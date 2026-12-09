// session_search: hybrid ranking, exact strings, fallback to word search with its reason, time budget, one hit per turn.
import { test, expect, beforeAll, afterAll, beforeEach } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { EMBEDDING_MISSING, type EmbeddingApi } from "../embedding-link.ts";
import { runPass } from "../indexer.ts";
import { fuse, searchLimit, searchSessions, snippet } from "../search.ts";
import { storeDir } from "../agent-dir.ts";
import { fakeApi } from "./fake-embedding-api.ts";
import { assistant, branchSummary, header, tempRoot, toolResult, user, writeSession } from "./helpers.ts";

let suite: string;
let agent: string;
let n = 0;
const saved = process.env.PI_CODING_AGENT_DIR;

beforeAll(() => {
	suite = tempRoot("search");
});
afterAll(() => {
	if (saved === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = saved;
	fs.rmSync(suite, { recursive: true, force: true });
});
beforeEach(() => {
	agent = path.join(suite, `case-${++n}`, "agent");
	fs.mkdirSync(agent, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = agent;
});

const conv = (id: string, q: string, a: string, cwd = "/work/demo") => [header(cwd, id), user(`${id}-u`, null, q), assistant(`${id}-a`, `${id}-u`, [{ text: a }])];

async function build(embedding?: EmbeddingApi) {
	const result = await runPass(storeDir(), path.join(agent, "sessions"), { duty: 1, embedding });
	expect(result.error).toBeUndefined();
}

function seed() {
	writeSession(agent, "--proj--", "s1.jsonl", [
		...conv("s1", "Why did we stop it?", "The daemon started on every host caused crash loops, so one service per computer was dropped."),
		toolResult("s1-r", "s1-a", "none", "bash", "unused"),
	]);
	writeSession(agent, "--proj--", "s2.jsonl", conv("s2", "What port does it use?", "It listens on port 18765 and the file is embedding.ts in the repo.", "/work/other"));
	writeSession(agent, "--proj--", "s3.jsonl", conv("s3", "Weather chat", "Nothing about computers here, only rain and sun and tea."));
	writeSession(agent, "--proj--", "s4.jsonl", [header("/work/demo", "s4"), user("s4-u", null, "Check the error"), assistant("s4-a", "s4-u", [{ text: "Found it." }]), branchSummary("s4-b", "s4-a", "Hash 3f9a1c7e2b4d5a6f7081920a3b4c5d6e7f8091a2 was the bad commit.")]);
}

test("meaning search finds a chunk that shares no word with the query, and the answer says which method ran", async () => {
	const { api } = fakeApi();
	seed();
	await build(api);
	const r = await searchSessions({ query: "machine launch failure" }, { embedding: api });
	expect(r.mode).toBe("hybrid");
	expect(r.text.split("\n")[0]).toContain("의미 검색 + 단어 검색 (test/embed-1)");
	const first = r.text.split("\n\n")[1];
	expect(first).toContain("s1.jsonl");
	expect(first).toContain("항목 id: s1-u");
	expect(first).toContain("/work/demo");
	expect(first).toMatch(/의미 #1/);
});

test("vector coverage excludes tool-only pieces and disappears when embedding finishes", async () => {
	const { api } = fakeApi();
	writeSession(agent, "--proj--", "original.jsonl", conv("original", "Check the daemon", "The daemon is running."));
	await build(api);
	writeSession(agent, "--proj--", "tool.jsonl", [header(), user("tool-u", null, ""), toolResult("tool-r", "tool-u", "none", "bash", "daemon check")]);
	writeSession(agent, "--proj--", "later.jsonl", conv("later", "Check the process", "The process is still running."));
	await build();
	const search = () => searchSessions({ query: "daemon" }, { embedding: api });
	const partial = await search();
	expect(partial.mode).toBe("hybrid");
	expect(partial.text.split("\n")[0]).toContain("의미 벡터 1/2개");
	expect(partial.text).toContain("tool.jsonl");
	await build(api);
	const complete = await search();
	expect(complete.mode).toBe("hybrid");
	expect(complete.text.split("\n")[0]).not.toContain("의미 벡터");
});

test("a tool-only index does not claim that document vectors are still being built", async () => {
	const { api } = fakeApi();
	writeSession(agent, "--proj--", "tool.jsonl", [header(), user("u", null, ""), toolResult("r", "u", "none", "bash", "daemon check")]);
	await build(api);
	const r = await searchSessions({ query: "daemon" }, { embedding: api });
	expect(r.mode).toBe("lexical");
	expect(r.reason).toBe("임베딩할 조각이 없음");
	expect(r.text).toContain("tool.jsonl");
});

test("an exact string (port, file name, hash prefix) finds its chunk even when meaning search disagrees", async () => {
	const { api } = fakeApi();
	seed();
	await build(api);
	for (const [q, file] of [["18765", "s2.jsonl"], ["embedding.ts", "s2.jsonl"], ["3f9a1c7", "s4.jsonl"]] as const) {
		const r = await searchSessions({ query: q }, { embedding: api });
		expect(r.mode).toBe("hybrid");
		expect(r.text.split("\n\n")[1]).toContain(file);
		expect(r.text.split("\n\n")[1]).toContain("단어 #1");
	}
});

test("without the provider extension the word search answers and says the extension is missing", async () => {
	seed();
	await build();
	for (const embedding of [undefined, () => undefined, () => { throw new Error("stale pi"); }]) {
		const r = await searchSessions({ query: "18765" }, { embedding });
		expect(r.mode).toBe("lexical");
		expect(r.reason).toBe(EMBEDDING_MISSING);
		expect(r.text).toContain(`이유: ${EMBEDDING_MISSING}`);
		expect(r.text.split("\n\n")[1]).toContain("s2.jsonl");
	}
});

test("a server that cannot be reached gives the word search answer and names the reason", async () => {
	const { api } = fakeApi({ down: true });
	seed();
	await build();
	const r = await searchSessions({ query: "18765" }, { embedding: api });
	expect(r.mode).toBe("lexical");
	expect(r.text.split("\n")[0]).toContain("검색 방식: 단어 검색");
	expect(r.text).toContain("이유: 임베딩 서버를 쓸 수 없음: unreachable (connection refused)");
	expect(r.text.split("\n\n")[1]).toContain("s2.jsonl");
});

test("a server that answers too slowly does not hold the search past the settings' time budget", async () => {
	const fake = fakeApi();
	seed();
	await build(fake.api);
	fake.opt.delayMs = 3000;
	fake.opt.settings = { timeoutMs: 300 };
	const t = Date.now();
	const r = await searchSessions({ query: "embedding.ts" }, { embedding: fake.api });
	expect(Date.now() - t).toBeLessThan(1500);
	expect(r.mode).toBe("lexical");
	expect(r.text.split("\n\n")[1]).toContain("s2.jsonl");
});

test("embedding turned off, no address, an unusable settings file, or vectors not built yet each answer with the word search and say why", async () => {
	seed();
	await build();
	const fake = fakeApi({ settings: { mode: "off" } });
	expect((await searchSessions({ query: "daemon" }, { embedding: fake.api })).reason).toContain("꺼져 있음");
	fake.opt.settings = { url: "" };
	expect((await searchSessions({ query: "daemon" }, { embedding: fake.api })).reason).toContain("주소가 설정되지 않음");
	// The query still goes to the provider without an address: it may ask for one on the first search.
	expect(fake.calls.at(-1)?.kind).toBe("query");
	fake.opt.settings = { invalid: "JSON이 아님" };
	expect((await searchSessions({ query: "daemon" }, { embedding: fake.api })).reason).toContain("설정 파일을 쓸 수 없음: JSON이 아님");
	fake.opt.settings = {};
	const r = await searchSessions({ query: "daemon" }, { embedding: fake.api });
	expect(r.reason).toContain("벡터가 아직 없음");
	expect(r.text.split("\n\n")[1]).toContain("s1.jsonl");
});

test("vectors made with another model are not compared with the query", async () => {
	const fake = fakeApi({ model: "test/embed-1" });
	seed();
	await build(fake.api);
	fake.opt.model = "test/embed-2";
	const r = await searchSessions({ query: "daemon" }, { embedding: fake.api });
	expect(r.mode).toBe("lexical");
	expect(r.reason).toContain("다름");
});

test("one result per turn, however many pieces matched", async () => {
	writeSession(agent, "--proj--", "long.jsonl", conv("l", "Explain widgets", `widget ${"filler ".repeat(100)}\n\n`.repeat(8)));
	await build();
	const r = await searchSessions({ query: "widget", limit: 10 });
	expect(r.returned).toBe(1);
});

test("no index yet, empty query and limits", async () => {
	expect((await searchSessions({ query: "anything" })).text).toContain("아직 색인된 세션이 없습니다");
	expect((await searchSessions({ query: "  " })).returned).toBe(0);
	expect(searchLimit(undefined)).toBe(5);
	expect(searchLimit(null)).toBe(5);
	expect(searchLimit("null")).toBe(5);
	expect(searchLimit(0)).toBe(5);
	expect(searchLimit(7)).toBe(7);
	expect(searchLimit(500)).toBe(20);
});

test("a query nothing matches says so", async () => {
	seed();
	await build();
	expect((await searchSessions({ query: "zzzqqq" })).text).toContain("일치하는 항목이 없습니다");
});

test("fuse weighs the word ranking up and keeps chunks found by one list", () => {
	const lex = [{ doc: 1 }, { doc: 2 }];
	const sem = [{ doc: 3 }, { doc: 1 }];
	const even = fuse(lex, sem, 1);
	expect(even[0].seq).toBe(1);
	const exact = fuse([{ doc: 2 }, { doc: 1 }], [{ doc: 3 }], 2.5);
	expect(exact[0].seq).toBe(2);
	expect(exact.map((r) => r.seq).sort()).toEqual([1, 2, 3]);
});

test("snippet is centred on the query terms and falls back to the opening", () => {
	const text = `${"intro ".repeat(200)}the needle sits here ${"outro ".repeat(200)}`;
	const s = snippet(text, ["needle"]);
	expect(s).toContain("needle");
	expect(s.length).toBeLessThan(460);
	expect(snippet("short text", ["absent"])).toBe("short text");
	expect(snippet(text, ["absent"]).startsWith("intro")).toBe(true);
});
