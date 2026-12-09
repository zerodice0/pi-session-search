// session_search: hybrid ranking, exact strings, fallback to word search with its reason, time budget, one hit per turn.
import { test, expect, beforeAll, afterAll, beforeEach } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { resetEmbeddingState } from "../embedding.ts";
import { embedPending, indexSessions } from "../indexer.ts";
import { fuse, searchLimit, searchSessions, snippet } from "../search.ts";
import { openForWrite, storeDir, storeFor } from "../store.ts";
import { fakeServer } from "./fake-embed-server.ts";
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
	resetEmbeddingState();
	fs.rmSync(suite, { recursive: true, force: true });
});
beforeEach(() => {
	agent = path.join(suite, `case-${++n}`, "agent");
	fs.mkdirSync(agent, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = agent;
	resetEmbeddingState();
});

const useServer = (url: string, extra: object = {}) => fs.writeFileSync(path.join(agent, "embedding.json"), JSON.stringify({ mode: "on", url, timeoutMs: 1000, ...extra }));
const conv = (id: string, q: string, a: string, cwd = "/work/demo") => [header(cwd, id), user(`${id}-u`, null, q), assistant(`${id}-a`, `${id}-u`, [{ text: a }])];

async function build(withVectors: boolean) {
	const dir = storeDir();
	openForWrite(dir);
	const store = storeFor(dir);
	await store.refresh();
	await indexSessions(store, path.join(agent, "sessions"), { duty: 1 });
	if (withVectors) await embedPending(store, { duty: 1 });
	return store;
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
	const srv = fakeServer();
	useServer(srv.url);
	try {
		seed();
		await build(true);
		const r = await searchSessions({ query: "machine launch failure" });
		expect(r.mode).toBe("hybrid");
		expect(r.text.split("\n")[0]).toContain("의미 검색 + 단어 검색 (test/embed-1)");
		const first = r.text.split("\n\n")[1];
		expect(first).toContain("s1.jsonl");
		expect(first).toContain("항목 id: s1-u");
		expect(first).toContain("/work/demo");
		expect(first).toMatch(/의미 #1/);
	} finally {
		srv.stop();
	}
});

test("an exact string (port, file name, hash prefix) finds its chunk even when meaning search disagrees", async () => {
	const srv = fakeServer();
	useServer(srv.url);
	try {
		seed();
		await build(true);
		for (const [q, file] of [["18765", "s2.jsonl"], ["embedding.ts", "s2.jsonl"], ["3f9a1c7", "s4.jsonl"]] as const) {
			const r = await searchSessions({ query: q });
			expect(r.text.split("\n\n")[1]).toContain(file);
			expect(r.text.split("\n\n")[1]).toContain("단어 #1");
		}
	} finally {
		srv.stop();
	}
});

test("a wrong server address gives the word search answer and names the reason", async () => {
	useServer("http://127.0.0.1:9");
	seed();
	await build(false);
	const t = Date.now();
	const r = await searchSessions({ query: "18765" });
	expect(Date.now() - t).toBeLessThan(2500);
	expect(r.mode).toBe("lexical");
	expect(r.text.split("\n")[0]).toContain("검색 방식: 단어 검색");
	expect(r.text).toContain("이유: 임베딩 서버를 쓸 수 없음");
	expect(r.text.split("\n\n")[1]).toContain("s2.jsonl");
});

test("a server that answers too slowly does not hold the search past its time budget", async () => {
	const srv = fakeServer();
	useServer(srv.url);
	try {
		seed();
		await build(true);
		srv.opt.embedDelayMs = 3000;
		resetEmbeddingState();
		useServer(srv.url, { timeoutMs: 300 });
		const t = Date.now();
		const r = await searchSessions({ query: "embedding.ts" });
		expect(Date.now() - t).toBeLessThan(1500);
		expect(r.mode).toBe("lexical");
		expect(r.text.split("\n\n")[1]).toContain("s2.jsonl");
	} finally {
		srv.stop();
	}
});

test("embedding turned off, no address, or vectors not built yet each answer with the word search and say why", async () => {
	seed();
	await build(false);
	fs.writeFileSync(path.join(agent, "embedding.json"), JSON.stringify({ mode: "off", url: "http://127.0.0.1:9", timeoutMs: 500 }));
	expect((await searchSessions({ query: "daemon" })).reason).toContain("꺼져 있음");
	fs.writeFileSync(path.join(agent, "embedding.json"), JSON.stringify({ mode: "on", url: "", timeoutMs: 500 }));
	expect((await searchSessions({ query: "daemon" })).reason).toContain("주소가 설정되지 않음");
	const srv = fakeServer();
	try {
		useServer(srv.url);
		const r = await searchSessions({ query: "daemon" });
		expect(r.reason).toContain("벡터가 아직 없음");
		expect(r.text.split("\n\n")[1]).toContain("s1.jsonl");
	} finally {
		srv.stop();
	}
});

test("vectors made with another model are not compared with the query", async () => {
	const srv = fakeServer({ model: "test/embed-1" });
	useServer(srv.url);
	try {
		seed();
		await build(true);
		srv.opt.model = "test/embed-2";
		resetEmbeddingState();
		const r = await searchSessions({ query: "daemon" });
		expect(r.mode).toBe("lexical");
		expect(r.reason).toContain("다름");
	} finally {
		srv.stop();
	}
});

test("one result per turn, however many pieces matched", async () => {
	useServer("http://127.0.0.1:9");
	writeSession(agent, "--proj--", "long.jsonl", conv("l", "Explain widgets", `widget ${"filler ".repeat(100)}\n\n`.repeat(8)));
	await build(false);
	const r = await searchSessions({ query: "widget", limit: 10 });
	expect(r.returned).toBe(1);
});

test("no index yet, empty query and limits", async () => {
	useServer("http://127.0.0.1:9");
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
	useServer("http://127.0.0.1:9");
	seed();
	await build(false);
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
