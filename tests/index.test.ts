// The extension wiring: the tool, who indexes, and what the tool returns.
import { test, expect, beforeAll, afterAll, beforeEach } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import extension from "../index.ts";
import { EMBEDDING_MISSING, type EmbeddingApi } from "../embedding-link.ts";
import { runPass, tryWriterLock } from "../indexer.ts";
import { openForWrite, type StoreReader, storeFor } from "../store.ts";
import { storeDir } from "../agent-dir.ts";
import { eventsFor, fakeApi } from "./fake-embedding-api.ts";
import { assistant, header, jsonl, tempRoot, user, writeSession } from "./helpers.ts";

let suite: string;
let agent: string;
let n = 0;
const saved = { dir: process.env.PI_CODING_AGENT_DIR, child: process.env.PI_SUBAGENT_CHILD, delay: process.env.PI_SESSION_SEARCH_START_DELAY_MS };

beforeAll(() => {
	suite = tempRoot("index");
});
afterAll(() => {
	for (const [k, v] of [["PI_CODING_AGENT_DIR", saved.dir], ["PI_SUBAGENT_CHILD", saved.child], ["PI_SESSION_SEARCH_START_DELAY_MS", saved.delay]] as const) {
		if (v === undefined) delete process.env[k];
		else process.env[k] = v;
	}
	fs.rmSync(suite, { recursive: true, force: true });
});
beforeEach(() => {
	agent = path.join(suite, `case-${++n}`, "agent");
	fs.mkdirSync(agent, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = agent;
	process.env.PI_SESSION_SEARCH_START_DELAY_MS = "0";
	delete process.env.PI_SUBAGENT_CHILD;
});

/** Load the extension into a stand-in `pi`; `provider` answers on its event bus as pi-embedding-gemma2 does. */
function load(provider?: { current: EmbeddingApi | undefined }) {
	const handlers: Record<string, ((...a: any[]) => any)[]> = {};
	const tools: any[] = [];
	const events = { emit: (channel: string, data: unknown) => eventsFor(provider?.current).emit(channel, data) };
	extension({ on: (e: string, h: any) => void (handlers[e] ??= []).push(h), registerTool: (t: any) => void tools.push(t), events } as any);
	const fire = async (e: string, ctx?: unknown) => {
		for (const h of handlers[e] ?? []) await h({}, ctx);
	};
	return { tools, fire };
}
const seed = () => writeSession(agent, "--proj--", "a.jsonl", [header("/work/demo", "a"), user("a-u", null, "question about the harbor tide"), assistant("a-a", "a-u", [{ text: "the answer mentions the lighthouse" }])]);
const until = async (ok: () => boolean) => {
	for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 30));
};

const indexed = (count: (r: StoreReader) => number) => {
	const r = storeFor(storeDir()).read();
	try {
		return count(r) > 0;
	} finally {
		r.close();
	}
};

test("registers session_search with a query and an optional limit", () => {
	const { tools } = load();
	expect(tools.map((t) => t.name)).toEqual(["session_search"]);
	const props = tools[0].parameters.properties;
	expect(Object.keys(props).sort()).toEqual(["limit", "query"]);
	expect(tools[0].parameters.required).toEqual(["query"]);
});

test("a session indexes in the background and the tool then finds the conversation", async () => {
	seed();
	const { tools, fire } = load();
	await fire("session_start");
	try {
		await until(() => indexed((r) => r.chunkCount));
		const r = await tools[0].execute("id", { query: "lighthouse" });
		expect(r.content[0].text).toContain("a.jsonl");
		expect(r.content[0].text).toContain("a-u");
		expect(r.details.returned).toBe(1);
		expect(r.details.latencyMs).toBeGreaterThanOrEqual(0);
		expect(r.details.rssBeforeBytes).toBeGreaterThan(0);
		expect(r.details.rssAfterBytes).toBeGreaterThan(0);
		expect(r.details).not.toHaveProperty("vectorLoadMs");
		expect(r.details.reason).toBe(EMBEDDING_MISSING);
	} finally {
		await fire("session_shutdown");
	}
});

test("with the provider on the event bus, the background makes vectors and the tool answers by meaning too", async () => {
	seed();
	const provider = { current: fakeApi().api as EmbeddingApi | undefined };
	const { tools, fire } = load(provider);
	await fire("session_start");
	try {
		await until(() => indexed((r) => r.vectorCount));
		const r = await tools[0].execute("id", { query: "lighthouse" });
		expect(r.details.mode).toBe("hybrid");
		expect(r.details.vectorLoadMs).toBeGreaterThanOrEqual(0);
		const cached = await tools[0].execute("cached", { query: "lighthouse" });
		expect(cached.details.mode).toBe("hybrid");
		expect(cached.details).not.toHaveProperty("vectorLoadMs");
		expect(r.content[0].text.split("\n")[0]).toContain("의미 검색 + 단어 검색 (test/embed-1)");
		// The provider is looked up for every search: once it is gone, word search answers.
		provider.current = undefined;
		const after = await tools[0].execute("id", { query: "lighthouse" });
		expect(after.details.reason).toBe(EMBEDDING_MISSING);
	} finally {
		await fire("session_shutdown");
	}
});

const withSessionDir = (dir: string) => ({ sessionManager: { getSessionDir: () => dir } });
const writeAt = (file: string, entries: object[]) => {
	fs.mkdirSync(path.dirname(file), { recursive: true });
	fs.writeFileSync(file, jsonl(entries));
	const t = new Date(Date.now() - 3600_000);
	fs.utimesSync(file, t, t);
};
const session = (keyword: string) => [header(), user("u1", null, `find the ${keyword} marker`)];

test("the default and team roots use the same filters and show distinct session labels", async () => {
	const sessions = path.join(agent, "sessions");
	const team = path.join(agent, "teams", "team-one", "sessions");
	seed();
	writeAt(path.join(sessions, "project", "runs", "session.jsonl"), session("childmarker"));
	writeAt(path.join(team, "2026-01-01_run1.jsonl"), session("teammarker"));
	writeAt(path.join(team, "subagent-artifacts", "artifact.jsonl"), session("artifactmarker"));
	writeAt(path.join(team, "bad.jsonl"), [user("u1", null, "invalidmarker")]);
	writeAt(path.join(agent, "teams", "team-one", "other", "outside.jsonl"), session("outsidemarker"));
	const { tools, fire } = load();
	for (const root of [path.join(sessions, "project"), team]) {
		await fire("session_start", withSessionDir(root));
		await fire("session_shutdown");
	}
	const result = await runPass(storeDir(), sessions, { duty: 1 });
	expect(result.error).toBeUndefined();
	expect(result.index?.added).toBe(3);
	const execute = (query: string) => tools[0].execute("id", { query });
	expect((await execute("teammarker")).content[0].text).toContain("pi-team 구성원 실행");
	expect((await execute("childmarker")).content[0].text).toContain("하위 에이전트 실행");
	for (const q of ["artifactmarker", "invalidmarker", "outsidemarker"]) expect((await execute(q)).details.returned).toBe(0);
	const db = openForWrite(storeDir());
	try {
		expect(db.additionalSessionRoots()).toEqual([]);
	} finally {
		db.close();
	}
});

test("custom roots reported under a held lock are remembered by later writers", async () => {
	const dirs = ["custom-one", "custom-two", "missing"].map((d) => path.join(path.dirname(agent), d));
	writeAt(path.join(dirs[0], "one.jsonl"), session("customone"));
	writeAt(path.join(dirs[1], "two.jsonl"), session("customtwo"));
	writeAt(path.join(dirs[0], "subagent-artifacts", "artifact.jsonl"), session("ignoredartifact"));
	writeAt(path.join(dirs[0], "other", "nested.jsonl"), session("ignorednested"));
	writeAt(path.join(dirs[1], "bad.jsonl"), [user("u1", null, "invalidcustom")]);
	const lock = tryWriterLock(storeDir());
	expect(lock).toBeDefined();
	try {
		for (const dir of dirs) {
			const { fire } = load();
			await fire("session_start", withSessionDir(dir));
			await fire("session_shutdown");
		}
		expect(indexed((r) => r.chunkCount)).toBe(false);
	} finally {
		lock?.release();
	}
	const sessions = path.join(agent, "sessions");
	const first = await runPass(storeDir(), sessions, { duty: 1 });
	expect(first.error).toBeUndefined();
	expect(first.index?.added).toBe(2);
	writeAt(path.join(dirs[1], "later.jsonl"), session("customlater"));
	const next = await runPass(storeDir(), sessions, { duty: 1 });
	expect(next.error).toBeUndefined();
	expect(next.index?.added).toBe(1);
	const { tools } = load();
	for (const q of ["customone", "customtwo", "customlater"]) expect((await tools[0].execute("id", { query: q })).details.returned).toBe(1);
});

test("an unreadable or mismatched root request is dropped without stopping the pass", async () => {
	seed();
	const custom = path.join(path.dirname(agent), "custom-ok");
	writeAt(path.join(custom, "ok.jsonl"), session("customok"));
	const lock = tryWriterLock(storeDir());
	try {
		const { fire } = load();
		await fire("session_start", withSessionDir(custom));
		await fire("session_shutdown");
	} finally {
		lock?.release();
	}
	const pending = path.join(storeDir(), "session-roots.pending");
	const unreadable = path.join(pending, `${"a".repeat(64)}.root`);
	const mismatched = path.join(pending, `${"b".repeat(64)}.root`);
	fs.writeFileSync(unreadable, "/somewhere/else");
	fs.chmodSync(unreadable, 0o000);
	fs.writeFileSync(mismatched, "/not/the/hash/of/this/path");
	const r = await runPass(storeDir(), path.join(agent, "sessions"), { duty: 1 });
	expect(r.error).toBeUndefined();
	expect(r.index?.added).toBe(2);
	expect(fs.readdirSync(pending)).toEqual([]);
	const { tools } = load();
	expect((await tools[0].execute("id", { query: "customok" })).details.returned).toBe(1);
});

test("a subagent child neither indexes nor registers a custom root", async () => {
	process.env.PI_SUBAGENT_CHILD = "1";
	seed();
	const { tools, fire } = load();
	await fire("session_start", withSessionDir(path.join(path.dirname(agent), "child-external")));
	await new Promise((r) => setTimeout(r, 300));
	expect(fs.existsSync(storeDir())).toBe(false);
	const r = await tools[0].execute("id", { query: "lighthouse" });
	expect(r.content[0].text).toContain("아직 색인된 세션이 없습니다");
	await fire("session_shutdown");
});
