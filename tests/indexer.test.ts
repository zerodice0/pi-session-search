// The writer side: which files are indexed, incremental passes, de-duplication, embedding in small
// batches, the writer lock, and what a reader sees while the writer works.
import { test, expect, beforeAll, afterAll, beforeEach } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { EMBED_BATCH, embedPending, indexSessions, listSessionFiles, runPass, tryWriterLock } from "../indexer.ts";
import { appendChunks, appendVectors, openForWrite, readState, Store, storeDir, storeFor, useVectorModel, writerLockFile } from "../store.ts";
import { fakeApi } from "./fake-embedding-api.ts";
import { assistant, header, tempRoot, toolResult, user, writeSession, jsonl } from "./helpers.ts";

let suite: string;
let agent: string;
let dir: string;
let sessions: string;
let n = 0;
const saved = process.env.PI_CODING_AGENT_DIR;

beforeAll(() => {
	suite = tempRoot("indexer");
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
	dir = storeDir();
	sessions = path.join(agent, "sessions");
});

const simple = (id: string, q: string, a: string, cwd = "/work/demo") => [header(cwd, id), user(`${id}-u`, null, q), assistant(`${id}-a`, `${id}-u`, [{ text: a }])];
const opened = async () => {
	openForWrite(dir);
	const store = storeFor(dir);
	await store.refresh();
	return store;
};

test("session files are found in project folders and in subagent run folders, artifacts are skipped", () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	writeSession(agent, "--proj--/2026_x/run-id/run-0", "session.jsonl", simple("b", "question about beta", "answer about beta"));
	writeSession(agent, "--proj--/subagent-artifacts", "run_transcript.jsonl", simple("c", "question about gamma", "answer about gamma"));
	fs.writeFileSync(path.join(sessions, "--proj--", "notes.md"), "not a session");
	const files = listSessionFiles(sessions).map((f) => path.relative(sessions, f.file)).sort();
	expect(files).toEqual(["--proj--/2026_x/run-id/run-0/session.jsonl", "--proj--/a.jsonl"]);
});

test("a pass indexes new files once, skips unchanged ones and reads a grown file again without duplicating", async () => {
	const file = writeSession(agent, "--proj--", "a.jsonl", simple("a", "first question about alpha", "first answer about alpha"));
	const store = await opened();
	const first = await indexSessions(store, sessions, { duty: 1 });
	expect(first.added).toBe(1);
	expect(store.chunkCount).toBe(1);
	expect(readState(dir).files[file]).toBeDefined();
	const again = await indexSessions(store, sessions, { duty: 1 });
	expect(again.parsed).toBe(0);
	// The session continues: one more turn is appended to the same file.
	fs.appendFileSync(file, jsonl([user("a-u2", "a-a", "second question about beta"), assistant("a-a2", "a-u2", [{ text: "second answer about beta" }])]));
	const t = new Date(Date.now() - 3600_000);
	fs.utimesSync(file, t, t);
	const grown = await indexSessions(store, sessions, { duty: 1 });
	expect(grown.parsed).toBe(1);
	expect(grown.added).toBe(1);
	expect(store.chunkCount).toBe(2);
});

test("a file written to a moment ago is left for a later pass", async () => {
	writeSession(agent, "--proj--", "live.jsonl", simple("l", "question being asked right now", "answer still being written"), 1000);
	const store = await opened();
	const r = await indexSessions(store, sessions, { duty: 1 });
	expect(r.deferred).toBe(1);
	expect(store.chunkCount).toBe(0);
	const later = await indexSessions(store, sessions, { duty: 1, now: () => Date.now() + 10 * 60_000 });
	expect(later.added).toBe(1);
});

test("a fork that repeats earlier turns adds only the new content", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "shared question about gamma", "shared answer about gamma"));
	const fork = [...simple("b", "shared question about gamma", "shared answer about gamma"), user("b-u2", "b-a", "new question after the fork"), assistant("b-a2", "b-u2", [{ text: "new answer after the fork" }])];
	writeSession(agent, "--proj-2--", "b.jsonl", fork);
	const store = await opened();
	const r = await indexSessions(store, sessions, { duty: 1 });
	expect(r.added).toBe(2);
	expect(store.chunkCount).toBe(2);
});

test("a file that cannot be a session is remembered and not read again", async () => {
	const file = writeSession(agent, "--proj--", "odd.jsonl", [{ hello: "world" }]);
	const store = await opened();
	await indexSessions(store, sessions, { duty: 1 });
	expect(readState(dir).files[file]).toBeDefined();
	expect((await indexSessions(store, sessions, { duty: 1 })).parsed).toBe(0);
});

test("documents are embedded two at a time, conversation first and tool-only pieces last", async () => {
	const fake = fakeApi();
	// The first piece of this turn holds the conversation; the second holds only tool lines.
	const calls = Array.from({ length: 6 }, (_, i) => ({ call: { id: `c${i}`, name: "bash", args: { command: `echo laterpieceonly ${i} ${"x".repeat(80)}` } } }));
	const long = [header("/work/demo", "l"), user("l-u", null, "long question"), assistant("l-a", "l-u", [{ text: "word ".repeat(310) }, ...calls])];
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about the server", "answer about the daemon"));
	writeSession(agent, "--proj--", "b.jsonl", simple("b", "question about a crash", "answer about an error"));
	writeSession(agent, "--proj--", "c.jsonl", simple("c", "question about a signature", "answer about codesign"));
	writeSession(agent, "--proj--", "e.jsonl", long);
	const store = await opened();
	await indexSessions(store, sessions, { duty: 1 });
	const total = store.chunkCount;
	const r = await embedPending(store, { duty: 1, embedding: fake.api });
	expect(r.more).toBe(false);
	expect(r.embedded).toBe(total);
	await store.refresh();
	expect(store.vectorCount).toBe(total);
	expect(store.modelInfo?.model).toBe("test/embed-1");
	const reqs = fake.docRequests();
	expect(reqs.length).toBeGreaterThanOrEqual(Math.ceil(total / EMBED_BATCH));
	for (const q of reqs) expect(q.docs!.length).toBeLessThanOrEqual(EMBED_BATCH);
	const texts = reqs.flatMap((q) => q.docs!.map((d) => d.text));
	const toolOnlyAt = texts.findIndex((t) => t.includes("laterpieceonly") && !t.includes("사용자:") && !t.includes("어시스턴트:"));
	expect(toolOnlyAt).toBe(texts.length - 1);
});

test("when the embedding server is down, embedding stops without an error and indexing still worked", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	const store = await opened();
	await indexSessions(store, sessions, { duty: 1 });
	const r = await embedPending(store, { duty: 1, embedding: fakeApi({ down: true }).api });
	expect(r.embedded).toBe(0);
	expect(r.stopped).toBe("embedding server unavailable");
	expect(r.more).toBe(true);
	expect(store.chunkCount).toBe(1);
});

test("without the provider extension no vectors are made, and a lookup is asked again for every batch", async () => {
	for (const id of ["a", "b", "c", "d", "e"]) writeSession(agent, "--proj--", `${id}.jsonl`, simple(id, `question about ${id}`, `answer about ${id}`));
	const store = await opened();
	await indexSessions(store, sessions, { duty: 1 });
	expect(await embedPending(store, { duty: 1 })).toEqual({ embedded: 0, stopped: "embedding extension not found", more: true });
	// The provider answers for the first batch, then goes away (as after /reload).
	const fake = fakeApi();
	let lookups = 0;
	const r = await embedPending(store, { duty: 1, embedding: () => (++lookups === 1 ? fake.api : undefined) });
	expect(r).toEqual({ embedded: EMBED_BATCH, stopped: "embedding extension not found", more: true });
	expect(lookups).toBe(2);
	const again = await embedPending(store, { duty: 1, embedding: fake.api });
	expect(again.more).toBe(false);
	await store.refresh();
	expect(store.vectorCount).toBe(store.chunkCount);
});

test("a changed embedding model drops the vectors made with the old one", async () => {
	const store = await opened();
	appendChunks(dir, [{ id: "a".repeat(16), file: "/f", entry: "e", ts: "2026-01-01T00:00:00Z", cwd: "/c", kind: "turn", part: 0, parts: 1, head: "", text: "alpha text here" }]);
	useVectorModel(dir, { model: "m1", dim: 4, docFormat: "f" });
	appendVectors(dir, 4, [{ seq: 0, vector: new Float32Array([1, 0, 0, 0]) }]);
	await store.refresh();
	expect(store.vectorCount).toBe(1);
	useVectorModel(dir, { model: "m2", dim: 4, docFormat: "f" });
	await store.refresh();
	expect(store.vectorCount).toBe(0);
	expect(store.chunkCount).toBe(1);
	expect(store.modelInfo?.model).toBe("m2");
});

test("a reader sees only complete lines, and the writer cuts a torn tail before appending", async () => {
	openForWrite(dir);
	const rec = (id: string, text: string) => ({ id: id.padEnd(16, "0"), file: "/f", entry: "e", ts: "2026-01-01T00:00:00Z", cwd: "/c", kind: "turn" as const, part: 0, parts: 1, head: "", text });
	appendChunks(dir, [rec("a", "first chunk text")]);
	fs.appendFileSync(path.join(dir, "chunks.jsonl"), '{"id":"bbbb","file":"/f","te');
	const reader = new Store(dir);
	await reader.refresh();
	expect(reader.chunkCount).toBe(1);
	openForWrite(dir);
	appendChunks(dir, [rec("c", "third chunk text")]);
	await reader.refresh();
	expect(reader.chunkCount).toBe(2);
	expect(reader.readRecords([1]).get(1)?.text).toBe("third chunk text");
	// A vector record cut in half is ignored too.
	useVectorModel(dir, { model: "m", dim: 4, docFormat: "f" });
	appendVectors(dir, 4, [{ seq: 0, vector: new Float32Array([1, 0, 0, 0]) }]);
	fs.appendFileSync(path.join(dir, "vectors.bin"), Buffer.alloc(7));
	await reader.refresh();
	expect(reader.vectorCount).toBe(1);
	openForWrite(dir);
	expect(fs.statSync(path.join(dir, "vectors.bin")).size % 20).toBe(0);
});

test("refreshes that overlap load each chunk once, even when a load yields between slices", async () => {
	openForWrite(dir);
	const total = 4000;
	const words = (i: number) => Array.from({ length: 60 }, (_, k) => `w${(i * 7 + k) % 997}`).join(" ");
	appendChunks(dir, Array.from({ length: total }, (_, i) => ({ id: String(i).padStart(16, "0"), file: "/f", entry: `e${i}`, ts: "2026-01-01T00:00:00Z", cwd: "/c", kind: "turn" as const, part: 0, parts: 1, head: "", text: `사용자: ${words(i)}` })));
	// The search and the background pass of one process share this reader and refresh it at the same time.
	const reader = new Store(dir);
	await Promise.all([reader.refresh(), reader.refresh(), reader.refresh()]);
	expect(reader.chunkCount).toBe(total);
	expect(new Set(reader.ids()).size).toBe(total);
});

test("only one process writes: a second pass finds the lock taken, a dead holder's lock is taken over", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	const lock = tryWriterLock(dir)!;
	expect(lock).toBeDefined();
	expect((await runPass(dir, sessions, { duty: 1 })).locked).toBe(false);
	lock.release();
	const ok = await runPass(dir, sessions, { duty: 1 });
	expect(ok.locked).toBe(true);
	expect(ok.index?.added).toBe(1);
	expect(fs.existsSync(writerLockFile(dir))).toBe(false);
	// A lock whose pid is not running.
	fs.writeFileSync(writerLockFile(dir), "999999\ntoken\n");
	expect((await runPass(dir, sessions, { duty: 1 })).locked).toBe(true);
});
