// The writer side: which files are indexed, incremental passes, de-duplication, embedding in small
// batches, the writer lock, and what a reader sees while the writer works.
import { test, expect, beforeAll, afterAll, beforeEach, afterEach, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { EMBED_BATCH, embedPending, indexSessions, listSessionFiles, runPass, tryWriterLock } from "../indexer.ts";
import { databaseFile, openForWrite, Store, storeFor, StoreWriter, writerLockFile } from "../store.ts";
import { storeDir } from "../agent-dir.ts";
import { fakeApi } from "./fake-embedding-api.ts";
import { assistant, header, tempRoot, user, writeSession, jsonl } from "./helpers.ts";

let suite: string;
let agent: string;
let dir: string;
let sessions: string;
let n = 0;
let writer: StoreWriter | undefined;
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
const opened = () => (writer = openForWrite(dir));
afterEach(() => {
	try {
		writer?.close();
	} finally {
		writer = undefined;
	}
});
const read = <T>(get: (reader: ReturnType<Store["read"]>) => T) => {
	const r = storeFor(dir).read();
	try {
		return get(r);
	} finally {
		r.close();
	}
};
const indexed = (store: StoreWriter, file: string) => {
	const { size, mtimeMs } = fs.statSync(file);
	return store.indexed(file, size, mtimeMs);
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
	const store = opened();
	const first = await indexSessions(store, sessions, { duty: 1 });
	expect(first.added).toBe(1);
	expect(read((r) => r.chunkCount)).toBe(1);
	expect(indexed(store, file)).toBe(true);
	const again = await indexSessions(store, sessions, { duty: 1 });
	expect(again.parsed).toBe(0);
	// The session continues: one more turn is appended to the same file.
	fs.appendFileSync(file, jsonl([user("a-u2", "a-a", "second question about beta"), assistant("a-a2", "a-u2", [{ text: "second answer about beta" }])]));
	const t = new Date(Date.now() - 3600_000);
	fs.utimesSync(file, t, t);
	const grown = await indexSessions(store, sessions, { duty: 1 });
	expect(grown.parsed).toBe(1);
	expect(grown.added).toBe(1);
	expect(read((r) => r.chunkCount)).toBe(2);
});

test("a file written to a moment ago is left for a later pass", async () => {
	writeSession(agent, "--proj--", "live.jsonl", simple("l", "question being asked right now", "answer still being written"), 1000);
	const store = opened();
	const r = await indexSessions(store, sessions, { duty: 1 });
	expect(r.deferred).toBe(1);
	expect(read((r) => r.chunkCount)).toBe(0);
	const later = await indexSessions(store, sessions, { duty: 1, now: () => Date.now() + 10 * 60_000 });
	expect(later.added).toBe(1);
});

test("a fork that repeats earlier turns adds only the new content", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "shared question about gamma", "shared answer about gamma"));
	const fork = [...simple("b", "shared question about gamma", "shared answer about gamma"), user("b-u2", "b-a", "new question after the fork"), assistant("b-a2", "b-u2", [{ text: "new answer after the fork" }])];
	writeSession(agent, "--proj-2--", "b.jsonl", fork);
	const store = opened();
	const r = await indexSessions(store, sessions, { duty: 1 });
	expect(r.added).toBe(2);
	expect(read((r) => r.chunkCount)).toBe(2);
});

test("a file that cannot be a session is remembered and not read again", async () => {
	const file = writeSession(agent, "--proj--", "odd.jsonl", [{ hello: "world" }]);
	const store = opened();
	await indexSessions(store, sessions, { duty: 1 });
	expect(indexed(store, file)).toBe(true);
	expect((await indexSessions(store, sessions, { duty: 1 })).parsed).toBe(0);
});

test("every piece of a long answer is pending even without a speaker prefix", async () => {
	const answer = Array.from({ length: 6 }, (_, i) => `Paragraph ${i}: ${"continuation ".repeat(70)}`).join("\n\n");
	writeSession(agent, "--proj--", "long.jsonl", simple("long", "Explain the process", answer));
	const store = opened();
	const { added } = await indexSessions(store, sessions, { duty: 1 });
	const records = store.pending(100).map((seq) => store.readRecord(seq));
	expect(added).toBeGreaterThan(2);
	expect(records).toHaveLength(added);
	expect(records.some((r) => r.part > 0 && r.text.startsWith("Paragraph"))).toBe(true);
});

test("documents are embedded two at a time and tool-only pieces are still searchable without vectors", async () => {
	const fake = fakeApi();
	// The first piece of this turn holds the conversation; the second holds only tool lines.
	const calls = Array.from({ length: 6 }, (_, i) => ({ call: { id: `c${i}`, name: "bash", args: { command: `echo laterpieceonly ${i} ${"x".repeat(80)}` } } }));
	const long = [header("/work/demo", "l"), user("l-u", null, "long question"), assistant("l-a", "l-u", [{ text: "word ".repeat(310) }, ...calls])];
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about the server", "answer about the daemon"));
	writeSession(agent, "--proj--", "b.jsonl", simple("b", "question about a crash", "answer about an error"));
	writeSession(agent, "--proj--", "c.jsonl", simple("c", "question about a signature", "answer about codesign"));
	writeSession(agent, "--proj--", "e.jsonl", long);
	const store = opened();
	await indexSessions(store, sessions, { duty: 1 });
	const total = read((r) => r.chunkCount);
	const r = await embedPending(store, { duty: 1, embedding: fake.api });
	expect(r.more).toBe(false);
	expect(r.embedded).toBe(total - 1);
	expect(read((r) => r.vectorCount)).toBe(total - 1);
	expect(read((r) => r.modelInfo)?.model).toBe("test/embed-1");
	const reqs = fake.docRequests();
	expect(reqs).toHaveLength(Math.ceil((total - 1) / EMBED_BATCH));
	for (const q of reqs) expect(q.docs!.length).toBeLessThanOrEqual(EMBED_BATCH);
	const texts = reqs.flatMap((q) => q.docs!.map((d) => d.text));
	const toolOnlyAt = texts.findIndex((t) => t.includes("laterpieceonly") && !t.includes("사용자:") && !t.includes("어시스턴트:"));
	expect(toolOnlyAt).toBe(-1);
	const found = read((r) => r.readRecords(r.lexical(["laterpieceonly"], 10).map((h) => h.doc)));
	expect([...found.values()].some((c) => !/(^|\n)(사용자|어시스턴트): /.test(c.text))).toBe(true);
});

test("when the embedding server is down, embedding stops without an error and indexing still worked", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	const store = opened();
	await indexSessions(store, sessions, { duty: 1 });
	const r = await embedPending(store, { duty: 1, embedding: fakeApi({ down: true }).api });
	expect(r.embedded).toBe(0);
	expect(r.stopped).toBe("embedding server unavailable");
	expect(r.more).toBe(true);
	expect(read((r) => r.chunkCount)).toBe(1);
});

test("without the provider extension no vectors are made, and a lookup is asked again for every batch", async () => {
	for (const id of ["a", "b", "c", "d", "e"]) writeSession(agent, "--proj--", `${id}.jsonl`, simple(id, `question about ${id}`, `answer about ${id}`));
	const store = opened();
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
	expect(read((r) => r.vectorCount)).toBe(read((r) => r.chunkCount));
});

test("a provider that reports a changed model rebuilds vectors even without new chunks", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	const store = opened();
	const fake = fakeApi();
	await indexSessions(store, sessions, { duty: 1 });
	await embedPending(store, { duty: 1, embedding: fake.api });
	expect(store.pending(1)).toEqual([]);
	fake.opt.model = "test/embed-2";
	const rebuilt = await embedPending(store, { duty: 1, embedding: fake.api });
	expect(rebuilt.embedded).toBe(1);
	expect(rebuilt.more).toBe(false);
	expect(read((r) => r.modelInfo?.model)).toBe("test/embed-2");
	expect(read((r) => r.chunkCount)).toBe(1);
});

test("a writer pass never opens a search view and closes its writer before releasing the lock", async () => {
	writeSession(agent, "--proj--", "a.jsonl", simple("a", "question about alpha", "answer about alpha"));
	const readSpy = spyOn(Store.prototype, "read");
	const realClose = StoreWriter.prototype.close;
	const closeSpy = spyOn(StoreWriter.prototype, "close").mockImplementation(function (this: StoreWriter) {
		expect(fs.existsSync(writerLockFile(dir))).toBe(true);
		realClose.call(this);
	});
	try {
		const result = await runPass(dir, sessions, { duty: 1, embedding: fakeApi().api });
		expect(result.error).toBeUndefined();
		expect(result.index?.added).toBe(1);
		expect(result.embed?.embedded).toBe(1);
		expect(readSpy).not.toHaveBeenCalled();
		expect(closeSpy).toHaveBeenCalledTimes(1);
		expect(fs.existsSync(writerLockFile(dir))).toBe(false);
		expect(fs.statSync(`${databaseFile(dir)}-wal`, { throwIfNoEntry: false })?.size ?? 0).toBe(0);
	} finally {
		readSpy.mockRestore();
		closeSpy.mockRestore();
	}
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
