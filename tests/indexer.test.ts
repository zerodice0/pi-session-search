// The writer side: which files are indexed, incremental passes, de-duplication, embedding in small
// batches, the writer lock, and what a reader sees while the writer works.
import { test, expect, beforeAll, afterAll, beforeEach, afterEach, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { EMBED_BATCH, embedPending, indexSessions, listSessionFiles, runPass, tryWriterLock } from "../indexer.ts";
import { databaseFile, FAILURE_RETRY_MS, openForWrite, readPasses, Store, storeFor, StoreWriter, withIndexState, writerLockFile } from "../store.ts";
import { workerLaunch } from "../index-client.ts";
import { queueSessionRoot } from "../session-roots.ts";
import { tryChildLock, watchWriterLock } from "../writer-lock.ts";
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


test("only settled changes or root requests spawn an indexing child; embedding writes stay in the parent", async () => {
	const file = writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"), 1000);
	expect((await runPass(dir, sessions)).child).toBeUndefined();
	expect(readPasses(dir)).toEqual([]);
	fs.utimesSync(file, 1, 1);
	const lock = tryWriterLock(dir)!;
	try { expect(await runPass(dir, sessions)).toEqual({ locked: false }); }
	finally { lock.release(); }
	const api = fakeApi().api;
	const embed = spyOn(api, "embedDocuments");
	const result = await runPass(dir, sessions, { duty: 1, embedding: api });
	expect(result.error).toBeUndefined();
	expect(result.child?.metrics?.rssPeakBytes).toBeGreaterThan(0);
	expect(embed).toHaveBeenCalledTimes(1);
	const [stats] = readPasses(dir);
	expect(stats).toMatchObject({ files_processed: 1, chunks_added: 1, vectors_added: 1, end_reason: "completed" });
	for (const field of ["started_at_ms", "duration_ms", "rss_start_bytes", "rss_end_bytes", "rss_peak_bytes", "db_bytes", "child_rss_peak_bytes"]) expect(Number(stats[field])).toBeGreaterThan(0);
	expect(Number(stats.max_loop_delay_ms)).toBeGreaterThanOrEqual(0);
	expect((await runPass(dir, sessions, { embedding: api })).child).toBeUndefined();
	expect(readPasses(dir)).toHaveLength(1);
});

test("a child guard prevents a new writer if the parent loses the main lock", () => {
	const parent = tryWriterLock(dir)!;
	const guard = tryChildLock(dir, parent.owner)!;
	expect(guard).toBeDefined();
	parent.release();
	try { expect(tryWriterLock(dir)).toBeUndefined(); }
	finally { guard.release(); }
	const next = tryWriterLock(dir);
	expect(next).toBeDefined();
	next?.release();
	expect(tryChildLock(dir, parent.owner)).toBeUndefined();
});

test("timeout kills a stuck worker, records why, and lets the next pass finish", async () => {
	writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"));
	const entry = path.join(agent, "hang.ts");
	fs.writeFileSync(entry, 'process.on("SIGTERM", () => {}); setInterval(() => {}, 1000);');
	const pass = await runPass(dir, sessions, { duty: 1, childTimeoutMs: 150, childEntry: entry });
	expect(pass.error).toBe("child_timeout");
	expect(readPasses(dir)[0].end_reason).toBe("child_timeout");
	expect(fs.existsSync(writerLockFile(dir))).toBe(false);
	expect((await runPass(dir, sessions, { duty: 1 })).index?.parsed).toBe(1);
});

test("cancelling a pass waits for its worker and releases the lock", async () => {
	writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"));
	const entry = path.join(agent, "wait.ts");
	const marker = path.join(agent, "started");
	fs.writeFileSync(entry, `import { writeFileSync } from "node:fs"; writeFileSync(${JSON.stringify(marker)}, String(process.pid)); setInterval(() => {}, 1000);`);
	const control = new AbortController();
	const pending = runPass(dir, sessions, { duty: 1, childEntry: entry, signal: control.signal, childTimeoutMs: 3_000 });
	try {
		for (let i = 0; i < 100 && !fs.existsSync(marker); i++) await Bun.sleep(10);
		expect(fs.existsSync(marker)).toBe(true);
		expect(tryWriterLock(dir)).toBeUndefined();
	} finally { control.abort(); await pending; }
	expect(readPasses(dir)[0].end_reason).toBe("stopped");
	expect(() => process.kill(Number(fs.readFileSync(marker, "utf8")), 0)).toThrow();
	expect(fs.existsSync(writerLockFile(dir))).toBe(false);
});

test("a version-three index can add metrics without invalidating existing readers", async () => {
	writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"));
	expect((await runPass(dir, sessions, { duty: 1 })).index?.added).toBe(1);
	const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
	const db = new DatabaseSync(databaseFile(dir));
	try {
		db.exec("DROP TABLE index_passes; DROP TABLE index_failures");
		expect(db.prepare("PRAGMA user_version").get()?.user_version).toBe(3);
		expect(readPasses(dir)).toEqual([]);
		writeSession(agent, "project", "b.jsonl", simple("b", "a different question", "a different reply"));
		expect((await runPass(dir, sessions, { duty: 1 })).index?.added).toBe(1);
		expect(db.prepare("PRAGMA user_version").get()?.user_version).toBe(3);
		expect(read((r) => r.chunkCount)).toBe(2);
		expect(readPasses(dir)).toHaveLength(1);
	} finally { db.close(); }
});

test("pass history keeps only the most recent 500 rows", () => {
	const store = opened();
	for (let i = 0; i < 507; i++) {
		store.recordPass({ startedAtMs: i, durationMs: 10, filesProcessed: 1, chunksAdded: 2, vectorsAdded: 0, endReason: "completed", rssStartBytes: 3, rssEndBytes: 4, rssPeakBytes: 5, maxLoopDelayMs: 0 });
	}
	const rows = readPasses(dir);
	expect(rows).toHaveLength(500);
	expect(rows[0].started_at_ms).toBe(506);
	expect(rows.at(-1)?.started_at_ms).toBe(7);
});


test("only known TypeScript runtimes can launch a worker", () => {
	const node = { executable: "/bin/node", release: "node", node: "22.19.0" };
	const bun = { ...node, executable: "/bin/bun", bun: "1.4.3" };
	expect(workerLaunch(node)).toEqual({ executable: node.executable });
	expect(workerLaunch({ ...node, node: "22.18.0" })).toBeUndefined();
	expect(workerLaunch({ ...node, node: "23.5.0" })).toBeUndefined();
	expect(workerLaunch({ ...node, typeStripping: false })).toBeUndefined();
	expect(workerLaunch({ ...node, standalone: true })).toBeUndefined();
	expect(workerLaunch({ ...node, executable: "/bin/unknown" })).toBeUndefined();
	expect(workerLaunch(bun)).toEqual({ executable: bun.executable, asBun: true });
	expect(workerLaunch({ ...bun, executable: "/bin/pi", entry: "/$bunfs/root/pi" })).toBeUndefined();
	expect(workerLaunch({ ...bun, entry: "/$bunfs/root/pi" })).toBeUndefined();
	expect(workerLaunch({ ...bun, entry: "B:/~BUN/root/pi" })).toBeUndefined();
});

test("an application executable indexes locally without trying to spawn a worker", async () => {
	writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"));
	const descriptor = Object.getOwnPropertyDescriptor(process, "execPath")!;
	Object.defineProperty(process, "execPath", { ...descriptor, value: path.join(agent, "pi") });
	try {
		const pass = await runPass(dir, sessions, { duty: 1 });
		expect(pass.error).toBeUndefined();
		expect(pass.index?.parsed).toBe(1);
		expect(pass.child).toBeUndefined();
		expect(readPasses(dir)[0].child_rss_peak_bytes).toBeNull();
	} finally { Object.defineProperty(process, "execPath", descriptor); }
});

const lacksPosixPermissions = process.platform === "win32" || process.getuid?.() === 0;

test.skipIf(lacksPosixPermissions)("a chmod 000 session does not trigger another worker until its fingerprint changes", async () => {
	writeSession(agent, "project", "ok.jsonl", simple("ok", "find the accessible file", "accessible answer"));
	const bad = writeSession(agent, "project", "bad.jsonl", simple("bad", "find the other file", "other answer"));
	fs.chmodSync(bad, 0o000);
	try {
		const first = await runPass(dir, sessions, { duty: 1 });
		expect(first.child?.done).toBe(true);
		expect(first.index?.parsed).toBe(1);
		expect(first.error).toBeUndefined();
		const again = await runPass(dir, sessions, { duty: 1 });
		expect(again.child).toBeUndefined();
		expect(readPasses(dir)).toHaveLength(1);
	} finally { fs.chmodSync(bad, 0o600); }
	fs.utimesSync(bad, 42, 42);
	expect((await runPass(dir, sessions, { duty: 1 })).index?.parsed).toBe(1);
	expect(read((r) => r.chunkCount)).toBe(2);
});

test("a failures table without the failure time is replaced instead of stopping every pass", async () => {
	writeSession(agent, "project", "a.jsonl", simple("a", "synthetic question", "synthetic reply"));
	expect((await runPass(dir, sessions, { duty: 1 })).index?.added).toBe(1);
	const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
	const db = new DatabaseSync(databaseFile(dir));
	try {
		db.exec(`DROP TABLE index_failures; CREATE TABLE index_failures (kind TEXT NOT NULL, file TEXT NOT NULL, size INTEGER NOT NULL, mtime_ms REAL NOT NULL, PRIMARY KEY (kind, file)) WITHOUT ROWID`);
	} finally { db.close(); }
	writeSession(agent, "project", "b.jsonl", simple("b", "a different question", "a different reply"));
	const pass = await runPass(dir, sessions, { duty: 1 });
	expect(pass.error).toBeUndefined();
	expect(pass.index?.added).toBe(1);
	const after = new DatabaseSync(databaseFile(dir), { readOnly: true });
	try {
		expect(after.prepare("PRAGMA table_info(index_failures)").all().map((r) => r.name)).toContain("failed_at_ms");
	} finally { after.close(); }
});

test.skipIf(lacksPosixPermissions)("a session that failed is tried again after the retry time even when only its permissions were fixed", async () => {
	const bad = writeSession(agent, "project", "bad.jsonl", simple("bad", "find the fixed file", "fixed answer"));
	fs.chmodSync(bad, 0o000);
	try {
		expect((await runPass(dir, sessions, { duty: 1 })).index?.parsed).toBe(0);
	} finally { fs.chmodSync(bad, 0o600); }
	// chmod leaves size and mtime alone, so the failure still matches until it is old enough.
	expect((await runPass(dir, sessions, { duty: 1 })).child).toBeUndefined();
	const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
	const db = new DatabaseSync(databaseFile(dir));
	try {
		db.prepare("UPDATE index_failures SET failed_at_ms = ?").run(Date.now() - FAILURE_RETRY_MS - 1000);
	} finally { db.close(); }
	expect((await runPass(dir, sessions, { duty: 1 })).index?.parsed).toBe(1);
	expect(read((r) => r.chunkCount)).toBe(1);
});

test.skipIf(lacksPosixPermissions)("root requests that cannot be unlinked do not keep starting workers", async () => {
	const root = path.join(path.dirname(agent), "custom");
	fs.mkdirSync(root);
	const inbox = path.join(dir, "session-roots.pending");
	queueSessionRoot(dir, agent, root);
	const [name] = fs.readdirSync(inbox);
	const valid = path.join(inbox, name);
	const unreadable = path.join(inbox, `${"a".repeat(64)}.root`);
	fs.writeFileSync(unreadable, "discard this request", { mode: 0o000 });
	fs.chmodSync(inbox, 0o555);
	try {
		expect((await runPass(dir, sessions, { duty: 1 })).child?.done).toBe(true);
		expect(fs.readdirSync(inbox)).toHaveLength(2);
		expect((await runPass(dir, sessions, { duty: 1 })).child).toBeUndefined();
		expect(readPasses(dir)).toHaveLength(1);
		expect(withIndexState(dir, (state) => state?.roots)).toEqual([root]);
	} finally { fs.chmodSync(inbox, 0o700); }
	fs.utimesSync(valid, 42, 42);
	fs.utimesSync(unreadable, 42, 42);
	expect((await runPass(dir, sessions, { duty: 1 })).child?.done).toBe(true);
	expect(fs.readdirSync(inbox)).toEqual([]);
});

test("a settled session becomes word-searchable between embedding rounds of the same pass", async () => {
	for (let i = 0; i < 5; i++) {
		writeSession(agent, "project", `${i}.jsonl`, simple(`initial-${i}`, `backlog question ${i}`, `unique answer ${i}`));
	}
	const launches = path.join(agent, "launches");
	const entry = path.join(agent, "worker.ts");
	fs.writeFileSync(entry, `import { appendFileSync } from "node:fs";
		import ${JSON.stringify(new URL("../index-worker.ts", import.meta.url).href)};
		appendFileSync(${JSON.stringify(launches)}, ${JSON.stringify("started\n")});`);
	const api = fakeApi().api;
	const embed = api.embedDocuments;
	let time = Date.now();
	const clock = spyOn(Date, "now").mockImplementation(() => time);
	let calls = 0;
	let foundDuringEmbedding = false;
	api.embedDocuments = (docs, opts) => {
		if (++calls < 3) {
			if (calls === 2) writeSession(agent, "project", "later.jsonl", simple("later", "find the calendula", "another answer"));
			time += 60_001; // Force a new round while the backlog still remains.
		} else {
			foundDuringEmbedding = read((r) => r.lexical(["calendula"], 5).length > 0);
		}
		return embed(docs, opts);
	};
	try {
		const pass = await runPass(dir, sessions, { duty: 1, embedding: api, childEntry: entry });
		expect(pass.error).toBeUndefined();
		expect(foundDuringEmbedding).toBe(true);
		expect(fs.readFileSync(launches, "utf8")).toBe("started\nstarted\n");
		expect(readPasses(dir)).toMatchObject([{ files_processed: 6, chunks_added: 6, vectors_added: 6 }]);
	} finally { clock.mockRestore(); }
});

test("the writer and child locks recover despite a live pid when their heartbeat is stale", () => {
	const file = writerLockFile(dir);
	const parent = tryWriterLock(dir)!;
	const child = tryChildLock(dir, parent.owner)!;
	const old = new Date(Date.now() - 125_000);
	fs.utimesSync(file, old, old);
	// A stale parent does not bypass a recently refreshed child guard.
	expect(tryWriterLock(dir)).toBeUndefined();
	fs.utimesSync(`${file}.child`, old, old);
	const next = tryWriterLock(dir)!;
	try {
		expect(next.owner).toMatch(new RegExp(`^${process.pid}\\n[0-9a-f]+\\n$`));
		expect(next.owner).not.toBe(parent.owner);
		parent.release();
		child.release();
		expect(next.owns()).toBe(true);
		expect(tryChildLock(dir, parent.owner)).toBeUndefined();
	} finally { next.release(); }
});

test("heartbeats refresh a held lock and detect replacement before work resumes", () => {
	const parent = tryWriterLock(dir)!;
	const child = tryChildLock(dir, parent.owner)!;
	const parentBeat = watchWriterLock(parent);
	const childBeat = watchWriterLock(child);
	let time = performance.now();
	const clock = spyOn(performance, "now").mockImplementation(() => time);
	try {
		const file = writerLockFile(dir);
		const old = new Date(Date.now() - 125_000);
		fs.utimesSync(file, old, old);
		fs.utimesSync(`${file}.child`, old, old);
		time += 10_001;
		expect(parentBeat.lost()).toBe(false);
		expect(childBeat.lost()).toBe(false);
		expect(tryWriterLock(dir)).toBeUndefined();
		parent.release();
		time += 10_001;
		expect(parentBeat.lost()).toBe(true);
		expect(childBeat.lost()).toBe(true);
	} finally {
		clock.mockRestore();
		childBeat.stop();
		parentBeat.stop();
		child.release();
		parent.release();
	}
});
