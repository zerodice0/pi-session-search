/**
 * Background indexing. One pi process per host at a time holds the writer lock and runs passes: scan the
 * session files for new or changed ones, append their new chunks, then embed chunks that have no vector yet
 * in requests of `EMBED_BATCH` documents so queries from other sessions are not held up. The work is spread
 * out (`duty`) and yields to the event loop, so it never blocks a tool call.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";
import type { EmbeddingApi } from "./embedding-link.ts";
import { type LockFile, tryLockFile } from "./lockfile.ts";
import { SessionParser } from "./extract.ts";
import {
	type ChunkRecord,
	appendChunks,
	appendVectors,
	openForWrite,
	readState,
	Store,
	storeFor,
	useVectorModel,
	writeState,
	writerLockFile,
} from "./store.ts";

/** Documents per embedding request. Small, so a query from another session waits for at most one of them. */
export const EMBED_BATCH = 2;
const EMBED_TIMEOUT_MS = 30_000;
/** A session file written to more recently than this is left for a later pass: its last turn may still grow. */
export const SETTLE_MS = 2 * 60 * 1000;
const PAUSE_BETWEEN_EMBEDS_MS = 40;
const STATE_SAVE_EVERY = 25;
/** A writer lock whose pid cannot be read is left alone this long: its creator may not have written the pid yet. */
const LOCK_PID_GRACE_MS = 5000;
/** A writer lock that has not been touched for this long is taken over. */
const LOCK_STALE_MS = 2 * 60 * 1000;
const SKIP_DIRS = new Set(["subagent-artifacts"]);

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export interface SessionFile {
	file: string;
	size: number;
	mtimeMs: number;
}

/**
 * Every session file under `sessionsDir`: the sessions of each project folder and, deeper, the sessions
 * that subagents ran. The `subagent-artifacts` folders hold transcripts of those same runs in another format and are skipped.
 */
export function listSessionFiles(sessionsDir: string): SessionFile[] {
	const out: SessionFile[] = [];
	const walk = (dir: string) => {
		let entries: fs.Dirent[];
		try {
			entries = fs.readdirSync(dir, { withFileTypes: true });
		} catch {
			return;
		}
		for (const e of entries) {
			const full = path.join(dir, e.name);
			if (e.isDirectory()) {
				if (!SKIP_DIRS.has(e.name)) walk(full);
			} else if (e.isFile() && e.name.endsWith(".jsonl")) {
				try {
					const st = fs.statSync(full);
					out.push({ file: full, size: st.size, mtimeMs: st.mtimeMs });
				} catch {}
			}
		}
	};
	walk(sessionsDir);
	return out;
}

/** Spreads work out: after `pause`, sleeps so that about `duty` of the wall time was spent working. */
class Throttle {
	private since = Date.now();
	private duty: number;
	constructor(duty: number) {
		this.duty = duty;
	}
	async maybePause(sliceMs = 40): Promise<void> {
		if (Date.now() - this.since >= sliceMs) await this.pause();
	}
	async pause(): Promise<void> {
		const busy = Date.now() - this.since;
		if (this.duty < 1) await sleep(Math.min(2000, (busy * (1 - this.duty)) / this.duty));
		else await new Promise<void>((r) => setImmediate(r));
		this.since = Date.now();
	}
}

export interface PassOptions {
	/** Share of the time spent working, 0 < duty ≤ 1. Default 0.3. */
	duty?: number;
	/** Checked often; returns true to end the pass early. */
	stop?: () => boolean;
	/** Called as the pass makes progress, so its lock does not look abandoned. */
	touch?: () => void;
	/** Session files modified within this many ms are left for a later pass. */
	settleMs?: number;
	now?: () => number;
	/**
	 * The embedding API, or a lookup that finds it. A lookup is asked again for every batch, so a long pass
	 * notices when the provider extension went away (after `/reload`). Without an API no vectors are made.
	 */
	embedding?: EmbeddingSource;
}

export type EmbeddingSource = EmbeddingApi | (() => EmbeddingApi | undefined);

/** The API behind `source` now; undefined when there is none or the lookup fails. */
export function resolveEmbedding(source: EmbeddingSource | undefined): EmbeddingApi | undefined {
	try {
		return typeof source === "function" ? source() : source;
	} catch {
		return undefined;
	}
}

export interface IndexResult {
	files: number;
	parsed: number;
	deferred: number;
	added: number;
}

/** Append the chunks of new and changed session files. Call with the writer lock held and `store` refreshed. */
export async function indexSessions(store: Store, sessionsDir: string, opts: PassOptions = {}): Promise<IndexResult> {
	const dir = store.dir;
	const now = opts.now ?? Date.now;
	const settle = opts.settleMs ?? SETTLE_MS;
	const throttle = new Throttle(opts.duty ?? 0.3);
	const state = readState(dir);
	const seen = new Set(store.ids());
	const all = listSessionFiles(sessionsDir).sort((a, b) => b.mtimeMs - a.mtimeMs);
	const result: IndexResult = { files: all.length, parsed: 0, deferred: 0, added: 0 };
	// Files that disappeared stay indexed: their chunks are still worth finding.
	let sinceSave = 0;
	const save = () => {
		writeState(dir, state);
		sinceSave = 0;
	};
	for (const f of all) {
		if (opts.stop?.()) break;
		const done = state.files[f.file];
		if (done && done.size === f.size && done.mtimeMs === f.mtimeMs) continue;
		if (now() - f.mtimeMs < settle) {
			result.deferred++;
			continue;
		}
		const parser = new SessionParser();
		try {
			const rl = readline.createInterface({ input: fs.createReadStream(f.file, { encoding: "utf8", highWaterMark: 1 << 20 }), crlfDelay: Infinity });
			let n = 0;
			for await (const line of rl) {
				parser.feed(line);
				if ((++n & 31) === 0) await throttle.maybePause();
			}
		} catch {
			continue; // unreadable now; tried again next pass
		}
		const parsed = parser.finish();
		const records: ChunkRecord[] = [];
		for (const c of parsed.chunks) {
			if (seen.has(c.id)) continue;
			seen.add(c.id);
			records.push({ id: c.id, file: f.file, entry: c.entry, ts: c.ts, cwd: parsed.cwd ?? "", kind: c.kind, part: c.part, parts: c.parts, head: c.head, text: c.text });
		}
		appendChunks(dir, records);
		result.parsed++;
		result.added += records.length;
		state.files[f.file] = { size: f.size, mtimeMs: f.mtimeMs };
		opts.touch?.();
		if (++sinceSave >= STATE_SAVE_EVERY) save();
		await throttle.pause();
	}
	save();
	await store.refresh();
	return result;
}

export interface EmbedResultSummary {
	embedded: number;
	/** Why embedding ended before the backlog did; undefined when it ran to the end or to the time budget. */
	stopped?: string;
	/** Chunks without a vector remain. */
	more: boolean;
}

const oneLine = (s: string, n: number) => s.replace(/\s+/g, " ").trim().slice(0, n);

/** Embed chunks that have no vector, newest first, for at most `budgetMs`. Call with the writer lock held. */
export async function embedPending(store: Store, opts: PassOptions & { budgetMs?: number } = {}): Promise<EmbedResultSummary> {
	const dir = store.dir;
	const deadline = Date.now() + (opts.budgetMs ?? 60_000);
	const throttle = new Throttle(opts.duty ?? 0.3);
	let embedded = 0;
	for (;;) {
		await store.refresh();
		const todo = store.pending(400);
		if (!todo.length) return { embedded, more: false };
		let restart = false;
		for (let i = 0; i < todo.length && !restart; i += EMBED_BATCH) {
			if (opts.stop?.()) return { embedded, stopped: "stopped", more: true };
			if (Date.now() > deadline) return { embedded, more: true };
			const seqs = todo.slice(i, i + EMBED_BATCH);
			const recs = store.readRecords(seqs);
			const usable = seqs.filter((s) => recs.has(s));
			if (!usable.length) continue;
			const docs = usable.map((s) => {
				const r = recs.get(s)!;
				return { title: oneLine(r.head || (r.kind === "turn" ? r.text : "요약"), 80), text: r.text };
			});
			const api = resolveEmbedding(opts.embedding);
			if (!api) return { embedded, stopped: "embedding extension not found", more: true };
			const r = await api.embedDocuments(docs, { timeoutMs: EMBED_TIMEOUT_MS, batch: EMBED_BATCH }).catch(() => undefined);
			if (!r || r.vectors.length !== docs.length) return { embedded, stopped: "embedding server unavailable", more: true };
			const before = store.meta;
			const meta = useVectorModel(dir, r.info);
			if (before && (before.model !== meta.model || before.vecEpoch !== meta.vecEpoch) && store.vectorCount) restart = true;
			const dim = meta.dim!;
			appendVectors(dir, dim, usable.flatMap((seq, k) => (r.vectors[k].length === dim ? [{ seq, vector: r.vectors[k] }] : [])));
			embedded += usable.length;
			opts.touch?.();
			if (restart) break;
			await sleep(PAUSE_BETWEEN_EMBEDS_MS);
			await throttle.maybePause(500);
		}
		if (!restart && todo.length < 400) {
			await store.refresh();
			return { embedded, more: store.pending(1).length > 0 };
		}
	}
}

const alive = (pid: number) => {
	try {
		process.kill(pid, 0);
		return true;
	} catch (e: any) {
		return e?.code === "EPERM";
	}
};

/** Take the right to write the index, or return undefined when another live process holds it. */
export function tryWriterLock(dir: string): LockFile | undefined {
	try {
		return tryLockFile(writerLockFile(dir), ({ pid, ageMs }) => (pid === undefined ? ageMs > LOCK_PID_GRACE_MS : !(alive(pid) && ageMs < LOCK_STALE_MS)));
	} catch {
		return undefined;
	}
}

export interface PassSummary {
	locked: boolean;
	index?: IndexResult;
	embed?: EmbedResultSummary;
	error?: string;
}

/**
 * One locked pass: index changed session files, then embed vectors, repeating while the backlog lasts and
 * the embedding server answers. Returns `locked: false` at once when another process holds the lock. Never throws.
 */
export async function runPass(dir: string, sessionsDir: string, opts: PassOptions & { rounds?: number; budgetMs?: number } = {}): Promise<PassSummary> {
	const lock = tryWriterLock(dir);
	if (!lock) return { locked: false };
	const summary: PassSummary = { locked: true };
	try {
		openForWrite(dir);
		const store = storeFor(dir);
		await store.refresh();
		const touch = () => {
			lock.touch();
			opts.touch?.();
		};
		const o = { ...opts, touch };
		for (let round = 0; round < (opts.rounds ?? 1000) && !opts.stop?.(); round++) {
			const idx = await indexSessions(store, sessionsDir, o);
			summary.index = summary.index ? { ...idx, parsed: summary.index.parsed + idx.parsed, added: summary.index.added + idx.added } : idx;
			const emb = await embedPending(store, o);
			summary.embed = { ...emb, embedded: (summary.embed?.embedded ?? 0) + emb.embedded };
			if (emb.stopped || !emb.more) break;
		}
	} catch (e: any) {
		summary.error = String(e?.message ?? e);
	} finally {
		lock.release();
	}
	return summary;
}

export interface Background {
	start(): void;
	stop(): void;
	/** Run a pass soon unless one is running or has run very recently. */
	kick(): void;
	readonly running: boolean;
}

/**
 * Passes on a timer. Every pi process that is not a subagent child runs one of these; the writer lock
 * lets one of them work at a time, and the others find it taken and try again later, so the work moves on
 * when the process that held it exits.
 */
export function createBackground(opts: { dir: string; sessionsDir: string; intervalMs?: number; startDelayMs?: number; duty?: number; embedding?: EmbeddingSource }): Background {
	let timer: ReturnType<typeof setInterval> | undefined;
	let first: ReturnType<typeof setTimeout> | undefined;
	let stopped = false;
	let running = false;
	let lastEnd = 0;
	const interval = opts.intervalMs ?? 2 * 60 * 1000;
	const pass = async () => {
		if (running || stopped) return;
		running = true;
		try {
			await runPass(opts.dir, opts.sessionsDir, { duty: opts.duty, stop: () => stopped, embedding: opts.embedding });
		} finally {
			running = false;
			lastEnd = Date.now();
		}
	};
	return {
		start() {
			stopped = false;
			first = setTimeout(() => void pass(), opts.startDelayMs ?? 5000);
			first.unref?.();
			timer = setInterval(() => void pass(), interval);
			timer.unref?.();
		},
		stop() {
			stopped = true;
			if (first) clearTimeout(first);
			if (timer) clearInterval(timer);
		},
		kick() {
			if (!running && !stopped && Date.now() - lastEnd > interval / 2) void pass();
		},
		get running() {
			return running;
		},
	};
}
