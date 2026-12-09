/**
 * Background indexing. One pi process per host at a time holds the writer lock and runs passes: scan the
 * session files for new or changed ones, append their new chunks, then embed chunks that have no vector yet
 * in requests of `EMBED_BATCH` documents so queries from other sessions are not held up. The work is spread
 * out (`duty`) and yields to the event loop between batches.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";
import type { EmbeddingApi } from "./embedding-link.ts";
import { indexInChild, type WorkerReport, workerLaunch } from "./index-client.ts";
import { measureProcess, type ProcessMetrics } from "./pass-metrics.ts";
import { SessionParser } from "./extract.ts";
import { ARTIFACTS_DIR, type FileState, sessionRootRequests, teamSessionRoots } from "./session-roots.ts";
import { openForWrite, type StoreWriter, withIndexState } from "./store.ts";
import { tryWriterLock } from "./writer-lock.ts";
export { tryWriterLock } from "./writer-lock.ts";

/** Documents per embedding request. Small, so a query from another session waits for at most one of them. */
export const EMBED_BATCH = 2;
const EMBED_TIMEOUT_MS = 30_000;
/** A session file written to more recently than this is left for a later pass: its last turn may still grow. */
export const SETTLE_MS = 2 * 60 * 1000;
const PAUSE_BETWEEN_EMBEDS_MS = 40;
/** Look up a bounded page of ids at a time, but read only the current batch's text. */
const PENDING_PAGE = 400;
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export type SessionFile = FileState;

/**
 * Every session file under `sessionsDir`: the sessions of each project folder and, deeper, the sessions
 * that subagents ran. The `subagent-artifacts` folders hold transcripts of those same runs in another format and are skipped.
 */
export function listSessionFiles(sessionsDir: string, recursive = true): SessionFile[] {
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
				if (recursive && e.name !== ARTIFACTS_DIR) walk(full);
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
	signal?: AbortSignal;
	agentDir?: string;
	roots?: string[];
	onIndexProgress?: (result: IndexResult) => void;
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

/** Save chunks of new and changed session files. Call with the writer lock held. */
export async function indexSessions(store: StoreWriter, sessionsDir: string, opts: PassOptions = {}): Promise<IndexResult> {
	const now = opts.now ?? Date.now;
	const settle = opts.settleMs ?? SETTLE_MS;
	const throttle = new Throttle(opts.duty ?? 0.3);
	const builtIn = new Set(opts.roots ?? [sessionsDir, ...teamSessionRoots(opts.agentDir ?? path.dirname(sessionsDir))]);
	const files = new Map<string, SessionFile>();
	for (const root of new Set([...builtIn, ...store.additionalSessionRoots()])) {
		for (const f of listSessionFiles(root, builtIn.has(root))) files.set(f.file, f);
	}
	const all = [...files.values()].sort((a, b) => b.mtimeMs - a.mtimeMs);
	const result: IndexResult = { files: all.length, parsed: 0, deferred: 0, added: 0 };
	// Files that disappeared stay indexed: their chunks are still worth finding.
	for (const f of all) {
		if (opts.stop?.()) break;
		if (store.indexed(f.file, f.size, f.mtimeMs) || store.failed("session", f)) continue;
		if (now() - f.mtimeMs < settle) {
			result.deferred++;
			continue;
		}
		const parser = new SessionParser();
		const input = fs.createReadStream(f.file, { encoding: "utf8", highWaterMark: 1 << 20 });
		try {
			const rl = readline.createInterface({ input, crlfDelay: Infinity });
			let n = 0;
			for await (const line of rl) {
				parser.feed(line);
				if ((++n & 31) === 0) {
					if (opts.stop?.()) return result;
					await throttle.maybePause(20);
				}
			}
		} catch {
			store.markFailed("session", f);
			continue;
		} finally { input.destroy(); }
		const parsed = parser.finish();
		const records = parsed.chunks.map((c) => ({ ...c, file: f.file, cwd: parsed.cwd ?? "" }));
		const pause = () => {
			opts.touch?.();
			return throttle.pause();
		};
		const saved = await store.saveSession(f.file, f.size, f.mtimeMs, records, { pause, stop: opts.stop });
		result.added += saved.added;
		if (saved.complete) result.parsed++;
		opts.onIndexProgress?.(result);
		if (!saved.complete) break;
		await pause();
	}
	return result;
}

async function untilAbort<T>(work: Promise<T>, signal?: AbortSignal): Promise<T | undefined> {
	if (!signal) return work;
	if (signal.aborted) return undefined;
	let abort: () => void = () => {};
	const cancelled = new Promise<undefined>((resolve) => {
		abort = () => resolve(undefined);
		signal.addEventListener("abort", abort, { once: true });
	});
	try { return await Promise.race([work, cancelled]); }
	finally { signal.removeEventListener("abort", abort); }
}

export interface EmbedResultSummary {
	embedded: number;
	/** Why embedding ended before the backlog did; undefined when it ran to the end or to the time budget. */
	stopped?: string;
	/** Chunks eligible for embedding but without a vector remain. */
	more: boolean;
}

const oneLine = (s: string, n: number) => s.replace(/\s+/g, " ").trim().slice(0, n);

/** Embed chunks that have no vector, newest first, for at most `budgetMs`. Call with the writer lock held. */
export async function embedPending(store: StoreWriter, opts: PassOptions & { budgetMs?: number } = {}): Promise<EmbedResultSummary> {
	const deadline = Date.now() + (opts.budgetMs ?? 60_000);
	const throttle = new Throttle(opts.duty ?? 0.3);
	let embedded = 0;
	for (;;) {
		if (opts.stop?.()) return { embedded, stopped: "stopped", more: true };
		let todo = store.pending(PENDING_PAGE);
		if (!todo.length) {
			// A query may already have found a model change even when there are no new chunks.
			const have = store.modelInfo;
			const status = have && resolveEmbedding(opts.embedding)?.status();
			const info = status?.state === "ok" ? status.info : undefined;
			if (have && info && (have.model !== info.model || have.dim !== info.dim || have.docFormat !== info.docFormat)) {
				store.saveVectors(info, []);
				todo = store.pending(PENDING_PAGE);
			}
			if (!todo.length) return { embedded, more: false };
		}
		let reset = false;
		for (let i = 0; i < todo.length; i += EMBED_BATCH) {
			if (opts.stop?.()) return { embedded, stopped: "stopped", more: true };
			if (Date.now() > deadline) return { embedded, more: true };
			const api = resolveEmbedding(opts.embedding);
			if (!api) return { embedded, stopped: "embedding extension not found", more: true };
			const seqs = todo.slice(i, i + EMBED_BATCH);
			const docs = seqs.map((seq) => {
				const r = store.readRecord(seq);
				return { title: oneLine(r.head || (r.kind === "turn" ? r.text : "요약"), 80), text: r.text };
			});
			const r = await untilAbort(api.embedDocuments(docs, { timeoutMs: EMBED_TIMEOUT_MS, batch: EMBED_BATCH }).catch(() => undefined), opts.signal);
			if (opts.stop?.()) return { embedded, stopped: "stopped", more: true };
			if (!r || r.vectors.length !== docs.length || r.vectors.some((v) => v.length !== r.info.dim)) {
				return { embedded, stopped: "embedding server unavailable", more: true };
			}
			const saved = store.saveVectors(r.info, seqs.map((seq, j) => ({ seq, vector: r.vectors[j] })));
			embedded += saved.added;
			opts.touch?.();
			await sleep(PAUSE_BETWEEN_EMBEDS_MS);
			await throttle.maybePause(500);
			if ((reset = saved.reset)) break;
		}
		if (!reset && todo.length < PENDING_PAGE) return { embedded, more: false };
	}
}

export interface PassSummary {
	locked: boolean;
	index?: IndexResult;
	embed?: EmbedResultSummary;
	child?: WorkerReport;
	error?: string;
}

function combineChildMetrics(prior?: ProcessMetrics, next?: ProcessMetrics): ProcessMetrics | undefined {
	if (!prior || !next) return next ?? prior;
	return {
		rssStartBytes: prior.rssStartBytes,
		rssEndBytes: next.rssEndBytes,
		rssPeakBytes: Math.max(prior.rssPeakBytes, next.rssPeakBytes),
		maxLoopDelayMs: Math.max(prior.maxLoopDelayMs, next.maxLoopDelayMs),
	};
}

/** One locked pass. Cheap, read-only checks avoid spawning a worker for an unchanged index. */
export async function runPass(dir: string, sessionsDir: string, opts: PassOptions & { rounds?: number; budgetMs?: number; childTimeoutMs?: number; childEntry?: string; skipIndex?: boolean; skipEmbedding?: boolean } = {}): Promise<PassSummary> {
	const lock = tryWriterLock(dir);
	if (!lock) return { locked: false };
	const summary: PassSummary = { locked: true };
	const startedAtMs = Date.now();
	const started = performance.now();
	const measure = measureProcess();
	// Older clients still consider an untouched writer lock stale after two minutes.
	const heartbeat = setInterval(() => lock.touch(), 10_000);
	heartbeat.unref();
	const stop = () => !!(opts.signal?.aborted || opts.stop?.());
	let store: StoreWriter | undefined;
	try {
		// Let a tool call that kicked the background pass continue before walking directories.
		await new Promise<void>((resolve) => setImmediate(resolve));
		if (stop()) return summary;
		const agentDir = opts.agentDir ?? path.dirname(sessionsDir);
		const indexChanged = async (): Promise<boolean> => {
			if (opts.skipIndex || stop()) return false;
			const roots = opts.roots ?? [sessionsDir, ...teamSessionRoots(agentDir)];
			const builtIn = new Set(roots);
			const now = (opts.now ?? Date.now)();
			const needsIndex = withIndexState(dir, (state) => {
				for (const request of sessionRootRequests(dir)) if (!state?.failed("root", request)) return true;
				for (const root of new Set([...roots, ...(state?.roots ?? [])])) {
					if (listSessionFiles(root, builtIn.has(root)).some((f) => now - f.mtimeMs >= (opts.settleMs ?? SETTLE_MS) && !state?.indexed(f.file, f.size, f.mtimeMs) && !state?.failed("session", f))) return true;
				}
				return false;
			});
			if (!needsIndex) return false;
			const launch = workerLaunch();
			let idx: IndexResult | undefined;
			if (launch) {
				// Keep the pass lock but close the parent's SQLite writer before the worker opens its own.
				store?.close();
				store = undefined;
				const controller = opts.stop ? new AbortController() : undefined;
				const checkStop = controller && setInterval(() => { if (stop()) controller.abort(); }, 50);
				try {
					const signal = controller && opts.signal ? AbortSignal.any([controller.signal, opts.signal]) : controller?.signal ?? opts.signal;
					const child = await indexInChild(launch, { dir, agentDir, roots, owner: lock.owner, duty: opts.duty, settleMs: opts.settleMs, now: opts.now?.() }, { signal, timeoutMs: opts.childTimeoutMs, entry: opts.childEntry });
					summary.child = { ...child, metrics: combineChildMetrics(summary.child?.metrics, child.metrics) };
					idx = child.index;
					if (child.reason && child.reason !== "stopped") summary.error = child.reason;
				} finally { clearInterval(checkStop); }
			} else {
				store ??= openForWrite(dir);
				idx = await indexSessions(store, sessionsDir, { ...opts, roots, stop });
			}
			if (idx) summary.index = { ...idx, parsed: (summary.index?.parsed ?? 0) + idx.parsed, added: (summary.index?.added ?? 0) + idx.added };
			return true;
		};
		if (!await indexChanged()) {
			const api = opts.skipEmbedding ? undefined : resolveEmbedding(opts.embedding);
			if (!api || !withIndexState(dir, (state) => {
				if (!state || state.hasPendingVectors()) return !!state;
				const have = state.modelInfo();
				const status = have && api.status();
				const info = status?.state === "ok" ? status.info : undefined;
				return !!(have && info && (have.model !== info.model || have.dim !== info.dim || have.docFormat !== info.docFormat));
			})) return summary;
		}
		store ??= openForWrite(dir);
		if (!opts.skipEmbedding) {
			for (let round = 0; round < (opts.rounds ?? 1000) && !stop() && !summary.child?.reason; round++) {
				if (round > 0) await indexChanged();
				store ??= openForWrite(dir);
				if (stop() || summary.child?.reason) break;
				const emb = await embedPending(store, { ...opts, stop, touch: () => { lock.touch(); opts.touch?.(); } });
				summary.embed = { ...emb, embedded: (summary.embed?.embedded ?? 0) + emb.embedded };
				if (emb.stopped || !emb.more) break;
			}
		}
	} catch (e) {
		summary.error = e instanceof Error ? e.message : String(e);
	} finally {
		clearInterval(heartbeat);
		try {
			const metrics = measure.stop();
			store?.recordPass({
				...metrics, child: summary.child?.metrics, startedAtMs, durationMs: performance.now() - started,
				filesProcessed: summary.index?.parsed ?? 0, chunksAdded: summary.index?.added ?? 0,
				vectorsAdded: summary.embed?.embedded ?? 0,
				endReason: summary.child?.reason ?? (summary.error ? "error" : stop() ? "stopped" : summary.embed?.stopped ?? (summary.embed?.more ? "round limit reached" : "completed")),
			});
		} catch (e) {
			summary.error ??= e instanceof Error ? e.message : String(e);
		}
		try {
			store?.close();
		} catch (e) {
			summary.error ??= e instanceof Error ? e.message : String(e);
		} finally {
			try { lock.release(); } catch (e) { summary.error ??= e instanceof Error ? e.message : String(e); }
		}
	}
	return summary;
}

export interface Background {
	start(): void;
	stop(): Promise<void>;
	/** Run a pass soon unless one is running or has run very recently. */
	kick(): void;
	readonly running: boolean;
}

/**
 * Passes on a timer. Every pi process that is not a subagent child runs one of these; the writer lock
 * lets one of them work at a time, and the others find it taken and try again later, so the work moves on
 * when the process that held it exits.
 */
export function createBackground(opts: { dir: string; agentDir?: string; sessionsDir: string; intervalMs?: number; startDelayMs?: number; duty?: number; embedding?: EmbeddingSource }): Background {
	let timer: ReturnType<typeof setInterval> | undefined;
	let first: ReturnType<typeof setTimeout> | undefined;
	let stopped = false;
	let active: Promise<void> | undefined;
	let controller: AbortController | undefined;
	let lastEnd = 0;
	const interval = opts.intervalMs ?? 2 * 60 * 1000;
	const pass = () => {
		if (active || stopped) return;
		controller = new AbortController();
		active = runPass(opts.dir, opts.sessionsDir, { ...opts, signal: controller.signal }).then(() => {}).finally(() => {
			active = undefined;
			controller = undefined;
			lastEnd = Date.now();
		});
	};
	return {
		start() {
			stopped = false;
			first = setTimeout(() => void pass(), opts.startDelayMs ?? 5000);
			first.unref?.();
			timer = setInterval(() => void pass(), interval);
			timer.unref?.();
		},
		async stop() {
			stopped = true;
			if (first) clearTimeout(first);
			if (timer) clearInterval(timer);
			controller?.abort();
			await active;
		},
		kick() {
			if (!active && !stopped && Date.now() - lastEnd > interval / 2) void pass();
		},
		get running() {
			return !!active;
		},
	};
}
