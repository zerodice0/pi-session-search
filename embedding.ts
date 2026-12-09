/**
 * Shared embedding client. This file is shared verbatim with pi-team: change it in pi-autolearn and
 * copy it over, byte for byte. It may import only node builtins and `getAgentDir`, and must stay free
 * of anything specific to one extension.
 *
 * It talks to a small HTTP embedding server (`GET /health`, `POST /embed`), keeps its settings in
 * `<agent dir>/embedding.json`, and never throws to callers: when the server is off, unset, loading
 * or unreachable, the embed functions return `undefined` and `embeddingStatus()` says why.
 *
 * Time budget. A tool call that uses this file must not wait much longer than `timeoutMs` from the
 * settings. `embedQueries` therefore has an overall deadline (default `timeoutMs`) that covers the
 * `/health` refresh and every `/embed` request of the call. To also embed documents in the same
 * call, pass `deadlineMs` = what is left of that budget to `embedDocuments`; when it returns
 * `undefined`, answer without vectors and fill them in later with `embedDocuments(docs, { timeoutMs })`
 * (per-request timeout, no overall deadline) from the background. A document request that runs
 * into the caller's own deadline is not held against the server. A document request that exceeds
 * its `timeoutMs` pauses document embedding for `DOC_RETRY_MS` and leaves query embedding alone;
 * connection failures and query timeouts pause everything for `UNREACHABLE_BACKOFF_MS`.
 *
 * Prompts. Several extensions may carry this file. Each calls `registerEmbeddingPrompter(name, priority)`
 * while it loads, and `ensureEmbeddingChoice(ctx, name)` later; only the highest-priority registered
 * name (ties: the first registered) shows the question, so two extensions never ask at once.
 */
import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";

// ---------------------------------------------------------------- constants

export const EMBEDDING_DIM = 768;
export const DEFAULT_TIMEOUT_MS = 2000;
/** Documents per request; the server accepts at most this many. */
export const MAX_BATCH = 64;
/** How long the server is left alone after a connection failure, a query timeout or an unusable answer. */
export const UNREACHABLE_BACKOFF_MS = 5 * 60 * 1000;
/** How long document embedding (only) is paused after a document request timed out. */
export const DOC_RETRY_MS = 30 * 1000;
const DEFAULT_RETRY_SEC = 5;
const INFO_TTL_MS = 10 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;
const SERVER_NAME = "eg-embed";
/** A connection test may need a cold server; it waits at least this long. */
const TEST_MIN_TIMEOUT_MS = 5000;

// ---------------------------------------------------------------- config file

export interface EmbeddingConfig {
	mode: "on" | "off";
	/** Server address such as `http://server.example:18765`; empty = not chosen yet. */
	url: string;
	timeoutMs: number;
	/** Do not ask for a server address before this time (ms since the epoch). */
	snoozeUntil?: number;
}

export interface LoadedEmbeddingConfig {
	config: EmbeddingConfig;
	/** Why the file could not be used. The config is then `off` and nothing is asked or sent. */
	invalid?: string;
}

type Raw = Record<string, unknown>;
const isObj = (v: unknown): v is Raw => typeof v === "object" && v !== null && !Array.isArray(v);
const defaults = (): EmbeddingConfig => ({ mode: "on", url: "", timeoutMs: DEFAULT_TIMEOUT_MS });

export function embeddingConfigPath(): string {
	return path.join(getAgentDir(), "embedding.json");
}

/** `http(s)://host[:port]` from what a user typed (a missing scheme means http), or undefined. */
export function normalizeServerUrl(input: string): string | undefined {
	const s = input.trim();
	if (!s) return undefined;
	try {
		const u = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(s) ? s : `http://${s}`);
		if ((u.protocol !== "http:" && u.protocol !== "https:") || !u.hostname) return undefined;
		return `${u.protocol}//${u.host}`;
	} catch {
		return undefined;
	}
}

function parseEmbeddingConfig(raw: Raw): LoadedEmbeddingConfig {
	const config = defaults();
	const bad = (reason: string): LoadedEmbeddingConfig => ({ config: { ...defaults(), mode: "off" }, invalid: reason });
	if (raw.mode !== undefined) {
		if (raw.mode !== "on" && raw.mode !== "off") return bad(`mode는 "on" 또는 "off"여야 합니다`);
		config.mode = raw.mode;
	}
	if (raw.url !== undefined) {
		if (typeof raw.url !== "string") return bad("url은 문자열이어야 합니다");
		if (raw.url.trim()) {
			const url = normalizeServerUrl(raw.url);
			if (!url) return bad(`url "${raw.url}"은(는) http(s) 주소가 아닙니다`);
			config.url = url;
		}
	}
	if (raw.timeoutMs !== undefined) {
		if (typeof raw.timeoutMs !== "number" || !Number.isFinite(raw.timeoutMs) || raw.timeoutMs < 100 || raw.timeoutMs > 120_000)
			return bad("timeoutMs는 100~120000 사이의 숫자여야 합니다");
		config.timeoutMs = Math.round(raw.timeoutMs);
	}
	if (raw.snoozeUntil !== undefined) {
		if (typeof raw.snoozeUntil !== "number" || !Number.isFinite(raw.snoozeUntil)) return bad("snoozeUntil은 숫자여야 합니다");
		config.snoozeUntil = raw.snoozeUntil;
	}
	return { config };
}

function readRaw(file: string): { raw: Raw; invalid?: string } {
	let text: string;
	try {
		text = fs.readFileSync(file, "utf8");
	} catch (e: any) {
		if (e?.code === "ENOENT") return { raw: {} };
		return { raw: {}, invalid: `${file}을(를) 읽을 수 없음: ${e?.message ?? e}` };
	}
	try {
		const raw = JSON.parse(text);
		if (!isObj(raw)) return { raw: {}, invalid: `${file}은(는) JSON 객체가 아닙니다` };
		return { raw };
	} catch (e: any) {
		return { raw: {}, invalid: `${file}이(가) 올바른 JSON이 아닙니다: ${e?.message ?? e}` };
	}
}

/** The settings. A missing file gives the defaults; an unusable one gives `off` and the reason. Never throws. */
export function loadEmbeddingConfig(): LoadedEmbeddingConfig {
	try {
		const { raw, invalid } = readRaw(embeddingConfigPath());
		if (invalid) return { config: { ...defaults(), mode: "off" }, invalid };
		return parseEmbeddingConfig(raw);
	} catch (e: any) {
		return { config: { ...defaults(), mode: "off" }, invalid: String(e?.message ?? e) };
	}
}

/** A held lock file. `release` removes it only while it still carries this holder's token. */
export interface LockFile {
	/** Mark progress, so the lock does not look stale. Does nothing once the lock was taken over. */
	touch(): void;
	release(): void;
}

/** What a lock file says about its holder. `pid` is undefined when the file is unreadable. */
export interface LockInfo {
	pid?: number;
	ageMs: number;
}

const sleepSync = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/**
 * Create `lockFile` exclusively and write the holder's pid and a random token into it. When it exists
 * and `isStale` judges it dead, it is taken over: renamed to a unique name (so only one taker wins),
 * checked to be the very file that was judged (otherwise it is put back), and removed. Returns
 * undefined while another holder keeps it. Only a holder whose token is still in the file can touch
 * or release it, so a holder whose lock was taken over never deletes the new holder's lock.
 */
export function tryLockFile(lockFile: string, isStale: (info: LockInfo) => boolean): LockFile | undefined {
	fs.mkdirSync(path.dirname(lockFile), { recursive: true });
	const content = `${process.pid}\n${randomBytes(12).toString("hex")}\n`;
	for (let attempt = 0; attempt < 3; attempt++) {
		try {
			const fd = fs.openSync(lockFile, "wx", 0o600);
			try {
				fs.writeSync(fd, content);
			} finally {
				fs.closeSync(fd);
			}
			const mine = () => {
				try {
					return fs.readFileSync(lockFile, "utf8") === content;
				} catch {
					return false;
				}
			};
			return {
				touch: () => {
					if (!mine()) return;
					try {
						const now = new Date();
						fs.utimesSync(lockFile, now, now);
					} catch {}
				},
				release: () => {
					if (mine()) fs.rmSync(lockFile, { force: true });
				},
			};
		} catch (e: any) {
			if (e?.code !== "EEXIST") throw e;
		}
		let seen: string;
		let ageMs: number;
		try {
			seen = fs.readFileSync(lockFile, "utf8");
			ageMs = Date.now() - fs.statSync(lockFile).mtimeMs;
		} catch {
			continue; // released meanwhile
		}
		const pid = Number.parseInt(seen, 10);
		if (!isStale({ pid: Number.isInteger(pid) ? pid : undefined, ageMs })) return undefined;
		const aside = `${lockFile}.stale.${process.pid}.${randomBytes(4).toString("hex")}`;
		try {
			fs.renameSync(lockFile, aside);
		} catch {
			continue; // someone else took it over first
		}
		let moved: string | undefined;
		try {
			moved = fs.readFileSync(aside, "utf8");
		} catch {}
		if (moved === seen) fs.rmSync(aside, { force: true });
		else {
			// A different (live) lock was in place by now: put it back unless yet another one exists.
			try {
				fs.linkSync(aside, lockFile);
			} catch {}
			fs.rmSync(aside, { force: true });
			return undefined;
		}
	}
	return undefined;
}

/**
 * Run `fn` while holding an exclusive lock file shared by every process. A lock older than `staleMs`
 * (its holder died) is taken over. Throws when the lock stays busy for `waitMs`.
 */
export function withFileLockSync<T>(lockFile: string, fn: () => T, opts: { waitMs?: number; staleMs?: number } = {}): T {
	const waitMs = opts.waitMs ?? 5000;
	const staleMs = opts.staleMs ?? 10_000;
	const deadline = Date.now() + waitMs;
	let lock: LockFile | undefined;
	for (;;) {
		lock = tryLockFile(lockFile, (i) => i.ageMs > staleMs);
		if (lock) break;
		if (Date.now() > deadline) throw new Error(`${lockFile}을(를) 다른 프로세스가 쓰고 있습니다`);
		sleepSync(25);
	}
	try {
		return fn();
	} finally {
		lock.release();
	}
}

/**
 * Change the settings under a cross-process lock: lock file, temp file, rename. Keys the file has
 * besides ours are kept. Throws when the existing file is unusable (it is not overwritten).
 */
export function updateEmbeddingConfig(mutate: (config: EmbeddingConfig) => void): EmbeddingConfig {
	const file = embeddingConfigPath();
	return withFileLockSync(`${file}.lock`, () => {
		const { raw, invalid } = readRaw(file);
		if (invalid) throw new Error(`${invalid}. 파일을 고치거나 지운 뒤 다시 시도하세요.`);
		const loaded = parseEmbeddingConfig(raw);
		if (loaded.invalid) throw new Error(`${file}: ${loaded.invalid}. 파일을 고친 뒤 다시 시도하세요.`);
		const next = { ...loaded.config };
		mutate(next);
		const out: Raw = { ...raw, mode: next.mode, url: next.url, timeoutMs: next.timeoutMs };
		if (next.snoozeUntil === undefined) delete out.snoozeUntil;
		else out.snoozeUntil = next.snoozeUntil;
		fs.mkdirSync(path.dirname(file), { recursive: true });
		const tmp = `${file}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
		const fd = fs.openSync(tmp, "wx", 0o600);
		try {
			try {
				fs.writeFileSync(fd, `${JSON.stringify(out, null, 2)}\n`);
			} finally {
				fs.closeSync(fd);
			}
			fs.renameSync(tmp, file);
		} catch (e) {
			fs.rmSync(tmp, { force: true });
			throw e;
		}
		return next;
	});
}

// ---------------------------------------------------------------- shared in-memory state

export type EmbeddingState = "off" | "unset" | "unchecked" | "ok" | "loading" | "unreachable" | "invalid";

/** What a caller needs to know to decide whether vectors it stored earlier still fit. */
export interface EmbeddingInfo {
	model: string;
	dim: number;
	/** How the server formats a document before encoding, e.g. `title: {title} | text: {text}`. */
	docFormat: string;
	queryPrompt: string;
	version?: string;
	device?: string;
}

export interface EmbeddingStatus {
	state: EmbeddingState;
	error?: string;
	latencyMs?: number;
	/** When the server is tried again (ms since the epoch), while it is being left alone. */
	retryAt?: number;
	/** When document embedding is tried again, after a document request timed out. Queries are not affected. */
	docRetryAt?: number;
	info?: EmbeddingInfo;
	url?: string;
}

type Failure = "loading" | "unreachable" | "invalid";
interface Shared {
	prompt?: Promise<void>;
	promptDone: boolean;
	/** Per server address: the last outcome, and the time before which the server is not tried. */
	last: Record<string, { state: "ok" | Failure; error?: string; latencyMs?: number }>;
	backoff: Record<string, { until: number }>;
	/** Per server address: document embedding is paused until then after a document timeout (queries are not). */
	docBackoff: Record<string, { until: number; error: string }>;
	/** Extensions that may show the embedding question, in registration order. */
	prompters: { name: string; priority: number }[];
	info: Record<string, { info: EmbeddingInfo; at: number }>;
}

const KEY = Symbol.for("pi.embedding.v1");
/** One state per process, so every extension that carries this file sees the same prompt and backoff. */
function shared(): Shared {
	const g = globalThis as Record<symbol, unknown>;
	const s = (g[KEY] ??= { promptDone: false, last: {}, backoff: {}, docBackoff: {}, prompters: [], info: {} } satisfies Shared) as Shared;
	// A state object made by an older copy of this file lacks the newer fields.
	s.docBackoff ??= {};
	s.prompters ??= [];
	return s;
}

/** Forget the in-memory state (tests, and a settings change that should be tried at once). Without an address it also forgets the registered prompters. */
export function resetEmbeddingState(url?: string): void {
	const s = shared();
	if (url === undefined) {
		s.prompt = undefined;
		s.promptDone = false;
		s.prompters = [];
		s.last = {};
		s.backoff = {};
		s.docBackoff = {};
		s.info = {};
		return;
	}
	delete s.last[url];
	delete s.backoff[url];
	delete s.docBackoff[url];
	delete s.info[url];
}

function record(url: string, state: "ok" | Failure, o: { error?: string; latencyMs?: number; retrySec?: number } = {}): void {
	const s = shared();
	s.last[url] = { state, error: o.error, latencyMs: o.latencyMs };
	if (state === "ok") delete s.backoff[url];
	else s.backoff[url] = { until: Date.now() + (state === "loading" ? (o.retrySec ?? DEFAULT_RETRY_SEC) * 1000 : UNREACHABLE_BACKOFF_MS) };
}

/** The state of the embedding server as this process last saw it. Reads the settings file, so it is cheap but not free. */
export function embeddingStatus(): EmbeddingStatus {
	const { config, invalid } = loadEmbeddingConfig();
	if (invalid) return { state: "invalid", error: invalid };
	if (config.mode === "off") return { state: "off" };
	if (!config.url) return { state: "unset" };
	const s = shared();
	const last = s.last[config.url];
	const info = s.info[config.url]?.info;
	if (!last) return { state: "unchecked", url: config.url, info };
	const until = s.backoff[config.url]?.until;
	const docUntil = s.docBackoff[config.url]?.until;
	return {
		state: last.state,
		error: last.error,
		latencyMs: last.latencyMs,
		retryAt: until && until > Date.now() ? until : undefined,
		docRetryAt: docUntil && docUntil > Date.now() ? docUntil : undefined,
		info,
		url: config.url,
	};
}

/** One line for a status display. */
export function embeddingStatusLine(st: EmbeddingStatus = embeddingStatus()): string {
	const wait = st.retryAt ? Math.max(1, Math.ceil((st.retryAt - Date.now()) / 1000)) : 0;
	const later = !wait ? "" : wait >= 90 ? ` (${Math.round(wait / 60)}분 뒤 다시 시도)` : ` (${wait}초 뒤 다시 시도)`;
	switch (st.state) {
		case "off":
			return "꺼짐";
		case "unset":
			return "서버 주소가 설정되지 않음";
		case "unchecked":
			return `${st.url} · 아직 확인하지 않음`;
		case "ok": {
			const slow = st.docRetryAt ? ` · 문서 임베딩이 느려 ${Math.max(1, Math.ceil((st.docRetryAt - Date.now()) / 1000))}초 뒤 다시 시도` : "";
			return `연결됨 (${st.url}${st.info ? ` · ${st.info.model} ${st.info.dim}차원` : ""}${st.latencyMs !== undefined ? ` · ${Math.round(st.latencyMs)}ms` : ""})${slow}`;
		}
		case "loading":
			return `서버가 모델을 읽는 중${later}`;
		case "unreachable":
			return `연결할 수 없음: ${st.error ?? "알 수 없는 오류"}${later}`;
		case "invalid":
			return `사용할 수 없음: ${st.error ?? "알 수 없는 오류"}${later}`;
	}
}

// ---------------------------------------------------------------- HTTP

class Fail extends Error {
	state: Failure;
	retrySec?: number;
	/** The server did not answer in time (as opposed to a refused or failed connection). */
	timeout: boolean;
	constructor(state: Failure, message: string, retrySec?: number, timeout = false) {
		super(message);
		this.state = state;
		this.retrySec = retrySec;
		this.timeout = timeout;
	}
}

/** An overall deadline that the requests of one call share. */
class Budget {
	private readonly end: number;
	/** The last timeout handed out was set by the deadline (it was no longer than the per-request timeout), not by the per-request timeout. */
	clamped = false;
	constructor(totalMs: number | undefined) {
		this.end = totalMs === undefined ? Number.POSITIVE_INFINITY : Date.now() + totalMs;
	}
	/** The timeout for the next request: `perRequest`, or what is left of the deadline when that is less. */
	next(perRequest: number): number {
		const left = this.end - Date.now();
		this.clamped = left <= perRequest;
		if (left < 1) throw new Fail("unreachable", "제한 시간 안에 끝내지 못함", undefined, true);
		return Math.min(perRequest, left);
	}
}

async function call(url: string, route: string, timeoutMs: number, body?: unknown): Promise<{ status: number; json: any }> {
	let res: Response;
	try {
		res = await fetch(`${url}${route}`, {
			method: body === undefined ? "GET" : "POST",
			headers: body === undefined ? undefined : { "content-type": "application/json" },
			body: body === undefined ? undefined : JSON.stringify(body),
			signal: AbortSignal.timeout(timeoutMs),
			redirect: "error",
		});
	} catch (e: any) {
		const timedOut = e?.name === "TimeoutError" || e?.name === "AbortError";
		const code = e?.cause?.code ?? e?.code;
		throw new Fail("unreachable", timedOut ? `${Math.round(timeoutMs / 100) / 10}초 안에 답하지 않음` : `연결 실패${code ? ` (${code})` : `: ${e?.message ?? e}`}`, undefined, timedOut);
	}
	let json: any;
	try {
		json = await res.json();
	} catch (e: any) {
		if (e?.name === "TimeoutError" || e?.name === "AbortError") throw new Fail("unreachable", `${Math.round(timeoutMs / 100) / 10}초 안에 답하지 않음`, undefined, true);
		json = undefined;
	}
	return { status: res.status, json };
}

function readInfo(h: any): EmbeddingInfo {
	if (!isObj(h)) throw new Fail("invalid", "서버가 /health에 JSON 객체로 답하지 않음");
	if (h.name !== SERVER_NAME) throw new Fail("invalid", `${SERVER_NAME} 서버가 아님 (name: ${JSON.stringify(h.name)})`);
	if (h.dim !== EMBEDDING_DIM) throw new Fail("invalid", `벡터 차원이 ${EMBEDDING_DIM}이(가) 아님 (dim: ${JSON.stringify(h.dim)})`);
	if (typeof h.doc_format !== "string" || !h.doc_format) throw new Fail("invalid", "서버가 doc_format을 알려 주지 않음");
	if (typeof h.query_prompt !== "string" || !h.query_prompt) throw new Fail("invalid", "서버가 query_prompt를 알려 주지 않음");
	const info: EmbeddingInfo = {
		model: typeof h.model === "string" && h.model ? h.model : "unknown",
		dim: EMBEDDING_DIM,
		docFormat: h.doc_format,
		queryPrompt: h.query_prompt,
	};
	if (typeof h.version === "string") info.version = h.version;
	if (typeof h.device === "string") info.device = h.device;
	if (h.ready === false) {
		if (typeof h.error === "string" && h.error) throw new Fail("unreachable", `서버가 모델을 읽지 못함: ${h.error}`);
		throw new Fail("loading", "서버가 모델을 읽는 중", DEFAULT_RETRY_SEC);
	}
	return info;
}

async function fetchInfo(url: string, timeoutMs: number): Promise<EmbeddingInfo> {
	const { status, json } = await call(url, "/health", timeoutMs);
	if (status !== 200) throw new Fail(status === 404 ? "invalid" : "unreachable", `/health가 HTTP ${status}로 답함`);
	return readInfo(json);
}

function decodeVector(b64: unknown, dim: number): Float32Array {
	if (typeof b64 !== "string") throw new Fail("invalid", "벡터가 base64 문자열이 아님");
	const buf = Buffer.from(b64, "base64");
	if (buf.length !== dim * 4) throw new Fail("invalid", `벡터 길이가 ${dim * 4}바이트가 아님 (${buf.length})`);
	const view = new DataView(buf.buffer, buf.byteOffset, buf.length);
	const out = new Float32Array(dim);
	for (let i = 0; i < dim; i++) out[i] = view.getFloat32(i * 4, true);
	return out;
}

async function embedRequest(url: string, body: Raw, count: number, timeoutMs: number): Promise<{ vectors: Float32Array[]; model: string; ms: number }> {
	const t0 = Date.now();
	const { status, json } = await call(url, "/embed", timeoutMs, body);
	const ms = Date.now() - t0;
	if (status === 503) throw new Fail("loading", "서버가 모델을 읽는 중", Number.isFinite(json?.retry_after_sec) ? Math.max(1, Number(json.retry_after_sec)) : DEFAULT_RETRY_SEC);
	if (status !== 200) throw new Fail("unreachable", `/embed가 HTTP ${status}로 답함${typeof json?.error === "string" ? `: ${json.error}` : ""}`);
	if (!isObj(json) || json.encoding !== "f32-b64") throw new Fail("invalid", "서버가 f32-b64 형식으로 답하지 않음");
	if (json.dim !== EMBEDDING_DIM) throw new Fail("invalid", `벡터 차원이 ${EMBEDDING_DIM}이(가) 아님 (dim: ${JSON.stringify(json.dim)})`);
	if (!Array.isArray(json.vectors) || json.vectors.length !== count) throw new Fail("invalid", "서버가 요청한 개수만큼 벡터를 돌려주지 않음");
	return { vectors: json.vectors.map((v: unknown) => decodeVector(v, EMBEDDING_DIM)), model: typeof json.model === "string" ? json.model : "unknown", ms };
}

// ---------------------------------------------------------------- health check

export interface HealthResult {
	ok: boolean;
	info?: EmbeddingInfo;
	/** Round trip of the test query. */
	latencyMs?: number;
	error?: string;
	state: "ok" | Failure;
}

/**
 * Ask `GET /health`, then embed one short query to prove the server works. Valid only for an
 * `eg-embed` server with 768-dimensional vectors that names its document format and query prompt.
 * Ignores any backoff and updates the status that `embeddingStatus()` reports. `timeoutMs` is the
 * deadline for both requests together.
 */
export async function checkHealth(url: string, timeoutMs = TEST_MIN_TIMEOUT_MS): Promise<HealthResult> {
	const target = normalizeServerUrl(url) ?? url;
	// One deadline for /health and the test query together.
	const budget = new Budget(timeoutMs);
	try {
		const info = await fetchInfo(target, budget.next(timeoutMs));
		const r = await embedRequest(target, { kind: "query", texts: ["health check"] }, 1, budget.next(timeoutMs));
		const full = { ...info, model: r.model !== "unknown" ? r.model : info.model };
		shared().info[target] = { info: full, at: Date.now() };
		record(target, "ok", { latencyMs: r.ms });
		return { ok: true, info: full, latencyMs: r.ms, state: "ok" };
	} catch (e) {
		const f = e instanceof Fail ? e : new Fail("unreachable", String((e as any)?.message ?? e));
		record(target, f.state, { error: f.message, retrySec: f.retrySec });
		return { ok: false, error: f.message, state: f.state };
	}
}

// ---------------------------------------------------------------- embedding

export interface EmbedResult {
	vectors: Float32Array[];
	info: EmbeddingInfo;
	/** Server time of the request(s) in milliseconds. */
	ms: number;
}

export interface EmbedOptions {
	/** Timeout of each request, instead of `timeoutMs` from the settings, for work that is slower than a query (document batches). */
	timeoutMs?: number;
	/**
	 * Overall deadline in milliseconds for the whole call: the `/health` refresh and all `/embed` requests
	 * share it, and each request is cut short to what is left. Defaults to the settings' `timeoutMs` for
	 * `embedQueries` and to no deadline for `embedDocuments`. A caller that must answer within `timeoutMs`
	 * passes what is left of its budget here.
	 */
	deadlineMs?: number;
	/** Documents per request, at most 64. */
	batch?: number;
}

/** The server to use now, or undefined when it is off, unset, unusable or being left alone. */
function usable(kind: "query" | "document"): { url: string; timeoutMs: number } | undefined {
	const { config, invalid } = loadEmbeddingConfig();
	if (invalid || config.mode !== "on" || !config.url) return undefined;
	const s = shared();
	const wait = s.backoff[config.url];
	if (wait && wait.until > Date.now()) return undefined;
	const docWait = s.docBackoff[config.url];
	if (kind === "document" && docWait && docWait.until > Date.now()) return undefined;
	return { url: config.url, timeoutMs: config.timeoutMs };
}

async function serverInfo(url: string, perRequest: number, budget: Budget): Promise<EmbeddingInfo> {
	const s = shared();
	const cached = s.info[url];
	if (cached && Date.now() - cached.at < INFO_TTL_MS) return cached.info;
	const info = await fetchInfo(url, budget.next(perRequest));
	s.info[url] = { info, at: Date.now() };
	return info;
}

async function embedWith(
	kind: "query" | "document",
	build: (info: EmbeddingInfo) => { requests: { body: Raw; count: number }[] },
	opts: EmbedOptions,
): Promise<EmbedResult | undefined> {
	const use = usable(kind);
	if (!use) return undefined;
	const perRequest = opts.timeoutMs ?? use.timeoutMs;
	const budget = new Budget(opts.deadlineMs ?? (kind === "query" ? use.timeoutMs : undefined));
	let phase: "health" | "embed" = "health";
	try {
		let info = await serverInfo(use.url, perRequest, budget);
		phase = "embed";
		const vectors: Float32Array[] = [];
		let ms = 0;
		for (const req of build(info).requests) {
			const r = await embedRequest(use.url, req.body, req.count, budget.next(perRequest));
			if (r.model !== info.model) {
				// The server switched models since the last /health: keep the new name and look again next time.
				info = { ...info, model: r.model };
				delete shared().info[use.url];
			}
			vectors.push(...r.vectors);
			ms += r.ms;
		}
		record(use.url, "ok", { latencyMs: ms });
		if (kind === "document") delete shared().docBackoff[use.url];
		return { vectors, info, ms };
	} catch (e) {
		const f = e instanceof Fail ? e : new Fail("unreachable", String((e as any)?.message ?? e));
		if (kind === "document" && f.timeout) {
			// The caller's own deadline ran out, or the server is slow with documents: neither says the server is down,
			// so queries keep working. Only a real document timeout pauses document embedding for a short while.
			if (budget.clamped) return undefined;
			if (phase === "embed") {
				shared().docBackoff[use.url] = { until: Date.now() + DOC_RETRY_MS, error: f.message };
				return undefined;
			}
		}
		record(use.url, f.state, { error: f.message, retrySec: f.retrySec });
		return undefined;
	}
}

/**
 * Embed search queries within one deadline (`opts.deadlineMs`, default the settings' `timeoutMs`).
 * Returns undefined, never throws, when the server cannot be used or does not answer in time; a
 * timeout or connection failure then pauses all embedding for `UNREACHABLE_BACKOFF_MS`.
 */
export function embedQueries(texts: string[], opts: EmbedOptions = {}): Promise<EmbedResult | undefined> {
	if (!texts.length) return Promise.resolve(undefined);
	const batch = Math.min(MAX_BATCH, Math.max(1, opts.batch ?? MAX_BATCH));
	return embedWith("query", () => ({ requests: chunks(texts, batch).map((t) => ({ body: { kind: "query", texts: t }, count: t.length })) }), opts);
}

/**
 * Embed documents in requests of at most 64. Returns undefined, never throws, when the server cannot
 * be used. With `opts.deadlineMs` (what is left of the caller's budget) the call ends in time; a request
 * cut short by it is not counted against the server. A request that exceeds its own `timeoutMs` pauses
 * document embedding for `DOC_RETRY_MS` and does not affect `embedQueries`.
 */
export function embedDocuments(docs: { title: string; text: string }[], opts: EmbedOptions = {}): Promise<EmbedResult | undefined> {
	if (!docs.length) return Promise.resolve(undefined);
	const batch = Math.min(MAX_BATCH, Math.max(1, opts.batch ?? MAX_BATCH));
	return embedWith("document", () => ({ requests: chunks(docs, batch).map((d) => ({ body: { kind: "document", docs: d }, count: d.length })) }), opts);
}

function chunks<T>(items: T[], size: number): T[][] {
	const out: T[][] = [];
	for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size));
	return out;
}

/** Look at the server now unless it is being left alone, so a status display is current. Never throws. */
export async function probeEmbedding(): Promise<EmbeddingStatus> {
	const use = usable("query");
	if (use) await checkHealth(use.url, Math.max(use.timeoutMs, TEST_MIN_TIMEOUT_MS));
	return embeddingStatus();
}

// ---------------------------------------------------------------- vectors

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
	const n = Math.min(a.length, b.length);
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < n; i++) {
		dot += a[i] * b[i];
		na += a[i] * a[i];
		nb += b[i] * b[i];
	}
	return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** The `k` vectors closest to `query` by cosine, best first; ties keep their input order. */
export function topK(query: ArrayLike<number>, vectors: ArrayLike<number>[], k: number): { index: number; score: number }[] {
	return vectors
		.map((v, index) => ({ index, score: cosine(query, v) }))
		.sort((x, y) => y.score - x.score || x.index - y.index)
		.slice(0, Math.max(0, k));
}

// ---------------------------------------------------------------- screens

/** The part of pi's UI the screens use. */
export interface EmbeddingUI {
	select(title: string, options: string[]): Promise<string | undefined>;
	input(title: string, placeholder?: string): Promise<string | undefined>;
	notify?(message: string, level?: "info" | "warning" | "error"): void;
}

export interface EmbeddingPromptContext {
	hasUI: boolean;
	ui: EmbeddingUI;
}

const BACK = "← 뒤로";
const EXAMPLE_URL = "http://server.example:18765";
const testTimeout = () => Math.max(loadEmbeddingConfig().config.timeoutMs, TEST_MIN_TIMEOUT_MS);

/**
 * Ask for a server address, test it, and save it (mode on). When the test fails, offers to save it
 * anyway or to leave the settings as they are (`onFail: "keep"`) or turn the feature off (`"off"`).
 * Returns what happened; `"cancel"` leaves the settings untouched.
 */
async function askServerUrl(ui: EmbeddingUI, current: string, onFail: "keep" | "off"): Promise<"saved" | "off" | "cancel"> {
	let warn = "";
	for (;;) {
		const typed = await ui.input(`임베딩 서버 주소${warn} (예: ${EXAMPLE_URL})`, current || EXAMPLE_URL);
		if (typed === undefined) return "cancel";
		const url = normalizeServerUrl(typed);
		if (!url) {
			warn = ` — "${typed}"은(는) http(s) 주소가 아닙니다`;
			continue;
		}
		const r = await checkHealth(url, testTimeout());
		let result: "saved" | "off" = "saved";
		if (!r.ok) {
			const options = ["그래도 저장", onFail === "off" ? "사용 안 함으로 저장" : "저장하지 않음", "주소 다시 입력"];
			const pick = await ui.select(`${url}에 연결하지 못했습니다: ${r.error}`, options);
			if (pick === undefined) return "cancel";
			if (pick === options[2]) {
				warn = ` — ${r.error}`;
				current = typed;
				continue;
			}
			if (pick === options[1]) {
				if (onFail === "keep") return "cancel";
				result = "off";
			}
		}
		try {
			updateEmbeddingConfig((c) => {
				c.url = url;
				c.mode = result === "off" ? "off" : "on";
				delete c.snoozeUntil;
			});
		} catch (e: any) {
			ui.notify?.(`임베딩 설정을 저장하지 못했습니다: ${e?.message ?? e}`, "error");
			return "cancel";
		}
		resetEmbeddingState(url);
		if (r.ok) record(url, "ok", { latencyMs: r.latencyMs });
		return result;
	}
}

/**
 * Settings screen: mode, server address and live status, with actions to switch the mode, change the
 * address (tested before it is saved) and test the connection. Returns `"back"` for the back item and
 * `"cancel"` when the dialog is dismissed.
 */
export async function embeddingSettings(ui: EmbeddingUI): Promise<"back" | "cancel"> {
	let note = "";
	for (;;) {
		const { config, invalid } = loadEmbeddingConfig();
		const st = embeddingStatus();
		const toggle = config.mode === "on" ? "끄기" : "켜기";
		const options = [`임베딩 검색 ${toggle}`, "서버 주소 바꾸기 (연결 시험 포함)", "연결 시험", BACK];
		const head = invalid
			? `설정 파일을 쓸 수 없어 꺼진 것으로 다룹니다: ${invalid}`
			: `모드: ${config.mode === "on" ? "켜짐" : "꺼짐"} · 서버: ${config.url || "(없음)"} · 상태: ${embeddingStatusLine(st)}`;
		const pick = await ui.select(`임베딩 검색${note ? ` — ${note}` : ""}\n${head}`, options);
		note = "";
		if (pick === undefined) return "cancel";
		if (pick === BACK) return "back";
		try {
			if (pick === options[0]) {
				updateEmbeddingConfig((c) => void (c.mode = c.mode === "on" ? "off" : "on"));
				note = `${config.mode === "on" ? "껐습니다" : "켰습니다"}`;
			} else if (pick === options[1]) {
				const r = await askServerUrl(ui, config.url, "keep");
				note = r === "saved" ? "주소를 저장했습니다" : r === "off" ? "사용 안 함으로 저장했습니다" : "바꾸지 않았습니다";
			} else if (pick === options[2]) {
				if (!config.url) note = "서버 주소가 없습니다";
				else {
					const r = await checkHealth(config.url, testTimeout());
					note = r.ok ? `연결됨: ${r.info?.model} ${r.info?.dim}차원 ${Math.round(r.latencyMs ?? 0)}ms` : `연결 실패: ${r.error}`;
				}
			}
		} catch (e: any) {
			note = `실패: ${e?.message ?? e}`;
		}
	}
}

/**
 * Say that extension `name` may show the embedding question, with a priority (higher wins). Call it
 * while the extension loads, before any `session_start`, so every extension is known by the time one
 * of them asks. Registering a name again changes its priority and keeps its place in the order.
 */
export function registerEmbeddingPrompter(name: string, priority: number): void {
	const list = shared().prompters;
	const known = list.find((p) => p.name === name);
	if (known) known.priority = priority;
	else list.push({ name, priority });
}

/** The registered name that owns the question: the highest priority, the first registered among equals. */
function promptOwner(): string | undefined {
	let owner: { name: string; priority: number } | undefined;
	for (const p of shared().prompters) if (!owner || p.priority > owner.priority) owner = p;
	return owner?.name;
}

/**
 * Ask once per process which embedding server to use. Only when the feature is on, no address is
 * set, the question was not snoozed, there is a UI and this is not a subagent child. When prompters
 * are registered, only the owner (see `registerEmbeddingPrompter`) asks; a call with any other name
 * returns at once without asking. With nothing registered, any caller may ask. A second call from the
 * owner while the question is open waits for it instead of asking again. Never rejects.
 */
export function ensureEmbeddingChoice(ctx: EmbeddingPromptContext, name?: string): Promise<void> {
	const s = shared();
	const owner = promptOwner();
	if (owner !== undefined && owner !== name) return Promise.resolve();
	if (s.prompt) return s.prompt;
	if (s.promptDone || !ctx.hasUI || process.env.PI_SUBAGENT_CHILD === "1") return Promise.resolve();
	const { config, invalid } = loadEmbeddingConfig();
	if (invalid || config.mode !== "on" || config.url || (config.snoozeUntil !== undefined && config.snoozeUntil > Date.now())) return Promise.resolve();
	const run = (async () => {
		const options = ["서버 주소 입력", "사용 안 함", "이번 세션은 건너뛰기", "하루 동안 묻지 않기"];
		for (;;) {
			const pick = await ctx.ui.select(
				"의미 검색용 임베딩 서버를 쓰시겠습니까? 서버가 있으면 검색이 단어 일치 대신 의미 유사도로 순위를 매깁니다. 서버가 없거나 답하지 않으면 단어 검색을 씁니다.",
				options,
			);
			// Dismissing the dialog means "not now": ask again next session.
			if (pick === undefined || pick === options[2]) return;
			if (pick === options[0]) {
				if ((await askServerUrl(ctx.ui, "", "off")) === "cancel") continue;
				return;
			}
			if (pick === options[1]) updateEmbeddingConfig((c) => void (c.mode = "off"));
			else updateEmbeddingConfig((c) => void (c.snoozeUntil = Date.now() + DAY_MS));
			return;
		}
	})()
		.catch((e: any) => ctx.ui.notify?.(`임베딩 설정을 저장하지 못했습니다: ${e?.message ?? e}`, "error"))
		.finally(() => {
			s.prompt = undefined;
			s.promptDone = true;
		});
	s.prompt = run;
	return run;
}
