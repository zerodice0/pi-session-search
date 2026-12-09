/** SQLite owns the word index and file state. Only an active search can load a vector matrix. */
import { randomUUID } from "node:crypto";
import * as fs from "node:fs";
import { endianness } from "node:os";
import * as path from "node:path";
import type { DatabaseSync, StatementSync } from "node:sqlite";
import type { ParsedChunk } from "./extract.ts";
import { type Hit, isHexPrefix, tokenize } from "./lexical.ts";
import type { PassMetrics } from "./pass-metrics.ts";
import { type FileState, importSessionRoots } from "./session-roots.ts";

const STORE_VERSION = 3;
const RETAIN_PASSES = 500;
const PASS_SCHEMA = `CREATE TABLE IF NOT EXISTS index_passes (
	id INTEGER PRIMARY KEY,
	started_at_ms INTEGER NOT NULL,
	duration_ms REAL NOT NULL,
	files_processed INTEGER NOT NULL,
	chunks_added INTEGER NOT NULL,
	vectors_added INTEGER NOT NULL,
	end_reason TEXT NOT NULL,
	max_loop_delay_ms REAL NOT NULL,
	rss_start_bytes INTEGER NOT NULL,
	rss_end_bytes INTEGER NOT NULL,
	rss_peak_bytes INTEGER NOT NULL,
	child_max_loop_delay_ms REAL,
	child_rss_start_bytes INTEGER,
	child_rss_end_bytes INTEGER,
	child_rss_peak_bytes INTEGER,
	db_bytes INTEGER NOT NULL
)`;
const SESSION_ROOTS_SCHEMA = "CREATE TABLE session_roots (dir TEXT PRIMARY KEY) WITHOUT ROWID";
const FAILURE_SCHEMA = `CREATE TABLE IF NOT EXISTS index_failures (
	kind TEXT NOT NULL, file TEXT NOT NULL, size INTEGER NOT NULL, mtime_ms REAL NOT NULL, failed_at_ms REAL NOT NULL,
	PRIMARY KEY (kind, file)
) WITHOUT ROWID`;
type FailureKind = "session" | "root";
/**
 * A file that failed is not tried again until it changes or this much time has passed. The time limit
 * covers fixes that leave size and mtime alone (a chmod) and errors that pass by themselves (EIO, EMFILE).
 */
export const FAILURE_RETRY_MS = 60 * 60 * 1000;
const MATCH_FAILURE = "SELECT 1 FROM index_failures WHERE kind = ? AND file = ? AND size = ? AND mtime_ms = ? AND failed_at_ms > ?";
/** An `index_failures` table from before `failed_at_ms` existed. Failures are only retry hints, so such a table is dropped. */
const failuresLackClock = (db: DatabaseSync) => {
	const columns = db.prepare("PRAGMA table_info(index_failures)").all().map((row) => row.name);
	return columns.length > 0 && !columns.includes("failed_at_ms");
};
const BUSY_TIMEOUT_MS = 5000;
export const SEARCH_IDLE_MS = 2 * 60 * 1000;
const VECTOR_BLOCK_BYTES = 4 * 1024 * 1024;
const YIELD_AFTER_MS = 20;
const LITTLE_ENDIAN = endianness() === "LE";
const DB_FILE = "index.sqlite";
const LEGACY_FILES = ["chunks.jsonl", "vectors.bin", "meta.json", "state.json"];

export const indexDir = (agentDir: string) => path.join(agentDir, "cache", "session-search");
export const databaseFile = (dir: string) => path.join(dir, DB_FILE);
export const writerLockFile = (dir: string) => path.join(dir, "writer.lock");

export type ChunkRecord = Omit<ParsedChunk, "hasDialogue"> & {
	/** Absolute path of the session file the chunk was first found in. */
	file: string;
	cwd: string;
};
type ChunkInput = ChunkRecord & Pick<ParsedChunk, "hasDialogue">;

export interface VectorModel {
	model: string;
	dim: number;
	docFormat: string;
}

interface VectorMeta {
	identity: string;
	epoch: number;
	info?: VectorModel;
}

const CHUNK_COLUMNS = "id, file, entry, ts, cwd, kind, part, parts, head, text";
const SCHEMA = `
	CREATE TABLE metadata (
		singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
		identity TEXT NOT NULL,
		epoch INTEGER NOT NULL DEFAULT 0,
		model TEXT,
		dim INTEGER,
		doc_format TEXT
	);
	CREATE TABLE files (file TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ms REAL NOT NULL) WITHOUT ROWID;
	${SESSION_ROOTS_SCHEMA};
	${PASS_SCHEMA};
	${FAILURE_SCHEMA};
	CREATE TABLE chunks (
		seq INTEGER PRIMARY KEY,
		id TEXT NOT NULL UNIQUE,
		file TEXT NOT NULL,
		entry TEXT NOT NULL,
		ts TEXT NOT NULL,
		cwd TEXT NOT NULL,
		kind TEXT NOT NULL,
		part INTEGER NOT NULL,
		parts INTEGER NOT NULL,
		head TEXT NOT NULL,
		text TEXT NOT NULL,
		time_ms INTEGER NOT NULL,
		embeddable INTEGER NOT NULL
	);
	CREATE INDEX chunks_to_embed ON chunks(time_ms DESC, seq DESC) WHERE embeddable = 1;
	CREATE VIRTUAL TABLE chunks_fts USING fts5(terms, content = '');
	CREATE TABLE vectors (
		row INTEGER PRIMARY KEY,
		seq INTEGER NOT NULL UNIQUE REFERENCES chunks(seq),
		vector BLOB NOT NULL
	);
	PRAGMA user_version = ${STORE_VERSION};
`;

let Database: typeof DatabaseSync | undefined;

function connect(file: string, readOnly: boolean): DatabaseSync {
	if (!Database) {
		// Node 22 emits this on the synchronous builtin load. Leave every other warning alone.
		const emitWarning = process.emitWarning;
		process.emitWarning = ((...args: unknown[]) => {
			const [warning, type] = args;
			if (warning === "SQLite is an experimental feature and might change at any time" &&
				(type === "ExperimentalWarning" || (type && typeof type === "object" && "type" in type && type.type === "ExperimentalWarning"))) return;
			Reflect.apply(emitWarning, process, args);
		}) as typeof emitWarning;
		try {
			Database = (process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite")).DatabaseSync;
		} finally {
			process.emitWarning = emitWarning;
		}
	}
	const db = new Database(file, { readOnly });
	try {
		db.exec(`PRAGMA busy_timeout = ${BUSY_TIMEOUT_MS}`);
		return db;
	} catch (err) {
		db.close();
		throw err;
	}
}

const schemaVersion = (db: DatabaseSync) => Number(db.prepare("PRAGMA user_version").get()?.user_version);

function transaction<T>(db: DatabaseSync, work: () => T): T {
	db.exec("BEGIN IMMEDIATE");
	try {
		const result = work();
		db.exec("COMMIT");
		return result;
	} catch (err) {
		// Some I/O errors roll back the transaction themselves.
		try { db.exec("ROLLBACK"); } catch {}
		throw err;
	}
}

function endRead(db: DatabaseSync): void {
	try {
		db.exec("ROLLBACK");
	} finally {
		db.close();
	}
}

function vectorMeta(db: DatabaseSync): VectorMeta {
	const m = db.prepare("SELECT identity, epoch, model, dim, doc_format FROM metadata WHERE singleton = 1").get()!;
	return {
		identity: m.identity as string,
		epoch: m.epoch as number,
		info: m.model === null ? undefined : { model: m.model as string, dim: m.dim as number, docFormat: m.doc_format as string },
	};
}

// FTS sees one ASCII word per lexical token, even for accents and punctuation. Fixed-width
// hex bytes preserve prefixes without introducing token boundaries or FTS query syntax.
const ftsToken = (token: string) => `t${Buffer.from(token).toString("hex")}`;

/** Open a writer for one indexing pass. The caller must hold writer.lock. */
export function openForWrite(dir: string): StoreWriter {
	fs.mkdirSync(dir, { recursive: true });
	for (const file of LEGACY_FILES) fs.rmSync(path.join(dir, file), { force: true });
	const file = databaseFile(dir);
	try {
		// Keep session content private, including the WAL and shared memory sidecars SQLite creates.
		fs.closeSync(fs.openSync(file, "wx", 0o600));
	} catch (err) {
		if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
	}
	const db = connect(file, false);
	try {
		if (db.prepare("PRAGMA journal_mode = WAL").get()?.journal_mode !== "wal") {
			throw new Error("Session-search SQLite index requires WAL mode");
		}
		const version = schemaVersion(db);
		if (version === 0) {
			transaction(db, () => {
				db.exec(SCHEMA);
				db.prepare("INSERT INTO metadata(singleton, identity) VALUES (1, ?)").run(randomUUID());
			});
		} else if (version === 1 || version === 2) {
			transaction(db, () => {
				// Reparse version-one files once to recover dialogue continuations without a speaker prefix.
				if (version === 1) db.exec("DELETE FROM files");
				db.exec(SESSION_ROOTS_SCHEMA);
				db.exec(`${PASS_SCHEMA}; PRAGMA user_version = ${STORE_VERSION}`);
			});
		} else if (version !== STORE_VERSION) {
			throw new Error(`Unsupported session-search SQLite schema version: ${version}`);
		}
		return new StoreWriter(db, dir);
	} catch (err) {
		db.close();
		throw err;
	}
}

/** A cheap read-only view of stored file state, not chunk text or vectors. */
export function withIndexState<T>(dir: string, check: (state?: {
	roots: string[];
	indexed(file: string, size: number, mtimeMs: number): boolean;
	failed(kind: FailureKind, state: FileState): boolean;
	hasPendingVectors(): boolean;
	modelInfo(): VectorModel | undefined;
}) => T): T {
	const file = databaseFile(dir);
	if (!fs.existsSync(file)) return check();
	const db = connect(file, true);
	try {
		const version = schemaVersion(db);
		if (version === 0 || version === 1) return check();
		if (version > STORE_VERSION) throw new Error(`Unsupported session-search SQLite schema version: ${version}`);
		const fileState = db.prepare("SELECT 1 FROM files WHERE file = ? AND size = ? AND mtime_ms = ?");
		const failures = db.prepare("SELECT 1 FROM sqlite_schema WHERE name = 'index_failures'").get() && !failuresLackClock(db) ? db.prepare(MATCH_FAILURE) : undefined;
		return check({
			failed: (kind, { file, size, mtimeMs }) => !!failures?.get(kind, file, size, mtimeMs, Date.now() - FAILURE_RETRY_MS),
			roots: version >= 3 ? db.prepare("SELECT dir FROM session_roots").all().map((row) => row.dir as string) : [],
			indexed: (file, size, mtimeMs) => !!fileState.get(file, size, mtimeMs),
			hasPendingVectors: () => !!db.prepare(`SELECT 1 FROM chunks WHERE embeddable = 1
				AND NOT EXISTS (SELECT 1 FROM vectors WHERE vectors.seq = chunks.seq) LIMIT 1`).get(),
			modelInfo: () => vectorMeta(db).info,
		});
	} finally {
		db.close();
	}
}

export class StoreWriter {
	private db: DatabaseSync;
	private dir: string;
	private fileState: StatementSync;
	private matchFailure: StatementSync;
	private putFailure: StatementSync;
	private deleteFailure: StatementSync;
	private putFileState: StatementSync;
	private putChunk: StatementSync;
	private markEmbeddable: StatementSync;
	private putFTS: StatementSync;
	private missingVectors: StatementSync;
	private getChunk: StatementSync;
	private putVector: StatementSync;
	private closed = false;

	constructor(db: DatabaseSync, dir: string) {
		this.db = db;
		this.dir = dir;
		if (failuresLackClock(db)) db.exec("DROP TABLE index_failures");
		db.exec(FAILURE_SCHEMA);
		this.matchFailure = db.prepare(MATCH_FAILURE);
		this.putFailure = db.prepare(`INSERT INTO index_failures VALUES (?, ?, ?, ?, ?)
			ON CONFLICT(kind, file) DO UPDATE SET size = excluded.size, mtime_ms = excluded.mtime_ms, failed_at_ms = excluded.failed_at_ms`);
		this.deleteFailure = db.prepare("DELETE FROM index_failures WHERE kind = ? AND file = ?");
		this.fileState = db.prepare("SELECT 1 FROM files WHERE file = ? AND size = ? AND mtime_ms = ?");
		this.putFileState = db.prepare(`INSERT INTO files VALUES (?, ?, ?) ON CONFLICT(file) DO UPDATE SET size = excluded.size, mtime_ms = excluded.mtime_ms`);
		this.putChunk = db.prepare(`INSERT INTO chunks (${CHUNK_COLUMNS}, time_ms, embeddable) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING RETURNING seq`);
		this.markEmbeddable = db.prepare("UPDATE chunks SET embeddable = 1 WHERE id = ? AND embeddable = 0");
		this.putFTS = db.prepare("INSERT INTO chunks_fts(rowid, terms) VALUES (?, ?)");
		this.missingVectors = db.prepare(`
			SELECT seq FROM chunks
			WHERE embeddable = 1 AND NOT EXISTS (SELECT 1 FROM vectors WHERE vectors.seq = chunks.seq)
			ORDER BY time_ms DESC, seq DESC LIMIT ?
		`);
		this.getChunk = db.prepare(`SELECT ${CHUNK_COLUMNS} FROM chunks WHERE seq = ?`);
		this.putVector = db.prepare(`
			INSERT INTO vectors(seq, vector)
			SELECT seq, ? FROM chunks WHERE seq = ? AND embeddable = 1
			ON CONFLICT(seq) DO NOTHING
		`);
	}

	indexed(file: string, size: number, mtimeMs: number): boolean {
		return !!this.fileState.get(file, size, mtimeMs);
	}

	failed(kind: FailureKind, { file, size, mtimeMs }: FileState): boolean {
		return !!this.matchFailure.get(kind, file, size, mtimeMs, Date.now() - FAILURE_RETRY_MS);
	}

	markFailed(kind: FailureKind, { file, size, mtimeMs }: FileState): void {
		this.putFailure.run(kind, file, size, mtimeMs, Date.now());
	}

	additionalSessionRoots(): string[] {
		importSessionRoots(this.dir, {
			failed: (state) => this.failed("root", state),
			markFailed: (state) => this.markFailed("root", state),
			clearFailed: ({ file }) => { this.deleteFailure.run("root", file); },
			remember: (roots) => {
				const put = this.db.prepare("INSERT OR IGNORE INTO session_roots (dir) VALUES (?)");
				transaction(this.db, () => {
					for (const dir of roots) put.run(dir);
				});
			},
		});
		return this.db.prepare("SELECT dir FROM session_roots ORDER BY dir").all().map((row) => row.dir as string);
	}

	/** Save chunks and their FTS rows together. Only the last batch marks the file as indexed. */
	async saveSession(
		file: string,
		size: number,
		mtimeMs: number,
		records: ChunkInput[],
		opts: { pause?: () => Promise<void>; stop?: () => boolean } = {},
	): Promise<{ added: number; complete: boolean }> {
		let added = 0;
		let i = 0;
		while (!opts.stop?.()) {
			const until = performance.now() + YIELD_AFTER_MS;
			transaction(this.db, () => {
				while (i < records.length) {
					const r = records[i++];
					const embeddable = r.kind !== "turn" || r.hasDialogue;
					const row = this.putChunk.get(r.id, r.file, r.entry, r.ts, r.cwd, r.kind, r.part, r.parts, r.head, r.text, Date.parse(r.ts) || 0, Number(embeddable));
					if (row) {
						this.putFTS.run(row.seq as number, tokenize(r.text).map(ftsToken).join(" "));
						added++;
					} else if (embeddable) {
						// The same text is searchable by meaning if any occurrence is eligible.
						this.markEmbeddable.run(r.id);
					}
					if (performance.now() >= until) break;
				}
				if (i === records.length) {
					this.putFileState.run(file, size, mtimeMs);
					this.deleteFailure.run("session", file);
				}
			});
			if (i === records.length) return { added, complete: true };
			await (opts.pause ?? tick)();
		}
		return { added, complete: false };
	}

	pending(limit: number): number[] {
		return this.missingVectors.all(limit).map((row) => row.seq as number);
	}

	readRecord(seq: number): ChunkRecord {
		return this.getChunk.get(seq) as unknown as ChunkRecord;
	}

	get modelInfo(): VectorModel | undefined {
		return vectorMeta(this.db).info;
	}

	/** Store a batch of normalized little-endian float32 vectors. A model change invalidates vectors only. */
	saveVectors(info: VectorModel, rows: { seq: number; vector: Float32Array }[]): { added: number; reset: boolean } {
		return transaction(this.db, () => {
			const old = this.modelInfo;
			const changed = old?.model !== info.model || old?.dim !== info.dim || old?.docFormat !== info.docFormat;
			let reset = false;
			if (changed) {
				reset = Number(this.db.prepare("DELETE FROM vectors").run().changes) > 0;
				this.db.prepare("UPDATE metadata SET epoch = epoch + 1, model = ?, dim = ?, doc_format = ? WHERE singleton = 1").run(info.model, info.dim, info.docFormat);
			}
			let added = 0;
			for (const { seq, vector } of rows) {
				if (vector.length !== info.dim) continue;
				const bytes = Buffer.allocUnsafe(info.dim * 4);
				const scale = normalization(vector);
				for (let j = 0; j < info.dim; j++) bytes.writeFloatLE(vector[j] * scale, j * 4);
				added += Number(this.putVector.run(bytes, seq).changes);
			}
			return { added, reset };
		});
	}

	recordPass(m: PassMetrics): void {
		transaction(this.db, () => {
			// The table is additive: keep existing v3 readers working during a rolling extension reload.
			this.db.exec(PASS_SCHEMA);
			this.db.prepare(`INSERT INTO index_passes (
				started_at_ms, duration_ms, files_processed, chunks_added, vectors_added, end_reason,
				max_loop_delay_ms, rss_start_bytes, rss_end_bytes, rss_peak_bytes,
				child_max_loop_delay_ms, child_rss_start_bytes, child_rss_end_bytes, child_rss_peak_bytes, db_bytes
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)`).run(
				m.startedAtMs, m.durationMs, m.filesProcessed, m.chunksAdded, m.vectorsAdded, m.endReason,
				m.maxLoopDelayMs, m.rssStartBytes, m.rssEndBytes, m.rssPeakBytes,
				m.child?.maxLoopDelayMs ?? null, m.child?.rssStartBytes ?? null, m.child?.rssEndBytes ?? null, m.child?.rssPeakBytes ?? null,
			);
			this.db.prepare(`DELETE FROM index_passes WHERE id <= (
				SELECT id FROM index_passes ORDER BY id DESC LIMIT 1 OFFSET ?
			)`).run(RETAIN_PASSES);
			// Page count includes committed pages still in the WAL, but not the WAL's own overhead.
			this.db.exec(`UPDATE index_passes SET db_bytes =
				(SELECT page_count FROM pragma_page_count) * (SELECT page_size FROM pragma_page_size)
				WHERE id = last_insert_rowid()`);
		});
	}

	close(): void {
		if (this.closed) return;
		this.closed = true;
		try {
			// Checkpoint what readers have released; never wait for another process's search to reclaim the file.
			this.db.exec("PRAGMA wal_checkpoint(PASSIVE); PRAGMA busy_timeout = 0; PRAGMA wal_checkpoint(TRUNCATE)");
		} finally {
			this.db.close();
		}
	}
}

interface VectorBlock {
	rows: Float32Array<ArrayBuffer>;
	seqs: Float64Array<ArrayBuffer>;
}

const vectorBlockRows = (dim: number) => Math.max(1, Math.floor(VECTOR_BLOCK_BYTES / (dim * Float32Array.BYTES_PER_ELEMENT)));
const releasableBuffer = (bytes: number) => new ArrayBuffer(bytes, { maxByteLength: bytes });

interface Matrix {
	identity: string;
	epoch: number;
	lastRow: number;
	count: number;
	blocks: VectorBlock[];
}

const tick = () => new Promise<void>((resolve) => setImmediate(resolve));
const normalization = (vector: Float32Array) => {
	let sum = 0;
	for (const v of vector) sum += v * v;
	return sum > 0 ? 1 / Math.sqrt(sum) : 1;
};

/** A read snapshot for one search: the rankings, counts, embedding model and snippets agree while a writer commits. */
export class StoreReader {
	private db: DatabaseSync | undefined;
	private store: Store;
	private closed = false;
	private meta: VectorMeta | undefined;
	private chunks: number | undefined;
	private embeddable: number | undefined;
	private vectors: number | undefined;

	constructor(store: Store, db?: DatabaseSync) {
		this.db = db;
		this.store = store;
	}

	get chunkCount(): number {
		return this.db ? (this.chunks ??= Number(this.db.prepare("SELECT count(*) AS n FROM chunks").get()!.n)) : 0;
	}
	get embeddableCount(): number {
		return this.db ? (this.embeddable ??= Number(this.db.prepare("SELECT count(*) AS n FROM chunks WHERE embeddable = 1").get()!.n)) : 0;
	}
	get vectorCount(): number {
		return this.db ? (this.vectors ??= Number(this.db.prepare("SELECT count(*) AS n FROM vectors").get()!.n)) : 0;
	}
	get modelInfo(): VectorModel | undefined {
		if (this.db) this.meta ??= vectorMeta(this.db);
		return this.meta?.info;
	}

	readRecords(seqs: number[]): Map<number, ChunkRecord> {
		const out = new Map<number, ChunkRecord>();
		if (!this.db || !seqs.length) return out;
		const get = this.db.prepare(`SELECT ${CHUNK_COLUMNS} FROM chunks WHERE seq = ?`);
		for (const seq of seqs) {
			const row = get.get(seq);
			if (row) out.set(seq, row as unknown as ChunkRecord);
		}
		return out;
	}

	lexical(queryTokens: string[], k: number): Hit[] {
		if (!this.db || !queryTokens.length || k <= 0) return [];
		const match = [...new Set(queryTokens)].map((t) => `"${ftsToken(t)}"${isHexPrefix(t) ? "*" : ""}`).join(" OR ");
		return this.db.prepare("SELECT rowid AS doc, -bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score DESC, doc LIMIT ?")
			.all(match, k) as unknown as Hit[];
	}

	/** The closest `k` vectors, ranked by cosine similarity. */
	async semantic(query: Float32Array, k: number, onVectorLoad?: (ms: number) => void): Promise<Hit[]> {
		const dim = this.modelInfo?.dim;
		if (!this.db || !dim || query.length !== dim || k <= 0) return [];
		const count = this.vectorCount;
		if (!count) return [];
		const matrix = await this.store.matrix(this.db, this.meta!, dim, count, onVectorLoad);
		const scale = normalization(query);
		const q = query.map((v) => v * scale);
		const top: Hit[] = [];
		let floor = -Infinity;
		let remaining = count;
		let since = Date.now();
		// A fixed buffer keeps the dot-product loop fast. Copy and scan each block before yielding,
		// so another reader can reuse the scratch buffer between blocks.
		const scratch = this.store.scratchFor(Math.min(count, vectorBlockRows(dim)) * dim);
		for (const { rows, seqs } of matrix.blocks) {
			const take = Math.min(seqs.length, remaining);
			scratch.set(take === seqs.length ? rows : rows.subarray(0, take * dim));
			for (let row = 0; row < take; row++) {
				let dot = 0;
				const base = row * dim;
				for (let j = 0; j < dim; j++) dot += q[j] * scratch[base + j];
				const doc = seqs[row];
				if (top.length < k || dot > floor || (dot === floor && doc < top[k - 1].doc)) {
					top.push({ doc, score: dot });
					top.sort((a, b) => b.score - a.score || a.doc - b.doc);
					if (top.length > k) top.pop();
					floor = top.length === k ? top[k - 1].score : -Infinity;
				}
			}
			remaining -= seqs.length;
			if (remaining <= 0) break;
			if (Date.now() - since >= YIELD_AFTER_MS) {
				await tick();
				since = Date.now();
			}
		}
		return top;
	}

	close(): void {
		if (this.closed) return;
		this.closed = true;
		try {
			if (this.db) endRead(this.db);
		} finally {
			this.db = undefined;
			this.store.readerClosed();
		}
	}
}

/** Shared by searches, never by writers. The disk snapshot is per search; only vectors are cached. */
export class Store {
	readonly dir: string;
	private cached: Matrix | undefined;
	private scratch: Float32Array | undefined;
	private idle: ReturnType<typeof setTimeout> | undefined;
	private readers = 0;
	private loading = Promise.resolve();

	constructor(dir: string) {
		this.dir = dir;
	}

	read(): StoreReader {
		const file = databaseFile(this.dir);
		let db: DatabaseSync | undefined;
		if (fs.existsSync(file)) {
			db = connect(file, true);
			let begun = false;
			let version: number;
			try {
				db.exec("BEGIN");
				begun = true;
				version = schemaVersion(db);
			} catch (err) {
				if (begun) endRead(db);
				else db.close();
				throw err;
			}
			// The file may already exist although its first writer has not yet committed the schema.
			if (version < 1 || version > STORE_VERSION) {
				endRead(db);
				db = undefined;
			}
		}
		clearTimeout(this.idle);
		this.idle = undefined;
		this.readers++;
		return new StoreReader(this, db);
	}

	readerClosed(): void {
		const cached = this.cached;
		if (--this.readers > 0 || !cached) return;
		this.idle = setTimeout(() => {
			// No reader still holds these blocks. Shrink their buffers without waiting for GC.
			for (const { rows, seqs } of cached.blocks) {
				rows.buffer.resize(0);
				seqs.buffer.resize(0);
			}
			this.cached = undefined;
			this.scratch = undefined;
			this.idle = undefined;
		}, SEARCH_IDLE_MS);
		this.idle.unref?.();
	}

	scratchFor(size: number): Float32Array {
		if (!this.scratch || this.scratch.length < size) this.scratch = new Float32Array(size);
		return this.scratch;
	}

	matrix(db: DatabaseSync, meta: VectorMeta, dim: number, count: number, onVectorLoad?: (ms: number) => void): Promise<Matrix> {
		const next = this.loading.then(() => this.loadMatrix(db, meta, dim, count, onVectorLoad));
		this.loading = next.then(() => {}, () => {});
		return next;
	}

	private async loadMatrix(db: DatabaseSync, meta: VectorMeta, dim: number, count: number, onVectorLoad?: (ms: number) => void): Promise<Matrix> {
		const cached = this.cached;
		const same = cached?.identity === meta.identity && cached.epoch === meta.epoch;
		if (same && cached.count >= count) return cached;
		const started = performance.now();
		const matrix: Matrix = {
			identity: meta.identity,
			epoch: meta.epoch,
			lastRow: same ? cached.lastRow : 0,
			count: same ? cached.count : 0,
			blocks: same ? [...cached.blocks] : [],
		};
		const select = db.prepare("SELECT row, seq, vector FROM vectors WHERE row > ? ORDER BY row LIMIT ?");
		const blockRows = vectorBlockRows(dim);
		let since = Date.now();
		while (matrix.count < count) {
			const n = Math.min(count - matrix.count, blockRows);
			const rows = new Float32Array(releasableBuffer(n * dim * Float32Array.BYTES_PER_ELEMENT), 0, n * dim);
			const seqs = new Float64Array(releasableBuffer(n * Float64Array.BYTES_PER_ELEMENT), 0, n);
			let i = 0;
			for (const row of select.iterate(matrix.lastRow, n)) {
				const bytes = row.vector as Uint8Array;
				if (LITTLE_ENDIAN && bytes.byteOffset % 4 === 0) {
					rows.set(new Float32Array(bytes.buffer, bytes.byteOffset, dim), i * dim);
				} else {
					const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
					for (let j = 0; j < dim; j++) rows[i * dim + j] = view.getFloat32(j * 4, true);
				}
				matrix.lastRow = row.row as number;
				seqs[i++] = row.seq as number;
			}
			if (i !== n) throw new Error("Session-search vector count changed within a read snapshot");
			matrix.count += n;
			matrix.blocks.push({ rows, seqs });
			if (Date.now() - since >= YIELD_AFTER_MS) {
				await tick();
				since = Date.now();
			}
		}
		this.cached = matrix;
		onVectorLoad?.(performance.now() - started);
		return matrix;
	}
}

const stores = new Map<string, Store>();
export function storeFor(dir: string): Store {
	let store = stores.get(dir);
	if (!store) stores.set(dir, (store = new Store(dir)));
	return store;
}

export function readPasses(dir: string) {
	const file = databaseFile(dir);
	if (!fs.existsSync(file)) return [];
	const db = connect(file, true);
	try {
		if (!db.prepare("SELECT 1 FROM sqlite_schema WHERE name = 'index_passes'").get()) return [];
		return db.prepare("SELECT * FROM index_passes ORDER BY id DESC").all();
	} finally {
		db.close();
	}
}
