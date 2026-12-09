/**
 * The index on disk and its in-memory reader.
 *
 * Everything lives in `<agent dir>/cache/session-search/` and is append-only, so many pi processes can read
 * while the one process that holds the writer lock appends:
 * - `chunks.jsonl`: one chunk per line, the id first. A chunk's number is its line number.
 * - `vectors.bin`: records of a 4-byte chunk number and `dim` little-endian float32 (L2-normalized).
 * - `meta.json`: format version, the embedding model the vectors came from, and two epochs. A reader that
 *   sees a new epoch (or a file that got shorter) drops what it loaded and reads again.
 * - `state.json`: the size and mtime of every session file already indexed (writer only).
 * A reader only trusts complete lines and complete records, and the writer cuts a torn tail off before it appends.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { type Hit, Bm25Index, tokenize } from "./lexical.ts";

export const STORE_VERSION = 1;
const SLICE_BYTES = 8 * 1024 * 1024;
const YIELD_AFTER_MS = 20;

export const storeDir = () => path.join(getAgentDir(), "cache", "session-search");

export interface ChunkRecord {
	id: string;
	/** Absolute path of the session file the chunk was first found in. */
	file: string;
	entry: string;
	ts: string;
	cwd: string;
	kind: "turn" | "compaction" | "branch_summary";
	part: number;
	parts: number;
	head: string;
	text: string;
}

export interface StoreMeta {
	version: number;
	epoch: number;
	vecEpoch: number;
	model?: string;
	dim?: number;
	docFormat?: string;
}

export interface IndexState {
	version: number;
	files: Record<string, { size: number; mtimeMs: number }>;
}

const chunksFile = (dir: string) => path.join(dir, "chunks.jsonl");
const vectorsFile = (dir: string) => path.join(dir, "vectors.bin");
const metaFile = (dir: string) => path.join(dir, "meta.json");
const stateFile = (dir: string) => path.join(dir, "state.json");
export const writerLockFile = (dir: string) => path.join(dir, "writer.lock");

const sizeOf = (file: string) => {
	try {
		return fs.statSync(file).size;
	} catch {
		return 0;
	}
};

function writeJsonAtomic(file: string, value: unknown): void {
	const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
	try {
		fs.writeFileSync(tmp, JSON.stringify(value), { mode: 0o600 });
		fs.renameSync(tmp, file);
	} catch (e) {
		fs.rmSync(tmp, { force: true });
		throw e;
	}
}

export function readMeta(dir: string): StoreMeta | undefined {
	try {
		const m = JSON.parse(fs.readFileSync(metaFile(dir), "utf8"));
		return m && typeof m === "object" && typeof m.version === "number" ? (m as StoreMeta) : undefined;
	} catch {
		return undefined;
	}
}

// ---------------------------------------------------------------- writer (caller holds the writer lock)

/**
 * Prepare the store for appending: create it, wipe it when it has another format version, and cut a torn
 * tail (a half-written line or record from a writer that died) off both files.
 */
export function openForWrite(dir: string): StoreMeta {
	fs.mkdirSync(dir, { recursive: true });
	let meta = readMeta(dir);
	if (!meta || meta.version !== STORE_VERSION) {
		const epoch = (meta?.epoch ?? 0) + 1;
		for (const f of [chunksFile(dir), vectorsFile(dir), stateFile(dir)]) fs.rmSync(f, { force: true });
		meta = { version: STORE_VERSION, epoch, vecEpoch: 1 };
		writeJsonAtomic(metaFile(dir), meta);
	}
	const cf = chunksFile(dir);
	if (fs.existsSync(cf)) {
		const size = sizeOf(cf);
		const fd = fs.openSync(cf, "r+");
		try {
			// Look back from the end for the last newline.
			const tail = Buffer.alloc(Math.min(size, 1 << 20));
			fs.readSync(fd, tail, 0, tail.length, size - tail.length);
			const nl = tail.lastIndexOf(10);
			const keep = nl < 0 ? (size > tail.length ? size : 0) : size - tail.length + nl + 1;
			if (keep !== size) fs.ftruncateSync(fd, keep);
		} finally {
			fs.closeSync(fd);
		}
	}
	if (meta.dim && fs.existsSync(vectorsFile(dir))) {
		const rec = 4 + meta.dim * 4;
		const size = sizeOf(vectorsFile(dir));
		if (size % rec) fs.truncateSync(vectorsFile(dir), size - (size % rec));
	}
	return meta;
}

export function appendChunks(dir: string, records: ChunkRecord[]): void {
	if (!records.length) return;
	const lines = records.map((r) => `${JSON.stringify({ id: r.id, file: r.file, entry: r.entry, ts: r.ts, cwd: r.cwd, kind: r.kind, part: r.part, parts: r.parts, head: r.head, text: r.text })}\n`);
	fs.appendFileSync(chunksFile(dir), lines.join(""), { mode: 0o600 });
}

/** Record which embedding setup the vectors come from; vectors made with another one are dropped. */
export function useVectorModel(dir: string, info: { model: string; dim: number; docFormat: string }): StoreMeta {
	const meta = readMeta(dir) ?? openForWrite(dir);
	if (meta.model === info.model && meta.dim === info.dim && meta.docFormat === info.docFormat) return meta;
	fs.rmSync(vectorsFile(dir), { force: true });
	const next: StoreMeta = { ...meta, vecEpoch: meta.vecEpoch + 1, model: info.model, dim: info.dim, docFormat: info.docFormat };
	writeJsonAtomic(metaFile(dir), next);
	return next;
}

export function appendVectors(dir: string, dim: number, rows: { seq: number; vector: Float32Array }[]): void {
	if (!rows.length) return;
	const rec = 4 + dim * 4;
	const buf = Buffer.alloc(rec * rows.length);
	rows.forEach((r, i) => {
		buf.writeUInt32LE(r.seq, i * rec);
		let norm = 0;
		for (let j = 0; j < dim; j++) norm += r.vector[j] * r.vector[j];
		const scale = norm > 0 ? 1 / Math.sqrt(norm) : 1;
		for (let j = 0; j < dim; j++) buf.writeFloatLE(r.vector[j] * scale, i * rec + 4 + j * 4);
	});
	fs.appendFileSync(vectorsFile(dir), buf, { mode: 0o600 });
}

export function readState(dir: string): IndexState {
	try {
		const s = JSON.parse(fs.readFileSync(stateFile(dir), "utf8"));
		if (s && s.version === STORE_VERSION && s.files && typeof s.files === "object") return s as IndexState;
	} catch {}
	return { version: STORE_VERSION, files: {} };
}

export function writeState(dir: string, state: IndexState): void {
	writeJsonAtomic(stateFile(dir), state);
}

// ---------------------------------------------------------------- reader

const TALK = /(^|\n)(사용자|어시스턴트): /;
const tick = () => new Promise<void>((r) => setImmediate(r));

/** An incremental in-memory view of the store: BM25 postings, chunk offsets and the vectors. Reading never blocks for long. */
export class Store {
	private epoch = -1;
	private vecEpoch = -1;
	private chunkOff = 0;
	private vecOff = 0;
	private offsets: number[] = [];
	private lengths: number[] = [];
	private tsMs: number[] = [];
	private idList: string[] = [];
	/** 1 for turn pieces that hold no user or assistant text (only tool lines): embedded after everything else. */
	private toolOnly: number[] = [];
	private bm25 = new Bm25Index();
	private dim = 0;
	private rowSeq: number[] = [];
	private rowOf = new Map<number, number>();
	private data = new Float32Array(0);
	private busy: Promise<void> | undefined;
	meta: StoreMeta | undefined;

	readonly dir: string;
	constructor(dir: string) {
		this.dir = dir;
	}

	get chunkCount(): number {
		return this.offsets.length;
	}
	get vectorCount(): number {
		return this.rowSeq.length;
	}
	get modelInfo(): { model: string; dim: number; docFormat: string } | undefined {
		const m = this.meta;
		return m?.model && m.dim && m.docFormat ? { model: m.model, dim: m.dim, docFormat: m.docFormat } : undefined;
	}
	ids(): readonly string[] {
		return this.idList;
	}
	hasVector(seq: number): boolean {
		return this.rowOf.has(seq);
	}
	timeOf(seq: number): number {
		return this.tsMs[seq] ?? 0;
	}

	/**
	 * Load what was appended since the last call. Calls overlap safely: each one is chained, before it
	 * yields, behind the call before it, so two loads never read the same bytes at once (a load yields
	 * between slices of a large file).
	 */
	refresh(): Promise<void> {
		const next = (this.busy ?? Promise.resolve()).catch(() => {}).then(() => this.load());
		this.busy = next;
		return next;
	}

	private reset(chunks: boolean, vectors: boolean) {
		if (chunks) {
			this.chunkOff = 0;
			this.offsets = [];
			this.lengths = [];
			this.tsMs = [];
			this.idList = [];
			this.toolOnly = [];
			this.bm25.reset();
		}
		if (vectors || chunks) {
			this.vecOff = 0;
			this.rowSeq = [];
			this.rowOf.clear();
			this.data = new Float32Array(0);
		}
	}

	private async load(): Promise<void> {
		const meta = readMeta(this.dir);
		this.meta = meta;
		if (!meta || meta.version !== STORE_VERSION) {
			this.reset(true, true);
			this.epoch = -1;
			return;
		}
		if (meta.epoch !== this.epoch) {
			this.reset(true, true);
			this.epoch = meta.epoch;
			this.vecEpoch = meta.vecEpoch;
		} else if (meta.vecEpoch !== this.vecEpoch) {
			this.reset(false, true);
			this.vecEpoch = meta.vecEpoch;
		}
		await this.loadChunks();
		await this.loadVectors(meta);
	}

	private async loadChunks(): Promise<void> {
		const file = chunksFile(this.dir);
		const size = sizeOf(file);
		if (size < this.chunkOff) this.reset(true, true);
		if (size === this.chunkOff) return;
		const fd = fs.openSync(file, "r");
		let sliceStart = Date.now();
		try {
			while (this.chunkOff < size) {
				const want = Math.min(SLICE_BYTES, size - this.chunkOff);
				const buf = Buffer.alloc(want);
				const got = fs.readSync(fd, buf, 0, want, this.chunkOff);
				let start = 0;
				for (;;) {
					const nl = buf.indexOf(10, start);
					if (nl < 0 || nl >= got) break;
					const line = buf.toString("utf8", start, nl);
					try {
						const rec = JSON.parse(line) as ChunkRecord;
						this.offsets.push(this.chunkOff + start);
						this.lengths.push(nl - start);
						this.tsMs.push(Date.parse(rec.ts) || 0);
						this.idList.push(rec.id);
						this.toolOnly.push(rec.kind === "turn" && !TALK.test(rec.text) ? 1 : 0);
						this.bm25.add(tokenize(rec.text));
					} catch {
						// A line that is not a chunk still takes its number, so vector records keep pointing at the right chunk.
						this.offsets.push(this.chunkOff + start);
						this.lengths.push(nl - start);
						this.tsMs.push(0);
						this.idList.push("");
						this.toolOnly.push(0);
						this.bm25.add([]);
					}
					start = nl + 1;
					if (Date.now() - sliceStart > YIELD_AFTER_MS) {
						await tick();
						sliceStart = Date.now();
					}
				}
				if (start === 0) break; // no complete line in this slice
				this.chunkOff += start;
			}
		} finally {
			fs.closeSync(fd);
		}
	}

	private async loadVectors(meta: StoreMeta): Promise<void> {
		if (!meta.dim) return;
		if (meta.dim !== this.dim) {
			this.dim = meta.dim;
			this.reset(false, true);
		}
		const dim = this.dim;
		const file = vectorsFile(this.dir);
		const size = sizeOf(file);
		if (size < this.vecOff) this.reset(false, true);
		const rec = 4 + dim * 4;
		if (this.vecOff + rec > size) return;
		const fd = fs.openSync(file, "r");
		let sliceStart = Date.now();
		try {
			while (this.vecOff + rec <= size) {
				const records = Math.min(Math.floor(SLICE_BYTES / rec), Math.floor((size - this.vecOff) / rec));
				const buf = Buffer.alloc(records * rec);
				const whole = Math.floor(fs.readSync(fd, buf, 0, buf.length, this.vecOff) / rec);
				if (!whole) break;
				if ((this.rowSeq.length + whole) * dim > this.data.length) {
					const grown = new Float32Array(Math.max((this.rowSeq.length + whole) * dim, this.data.length * 2));
					grown.set(this.data.subarray(0, this.rowSeq.length * dim));
					this.data = grown;
				}
				let consumed = 0;
				for (; consumed < whole; consumed++) {
					const seq = buf.readUInt32LE(consumed * rec);
					// A vector for a chunk this reader has not loaded yet: it is read again on the next refresh.
					if (seq >= this.offsets.length) break;
					// A repeated record (a writer that was cut off and redid its batch): the first one stays.
					if (this.rowOf.has(seq)) continue;
					const base = this.rowSeq.length * dim;
					for (let j = 0; j < dim; j++) this.data[base + j] = buf.readFloatLE(consumed * rec + 4 + j * 4);
					this.rowOf.set(seq, this.rowSeq.length);
					this.rowSeq.push(seq);
				}
				this.vecOff += consumed * rec;
				if (consumed < whole) break;
				if (Date.now() - sliceStart > YIELD_AFTER_MS) {
					await tick();
					sliceStart = Date.now();
				}
			}
		} finally {
			fs.closeSync(fd);
		}
	}

	/** Chunks that have no vector yet: those with conversation text first, each group newest first. */
	pending(limit = Infinity): number[] {
		const out: number[] = [];
		for (let seq = 0; seq < this.offsets.length; seq++) if (!this.rowOf.has(seq) && this.idList[seq]) out.push(seq);
		out.sort((a, b) => this.toolOnly[a] - this.toolOnly[b] || this.tsMs[b] - this.tsMs[a] || b - a);
		return out.length > limit ? out.slice(0, limit) : out;
	}

	readRecords(seqs: number[]): Map<number, ChunkRecord> {
		const out = new Map<number, ChunkRecord>();
		if (!seqs.length) return out;
		const fd = fs.openSync(chunksFile(this.dir), "r");
		try {
			for (const seq of seqs) {
				if (seq < 0 || seq >= this.offsets.length) continue;
				const buf = Buffer.alloc(this.lengths[seq]);
				fs.readSync(fd, buf, 0, buf.length, this.offsets[seq]);
				try {
					out.set(seq, JSON.parse(buf.toString("utf8")) as ChunkRecord);
				} catch {}
			}
		} finally {
			fs.closeSync(fd);
		}
		return out;
	}

	lexical(queryTokens: string[], k: number): Hit[] {
		return this.bm25.search(queryTokens, k);
	}

	/** The `k` chunks whose vectors are closest to `query` (a unit vector of the store's dimension), best first. */
	semantic(query: Float32Array, k: number): Hit[] {
		const dim = this.dim;
		if (!dim || query.length !== dim || !this.rowSeq.length) return [];
		let norm = 0;
		for (let j = 0; j < dim; j++) norm += query[j] * query[j];
		const scale = norm > 0 ? 1 / Math.sqrt(norm) : 1;
		const q = new Float32Array(dim);
		for (let j = 0; j < dim; j++) q[j] = query[j] * scale;
		const top: Hit[] = [];
		let floor = -Infinity;
		const data = this.data;
		for (let row = 0; row < this.rowSeq.length; row++) {
			let dot = 0;
			const base = row * dim;
			for (let j = 0; j < dim; j++) dot += q[j] * data[base + j];
			if (top.length < k || dot > floor) {
				top.push({ doc: this.rowSeq[row], score: dot });
				top.sort((a, b) => b.score - a.score || a.doc - b.doc);
				if (top.length > k) top.pop();
				floor = top.length === k ? top[top.length - 1].score : -Infinity;
			}
		}
		return top;
	}
}

const stores = new Map<string, Store>();
/** One reader per directory in this process, so every search shares what was already loaded. */
export function storeFor(dir: string): Store {
	let s = stores.get(dir);
	if (!s) stores.set(dir, (s = new Store(dir)));
	return s;
}
