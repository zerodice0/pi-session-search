/**
 * Word search over the chunks: a tokenizer that keeps identifiers whole (file names, ports, error codes,
 * hashes) and splits Korean into syllable pairs, and a BM25 index that grows as chunks are appended.
 */

const HANGUL = "\\u3131-\\u318e\\uac00-\\ud7a3";
const WORD = /[\p{L}\p{N}_]+(?:[.\-/:@#\\][\p{L}\p{N}_]+)*/gu;
const PUNCT = /[.\-/:@#\\]/;
const RUN = new RegExp(`[${HANGUL}]+|[^${HANGUL}]+`, "gu");
const IS_HANGUL = new RegExp(`^[${HANGUL}]`, "u");
const MAX_TOKEN = 80;

/**
 * Terms of a text. An identifier such as `src/embedding.ts` or `127.0.0.1:18765` yields the whole string
 * and its parts; a run of Hangul yields every pair of neighbouring syllables, so `임베딩을` and `임베딩` share
 * terms without a morphological analyzer. Single Latin letters are dropped.
 */
export function tokenize(text: string): string[] {
	const out: string[] = [];
	const push = (t: string) => {
		if (t.length > 0 && t.length <= MAX_TOKEN) out.push(t);
	};
	for (const m of text.normalize("NFKC").toLowerCase().matchAll(WORD)) {
		const word = m[0];
		const parts = word.split(PUNCT);
		if (parts.length > 1) push(word);
		for (const part of parts) {
			for (const run of part.match(RUN) ?? []) {
				if (IS_HANGUL.test(run)) {
					if (run.length === 1) push(run);
					for (let i = 0; i + 2 <= run.length; i++) push(run.slice(i, i + 2));
					continue;
				}
				if (run.includes("_")) {
					push(run);
					for (const piece of run.split("_")) if (piece.length > 1 || /\d/.test(piece)) push(piece);
				} else if (run.length > 1 || /\d/.test(run)) push(run);
			}
		}
	}
	return out;
}

/** True for query terms that must match exactly: ports, versions, file names, error codes, hashes, snake_case names. */
export function isIdentifierLike(token: string): boolean {
	if (token.length < 3 || IS_HANGUL.test(token)) return false;
	if (/[./:\-@#\\_]/.test(token) && /[\p{L}\p{N}]/u.test(token)) return true;
	if (/\d/.test(token)) return true;
	return false;
}

const isHexPrefix = (t: string) => /^[0-9a-f]{7,64}$/.test(t) && /\d/.test(t) && /[a-f]/.test(t);

export interface Hit {
	doc: number;
	score: number;
}

/** An in-memory BM25 index. Documents are numbered in the order they are added. */
export class Bm25Index {
	private postings = new Map<string, number[]>();
	private lengths: number[] = [];
	private totalLength = 0;
	readonly k1 = 1.2;
	readonly b = 0.75;

	get size(): number {
		return this.lengths.length;
	}

	reset(): void {
		this.postings.clear();
		this.lengths = [];
		this.totalLength = 0;
	}

	add(tokens: string[]): number {
		const doc = this.lengths.length;
		const counts = new Map<string, number>();
		for (const t of tokens) counts.set(t, (counts.get(t) ?? 0) + 1);
		for (const [t, tf] of counts) {
			let list = this.postings.get(t);
			if (!list) this.postings.set(t, (list = []));
			list.push(doc, tf);
		}
		this.lengths.push(tokens.length);
		this.totalLength += tokens.length;
		return doc;
	}

	/** The query terms that exist in the index; a hash prefix of 7+ hex digits also matches the longer hashes it starts. */
	expand(queryTokens: string[]): string[] {
		const terms = new Set<string>();
		for (const t of queryTokens) {
			if (this.postings.has(t)) terms.add(t);
			if (isHexPrefix(t)) for (const known of this.postings.keys()) if (known.length > t.length && known.startsWith(t)) terms.add(known);
		}
		return [...terms];
	}

	/** The best `k` documents for the terms, best first. Ties keep the lower document number. */
	search(queryTokens: string[], k: number, accept?: (doc: number) => boolean): Hit[] {
		const n = this.lengths.length;
		if (!n) return [];
		const avg = this.totalLength / n || 1;
		const scores = new Map<number, number>();
		for (const term of this.expand(queryTokens)) {
			const list = this.postings.get(term)!;
			const df = list.length / 2;
			const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
			for (let i = 0; i < list.length; i += 2) {
				const doc = list[i];
				const tf = list[i + 1];
				const norm = tf + this.k1 * (1 - this.b + (this.b * this.lengths[doc]) / avg);
				scores.set(doc, (scores.get(doc) ?? 0) + (idf * tf * (this.k1 + 1)) / norm);
			}
		}
		const hits: Hit[] = [];
		for (const [doc, score] of scores) if (!accept || accept(doc)) hits.push({ doc, score });
		hits.sort((x, y) => y.score - x.score || x.doc - y.doc);
		return hits.slice(0, Math.max(0, k));
	}
}
