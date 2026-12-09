/**
 * Word search over the chunks: a tokenizer that keeps identifiers whole (file names, ports, error codes,
 * hashes) and splits Korean into syllable pairs.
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

export const isHexPrefix = (t: string) => /^[0-9a-f]{7,64}$/.test(t) && /\d/.test(t) && /[a-f]/.test(t);

export interface Hit {
	doc: number;
	score: number;
}
