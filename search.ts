/**
 * `session_search`: word search (BM25) and meaning search (embedding similarity) over the chunks, merged by
 * weighted reciprocal-rank fusion. Query embeddings come from the pi-embedding-gemma2 extension's API.
 * Without that API, or without its answer within the settings' time budget, the word search answers
 * alone, and the first line of the result says so and why.
 */
import * as path from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { EMBEDDING_MISSING, type EmbeddingApi } from "./embedding-link.ts";
import { type EmbeddingSource, resolveEmbedding } from "./indexer.ts";
import { isIdentifierLike, tokenize } from "./lexical.ts";
import { isTeamSessionPath } from "./session-roots.ts";
import { type ChunkRecord, type StoreReader, storeFor } from "./store.ts";
import { storeDir } from "./agent-dir.ts";

export const DEFAULT_LIMIT = 5;
export const MAX_LIMIT = 20;
/** Candidates each ranking contributes to the fusion. */
const CANDIDATES = 60;
const RRF_K = 60;
/** Weight of the word ranking when the query holds an identifier (port, file name, code, hash); the meaning ranking weighs 1. */
export const EXACT_WORD_WEIGHT = 2.5;
const SNIPPET_CHARS = 420;
const MAX_OUTPUT_CHARS = 24_000;

export function searchLimit(v: unknown): number {
	const n = typeof v === "number" ? v : typeof v === "string" && /^\d+$/.test(v.trim()) ? Number(v) : NaN;
	return Number.isFinite(n) && n >= 1 ? Math.min(MAX_LIMIT, Math.floor(n)) : DEFAULT_LIMIT;
}

export interface Ranked {
	seq: number;
	score: number;
	lexicalRank?: number;
	semanticRank?: number;
}

/** Merge two rankings: each chunk scores `weight / (RRF_K + rank)` per list it appears in. */
export function fuse(lexical: { doc: number }[], semantic: { doc: number }[], lexicalWeight: number, semanticWeight = 1): Ranked[] {
	const byDoc = new Map<number, Ranked>();
	const add = (list: { doc: number }[], weight: number, key: "lexicalRank" | "semanticRank") =>
		list.forEach((h, i) => {
			const r = byDoc.get(h.doc) ?? { seq: h.doc, score: 0 };
			r.score += weight / (RRF_K + i + 1);
			r[key] = i + 1;
			byDoc.set(h.doc, r);
		});
	add(lexical, lexicalWeight, "lexicalRank");
	add(semantic, semanticWeight, "semanticRank");
	return [...byDoc.values()].sort((a, b) => b.score - a.score || a.seq - b.seq);
}

/** A window of the chunk around the query terms; the opening of the chunk when no term occurs. */
export function snippet(text: string, terms: string[], max = SNIPPET_CHARS): string {
	const lower = text.toLowerCase();
	const wanted = [...new Set(terms.filter((t) => t.length >= 2))].slice(0, 40);
	const hits: { pos: number; end: number; w: number }[] = [];
	for (const t of wanted) {
		let from = 0;
		for (let n = 0; n < 6; n++) {
			const pos = lower.indexOf(t, from);
			if (pos < 0) break;
			hits.push({ pos, end: pos + t.length, w: t.length });
			from = pos + t.length;
		}
	}
	if (!hits.length || text.length <= max) return text.length <= max ? text : `${text.slice(0, max)}…`;
	let best = 0;
	let bestStart = 0;
	for (const h of hits) {
		const start = Math.max(0, h.pos - 60);
		const seen = new Map<number, number>();
		for (const o of hits) if (o.pos >= start && o.end <= start + max) seen.set(o.pos, Math.max(seen.get(o.pos) ?? 0, o.w));
		const score = [...seen.values()].reduce((a, b) => a + b, 0);
		if (score > best) {
			best = score;
			bestStart = start;
		}
	}
	let start = bestStart;
	if (start > 0) {
		const space = text.indexOf(" ", start);
		if (space >= 0 && space - start < 20) start = space + 1;
	}
	const end = Math.min(text.length, start + max);
	return `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`;
}

function when(ts: string): string {
	const d = new Date(ts);
	if (Number.isNaN(d.getTime())) return ts || "시각 미상";
	const p = (n: number) => String(n).padStart(2, "0");
	return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

export interface SearchAnswer {
	text: string;
	/** Results shown. */
	returned: number;
	mode: "hybrid" | "lexical";
	/** Why the word search answered alone; undefined in hybrid mode. */
	reason?: string;
}

/** Why the provider gave no query vector, from its settings and status. */
function whyNoEmbedding(api: EmbeddingApi): string {
	const { mode, url, invalid } = api.settings();
	if (invalid) return `임베딩 설정 파일을 쓸 수 없음: ${invalid}`;
	if (mode !== "on") return "임베딩 검색이 꺼져 있음";
	if (!url) return "임베딩 서버 주소가 설정되지 않음";
	return `임베딩 서버를 쓸 수 없음: ${api.statusLine()}`;
}

const header = (mode: string, store: StoreReader, shown: number, extra = "") => `검색 방식: ${mode} · 조각 ${store.chunkCount}개 중 ${shown}개 표시${extra}`;

export async function searchSessions(
	q: { query: string; limit?: unknown },
	opts: { dir?: string; embedding?: EmbeddingSource; onVectorLoad?: (ms: number) => void } = {},
): Promise<SearchAnswer> {
	const query = (q.query ?? "").trim();
	const limit = searchLimit(q.limit);
	if (!query) return { text: "검색어가 비어 있습니다.", returned: 0, mode: "lexical", reason: "검색어 없음" };
	// Start the query vector request before running FTS. The request goes to the provider even
	// without a server address: the provider may ask for one on the first search.
	const api = resolveEmbedding(opts.embedding);
	const embedding = api ? api.embedQueries([query], { deadlineMs: api.settings().timeoutMs }).catch(() => undefined) : Promise.resolve(undefined);
	const store = storeFor(opts.dir ?? storeDir()).read();
	try {
		const tokens = tokenize(query);
		const lexical = store.lexical(tokens, CANDIDATES);
		const embedded = await embedding;

		if (!store.chunkCount) {
			return { text: "아직 색인된 세션이 없습니다. 백그라운드 색인이 끝나면 검색됩니다.", returned: 0, mode: "lexical", reason: "색인이 비어 있음" };
		}

		let reason = api ? (embedded ? undefined : whyNoEmbedding(api)) : EMBEDDING_MISSING;
		let semantic: { doc: number; score: number }[] = [];
		if (!reason && embedded) {
			const have = store.modelInfo;
			if (!store.embeddableCount) reason = "임베딩할 조각이 없음";
			else if (!have || !store.vectorCount) reason = "문서 벡터가 아직 없음 (백그라운드에서 만드는 중)";
			else if (have.model !== embedded.info.model || have.dim !== embedded.info.dim || have.docFormat !== embedded.info.docFormat) reason = "저장된 벡터가 지금 서버의 모델과 다름";
			else semantic = await store.semantic(embedded.vectors[0], CANDIDATES, opts.onVectorLoad);
		}

		const exact = tokens.some(isIdentifierLike);
		const ranked = fuse(lexical, semantic, reason ? 1 : exact ? EXACT_WORD_WEIGHT : 1);
		const records = store.readRecords(ranked.map((r) => r.seq));

		// One result per turn: the pieces of a long turn are the same conversation.
		const picked: { r: Ranked; rec: ChunkRecord }[] = [];
		const turns = new Set<string>();
		for (const r of ranked) {
			const rec = records.get(r.seq);
			if (!rec) continue;
			const key = `${rec.file}\0${rec.entry}`;
			if (turns.has(key)) continue;
			turns.add(key);
			picked.push({ r, rec });
			if (picked.length >= limit) break;
		}

		const mode = reason ? "단어 검색" : `의미 검색 + 단어 검색 (${embedded!.info.model})`;
		const coverage = !reason && store.vectorCount < store.embeddableCount ? ` · 의미 벡터 ${store.vectorCount}/${store.embeddableCount}개` : "";
		const head = reason ? `${header(mode, store, picked.length)}\n(이유: ${reason})` : `${header(mode, store, picked.length, coverage)}`;
		if (!picked.length) return { text: `${head}\n\n일치하는 항목이 없습니다.`, returned: 0, mode: reason ? "lexical" : "hybrid", reason };

		const terms = [...new Set([...tokens, ...query.toLowerCase().split(/[\s,;()"'`]+/)])];
		const agentDir = getAgentDir();
		const blocks = picked.map(({ r, rec }, i) => {
			const via = [r.semanticRank ? `의미 #${r.semanticRank}` : "", r.lexicalRank ? `단어 #${r.lexicalRank}` : ""].filter(Boolean).join(" · ");
			const what = rec.kind === "turn" ? "사용자 질문과 응답" : rec.kind === "compaction" ? "압축 요약" : "분기 요약";
			const source = isTeamSessionPath(agentDir, rec.file) ? " · pi-team 구성원 실행" : path.basename(rec.file) === "session.jsonl" ? " · 하위 에이전트 실행" : "";
			const lines = [
				`[${i + 1}] ${when(rec.ts)} · ${rec.cwd || "cwd 미상"}`,
				`세션 파일: ${rec.file}`,
				`항목 id: ${rec.entry} (${what}${rec.parts > 1 ? `, 조각 ${rec.part + 1}/${rec.parts}` : ""}${source})`,
				`점수: ${r.score.toFixed(4)}${via ? ` (${via})` : ""}`,
			];
			if (rec.head) lines.push(`질문: ${rec.head}`);
			lines.push(`일치한 부분:\n${snippet(rec.text, terms)}`);
			return lines.join("\n");
		});
		let text = `${head}\n\n${blocks.join("\n\n")}`;
		if (text.length > MAX_OUTPUT_CHARS) text = `${text.slice(0, MAX_OUTPUT_CHARS)}\n…(출력이 잘렸습니다)`;
		return { text, returned: picked.length, mode: reason ? "lexical" : "hybrid", reason };
	} finally {
		store.close();
	}
}
