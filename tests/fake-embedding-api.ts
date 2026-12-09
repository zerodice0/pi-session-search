// A stand-in for the pi-embedding-gemma2 API: deterministic vectors built from word concepts, so a
// query can match a chunk that shares no word with it (like a real model would). It keeps the API's
// promises: no method throws, the embed methods give `undefined` when off, unset, down or late.
import type { EmbeddingApi, EmbeddingSettings, EmbeddingStatus } from "../embedding-link.ts";

export const CONCEPTS: string[][] = [
	["server", "daemon", "service"],
	["machine", "host", "computer"],
	["start", "launch", "spawn"],
	["fail", "error", "crash"],
	["sign", "codesign", "signature"],
	["retry", "again", "repeat"],
];
const DIM = 768;

export function encode(text: string): Float32Array {
	const v = new Float32Array(DIM);
	for (const w of text.toLowerCase().split(/[^a-z가-힣0-9]+/).filter(Boolean)) {
		const c = CONCEPTS.findIndex((group) => group.includes(w));
		let h = 0;
		for (const ch of w) h = (h * 31 + ch.codePointAt(0)!) % (DIM - CONCEPTS.length);
		v[c >= 0 ? c : CONCEPTS.length + h] += c >= 0 ? 2 : 1;
	}
	const n = Math.hypot(...v) || 1;
	return v.map((x) => x / n);
}

export interface FakeOptions {
	model?: string;
	docFormat?: string;
	/** The server cannot be reached: every embed call gives undefined and the status says unreachable. */
	down?: boolean;
	/** Every embed call takes this long (ms); a call whose deadline or per-request timeout is shorter gives undefined. */
	delayMs?: number;
	settings?: Partial<EmbeddingSettings>;
}

export function fakeApi(options: FakeOptions = {}) {
	const opt: FakeOptions = { model: "test/embed-1", docFormat: "title: {title} | text: {text}", ...options };
	const calls: { kind: "query" | "document"; texts?: string[]; docs?: { title: string; text: string }[] }[] = [];
	const settings = (): EmbeddingSettings => ({ mode: "on", url: "http://embed.example:18765", timeoutMs: 1000, ...opt.settings });
	const info = () => ({ model: opt.model!, dim: DIM, docFormat: opt.docFormat!, queryPrompt: "SearchQuery" });
	const status = (): EmbeddingStatus => {
		const s = settings();
		if (s.invalid) return { state: "invalid", error: s.invalid };
		if (s.mode !== "on") return { state: "off" };
		if (!s.url) return { state: "unset" };
		return opt.down ? { state: "unreachable", error: "connection refused", url: s.url } : { state: "ok", info: info(), url: s.url };
	};
	const embed = async (texts: string[], limitMs: number) => {
		const s = settings();
		if (s.invalid || s.mode !== "on" || !s.url || opt.down) return undefined;
		if (opt.delayMs) {
			await new Promise((r) => setTimeout(r, Math.min(opt.delayMs!, limitMs)));
			if (opt.delayMs > limitMs) return undefined;
		}
		return { vectors: texts.map(encode), info: info(), ms: 1 };
	};
	const api: EmbeddingApi = {
		version: 1,
		provider: "0.0.0-test",
		dim: DIM,
		maxBatch: 64,
		settings,
		status,
		statusLine: (st = status()) => `${st.state}${st.error ? ` (${st.error})` : ""}`,
		probe: async () => status(),
		embedQueries(texts, o = {}) {
			calls.push({ kind: "query", texts });
			return embed(texts, Math.min(o.deadlineMs ?? settings().timeoutMs, o.timeoutMs ?? Infinity));
		},
		embedDocuments(docs, o = {}) {
			calls.push({ kind: "document", docs });
			return embed(docs.map((d) => `${d.title} ${d.text}`), Math.min(o.deadlineMs ?? Infinity, o.timeoutMs ?? settings().timeoutMs));
		},
		cosine: (a, b) => {
			let s = 0;
			for (let i = 0; i < a.length; i++) s += a[i] * b[i];
			return s;
		},
		topK: (q, vs, k) => vs.map((v, index) => ({ index, score: api.cosine(q, v) })).sort((a, b) => b.score - a.score || a.index - b.index).slice(0, k),
	};
	return { api, opt, calls, docRequests: () => calls.filter((c) => c.kind === "document") };
}

/** A `pi` whose event bus answers `embedding:connect` with `api`, as the provider extension does. */
export function eventsFor(api: EmbeddingApi | undefined) {
	return {
		emit(channel: string, data: any) {
			if (api && channel === "embedding:connect" && data?.want === 1) data.reply(api);
		},
	};
}
