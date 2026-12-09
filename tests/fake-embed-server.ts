// A stand-in for the embedding server: same protocol, deterministic vectors built from word
// concepts, so a query can match a chunk that shares no word with it (like a real model would).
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

const b64 = (v: Float32Array) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64");

export interface FakeOptions {
	model?: string;
	docFormat?: string;
	/** /health says ready: false, and /embed answers 503. */
	loading?: boolean;
	/** Delay every /embed answer (ms). */
	embedDelayMs?: number;
}

export function fakeServer(options: FakeOptions = {}) {
	const opt: FakeOptions = { model: "test/embed-1", docFormat: "title: {title} | text: {text}", ...options };
	const log: { path: string; body?: any }[] = [];
	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch(req) {
			const url = new URL(req.url);
			const body = req.method === "POST" ? await req.json() : undefined;
			log.push({ path: url.pathname, body });
			if (url.pathname === "/health")
				return Response.json({
					name: "eg-embed", version: "0.1.0", model: opt.model, dtype: "float32", device: "cpu", dim: DIM, dims: [768, 512, 256, 128],
					query_prompt: "SearchQuery", doc_format: opt.docFormat, ready: !opt.loading, error: null, cache_entries: 0, uptime_sec: 1, pid: 1,
				});
			if (url.pathname === "/embed") {
				if (opt.loading) return Response.json({ error: "loading", retry_after_sec: 5 }, { status: 503 });
				if (opt.embedDelayMs) await new Promise((r) => setTimeout(r, opt.embedDelayMs));
				const items: string[] = body.kind === "query" ? body.texts : body.docs.map((d: any) => `${d.title} ${d.text}`);
				return Response.json({ model: opt.model, dim: DIM, encoding: "f32-b64", cached: 0, ms: 1, vectors: items.map((t) => b64(encode(t))) });
			}
			return Response.json({ error: "not found" }, { status: 404 });
		},
	});
	return {
		url: `http://127.0.0.1:${server.port}`,
		opt,
		log,
		docRequests: () => log.filter((l) => l.path === "/embed" && l.body?.kind === "document"),
		stop: () => server.stop(true),
	};
}
