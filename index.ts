/**
 * pi-session-search: `session_search` finds earlier conversations on this host by meaning and by word.
 * A background indexer (one pi process at a time, never a subagent child) keeps the index current.
 */
import * as path from "node:path";
import { getAgentDir, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { connectEmbedding } from "./embedding-link.ts";
import { createBackground, type Background } from "./indexer.ts";
import { DEFAULT_LIMIT, MAX_LIMIT, searchSessions } from "./search.ts";
import { queueSessionRoot } from "./session-roots.ts";
import { storeDir } from "./agent-dir.ts";

const DESC = `Search the conversations of earlier pi sessions on this machine (every project, not only the current one).
Includes the default sessions folder, pi-team member runs, and custom session folders reported by pi.
Finds user messages, assistant text, compaction and branch summaries, and for tool calls the command that ran and the first line of its result. Each turn (a user message and the answer to it) is one unit; long turns are cut into pieces.
Meaning search and word search are combined, so both a description ("why we stopped starting the server on every machine") and an exact string (a file name, port number, error code, commit hash) work. When the pi-embedding-gemma2 extension is not loaded or its server does not answer in time, word search alone answers, and the first line of the result says so.
Returns up to ${MAX_LIMIT} results (default ${DEFAULT_LIMIT}); each has the session file path, the entry id, the time, the working directory and the part that matched. Read the session file around the entry id for the full conversation.
Sessions are indexed in the background, so the newest conversations (the last couple of minutes) and, right after first use, older ones may be missing.
Omit \`limit\` when you do not set it; never pass the text "null".`;

export default function (pi: ExtensionAPI) {
	/** Subagent children read the index but never write it. */
	const child = process.env.PI_SUBAGENT_CHILD === "1";
	let background: Background | undefined;
	/** Looked up again for every search and every embedding batch, so a reloaded provider is found. */
	const embedding = () => connectEmbedding(pi);

	pi.on("session_start", async (_event, ctx) => {
		await background?.stop();
		background = undefined;
		if (child) return;
		const agentDir = getAgentDir();
		const dir = storeDir();
		try {
			const sessionDir = ctx?.sessionManager?.getSessionDir?.();
			if (sessionDir) queueSessionRoot(dir, agentDir, sessionDir);
		} catch {
			// A missing session manager or unavailable cache must not prevent pi from starting.
		}
		const delay = Number(process.env.PI_SESSION_SEARCH_START_DELAY_MS);
		background = createBackground({ dir, agentDir, sessionsDir: path.join(agentDir, "sessions"), startDelayMs: Number.isFinite(delay) && delay >= 0 && process.env.PI_SESSION_SEARCH_START_DELAY_MS ? delay : undefined, embedding });
		background.start();
	});
	pi.on("session_shutdown", async () => {
		await background?.stop();
		background = undefined;
	});

	pi.registerTool({
		name: "session_search",
		label: "Session Search",
		description: DESC,
		promptSnippet: "Search earlier pi sessions (all projects) by meaning or exact string",
		parameters: Type.Object({
			query: Type.String({ description: "what to look for: a description in natural language, or an exact string such as a file name, port, error code or hash" }),
			limit: Type.Optional(Type.Number({ description: `max results (default ${DEFAULT_LIMIT}, max ${MAX_LIMIT}); omit for the default` })),
		}),
		async execute(_id, p) {
			const started = performance.now();
			const rssBeforeBytes = process.memoryUsage.rss();
			let vectorLoadMs: number | undefined;
			const timing = () => ({ latencyMs: performance.now() - started, rssBeforeBytes, rssAfterBytes: process.memoryUsage.rss(), ...(vectorLoadMs === undefined ? {} : { vectorLoadMs }) });
			try {
				background?.kick();
				const r = await searchSessions(p, { embedding, onVectorLoad: (ms) => { vectorLoadMs = ms; } });
				return { content: [{ type: "text", text: r.text }], details: { mode: r.mode, returned: r.returned, reason: r.reason, ...timing() } };
			} catch {
				const reason = "세션 색인을 읽을 수 없음";
				return { content: [{ type: "text", text: "세션 색인을 읽을 수 없습니다." }], details: { mode: "lexical" as const, returned: 0, reason, ...timing() } };
			}
		},
	});
}
