// Run session_search queries against this agent dir's index and print the answer and its latency.
//   bun scripts/query.ts "query one" "query two" [--limit N] [--brief]
// Query vectors come from pi-embedding-gemma2's api.ts (see embedding-api.ts); without it word search answers.
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { searchSessions } from "../search.ts";
import { loadEmbeddingApi } from "./embedding-api.ts";

const args = process.argv.slice(2);
const limit = args.includes("--limit") ? Number(args[args.indexOf("--limit") + 1]) : undefined;
const brief = args.includes("--brief");
const queries = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--limit");
const embedding = await loadEmbeddingApi(getAgentDir());
for (const query of queries) {
	const t = Date.now();
	const r = await searchSessions({ query, limit }, { embedding });
	const ms = Date.now() - t;
	console.log(`\n=== ${query}  (${ms}ms, ${r.mode}${r.reason ? `: ${r.reason}` : ""})`);
	console.log(brief ? r.text.split("\n").filter((l) => /^(\[\d+\]|세션 파일|점수|검색 방식)/.test(l)).join("\n") : r.text);
}
