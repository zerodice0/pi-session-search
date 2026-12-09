// Run session_search queries against this agent dir's index and print the answer and its latency.
//   bun scripts/query.ts "query one" "query two" [--limit N] [--brief]
import { searchSessions } from "../search.ts";

const args = process.argv.slice(2);
const limit = args.includes("--limit") ? Number(args[args.indexOf("--limit") + 1]) : undefined;
const brief = args.includes("--brief");
const queries = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--limit");
for (const query of queries) {
	const t = Date.now();
	const r = await searchSessions({ query, limit });
	const ms = Date.now() - t;
	console.log(`\n=== ${query}  (${ms}ms, ${r.mode}${r.reason ? `: ${r.reason}` : ""})`);
	console.log(brief ? r.text.split("\n").filter((l) => /^(\[\d+\]|세션 파일|점수|검색 방식)/.test(l)).join("\n") : r.text);
}
