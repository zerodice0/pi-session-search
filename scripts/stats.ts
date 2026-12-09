// Summarize recent indexing passes. Pass an index directory, or use PI_CODING_AGENT_DIR.
import { homedir } from "node:os";
import * as path from "node:path";
import { indexDir, readPasses } from "../store.ts";

const dir = process.argv[2] ?? indexDir(process.env.PI_CODING_AGENT_DIR || path.join(homedir(), ".pi", "agent"));
const rows = readPasses(dir);
if (!rows.length) {
	console.log("No indexing passes recorded.");
} else {
	const latest = rows[0];
	const numbers = (key: string) => rows.flatMap((row) => typeof row[key] === "number" ? [row[key]] : []);
	const sum = (key: string) => numbers(key).reduce((a, b) => a + b, 0);
	const max = (key: string) => { const values = numbers(key); return values.length ? Math.max(...values) : null; };
	const reasons = new Map<string, number>();
	for (const row of rows) {
		const reason = String(row.end_reason);
		reasons.set(reason, (reasons.get(reason) ?? 0) + 1);
	}
	const mib = (n: unknown) => typeof n === "number" ? `${(n / 2 ** 20).toFixed(1)} MiB` : "n/a";
	console.log(`${rows.length} passes: ${sum("files_processed")} files, ${sum("chunks_added")} chunks, ${sum("vectors_added")} vectors`);
	console.log(`End reasons: ${[...reasons].map(([reason, n]) => `${reason}: ${n}`).join(", ")}`);
	console.log(`Longest pass: ${max("duration_ms")!.toFixed(1)} ms; max loop delay (parent/child): ${max("max_loop_delay_ms")!.toFixed(1)}/${max("child_max_loop_delay_ms")?.toFixed(1) ?? "n/a"} ms`);
	console.log(`Peak RSS (parent/child): ${mib(max("rss_peak_bytes"))}/${mib(max("child_rss_peak_bytes"))}`);
	console.log(`Latest: ${new Date(Number(latest.started_at_ms)).toISOString()}, ${Number(latest.duration_ms).toFixed(1)} ms, ${latest.end_reason}; DB ${mib(latest.db_bytes)}`);
	console.log(`Latest RSS start/peak/end: parent ${mib(latest.rss_start_bytes)}/${mib(latest.rss_peak_bytes)}/${mib(latest.rss_end_bytes)}; child ${mib(latest.child_rss_start_bytes)}/${mib(latest.child_rss_peak_bytes)}/${mib(latest.child_rss_end_bytes)}`);
}
