// Measure the extension's usual background scheduler with a disposable PI_CODING_AGENT_DIR.
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import * as path from "node:path";
import { createBackground } from "../indexer.ts";
import { indexDir, readPasses } from "../store.ts";
import { measureProcess } from "../pass-metrics.ts";

if (!process.env.PI_CODING_AGENT_DIR) throw new Error("Set PI_CODING_AGENT_DIR to a disposable agent directory");
const agentDir = getAgentDir();
const dir = indexDir(agentDir);
const before = readPasses(dir)[0]?.id;
// No provider is attached, just as when the embedding extension is disabled.
const background = createBackground({ dir, agentDir, sessionsDir: path.join(agentDir, "sessions"), intervalMs: 500 });
const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
const start = performance.now();
const measure = measureProcess();
try {
	background.kick();
	while (background.running) await wait(20);
	const parent = measure.stop();
	const elapsedMs = performance.now() - start;
	const latest = readPasses(dir)[0];
	if (!latest || latest.id === before || latest.child_rss_peak_bytes === null) throw new Error("No worker pass recorded; use a fresh index with settled sessions");
	if (latest.end_reason !== "completed" && latest.end_reason !== "embedding extension not found") throw new Error(`Indexing stopped: ${latest.end_reason}`);
	await wait(300);
	background.kick();
	while (background.running) await wait(20);
	const unchanged = readPasses(dir)[0]?.id === latest.id;
	console.log(JSON.stringify({ node: process.version, elapsedMs, parent, unchanged, latest }, null, 2));
	if (!unchanged) throw new Error("The unchanged probe produced another pass");
} finally {
	measure.stop();
	await background.stop();
}
