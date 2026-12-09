/** The temporary indexer must load with only Node builtins and this checkout. */
import { indexSessions, type IndexResult } from "./indexer.ts";
import type { WorkerReport } from "./index-client.ts";
import { measureProcess } from "./pass-metrics.ts";
import { openForWrite } from "./store.ts";
import { tryChildLock, watchWriterLock } from "./writer-lock.ts";

interface Work { dir: string; agentDir: string; now?: number; roots: string[]; owner: string; duty?: number; settleMs?: number }

if (process.send) {
	let stopped = false;
	const parentGone = () => { process.exit(1); };
	process.on("disconnect", parentGone);
	process.on("SIGTERM", () => { stopped = true; });
	process.once("message", async ({ dir, agentDir, now, roots, owner, duty, settleMs }: Work) => {
		const measure = measureProcess(true);
		let result: IndexResult | undefined;
		let reason: WorkerReport["reason"];
		const send = (message: WorkerReport) => { if (process.connected) process.send?.(message); };
		try {
			const guard = tryChildLock(dir, owner);
			if (!guard) throw new Error("Writer reservation lost");
			const heartbeat = watchWriterLock(guard);
			try {
				const store = openForWrite(dir);
				try {
					result = await indexSessions(store, roots[0], {
						agentDir, roots, duty, settleMs, now: now === undefined ? undefined : () => now, stop: () => stopped || heartbeat.lost(),
						onIndexProgress: (index) => { result = index; send({ index, metrics: measure.snapshot() }); },
					});
				} finally { store.close(); }
				if (!guard.owns()) stopped = true;
			} finally {
				heartbeat.stop();
				guard.release();
			}
		} catch {
			reason = "child_error";
		}
		const report: WorkerReport = { index: result, metrics: measure.stop(), done: true, reason: reason ?? (stopped ? "stopped" : undefined) };
		if (process.connected) process.send?.(report, () => {
			process.off("disconnect", parentGone);
			process.disconnect();
		});
	});
}
