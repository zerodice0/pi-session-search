import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { IndexResult } from "./indexer.ts";
import type { ProcessMetrics } from "./pass-metrics.ts";

export interface WorkerReport {
	index?: IndexResult;
	metrics?: ProcessMetrics;
	reason?: "stopped" | "child_error" | "child_timeout";
	done?: boolean;
}

export function indexInChild(args: {
	dir: string; agentDir: string; now?: number; roots: string[]; owner: string; duty?: number; settleMs?: number;
}, opts: { signal?: AbortSignal; timeoutMs?: number; entry?: string } = {}): Promise<WorkerReport> {
	if (opts.signal?.aborted) return Promise.resolve({ reason: "stopped" });
	return new Promise((resolve) => {
		const entry = opts.entry ?? fileURLToPath(new URL("./index-worker.ts", import.meta.url));
		const child = spawn(process.execPath, [entry], {
			stdio: ["ignore", "ignore", "ignore", "ipc"],
		});
		let report: WorkerReport = {};
		let reason: WorkerReport["reason"];
		let killTimer: ReturnType<typeof setTimeout> | undefined;
		const terminate = (why: NonNullable<WorkerReport["reason"]>) => {
			if (reason) return;
			reason = why;
			child.kill("SIGTERM");
			killTimer = setTimeout(() => child.kill("SIGKILL"), 1000);
		};
		const abort = () => terminate("stopped");
		const timer = setTimeout(() => terminate("child_timeout"), opts.timeoutMs ?? 30 * 60_000);
		opts.signal?.addEventListener("abort", abort, { once: true });
		child.on("message", (message: WorkerReport) => { report = message; });
		child.on("error", () => terminate("child_error"));
		child.once("close", (code) => {
			clearTimeout(timer);
			clearTimeout(killTimer);
			opts.signal?.removeEventListener("abort", abort);
			resolve({ ...report, reason: reason ?? (code !== 0 || !report.done ? "child_error" : report.reason) });
		});
		child.send(args, (error) => { if (error) terminate("child_error"); });
	});
}
