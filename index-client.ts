import { spawn } from "node:child_process";
import { win32 } from "node:path";
import { fileURLToPath } from "node:url";
import type { IndexResult } from "./indexer.ts";
import type { ProcessMetrics } from "./pass-metrics.ts";

export interface WorkerReport {
	index?: IndexResult;
	metrics?: ProcessMetrics;
	reason?: "stopped" | "child_error" | "child_timeout";
	done?: boolean;
}

interface RuntimeIdentity {
	executable: string;
	entry?: string;
	node?: string;
	bun?: string;
	standalone?: boolean;
	typeStripping?: boolean;
	release: string;
}

interface WorkerLaunch { executable: string; asBun?: true }

/** Only launch binaries known to run a TypeScript entry point, never an application executable. */
export function workerLaunch(runtime: RuntimeIdentity = {
	executable: process.execPath,
	entry: process.argv[1],
	node: process.versions.node,
	bun: process.versions.bun,
	standalone: !process.versions.bun && process.getBuiltinModule("node:sea")?.isSea(),
	typeStripping: process.features.typescript !== false,
	release: process.release.name,
}): WorkerLaunch | undefined {
	const name = win32.basename(runtime.executable).toLowerCase();
	if (runtime.standalone) return;
	if (runtime.bun) {
		if (/\$bunfs|~bun|%7ebun/i.test(runtime.entry ?? "") || !/^bun(?:\.exe)?$/.test(name)) return;
		// Even a compiled executable named bun must enter Bun's CLI rather than its embedded app.
		return { executable: runtime.executable, asBun: true };
	}
	if (runtime.typeStripping === false || runtime.release !== "node" || !/^node(?:js)?(?:\.exe)?$/.test(name)) return;
	const [major, minor] = (runtime.node ?? "").split(".").map(Number);
	if (major >= 24 || (major === 23 && minor >= 6) || (major === 22 && minor >= 19)) return { executable: runtime.executable };
}

export function indexInChild(launch: WorkerLaunch, args: {
	dir: string; agentDir: string; now?: number; roots: string[]; owner: string; duty?: number; settleMs?: number;
}, opts: { signal?: AbortSignal; timeoutMs?: number; entry?: string } = {}): Promise<WorkerReport> {
	if (opts.signal?.aborted) return Promise.resolve({ reason: "stopped" });
	return new Promise((resolve) => {
		const entry = opts.entry ?? fileURLToPath(new URL("./index-worker.ts", import.meta.url));
		const child = spawn(launch.executable, [entry], {
			env: launch.asBun ? { ...process.env, BUN_BE_BUN: "1" } : process.env,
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
