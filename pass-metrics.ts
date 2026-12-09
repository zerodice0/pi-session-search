import { readFileSync } from "node:fs";

/** RSS is in bytes; event-loop blocking is estimated from the lateness of a periodic callback. */
export interface ProcessMetrics {
	rssStartBytes: number;
	rssEndBytes: number;
	rssPeakBytes: number;
	maxLoopDelayMs: number;
}

export interface PassMetrics extends ProcessMetrics {
	startedAtMs: number;
	durationMs: number;
	filesProcessed: number;
	chunksAdded: number;
	vectorsAdded: number;
	endReason: string;
	child?: ProcessMetrics;
}

function execPeakRss(): number {
	// Linux getrusage().maxRSS can include memory inherited from the parent before exec.
	// VmHWM starts at exec; on other platforms, keep the peak from interval samples.
	if (process.platform !== "linux") return 0;
	try {
		const match = /^VmHWM:\s+(\d+) kB$/m.exec(readFileSync("/proc/self/status", "utf8"));
		return match ? Number(match[1]) * 1024 : 0;
	} catch { return 0; }
}

export function measureProcess(includeExecPeak = false) {
	const rssStartBytes = process.memoryUsage.rss();
	let rssPeakBytes = rssStartBytes;
	let maxLoopDelayMs = 0;
	const interval = 20;
	let last = performance.now();
	const sample = () => {
		const now = performance.now();
		maxLoopDelayMs = Math.max(maxLoopDelayMs, now - last - interval);
		last = now;
		rssPeakBytes = Math.max(rssPeakBytes, process.memoryUsage.rss());
	};
	const timer = setInterval(sample, interval);
	timer.unref();
	const snapshot = (): ProcessMetrics => {
		const rssEndBytes = process.memoryUsage.rss();
		return {
			rssStartBytes, rssEndBytes,
			rssPeakBytes: Math.max(rssPeakBytes, rssEndBytes, includeExecPeak ? execPeakRss() : 0),
			maxLoopDelayMs: Math.max(maxLoopDelayMs, performance.now() - last - interval),
		};
	};
	return { snapshot, stop: () => { clearInterval(timer); return snapshot(); } };
}
