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

export function measureProcess(includeLifetimePeak = false) {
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
			rssPeakBytes: Math.max(rssPeakBytes, rssEndBytes, includeLifetimePeak ? process.resourceUsage().maxRSS * 1024 : 0),
			maxLoopDelayMs: Math.max(maxLoopDelayMs, performance.now() - last - interval),
		};
	};
	return { snapshot, stop: () => { clearInterval(timer); return snapshot(); } };
}
