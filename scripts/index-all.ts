// Index every session of this agent dir once, without the background throttle, and print what it cost.
//   bun scripts/index-all.ts [--no-embed] [--embed-only] [--budget-sec N]
// PI_CODING_AGENT_DIR picks the agent dir (its sessions/ are read, its cache/session-search/ is written).
// Vectors come from pi-embedding-gemma2's api.ts (see embedding-api.ts); without it none are made.
import * as fs from "node:fs";
import * as path from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { embedPending, indexSessions, runPass, tryWriterLock } from "../indexer.ts";
import { openForWrite, storeDir, storeFor } from "../store.ts";
import { loadEmbeddingApi } from "./embedding-api.ts";

const args = process.argv.slice(2);
const flag = (n: string) => args.includes(n);
const budgetSec = Number(args[args.indexOf("--budget-sec") + 1]) || 0;
const dir = storeDir();
const sessions = path.join(getAgentDir(), "sessions");
const t0 = Date.now();
const embedding = flag("--no-embed") ? undefined : await loadEmbeddingApi(getAgentDir());
const log = (m: string) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] ${m}`);

if (flag("--no-embed") || flag("--embed-only")) {
	const lock = tryWriterLock(dir);
	if (!lock) throw new Error("another process holds the writer lock");
	try {
		openForWrite(dir);
		const store = storeFor(dir);
		await store.refresh();
		if (!flag("--embed-only")) {
			const r = await indexSessions(store, sessions, { duty: 1, touch: () => lock.touch() });
			log(`indexed: ${JSON.stringify(r)}`);
		} else {
			const timer = setInterval(async () => log(`vectors ${store.vectorCount}/${store.chunkCount}`), 15000);
			const e = await embedPending(store, { duty: 1, budgetMs: (budgetSec || 3600) * 1000, touch: () => lock.touch(), embedding });
			clearInterval(timer);
			await store.refresh();
			log(`embedded: ${JSON.stringify(e)} vectors ${store.vectorCount}/${store.chunkCount}`);
		}
	} finally {
		lock.release();
	}
} else {
	const r = await runPass(dir, sessions, { duty: 1, embedding });
	log(`pass: ${JSON.stringify(r)}`);
}
const store = storeFor(dir);
await store.refresh();
const size = (f: string) => (fs.existsSync(path.join(dir, f)) ? fs.statSync(path.join(dir, f)).size : 0);
log(`chunks ${store.chunkCount}, vectors ${store.vectorCount}; chunks.jsonl ${(size("chunks.jsonl") / 1e6).toFixed(1)}MB, vectors.bin ${(size("vectors.bin") / 1e6).toFixed(1)}MB, state.json ${(size("state.json") / 1e3).toFixed(0)}KB`);
