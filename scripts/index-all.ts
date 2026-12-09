// Index every session of this agent dir once, without the background throttle, and print what it cost.
//   node scripts/index-all.ts [--no-embed] [--embed-only] [--budget-sec N]
// PI_CODING_AGENT_DIR picks the agent dir (its session roots are read, its cache/session-search/ is written).
// Vectors come from pi-embedding-gemma2's api.ts (see embedding-api.ts); without it none are made.
import * as fs from "node:fs";
import * as path from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { embedPending, indexSessions, runPass, tryWriterLock } from "../indexer.ts";
import { databaseFile, openForWrite, storeFor } from "../store.ts";
import { storeDir } from "../agent-dir.ts";
import { loadEmbeddingApi } from "./embedding-api.ts";

const args = process.argv.slice(2);
const flag = (n: string) => args.includes(n);
const budgetIndex = args.indexOf("--budget-sec");
const budgetSec = budgetIndex < 0 ? NaN : Number(args[budgetIndex + 1]);
const budgetMs = Number.isFinite(budgetSec) && budgetSec > 0 ? budgetSec * 1000 : undefined;
const dir = storeDir();
const sessions = path.join(getAgentDir(), "sessions");
const t0 = performance.now();
const embedding = flag("--no-embed") ? undefined : await loadEmbeddingApi(getAgentDir());
const log = (m: string) => console.log(`[${((performance.now() - t0) / 1000).toFixed(2)}s, RSS ${(process.memoryUsage.rss() / 2 ** 20).toFixed(1)} MiB] ${m}`);
const counts = () => {
	const r = storeFor(dir).read();
	try {
		return { chunks: r.chunkCount, embeddable: r.embeddableCount, vectors: r.vectorCount };
	} finally {
		r.close();
	}
};

log("starting pass");
if (flag("--no-embed") || flag("--embed-only")) {
	const lock = tryWriterLock(dir);
	if (!lock) throw new Error("another process holds the writer lock");
	try {
		const writer = openForWrite(dir);
		try {
			const opts = { duty: 1, touch: () => lock.touch() };
			if (!flag("--embed-only")) {
				log(`indexed: ${JSON.stringify(await indexSessions(writer, sessions, opts))}`);
			} else {
				const timer = setInterval(() => log(`progress: ${JSON.stringify(counts())}`), 15_000);
				try {
					const e = await embedPending(writer, { ...opts, budgetMs: budgetMs ?? 3600_000, embedding });
					log(`embedded: ${JSON.stringify(e)} ${JSON.stringify(counts())}`);
				} finally {
					clearInterval(timer);
				}
			}
		} finally {
			writer.close();
		}
	} finally {
		lock.release();
	}
} else {
	const r = await runPass(dir, sessions, { duty: 1, embedding });
	log(`pass: ${JSON.stringify(r)}`);
	if (r.error) process.exitCode = 1;
}
log("writer closed");
const db = databaseFile(dir);
const size = (file: string) => fs.statSync(file, { throwIfNoEntry: false })?.size ?? 0;
const { chunks, embeddable, vectors } = counts();
log(`chunks ${chunks}, embeddable ${embeddable}, vectors ${vectors}; index.sqlite ${size(db)} bytes, index.sqlite-wal ${size(`${db}-wal`)} bytes`);
