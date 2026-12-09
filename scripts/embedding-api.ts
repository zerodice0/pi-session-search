// The embedding API for scripts that run outside pi, where no extension answers `embedding:connect`.
// It is created from the provider's `api.ts`: PI_EMBEDDING_GEMMA2_DIR, else a pi-embedding-gemma2
// checkout next to this repository. Without one the scripts run with word search only and say so.
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { EmbeddingApi } from "../embedding-link.ts";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export async function loadEmbeddingApi(agentDir: string): Promise<EmbeddingApi | undefined> {
	const apiFile = path.resolve(process.env.PI_EMBEDDING_GEMMA2_DIR || path.join(repoRoot, "..", "pi-embedding-gemma2"), "api.ts");
	let reason = "not found";
	if (fs.existsSync(apiFile)) {
		try {
			const { createEmbeddingApi } = await import(pathToFileURL(apiFile).href);
			return createEmbeddingApi({ agentDir });
		} catch (error) {
			reason = `could not load: ${error instanceof Error ? error.message : String(error)}`;
		}
	}
	console.log(`pi-embedding-gemma2 ${reason} (checked ${apiFile}); running with word search only.`);
	return undefined;
}
