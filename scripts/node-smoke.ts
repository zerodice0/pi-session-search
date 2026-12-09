import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { databaseFile, openForWrite, Store } from "../store.ts";

const warningProbe = "session-search smoke warning probe";

if (process.argv[2] !== "--child") {
	const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), "--child"], { encoding: "utf8" });
	if (child.error) throw child.error;
	assert.equal(child.status, 0, child.stderr || `Child exited on ${child.signal}`);
	assert.doesNotMatch(child.stderr, /SQLite is an experimental feature/i);
	assert.match(child.stderr, new RegExp(`ExperimentalWarning: ${warningProbe}`));
	console.log(`Node ${process.version}: FTS5, read-only connection and SQLite warning suppression OK`);
} else {
	const dir = mkdtempSync(join(tmpdir(), "session-search-smoke-"));
	try {
		const writer = openForWrite(dir);
		try {
			await writer.saveSession("example.jsonl", 1, 1, [{
				id: "example", file: "example.jsonl", entry: "u1", ts: "2026-01-01T00:00:00Z", cwd: "",
				kind: "turn", part: 0, parts: 1, head: "", text: "사용자: review module@scope#key", hasDialogue: true,
			}]);
		} finally {
			writer.close();
		}
		const reader = new Store(dir).read();
		try {
			const hits = reader.lexical(["module@scope#key"], 10);
			assert.equal(hits.length, 1);
			assert.equal(reader.readRecords([hits[0].doc]).get(hits[0].doc)?.id, "example");
		} finally {
			reader.close();
		}
		const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
		const readOnly = new DatabaseSync(databaseFile(dir), { readOnly: true });
		try {
			assert.equal(readOnly.prepare("SELECT count(*) AS n FROM files").get()?.n, 1);
			assert.throws(() => readOnly.exec("DELETE FROM files"), /readonly database/i);
		} finally {
			readOnly.close();
		}
		process.emitWarning(warningProbe, "ExperimentalWarning");
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}
