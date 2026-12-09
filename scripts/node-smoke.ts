import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from "node:fs";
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
	const installed = mkdtempSync(join(tmpdir(), "session-search-installed-"));
	try {
		const source = fileURLToPath(new URL("..", import.meta.url));
		for (const file of readdirSync(source)) {
			if (file.endsWith(".ts") || file === "package.json") copyFileSync(join(source, file), join(installed, file));
		}
		assert.equal(existsSync(join(installed, "node_modules")), false);
		const sessions = join(installed, "agent", "sessions");
		mkdirSync(sessions, { recursive: true });
		const file = join(sessions, "example.jsonl");
		const ts = "2026-01-01T00:00:00Z";
		writeFileSync(file, [
			{ type: "session", version: 3, id: "smoke", timestamp: ts, cwd: "/demo" },
			{ type: "message", id: "u1", parentId: null, timestamp: ts, message: { role: "user", content: "synthetic smoke check" } },
		].map((row) => JSON.stringify(row)).join("\n") + "\n");
		utimesSync(file, 0, 0);
		const worker = spawnSync(process.execPath, ["--input-type=module", "--eval", `
			import assert from "node:assert/strict";
			import { runPass } from "./indexer.ts";
			import { readPasses } from "./store.ts";
			const result = await runPass("./cache", "./agent/sessions", { duty: 1 });
			assert.equal(result.error, undefined);
			assert.equal(result.index?.added, 1);
			assert.ok(readPasses("./cache")[0]?.child_rss_peak_bytes);
			assert.equal((await runPass("./cache", "./agent/sessions")).child, undefined);
		`], { cwd: installed, encoding: "utf8", timeout: 15_000 });
		if (worker.error) throw worker.error;
		assert.equal(worker.status, 0, worker.stderr || `Worker probe exited on ${worker.signal}`);
		assert.equal(worker.stderr, "");
	} finally {
		rmSync(installed, { recursive: true, force: true });
	}
	console.log(`Node ${process.version}: FTS5, read-only connection, SQLite warning suppression and worker without node_modules OK`);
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
