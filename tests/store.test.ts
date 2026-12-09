import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { tokenize } from "../lexical.ts";
import { databaseFile, openForWrite, SEARCH_IDLE_MS, Store, type StoreWriter } from "../store.ts";
import { repo, tempRoot } from "./helpers.ts";

let dir: string;
let writer: StoreWriter | undefined;
beforeEach(() => {
	dir = tempRoot("store");
});
afterEach(() => {
	try {
		writer?.close();
	} finally {
		writer = undefined;
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

type Input = Parameters<StoreWriter["saveSession"]>[3][number];
const record = (id: string, text: string, hasDialogue = true): Input => ({
	id, file: "/work/example.jsonl", entry: id, ts: "2026-01-01T00:00:00Z", cwd: "/work", kind: "turn", part: 0, parts: 1, head: "", text, hasDialogue,
});
const model = { model: "test/model", dim: 2, docFormat: "v1" };

async function seed(records: Input[]) {
	writer = openForWrite(dir);
	await writer.saveSession("f", 1, 1, records);
	return writer;
}

test("FTS keeps tokenizer tokens intact, matching accents and punctuation without MATCH syntax", async () => {
	await seed([
		record("exact", "사용자: café@package#label\\folder/file_name.ts"),
		record("parts", "사용자: café package label folder file_name ts"),
		record("unaccented", "사용자: cafe@package#label\\folder/file_name.ts"),
	]);
	const reader = new Store(dir).read();
	try {
		const ids = (tokens: string[]) => [...reader.readRecords(reader.lexical(tokens, 10).map((h) => h.doc)).values()].map((r) => r.id);
		const identifier = "café@package#label\\folder/file_name.ts";
		expect(tokenize(identifier)).toContain(identifier);
		expect(ids([identifier])).toEqual(["exact"]);
		expect(ids(["café"]).sort()).toEqual(["exact", "parts"]);
		expect(ids(["cafe"])).toEqual(["unaccented"]);
		expect(ids([`" OR * NEAR(package, label) NOT - ^ : {terms} \0`])).toEqual([]);
		expect(ids(tokenize(`"package" OR NEAR(label*)`)).sort()).toEqual(["exact", "parts", "unaccented"]);
		expect(ids([])).toEqual([]);
	} finally {
		reader.close();
	}
});

test("FTS BM25 ranks a rare term first and matches only eligible hash prefixes", async () => {
	await seed([
		record("common", "서버에서 commit updated the server"),
		record("rare", "서버에서 commit 3f9a1c7e2b4d5a6f7081920a3b4c5d6e7f8091a2 fixed the server"),
		record("third", "server again and again"),
	]);
	const reader = new Store(dir).read();
	try {
		const ids = (query: string) => [...reader.readRecords(reader.lexical(tokenize(query), 10).map((h) => h.doc)).values()].map((r) => r.id);
		expect(ids("server 3f9a1c7")[0]).toBe("rare");
		expect(ids("3f9a1c7")).toEqual(["rare"]);
		expect(ids("3f9a1")).toEqual([]);
		expect(ids("서버").sort()).toEqual(["common", "rare"]);
	} finally {
		reader.close();
	}
});

test("legacy files are removed by the writer and a failed transaction leaves no partial chunks or FTS rows", async () => {
	const legacy = ["chunks.jsonl", "vectors.bin", "meta.json", "state.json"];
	for (const f of legacy) fs.writeFileSync(path.join(dir, f), "previous format");
	const store = new Store(dir);
	const empty = store.read();
	try {
		expect(empty.chunkCount).toBe(0);
		for (const f of legacy) expect(fs.existsSync(path.join(dir, f))).toBe(true);
	} finally {
		empty.close();
	}
	const db = await seed([record("good", "stable row")]);
	for (const f of legacy) expect(fs.existsSync(path.join(dir, f))).toBe(false);
	const partial = record("partial", "do not commit this");
	const broken = { ...record("bad", "unused"), text: undefined } as unknown as Input;
	const clock = spyOn(performance, "now").mockReturnValue(0);
	try {
		await expect(db.saveSession("broken", 2, 2, [partial, broken])).rejects.toThrow();
	} finally {
		clock.mockRestore();
	}
	expect(db.indexed("broken", 2, 2)).toBe(false);
	const reader = store.read();
	try {
		expect(reader.chunkCount).toBe(1);
		expect(reader.lexical(["commit"], 10)).toEqual([]);
	} finally {
		reader.close();
	}
	expect(await db.saveSession("fixed", 2, 2, [partial, record("good", "duplicate id")])).toEqual({ added: 1, complete: true });
	expect(db.indexed("fixed", 2, 2)).toBe(true);
});

test("a committed batch is searchable before file state is saved, and a retry skips it by id", async () => {
	let db = await seed([]);
	const store = new Store(dir);
	const records = [record("first", "firstbatch"), record("second", "lastbatch")];
	let stopped = false;
	const clock = spyOn(performance, "now").mockReturnValueOnce(0).mockReturnValueOnce(25);
	try {
		const result = await db.saveSession("f", 2, 2, records, {
			stop: () => stopped,
			pause: async () => {
				stopped = true;
				expect(db.indexed("f", 1, 1)).toBe(true);
				expect(db.indexed("f", 2, 2)).toBe(false);
				const reader = store.read();
				try {
					expect(reader.lexical(["firstbatch"], 10)).toHaveLength(1);
					expect(reader.lexical(["lastbatch"], 10)).toHaveLength(0);
				} finally {
					reader.close();
				}
			},
		});
		expect(result).toEqual({ added: 1, complete: false });
	} finally {
		clock.mockRestore();
	}
	db.close();
	writer = db = openForWrite(dir);
	expect(db.indexed("f", 2, 2)).toBe(false);
	expect(await db.saveSession("f", 2, 2, records)).toEqual({ added: 1, complete: true });
	expect(db.indexed("f", 2, 2)).toBe(true);
	const reader = store.read();
	try {
		expect(reader.lexical(["firstbatch", "lastbatch"], 10)).toHaveLength(2);
	} finally {
		reader.close();
	}
});

test("a version-one index rechecks files and recovers missing candidates without duplicating chunks", async () => {
	const original = record("first", "사용자: first part");
	const continuation = record("second", "the conversation continues here", false);
	let db = await seed([original, continuation]);
	db.saveVectors(model, [{ seq: db.pending(1)[0], vector: new Float32Array([1, 0]) }]);
	db.close();
	const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
	const v1 = new DatabaseSync(databaseFile(dir));
	try {
		v1.exec("DROP TABLE session_roots; PRAGMA user_version = 1");
	} finally {
		v1.close();
	}
	writer = db = openForWrite(dir);
	expect(db.indexed("f", 1, 1)).toBe(false);
	expect(await db.saveSession("f", 1, 1, [original, { ...continuation, hasDialogue: true }])).toEqual({ added: 0, complete: true });
	expect(db.pending(10).map((seq) => db.readRecord(seq).id)).toEqual([continuation.id]);
	const reader = new Store(dir).read();
	try {
		expect(reader.vectorCount).toBe(1);
		expect(reader.lexical(["continues"], 10)).toHaveLength(1);
	} finally {
		reader.close();
	}
});

test("version-two indexes keep file state when the extra-root table is added", async () => {
	(await seed([record("existing", "previously indexed")])).close();
	const { DatabaseSync } = process.getBuiltinModule("node:sqlite") as typeof import("node:sqlite");
	const v2 = new DatabaseSync(databaseFile(dir));
	try {
		v2.exec("DROP TABLE session_roots; PRAGMA user_version = 2");
	} finally {
		v2.close();
	}
	const db = (writer = openForWrite(dir));
	expect(db.indexed("f", 1, 1)).toBe(true);
	expect(db.additionalSessionRoots()).toEqual([]);
});

test("an open read snapshot does not block another process's writer in WAL mode", async () => {
	(await seed([record("old", "사용자: first edition")])).close();
	const store = new Store(dir);
	const old = store.read();
	try {
		expect(old.chunkCount).toBe(1);
		const child = Bun.spawnSync([process.execPath, "-e", `
			import { openForWrite } from "./store.ts";
			const db = openForWrite(process.argv[1]);
			try {
				const [seq] = db.pending(1);
				db.saveVectors(${JSON.stringify(model)}, [{ seq, vector: new Float32Array([1, 0]) }]);
				await db.saveSession("f", 2, 2, [${JSON.stringify(record("new", "사용자: revised edition"))}]);
			} finally {
				db.close();
			}
		`, dir], { cwd: repo, stdout: "pipe", stderr: "pipe" });
		if (child.exitCode !== 0) throw new Error(child.stderr.toString());
		const fresh = store.read();
		try {
			expect(fresh.chunkCount).toBe(2);
			expect(fresh.vectorCount).toBe(1);
			expect(fresh.lexical(["revised"], 10)).toHaveLength(1);
			expect(old.chunkCount).toBe(1);
			expect(old.vectorCount).toBe(0);
			expect(old.lexical(["revised"], 10)).toEqual([]);
		} finally {
			fresh.close();
		}
	} finally {
		old.close();
	}
	openForWrite(dir).close();
	const wal = path.join(dir, "index.sqlite-wal");
	expect(fs.existsSync(wal) ? fs.statSync(wal).size : 0).toBe(0);
});

test("same-count model changes invalidate the cached vector matrix without dropping word results", async () => {
	const db = await seed([record("one", "사용자: lasting text")]);
	const [seq] = db.pending(1);
	const x = new Float32Array([1, 0]);
	const y = new Float32Array([0, 1]);
	const store = new Store(dir);
	db.saveVectors(model, [{ seq, vector: x }]);
	const old = store.read();
	try {
		expect((await old.semantic(x, 1))[0].score).toBeCloseTo(1);
		const nextModel = { ...model, docFormat: "v2" };
		expect(db.saveVectors(nextModel, [{ seq, vector: y }])).toEqual({ added: 1, reset: true });
		const next = store.read();
		try {
			expect(next.modelInfo).toEqual(nextModel);
			expect((await next.semantic(x, 1))[0].score).toBeCloseTo(0);
			expect(next.lexical(["lasting"], 1)[0].doc).toBe(seq);
			expect((await old.semantic(x, 1))[0].score).toBeCloseTo(1);
		} finally {
			next.close();
		}
	} finally {
		old.close();
	}
});

test("a cached matrix adds new vectors even when their chunk ids precede cached vectors", async () => {
	const db = await seed([
		record("older", "사용자: first"),
		record("newer", "사용자: second"),
	]);
	const [newer, older] = db.pending(2);
	const store = new Store(dir);
	const x = new Float32Array([1, 0]);
	db.saveVectors(model, [{ seq: newer, vector: new Float32Array([0, 1]) }]);
	const old = store.read();
	try {
		expect((await old.semantic(x, 2)).map((h) => h.doc)).toEqual([newer]);
		db.saveVectors(model, [{ seq: older, vector: x }]);
		const fresh = store.read();
		try {
			expect((await fresh.semantic(x, 2)).map((h) => h.doc)).toEqual([older, newer]);
			expect((await old.semantic(x, 2)).map((h) => h.doc)).toEqual([newer]);
		} finally {
			fresh.close();
		}
	} finally {
		old.close();
	}
});

test("an older snapshot can scan the prefix of a larger cached block", async () => {
	const db = await seed([record("older", "사용자: first"), record("newer", "사용자: second")]);
	const [newer, older] = db.pending(2);
	const store = new Store(dir);
	const x = new Float32Array([1, 0]);
	db.saveVectors(model, [{ seq: newer, vector: new Float32Array([0, 1]) }]);
	const old = store.read();
	try {
		db.saveVectors(model, [{ seq: older, vector: x }]);
		const fresh = store.read();
		try {
			expect((await fresh.semantic(x, 2)).map((h) => h.doc)).toEqual([older, newer]);
		} finally {
			fresh.close();
		}
		expect((await old.semantic(x, 2)).map((h) => h.doc)).toEqual([newer]);
	} finally {
		old.close();
	}
});

test("only semantic search loads vectors; any search postpones releasing them until idle", async () => {
	const db = await seed([record("one", "사용자: lexical vector")]);
	const [seq] = db.pending(1);
	db.saveVectors(model, [{ seq, vector: new Float32Array([1, 0]) }]);
	const store = new Store(dir);
	const cached = () => Reflect.get(store, "cached") as { blocks: { rows: Float32Array; seqs: Float64Array }[] } | undefined;
	const lex = () => {
		const r = store.read();
		try {
			expect(r.lexical(["lexical"], 1)[0].doc).toBe(seq);
		} finally {
			r.close();
		}
	};
	let expire: (() => void) | undefined;
	const pending = setTimeout(() => {}, 60_000);
	const timer = spyOn(globalThis, "setTimeout").mockImplementation((fn, delay) => {
		expect(delay).toBe(SEARCH_IDLE_MS);
		expire = fn as () => void;
		return pending;
	});
	try {
		lex();
		expect(cached()).toBeUndefined();
		expect(timer).not.toHaveBeenCalled();
		const r = store.read();
		try {
			expect(await r.semantic(new Float32Array([1, 0]), 1)).toEqual([{ doc: seq, score: 1 }]);
			expect(cached()).toBeDefined();
			expect(timer).not.toHaveBeenCalled();
		} finally {
			r.close();
		}
		expect(timer).toHaveBeenCalledTimes(1);
		const first = expire;
		const [{ rows, seqs }] = cached()!.blocks;
		lex();
		expect(timer).toHaveBeenCalledTimes(2);
		expect(expire).not.toBe(first);
		expect(rows.buffer.byteLength).toBeGreaterThan(0);
		expire!();
		expect(cached()).toBeUndefined();
		expect(rows.buffer.byteLength).toBe(0);
		expect(seqs.buffer.byteLength).toBe(0);
		const next = store.read();
		try {
			expect(await next.semantic(new Float32Array([1, 0]), 1)).toEqual([{ doc: seq, score: 1 }]);
		} finally {
			next.close();
		}
		expire!();
	} finally {
		timer.mockRestore();
		clearTimeout(pending);
	}
});
