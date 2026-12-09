// Tokenizer and BM25: identifiers stay whole, Korean matches across particles, hash prefixes match.
import { test, expect } from "bun:test";
import { Bm25Index, isIdentifierLike, tokenize } from "../lexical.ts";

test("an identifier yields the whole string and its parts", () => {
	const t = tokenize("see src/embedding.ts and 127.0.0.1:18765");
	expect(t).toContain("src/embedding.ts");
	expect(t).toContain("embedding");
	expect(t).toContain("ts");
	expect(t).toContain("127.0.0.1:18765");
	expect(t).toContain("18765");
});

test("snake_case yields the name and its words; single letters are dropped", () => {
	const t = tokenize("run session_search a b");
	expect(t).toContain("session_search");
	expect(t).toContain("session");
	expect(t).toContain("search");
	expect(t).not.toContain("a");
});

test("Korean is split into syllable pairs so particles do not hide a word", () => {
	const doc = tokenize("임베딩을 서버에서");
	const query = tokenize("임베딩 서버");
	expect(query.every((q) => doc.includes(q))).toBe(true);
});

test("isIdentifierLike picks ports, file names, snake_case and hashes but not plain words", () => {
	for (const t of ["18765", "embedding.ts", "session_search", "a1b2c3d4e5f6", "src/a-b"]) expect(isIdentifierLike(t)).toBe(true);
	for (const t of ["server", "임베딩", "ts"]) expect(isIdentifierLike(t)).toBe(false);
});

test("BM25 ranks the document with the rare term first", () => {
	const ix = new Bm25Index();
	ix.add(tokenize("common words about the server and the port"));
	ix.add(tokenize("the server restarted with error E1234 today"));
	ix.add(tokenize("common words about the server again and again"));
	const hits = ix.search(tokenize("server E1234"), 3);
	expect(hits[0].doc).toBe(1);
	expect(hits.length).toBe(3);
});

test("a hash prefix of 7 or more hex digits matches the full hash", () => {
	const ix = new Bm25Index();
	ix.add(tokenize("commit 3f9a1c7e2b4d5a6f7081920a3b4c5d6e7f8091a2 fixed it"));
	ix.add(tokenize("commit without any hash here"));
	expect(ix.search(tokenize("3f9a1c7"), 5).map((h) => h.doc)).toEqual([0]);
	expect(ix.search(tokenize("3f9a1"), 5)).toEqual([]);
});

test("documents added later are found and the index can be reset", () => {
	const ix = new Bm25Index();
	ix.add(tokenize("alpha beta"));
	expect(ix.search(tokenize("gamma"), 5)).toEqual([]);
	ix.add(tokenize("gamma delta"));
	expect(ix.search(tokenize("gamma"), 5)[0].doc).toBe(1);
	ix.reset();
	expect(ix.size).toBe(0);
	expect(ix.search(tokenize("gamma"), 5)).toEqual([]);
});
