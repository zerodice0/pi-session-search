// Tokenizer: identifiers stay whole and Korean matches across particles.
import { test, expect } from "bun:test";
import { isIdentifierLike, tokenize } from "../lexical.ts";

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
