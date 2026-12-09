// What the parser turns a session file into: turns by tree, tool lines, summaries, splitting, ids.
import { test, expect } from "bun:test";
import { chunkId, parseSessionText, splitBlocks, toolSummary, MAX_CHUNK_CHARS } from "../extract.ts";
import { assistant, branchSummary, compaction, header, jsonl, system, toolResult, user } from "./helpers.ts";

test("a turn holds the question, the answer text, the tool command and the first result line", () => {
	const p = parseSessionText(
		jsonl([
			header("/work/demo", "s1"),
			system("sys", null, "SYSTEM PROMPT NOT INDEXED"),
			user("u1", "sys", "How do I list files?"),
			assistant("a1", "u1", [{ thinking: "secret reasoning" }, { text: "Let me look." }, { call: { id: "c1", name: "bash", args: { command: "ls -la /tmp/demo", timeout: 5 } } }]),
			toolResult("r1", "a1", "c1", "bash", "total 8\nsecond line stays out"),
			assistant("a2", "r1", [{ text: "There are two files." }]),
		]),
	);
	expect(p.cwd).toBe("/work/demo");
	expect(p.sessionId).toBe("s1");
	expect(p.chunks.length).toBe(1);
	const c = p.chunks[0];
	expect(c.kind).toBe("turn");
	expect(c.entry).toBe("u1");
	expect(c.text).toContain("사용자: How do I list files?");
	expect(c.text).toContain("어시스턴트: Let me look.");
	expect(c.text).toContain("[bash] ls -la /tmp/demo\n→ total 8");
	expect(c.text).toContain("어시스턴트: There are two files.");
	expect(c.text).not.toContain("secret reasoning");
	expect(c.text).not.toContain("second line");
	expect(c.text).not.toContain("SYSTEM PROMPT");
});

test("branches stay apart: each user message owns the entries under it", () => {
	const p = parseSessionText(
		jsonl([
			header(),
			user("u1", null, "first question"),
			assistant("a1", "u1", [{ text: "first answer" }]),
			user("u2", "a1", "second question on the main branch"),
			assistant("a2", "u2", [{ text: "main branch answer" }]),
			user("u3", "a1", "second question on another branch"),
			assistant("a3", "u3", [{ text: "other branch answer" }]),
		]),
	);
	const byEntry = Object.fromEntries(p.chunks.map((c) => [c.entry, c.text]));
	expect(byEntry.u2).toContain("main branch answer");
	expect(byEntry.u2).not.toContain("other branch answer");
	expect(byEntry.u3).toContain("other branch answer");
	expect(byEntry.u1).not.toContain("main branch answer");
});

test("compaction and branch summaries are chunks of their own", () => {
	const p = parseSessionText(
		jsonl([header(), user("u1", null, "question one is long enough"), assistant("a1", "u1", [{ text: "answer one is long enough" }]), compaction("c1", "a1", "Summary of the earlier talk about retries."), branchSummary("b1", "a1", "The abandoned branch tried a cache.")]),
	);
	expect(p.chunks.map((c) => c.kind)).toEqual(["turn", "compaction", "branch_summary"]);
	expect(p.chunks[1].entry).toBe("c1");
	expect(p.chunks[1].text).toContain("retries");
});

test("a long turn is cut into pieces that carry the opening of the question", () => {
	const para = (n: number) => `paragraph ${n} ${"word ".repeat(120)}`.trim();
	const p = parseSessionText(jsonl([header(), user("u1", null, "Explain the long thing"), assistant("a1", "u1", [{ text: [1, 2, 3, 4, 5].map(para).join("\n\n") }])]));
	expect(p.chunks.length).toBeGreaterThan(2);
	for (const c of p.chunks) expect(c.text.length).toBeLessThanOrEqual(MAX_CHUNK_CHARS * 1.25);
	expect(p.chunks.map((c) => c.part)).toEqual(p.chunks.map((_, i) => i));
	expect(p.chunks.every((c) => c.parts === p.chunks.length)).toBe(true);
	expect(p.chunks[0].head).toBe("");
	expect(p.chunks[1].head).toBe("Explain the long thing");
	expect(p.chunks.every((c) => c.hasDialogue)).toBe(true);
});

test("splitBlocks keeps short blocks whole and joins a tiny tail to the piece before it", () => {
	const block = (text: string, hasDialogue = false) => ({ text, hasDialogue });
	expect(splitBlocks([block("aaa"), block("bbb", true)])).toEqual([block("aaa\nbbb", true)]);
	const tool = "x".repeat(1600);
	expect(splitBlocks([block(tool), block("tail", true)])).toEqual([block(`${tool}\ntail`, true)]);
});

test("the same content gets the same id in any file, and a different kind another id", () => {
	const entries = [header("/a", "s1"), user("u1", null, "same question text"), assistant("a1", "u1", [{ text: "same answer text" }])];
	const forked = [header("/b", "s2"), user("zz", null, "same question text"), assistant("yy", "zz", [{ text: "same answer text" }])];
	expect(parseSessionText(jsonl(entries)).chunks[0].id).toBe(parseSessionText(jsonl(forked)).chunks[0].id);
	expect(chunkId("turn", "x y")).toBe(chunkId("turn", "X   Y"));
	expect(chunkId("turn", "x y")).not.toBe(chunkId("compaction", "x y"));
});

test("a half-written last line and a file without a session header are skipped", () => {
	const good = jsonl([header(), user("u1", null, "a complete question here"), assistant("a1", "u1", [{ text: "a complete answer here" }])]);
	expect(parseSessionText(`${good}{"type":"message","id":"u2","pare`).chunks.length).toBe(1);
	expect(parseSessionText(jsonl([user("u1", null, "no header")])).chunks).toEqual([]);
	expect(parseSessionText("").chunks).toEqual([]);
});

test("a tool call without a result still shows what was tried", () => {
	const p = parseSessionText(jsonl([header(), user("u1", null, "run it please"), assistant("a1", "u1", [{ call: { id: "c1", name: "read", args: { path: "/work/demo/notes.md", offset: 3 } } }])]));
	expect(p.chunks[0].text).toContain("[read] /work/demo/notes.md");
});

test("toolSummary picks the key argument", () => {
	expect(toolSummary({ command: "git status", timeout: 3 })).toBe("git status");
	expect(toolSummary({ pattern: "TODO", path: "src" })).toBe("TODO src");
	expect(toolSummary({ edits: [], path: "a.ts" })).toBe("a.ts");
	expect(toolSummary({ n: 1 })).toBe("");
	expect(toolSummary({ command: "x".repeat(1000) }).length).toBeLessThan(310);
});
