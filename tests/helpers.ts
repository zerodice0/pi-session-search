// Builders for invented session files and temporary agent directories.
import * as fs from "node:fs";
import * as path from "node:path";

export const repo = path.resolve(import.meta.dir, "..");

export function tempRoot(name: string): string {
	fs.mkdirSync(path.join(repo, ".test-tmp"), { recursive: true });
	return fs.mkdtempSync(path.join(repo, ".test-tmp", `${name}-`));
}

let counter = 0;
const ts = (n: number) => new Date(Date.UTC(2026, 0, 1, 0, 0, n)).toISOString();
export const header = (cwd = "/work/demo", id = "sess-1") => ({ type: "session", version: 3, id, timestamp: ts(0), cwd });
export const user = (id: string, parentId: string | null, text: string, at = ++counter) => ({ type: "message", id, parentId, timestamp: ts(at), message: { role: "user", content: text } });
export const assistant = (id: string, parentId: string | null, parts: { text?: string; thinking?: string; call?: { id: string; name: string; args: object } }[], at = ++counter) => ({
	type: "message",
	id,
	parentId,
	timestamp: ts(at),
	message: {
		role: "assistant",
		content: parts.map((p) => (p.text !== undefined ? { type: "text", text: p.text } : p.thinking !== undefined ? { type: "thinking", thinking: p.thinking } : { type: "toolCall", id: p.call!.id, name: p.call!.name, arguments: p.call!.args })),
	},
});
export const toolResult = (id: string, parentId: string, callId: string, name: string, text: string, at = ++counter) => ({
	type: "message", id, parentId, timestamp: ts(at), message: { role: "toolResult", toolCallId: callId, toolName: name, content: [{ type: "text", text }], isError: false },
});
export const compaction = (id: string, parentId: string, summary: string, at = ++counter) => ({ type: "compaction", id, parentId, timestamp: ts(at), summary, firstKeptEntryId: id, tokensBefore: 1000 });
export const branchSummary = (id: string, parentId: string, summary: string, at = ++counter) => ({ type: "branch_summary", id, parentId, timestamp: ts(at), fromId: parentId, summary });
export const system = (id: string, parentId: string | null, text: string) => ({ type: "message", id, parentId, timestamp: ts(0), message: { role: "system", content: text } });

export const jsonl = (entries: object[]) => `${entries.map((e) => JSON.stringify(e)).join("\n")}\n`;

/** Write a session file under `<agent>/sessions/<project>/` and return its path. */
export function writeSession(agent: string, project: string, name: string, entries: object[], mtimeAgoMs = 60 * 60 * 1000): string {
	const dir = path.join(agent, "sessions", project);
	fs.mkdirSync(dir, { recursive: true });
	const file = path.join(dir, name);
	fs.writeFileSync(file, jsonl(entries));
	const t = new Date(Date.now() - mtimeAgoMs);
	fs.utimesSync(file, t, t);
	return file;
}
