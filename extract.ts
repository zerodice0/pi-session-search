/**
 * Turns the lines of one pi session file into searchable chunks.
 *
 * A turn is a user message plus everything under it in the entry tree up to the next user message:
 * the assistant's text, the tools it ran (name and key argument) and the first line of each tool result.
 * Entries are attached to their turn through `parentId`, so branches of one file never mix. Compaction and
 * branch summaries are chunks of their own. Long turns are cut into pieces of about `MAX_CHUNK_CHARS`.
 * Thinking blocks, system messages, extension messages and image data are not indexed.
 */
import { createHash } from "node:crypto";

export const MAX_CHUNK_CHARS = 1600;
const MAX_ARG_CHARS = 300;
const MAX_RESULT_LINE_CHARS = 240;
const HEAD_CHARS = 160;
/** A last piece shorter than this is joined to the one before it. */
const MIN_TAIL_CHARS = 300;

export type ChunkKind = "turn" | "compaction" | "branch_summary";

export interface ParsedChunk {
	/** sha256 prefix of the kind and the normalized text; the same content gets the same id in every file. */
	id: string;
	kind: ChunkKind;
	/** Id of the entry the chunk starts at: the user message of a turn, or the summary entry. */
	entry: string;
	ts: string;
	part: number;
	parts: number;
	/** The opening of the user message, for pieces after the first. */
	head: string;
	text: string;
}

export interface ParsedSession {
	sessionId?: string;
	cwd?: string;
	chunks: ParsedChunk[];
}

const collapse = (s: string) => s.replace(/\s+/g, " ").trim();
const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n)}…` : s);

export function chunkId(kind: ChunkKind, text: string): string {
	return createHash("sha256").update(`${kind}\0${collapse(text).toLowerCase()}`).digest("hex").slice(0, 16);
}

function textOf(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const out: string[] = [];
	for (const b of content) if (b && typeof b === "object" && (b as any).type === "text" && typeof (b as any).text === "string") out.push((b as any).text);
	return out.join("\n");
}

const ARG_KEYS = ["command", "pattern", "query", "url", "task", "message", "path", "file_path", "name", "action"];

/** The one argument that says what a tool call did, such as the bash command or the path. */
export function toolSummary(args: unknown): string {
	if (!args || typeof args !== "object") return "";
	const a = args as Record<string, unknown>;
	let value: string | undefined;
	for (const k of ARG_KEYS) {
		if (typeof a[k] === "string" && a[k]) {
			value = a[k] as string;
			break;
		}
	}
	value ??= Object.values(a).find((v): v is string => typeof v === "string" && v.length > 0);
	if (value === undefined) return "";
	const extra = typeof a.path === "string" && a.path && value !== a.path && (a.pattern === value || a.query === value) ? ` ${a.path}` : "";
	return clip(collapse(value), MAX_ARG_CHARS) + extra;
}

function firstLine(content: unknown): string {
	for (const line of textOf(content).split("\n")) {
		const t = collapse(line);
		if (t) return clip(t, MAX_RESULT_LINE_CHARS);
	}
	return "";
}

interface Turn {
	entry: string;
	ts: string;
	head: string;
	blocks: string[];
}

interface Call {
	name: string;
	summary: string;
	turn?: string;
}

/** Cut `blocks` into pieces of at most about `max` characters; blocks stay whole when they fit, else break at paragraph, line or space. */
export function splitBlocks(blocks: string[], max = MAX_CHUNK_CHARS): string[] {
	const units: string[] = [];
	for (const block of blocks) {
		let rest = block;
		while (rest.length > max) {
			let cut = rest.lastIndexOf("\n\n", max);
			if (cut < max / 2) cut = rest.lastIndexOf("\n", max);
			if (cut < max / 2) cut = rest.lastIndexOf(" ", max);
			if (cut < max / 2) cut = max;
			units.push(rest.slice(0, cut).trim());
			rest = rest.slice(cut).trim();
		}
		if (rest) units.push(rest);
	}
	const pieces: string[] = [];
	let cur = "";
	for (const u of units) {
		if (cur && cur.length + 1 + u.length > max) {
			pieces.push(cur);
			cur = u;
		} else cur = cur ? `${cur}\n${u}` : u;
	}
	if (cur) {
		if (pieces.length && cur.length < MIN_TAIL_CHARS && pieces[pieces.length - 1].length + 1 + cur.length <= max * 1.25) pieces[pieces.length - 1] += `\n${cur}`;
		else pieces.push(cur);
	}
	return pieces;
}

/** Feed the lines of one session file, then call `finish`. Lines that are not JSON (a half-written last line) are skipped. */
export class SessionParser {
	sessionId?: string;
	cwd?: string;
	/** False until a `session` header line was seen; files without one are not sessions. */
	valid = false;
	private seenFirst = false;
	private turns = new Map<string, Turn>();
	private turnOf = new Map<string, string | undefined>();
	private calls = new Map<string, Call>();
	private summaries: { kind: ChunkKind; entry: string; ts: string; text: string }[] = [];

	feed(line: string): void {
		if (!line.trim()) return;
		let e: any;
		try {
			e = JSON.parse(line);
		} catch {
			return;
		}
		if (!e || typeof e !== "object") return;
		if (!this.seenFirst) {
			this.seenFirst = true;
			if (e.type !== "session") return;
			this.valid = true;
			this.sessionId = typeof e.id === "string" ? e.id : undefined;
			this.cwd = typeof e.cwd === "string" ? e.cwd : undefined;
			return;
		}
		if (!this.valid || typeof e.id !== "string") return;
		const parentTurn = typeof e.parentId === "string" ? this.turnOf.get(e.parentId) : undefined;
		let turn = parentTurn;
		const ts = typeof e.timestamp === "string" ? e.timestamp : "";
		if (e.type === "compaction" || e.type === "branch_summary") {
			if (typeof e.summary === "string" && e.summary.trim()) this.summaries.push({ kind: e.type, entry: e.id, ts, text: e.summary.trim() });
		} else if (e.type === "message" && e.message && typeof e.message === "object") {
			const m = e.message;
			const into = (block: string) => {
				if (turn) this.turns.get(turn)?.blocks.push(block);
			};
			switch (m.role) {
				case "user": {
					const text = textOf(m.content).trim();
					turn = e.id;
					this.turns.set(e.id, { entry: e.id, ts, head: clip(collapse(text), HEAD_CHARS), blocks: text ? [`사용자: ${text}`] : [] });
					break;
				}
				case "assistant": {
					const text = textOf(m.content).trim();
					if (text) into(`어시스턴트: ${text}`);
					if (Array.isArray(m.content))
						for (const b of m.content)
							if (b && b.type === "toolCall" && typeof b.id === "string") this.calls.set(b.id, { name: String(b.name ?? "tool"), summary: toolSummary(b.arguments), turn });
					break;
				}
				case "toolResult": {
					const call = typeof m.toolCallId === "string" ? this.calls.get(m.toolCallId) : undefined;
					const name = call?.name ?? (typeof m.toolName === "string" ? m.toolName : "tool");
					const first = firstLine(m.content);
					const target = turn ?? call?.turn;
					if (call && typeof m.toolCallId === "string") this.calls.delete(m.toolCallId);
					const line = `[${name}] ${call?.summary ?? ""}${first ? `\n→ ${m.isError ? "오류: " : ""}${first}` : ""}`.trim();
					if (target) this.turns.get(target)?.blocks.push(line);
					turn = target;
					break;
				}
				case "bashExecution": {
					const first = firstLine(m.output);
					into(`[bash] ${clip(collapse(String(m.command ?? "")), MAX_ARG_CHARS)}${first ? `\n→ ${first}` : ""}`);
					break;
				}
				default:
					break;
			}
		}
		this.turnOf.set(e.id, turn);
	}

	finish(): ParsedSession {
		// Calls that never got a result still say what the agent tried.
		for (const call of this.calls.values()) if (call.turn) this.turns.get(call.turn)?.blocks.push(`[${call.name}] ${call.summary}`.trim());
		this.calls.clear();
		const chunks: ParsedChunk[] = [];
		const add = (kind: ChunkKind, entry: string, ts: string, head: string, blocks: string[]) => {
			const pieces = splitBlocks(blocks).filter((p) => p.length >= 8);
			pieces.forEach((text, i) =>
				chunks.push({ id: chunkId(kind, text), kind, entry, ts, part: i, parts: pieces.length, head: i > 0 ? head : "", text }),
			);
		};
		for (const t of this.turns.values()) add("turn", t.entry, t.ts, t.head, t.blocks);
		for (const s of this.summaries) add(s.kind, s.entry, s.ts, "", [s.text]);
		return { sessionId: this.sessionId, cwd: this.cwd, chunks };
	}
}

/** Parse a whole file's text at once (tests and small files). */
export function parseSessionText(text: string): ParsedSession {
	const p = new SessionParser();
	for (const line of text.split("\n")) p.feed(line);
	return p.finish();
}
