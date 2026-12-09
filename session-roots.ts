import { createHash, randomUUID } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

export const ARTIFACTS_DIR = "subagent-artifacts";

function relativeParts(root: string, entry: string): string[] | undefined {
	const relative = path.relative(root, entry);
	if (!relative) return [];
	const parts = relative.split(path.sep);
	return path.isAbsolute(relative) || parts[0] === ".." ? undefined : parts;
}

export function isTeamSessionPath(agentDir: string, entry: string): boolean {
	const parts = relativeParts(path.join(agentDir, "teams"), entry);
	return !!parts && parts[0] !== ARTIFACTS_DIR && parts[1] === "sessions";
}

function dirents(dir: string): fs.Dirent[] {
	try {
		return fs.readdirSync(dir, { withFileTypes: true });
	} catch {
		return [];
	}
}

export function teamSessionRoots(agentDir: string): string[] {
	const teams = path.join(agentDir, "teams");
	return dirents(teams)
		.filter((d) => d.isDirectory() && d.name !== ARTIFACTS_DIR)
		.map((d) => path.join(teams, d.name, "sessions"));
}

const inbox = (dir: string) => path.join(dir, "session-roots.pending");
const isRequest = (entry: fs.Dirent) => entry.isFile() && /^[a-f0-9]{64}\.root$/.test(entry.name);
export interface FileState { file: string; size: number; mtimeMs: number }

export function* sessionRootRequests(dir: string): Generator<FileState> {
	const pending = inbox(dir);
	for (const entry of dirents(pending)) {
		if (!isRequest(entry)) continue;
		const file = path.join(pending, entry.name);
		try {
			const { size, mtimeMs } = fs.statSync(file);
			yield { file, size, mtimeMs };
		} catch {} // A concurrent removal or inaccessible entry is not actionable.
	}
}
const requestName = (root: string) => `${createHash("sha256").update(root).digest("hex")}.root`;

/** Queue a directory even if another process holds the writer lock or this session exits at once. */
export function queueSessionRoot(dir: string, agentDir: string, sessionDir: string): void {
	if (!sessionDir) return;
	const root = path.resolve(sessionDir);
	if (root.split(path.sep).includes(ARTIFACTS_DIR) || relativeParts(path.join(agentDir, "sessions"), root) || isTeamSessionPath(agentDir, root)) return;
	const pending = inbox(dir);
	fs.mkdirSync(pending, { recursive: true, mode: 0o700 });
	const request = path.join(pending, requestName(root));
	if (fs.existsSync(request)) return;
	const temp = path.join(pending, `${randomUUID()}.tmp`);
	try {
		fs.writeFileSync(temp, root, { flag: "wx", mode: 0o600 });
		fs.renameSync(temp, request);
	} finally {
		fs.rmSync(temp, { force: true });
	}
}

/** Called by the lock holder. A valid request is removed only after its directory is durable. */
export function importSessionRoots(dir: string, requests: {
	remember(roots: string[]): void;
	failed(file: FileState): boolean;
	markFailed(file: FileState): void;
	clearFailed(file: FileState): void;
}): void {
	const entries: { state: FileState; root: string }[] = [];
	const remove = (state: FileState) => {
		try { fs.rmSync(state.file, { force: true }); }
		catch { requests.markFailed(state); return; }
		requests.clearFailed(state);
	};
	for (const state of sessionRootRequests(dir)) {
		if (requests.failed(state)) continue;
		let root: string | undefined;
		try { root = fs.readFileSync(state.file, "utf8"); }
		catch {} // One unreadable request must not stop indexing.
		if (root !== undefined && path.isAbsolute(root) && requestName(root) === path.basename(state.file)) entries.push({ state, root });
		else remove(state);
	}
	if (!entries.length) return;
	requests.remember(entries.map(({ root }) => root));
	for (const { state } of entries) remove(state);
}
