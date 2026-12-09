import * as fs from "node:fs";
import { type LockFile, tryLockFile } from "./lockfile.ts";
import { writerLockFile } from "./store.ts";

const childLockFile = (dir: string) => `${writerLockFile(dir)}.child`;
const owner = (file: string) => {
	try { return fs.readFileSync(file, "utf8"); } catch { return undefined; }
};
const alive = (pid: number) => {
	if (pid <= 0) return false;
	try { process.kill(pid, 0); return true; } catch (e) { return (e as NodeJS.ErrnoException).code === "EPERM"; }
};
const STALE_MS = 2 * 60_000; // Keep the same cutoff and pid/token format as older extensions.
const HEARTBEAT_MS = 10_000;
const take = (file: string) => tryLockFile(file, ({ pid, ageMs }) => pid === undefined ? ageMs > 5000 : ageMs >= STALE_MS || !alive(pid));

export interface WriterLock extends LockFile { owner: string; owns(): boolean }

/** Refresh a held lock. Check ownership before resuming work after a long event-loop stall. */
export function watchWriterLock(lock: WriterLock) {
	let lost = false;
	let last = performance.now();
	const refresh = () => {
		if (lost) return;
		last = performance.now();
		if (lock.owns()) lock.touch();
		else lost = true;
	};
	const timer = setInterval(refresh, HEARTBEAT_MS);
	timer.unref();
	return {
		lost: () => {
			if (performance.now() - last >= HEARTBEAT_MS) refresh();
			return lost;
		},
		stop: () => clearInterval(timer),
	};
}

/** A live, recently refreshed writer or child guard is never evicted. */
export function tryWriterLock(dir: string): WriterLock | undefined {
	let lock: LockFile | undefined;
	try {
		const file = writerLockFile(dir);
		lock = take(file);
		if (!lock) return undefined;
		// If a parent died, its worker may still be exiting. Do not write over it.
		const guard = take(childLockFile(dir));
		const token = owner(file);
		guard?.release();
		if (guard && token !== undefined) return { ...lock, owner: token, owns: () => owner(file) === token };
	} catch {
		// An unusable cache must not disrupt the host.
	}
	try { lock?.release(); } catch {}
	return undefined;
}

/** Reserve the child guard before validating the parent's ownership, closing the parent-death race. */
export function tryChildLock(dir: string, expectedOwner: string): WriterLock | undefined {
	const file = childLockFile(dir);
	const parent = writerLockFile(dir);
	const guard = take(file);
	const token = owner(file);
	if (guard && token !== undefined && expectedOwner === owner(parent)) {
		return { ...guard, owner: token, owns: () => owner(file) === token && owner(parent) === expectedOwner };
	}
	guard?.release();
	return undefined;
}
