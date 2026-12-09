import * as fs from "node:fs";
import { type LockFile, tryLockFile } from "./lockfile.ts";
import { writerLockFile } from "./store.ts";

const childLockFile = (dir: string) => `${writerLockFile(dir)}.child`;
const owner = (dir: string) => {
	try { return fs.readFileSync(writerLockFile(dir), "utf8"); } catch { return undefined; }
};
const alive = (pid: number) => {
	if (pid <= 0) return false;
	try { process.kill(pid, 0); return true; } catch (e) { return (e as NodeJS.ErrnoException).code === "EPERM"; }
};
const take = (file: string) => tryLockFile(file, ({ pid, ageMs }) => pid === undefined ? ageMs > 5000 : !alive(pid));

export interface WriterLock extends LockFile { owner: string }

/** A live holder is never evicted by age. A timeout kills a hung worker before its parent unlocks. */
export function tryWriterLock(dir: string): WriterLock | undefined {
	let lock: LockFile | undefined;
	try {
		lock = take(writerLockFile(dir));
		if (!lock) return undefined;
		// If a parent died, its worker may still be exiting. Do not write over it.
		const guard = take(childLockFile(dir));
		const token = owner(dir);
		guard?.release();
		if (guard && token !== undefined) return { ...lock, owner: token };
	} catch {
		// An unusable cache must not disrupt the host.
	}
	try { lock?.release(); } catch {}
	return undefined;
}

/** Reserve the child guard before validating the parent's ownership, closing the parent-death race. */
export function tryChildLock(dir: string, expectedOwner: string): LockFile | undefined {
	const guard = take(childLockFile(dir));
	if (guard && expectedOwner === owner(dir)) return guard;
	guard?.release();
	return undefined;
}
