// The cross-process lock helpers: taking over a stale lock, never deleting another holder's lock.
import { test, expect, beforeEach, afterAll } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { tryLockFile, withFileLockSync } from "../lockfile.ts";
import { tempRoot } from "./helpers.ts";

const suite = tempRoot("lockfile");
let dir: string;
let n = 0;

beforeEach(() => {
	dir = path.join(suite, `case-${++n}`);
	fs.mkdirSync(dir, { recursive: true });
});
afterAll(() => fs.rmSync(suite, { recursive: true, force: true }));

test("a stale lock is taken over by renaming, and a holder releases only its own token", () => {
	const file = path.join(dir, "x.lock");
	const first = tryLockFile(file, () => false)!;
	expect(first).toBeDefined();
	const [pid, token] = fs.readFileSync(file, "utf8").trim().split("\n");
	expect(Number(pid)).toBe(process.pid);
	expect(token).toMatch(/^[0-9a-f]{24}$/);
	expect(tryLockFile(file, () => false)).toBeUndefined(); // busy
	// The lock goes stale and another holder takes it over.
	const second = tryLockFile(file, () => true)!;
	expect(second).toBeDefined();
	expect(fs.readdirSync(dir).filter((f) => f.includes(".stale."))).toEqual([]);
	// The first holder wakes up late: its release and touch must not hurt the new holder.
	first.touch();
	first.release();
	expect(fs.existsSync(file)).toBe(true);
	expect(tryLockFile(file, () => false)).toBeUndefined();
	second.release();
	expect(fs.existsSync(file)).toBe(false);
});

test("taking over puts back a lock that was replaced after it was judged stale", () => {
	const file = path.join(dir, "y.lock");
	fs.writeFileSync(file, "999999\nold-token\n");
	// While the taker decides, another process already took over and wrote a live lock.
	const got = tryLockFile(file, () => {
		fs.writeFileSync(file, `${process.pid}\nlive-token\n`);
		return true;
	});
	expect(got).toBeUndefined();
	expect(fs.readFileSync(file, "utf8")).toBe(`${process.pid}\nlive-token\n`);
	expect(fs.readdirSync(dir).filter((f) => f.includes(".stale."))).toEqual([]);
});

test("withFileLockSync waits, takes over an old lock and removes only its own", () => {
	const file = path.join(dir, "z.lock");
	fs.writeFileSync(file, "999999\nold\n");
	const old = new Date(Date.now() - 60_000);
	fs.utimesSync(file, old, old);
	expect(withFileLockSync(file, () => fs.existsSync(file), { staleMs: 1000 })).toBe(true);
	expect(fs.existsSync(file)).toBe(false);
	fs.writeFileSync(file, `${process.pid}\nbusy\n`);
	expect(() => withFileLockSync(file, () => 1, { waitMs: 100 })).toThrow("다른 프로세스");
	expect(fs.readFileSync(file, "utf8")).toBe(`${process.pid}\nbusy\n`);
});
