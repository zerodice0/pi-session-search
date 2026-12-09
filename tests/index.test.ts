// The extension wiring: the tool, who indexes, and what the tool returns.
import { test, expect, beforeAll, afterAll, beforeEach } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import extension from "../index.ts";
import { resetEmbeddingState } from "../embedding.ts";
import { storeDir } from "../store.ts";
import { assistant, header, tempRoot, user, writeSession } from "./helpers.ts";

let suite: string;
let agent: string;
let n = 0;
const saved = { dir: process.env.PI_CODING_AGENT_DIR, child: process.env.PI_SUBAGENT_CHILD, delay: process.env.PI_SESSION_SEARCH_START_DELAY_MS };

beforeAll(() => {
	suite = tempRoot("index");
});
afterAll(() => {
	for (const [k, v] of [["PI_CODING_AGENT_DIR", saved.dir], ["PI_SUBAGENT_CHILD", saved.child], ["PI_SESSION_SEARCH_START_DELAY_MS", saved.delay]] as const) {
		if (v === undefined) delete process.env[k];
		else process.env[k] = v;
	}
	resetEmbeddingState();
	fs.rmSync(suite, { recursive: true, force: true });
});
beforeEach(() => {
	agent = path.join(suite, `case-${++n}`, "agent");
	fs.mkdirSync(agent, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = agent;
	process.env.PI_SESSION_SEARCH_START_DELAY_MS = "0";
	delete process.env.PI_SUBAGENT_CHILD;
	fs.writeFileSync(path.join(agent, "embedding.json"), JSON.stringify({ mode: "off", url: "", timeoutMs: 500 }));
	resetEmbeddingState();
});

function load() {
	const handlers: Record<string, ((...a: any[]) => any)[]> = {};
	const tools: any[] = [];
	extension({ on: (e: string, h: any) => void (handlers[e] ??= []).push(h), registerTool: (t: any) => void tools.push(t) } as any);
	const fire = async (e: string) => {
		for (const h of handlers[e] ?? []) await h({}, {});
	};
	return { tools, fire };
}
const seed = () => writeSession(agent, "--proj--", "a.jsonl", [header("/work/demo", "a"), user("a-u", null, "question about the harbor tide"), assistant("a-a", "a-u", [{ text: "the answer mentions the lighthouse" }])]);
const until = async (ok: () => boolean) => {
	for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 30));
};

test("registers session_search with a query and an optional limit", () => {
	const { tools } = load();
	expect(tools.map((t) => t.name)).toEqual(["session_search"]);
	const props = tools[0].parameters.properties;
	expect(Object.keys(props).sort()).toEqual(["limit", "query"]);
	expect(tools[0].parameters.required).toEqual(["query"]);
});

test("a session indexes in the background and the tool then finds the conversation", async () => {
	seed();
	const { tools, fire } = load();
	await fire("session_start");
	try {
		await until(() => fs.existsSync(path.join(storeDir(), "chunks.jsonl")) && fs.statSync(path.join(storeDir(), "chunks.jsonl")).size > 0);
		const r = await tools[0].execute("id", { query: "lighthouse" });
		expect(r.content[0].text).toContain("a.jsonl");
		expect(r.content[0].text).toContain("a-u");
		expect(r.details.returned).toBe(1);
	} finally {
		await fire("session_shutdown");
	}
});

test("a subagent child never indexes", async () => {
	process.env.PI_SUBAGENT_CHILD = "1";
	seed();
	const { tools, fire } = load();
	await fire("session_start");
	await new Promise((r) => setTimeout(r, 300));
	expect(fs.existsSync(storeDir())).toBe(false);
	const r = await tools[0].execute("id", { query: "lighthouse" });
	expect(r.content[0].text).toContain("아직 색인된 세션이 없습니다");
	await fire("session_shutdown");
});
