// layerTimes.test.ts: a new map layer has a time limit (owner, 2026-12-28: "everything has to have a speed thing").
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (p: string) => JSON.parse(fs.readFileSync(path.join(root, p), "utf8"));
interface Entry { waits?: string; frame_ms?: number; stop_ms?: number; on?: string; version?: string; over?: string }
interface Times { limit: { frame_ms: number; stop_ms: number }; max_waiting: number; layers: Record<string, Entry>; before_the_limit: string[] }
/** how many layers were there before the limit: this only goes down */
const BEFORE = 300;

/** what is wrong with the list, one line each */
export function problems(t: Times, live: string[]): string[] {
  const out: string[] = [], old = new Set(t.before_the_limit), waiting: string[] = [];
  for (const id of live) {
    const e = t.layers[id];
    if (old.has(id)) { if (e) out.push(`${id}: measured now, so take it off before_the_limit`); continue; }
    if (!e) { out.push(`${id}: a new layer. Measure it (scripts/speed-test/README.md), or add it as waiting with its pull request`); continue; }
    if (e.waits) { waiting.push(id); if (!/^#\d+$/.test(e.waits)) out.push(`${id}: waits needs its pull request, like "#1234"`); continue; }
    if (typeof e.frame_ms !== "number" || typeof e.stop_ms !== "number" || !/^20\d\d-\d\d-\d\d$/.test(e.on ?? "") || !e.version) { out.push(`${id}: needs frame_ms, stop_ms, on and version`); continue; }
    if ((e.frame_ms > t.limit.frame_ms || e.stop_ms > t.limit.stop_ms) && !(e.over && e.over.length > 20)) out.push(`${id}: ${e.frame_ms} ms a frame and a stop of ${e.stop_ms} ms, over the limit. Make it lighter, or say in "over" why it is worth it`);
  }
  if (waiting.length > t.max_waiting) out.push(`${waiting.length} layers wait to be measured, at most ${t.max_waiting} may: ${waiting.join(", ")}`);
  if (old.size > BEFORE) out.push("before_the_limit only gets shorter");
  return out;
}

const times = read("scripts/speed-test/layer_times.json") as Times;
const live = (read("datacore/layers.json").layers as { id: string; status: string }[]).filter((l) => l.status !== "planned").map((l) => l.id);

test("every map layer added since 2026-12-28 is within its time limit, or waits to be measured", () => {
  assert.deepEqual(problems(times, live), []);
  assert.deepEqual(times.limit, { frame_ms: 2, stop_ms: 100 });
  assert.equal(times.max_waiting, 10);
});

test("the check says what is missing, and lets a layer go live before it is measured", () => {
  const t = (layers: Record<string, Entry>, before: string[] = ["old"]): Times => ({ limit: { frame_ms: 2, stop_ms: 100 }, max_waiting: 2, layers, before_the_limit: before });
  const good = { frame_ms: 0.4, stop_ms: 60, on: "2026-12-29", version: "1.0.1920" };
  assert.deepEqual(problems(t({ a: good, b: { waits: "#2300" } }), ["old", "a", "b"]), []);
  assert.match(problems(t({}), ["old", "a"])[0], /^a: a new layer/);
  assert.match(problems(t({ a: { ...good, frame_ms: 3 } }), ["a"])[0], /over the limit/);
  assert.match(problems(t({ a: { ...good, stop_ms: 400 } }), ["a"])[0], /over the limit/);
  assert.deepEqual(problems(t({ a: { ...good, frame_ms: 3, over: "the ground itself, everything stands on it" } }), ["a"]), []);
  assert.match(problems(t({ a: { frame_ms: 1 } }), ["a"])[0], /needs frame_ms/);
  assert.match(problems(t({ a: { waits: "later" } }), ["a"])[0], /pull request/);
  assert.match(problems(t({ a: { waits: "#1" }, b: { waits: "#1" }, c: { waits: "#1" } }), ["a", "b", "c"])[0], /3 layers wait/);
  assert.match(problems(t({ old: good }), ["old"])[0], /take it off/);
});

test("the test page is there, and neither reads nor writes what the owner has saved", () => {
  const js = fs.readFileSync(path.join(root, "scripts/speed-test/speed-test.js"), "utf8");
  assert.match(js, /V\.layer=async id=>/);
  assert.match(js, /defineProperty\(W,'localStorage'/);
  assert.doesNotMatch(js.replace(/defineProperty\(W,'localStorage'/, ""), /localStorage/);
});
