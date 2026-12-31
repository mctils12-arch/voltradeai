// How much the clouds may work, and that nothing is fetched or kept that is already held.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { AIR_LEVELS, NX, NY, gfsRuns, loadAir, type Air } from "./air";
import type { FetchLike } from "./bytes";
import { MOSAIC } from "./geo";
import { EFFORT, Pace, QUICK_MS, SLOW_MS } from "./pace";
import { BUDGET } from "./renderer";
import { Sky, loadMosaic, type Mosaic } from "./satellites";
import { AIR } from "./shader";
import { CloudDesk, type Told } from "./worker";

const run = (p: Pace, from: number, gap: number, frames: number): number => { let t = from; for (let i = 0; i < frames; i++) p.frame(t += gap); return t; };

test("every step down is less of everything, and the lowest is still a picture", () => {
  for (let i = 1; i < EFFORT.length; i++) {
    const a = EFFORT[i - 1], b = EFFORT[i];
    assert.ok(b.moving < a.moving && b.rest < a.rest && b.steps < a.steps && b.passes < a.passes && b.everyMs > a.everyMs, `${i}`);
  }
  const low = EFFORT[EFFORT.length - 1];
  assert.ok(BUDGET.narrow.pixels * low.rest > 25_000 && Math.round(BUDGET.narrow.movingSteps * low.steps) >= 12 && low.passes >= 4);
});
test("slow frames give way at once, very slow ones faster, never past the last step", () => {
  const p = new Pace(); assert.equal(p.level, 1, "nobody starts at the top");
  run(p, 0, SLOW_MS + 5, 10); assert.equal(p.level, 2);
  const q = new Pace(); run(q, 0, 100, 10); assert.equal(q.level, 3);
  run(q, 5000, 200, 200); assert.equal(q.level, EFFORT.length - 1);
});
test("it is taken back only after a long good run, and not soon after it failed", () => {
  const p = new Pace(); let t = run(p, 0, QUICK_MS - 2, 60); assert.equal(p.level, 1, "a second of good frames is not enough");
  t = run(p, t, QUICK_MS - 2, 60); assert.equal(p.level, 0);
  t = run(p, t, 40, 9); assert.equal(p.level, 1); const failed = t;
  while (t < failed + 55_000) t = run(p, t, 16, 10);
  assert.equal(p.level, 1, "not again within the minute");
  while (t < failed + 65_000) t = run(p, t, 16, 10);
  assert.equal(p.level, 0);
  const mid = new Pace(); run(mid, 0, (SLOW_MS + QUICK_MS) / 2, 2000); assert.equal(mid.level, 1, "in between nothing changes: no going up and down");
});
test("a pause, or a tab that was away, is not a slow frame", () => {
  const p = new Pace(); let t = 0;
  for (let i = 0; i < 40; i++) { t = run(p, t, 20, 3); p.pause(); t += 900; }
  for (let i = 0; i < 40; i++) { t = run(p, t, 20, 3); t += 5000; }
  assert.equal(p.level, 1);
});

// ── what is held is not fetched again ───────────────────────────────────────

const at = Date.UTC(2026, 11, 29, 20, 50), [{ runMs, fhour }] = gfsRuns(at, at), grid = (v: number): Float32Array => new Float32Array(NX * NY).fill(v);
const model = (): Air => ({ runMs, validMs: runMs + fhour * 3_600_000, t: AIR_LEVELS.map((_, k) => grid(290 - k * 6)), z: AIR_LEVELS.map((_, k) => grid(100 + k * 900)), fields: { tSkin: grid(289), ground: grid(0), z500: grid(5600), land: grid(0), t2: grid(290), td2: grid(285), low: grid(0.4), mid: grid(0), high: grid(0) } });
const file = (k: string): string => `${k}/2026/12/29/20/a.nc`, key = (step: number): string => `${file("GMGSI_LW")},${file("GMGSI_WV")},${step}`;
const mosaic = (step: 1 | 2): Mosaic => { const n = (MOSAIC.w / step) * (MOSAIC.h / step); return { atMs: Date.UTC(2026, 11, 29, 20), ir: new Uint8Array(n).fill(180), wv: new Uint8Array(n).fill(190), bytes: 0, step, key: key(step) }; };
/** lists the hour's two files and nothing else: a request for the files themselves is an error */
const lists = (asked: string[]): FetchLike => async (url) => {
  asked.push(url);
  const k = /GMGSI_(LW|WV)/.exec(decodeURIComponent(url))?.[0];
  return url.includes("list-type") && k ? new Response(`<L><Contents><Key>${file(k)}</Key><Size>9</Size></Contents></L>`) : new Response("no", { status: 404 });
};
test("the same hour's picture and the same forecast are not downloaded twice", async () => {
  const asked: string[] = [], had = mosaic(2);
  assert.equal(await loadMosaic(at, lists(asked), 2, had), had); assert.ok(asked.length === 2 && asked.every((u) => u.includes("list-type")));
  await assert.rejects(loadMosaic(at, lists([]), 1, had), "a finer one than is held is another picture");
  assert.equal(await loadAir(at, async () => { throw new Error("asked"); }, at, model()), null);
  await assert.rejects(loadAir(at, async () => { throw new Error("asked"); }, at, { runMs: runMs - 1, validMs: 0 }), /asked/);
});
test("the sky gives back what only its making needed, and a coarser mosaic says the same", () => {
  const s = new Sky(model(), mosaic(2)); assert.ok(!("t" in s.air) && !("z" in s.air) && !("z500" in s.air.fields));
  assert.equal(new Sky(s, mosaic(2)).tops, s.tops, "a new picture under the same forecast works nothing out again");
  const fine = new Sky(s, mosaic(1)); assert.deepEqual(fine.world(-40, 20), s.world(-40, 20)); assert.deepEqual(fine.world(179.99, -60), s.world(179.99, -60));
});
test("the worker says nothing new when nothing is, and everything once more when the graphics chip lost it", async () => {
  const told: Told[] = [], asked: string[] = [], desk = new CloudDesk((m) => told.push(m), lists(asked)), real = Date.now;
  Date.now = () => at;
  try {
    (desk as unknown as { sky: Sky }).sky = new Sky(model(), mosaic(2));
    await desk.hear({ type: "world", atMs: at, n: 32 }); assert.deepEqual(told.map((m) => m.type), ["world"]);
    told.length = 0; await desk.hear({ type: "world", atMs: at, n: 32, again: true });
    assert.equal(told.filter((m) => m.type === "noise").length, 1); assert.equal(told.filter((m) => m.type === "face").length, 12);
    assert.ok(asked.every((u) => u.includes("list-type")), "from what it holds, not from the network");
  } finally { Date.now = real; }
});
test("the air behind is laid only near the ground and only where the map drew nothing", () => {
  for (const f of [false, true]) { const s = AIR(f); assert.equal(/#define FLAT/.test(s), f); assert.match(s, /smoothstep\(60\.0, 240\.0, u_height\)/); }
});
