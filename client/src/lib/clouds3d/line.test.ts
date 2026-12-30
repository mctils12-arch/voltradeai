// Who goes first on the line, and that the first thing on screen doesn't wait for the last.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { NX, NY, type Ground } from "./air";
import type { FetchLike } from "./bytes";
import { cloudCard, cloudNote } from "./cloudCard";
import { MOSAIC, mosaicAt, mosaicSpot } from "./geo";
import { GONE, Line } from "./line";
import { Pace, SLOW_MS } from "./pace";
import { BUDGET } from "./renderer";
import { NO_MOSAIC, Sky, lowFace, touches, worldFace } from "./satellites";
import { CloudDesk, facesFrom, roughOf, type Told } from "./worker";

const rest = (): Promise<void> => new Promise((r) => setTimeout(r, 0));
/** a net whose answers come when the test says so */
function slow() {
  const asked: string[] = [], open: Array<() => void> = [];
  const net: FetchLike = (url) => { asked.push(url); return new Promise((r) => open.push(() => r(new Response("ok")))); };
  return { asked, net, answer: async (n = 1) => { for (let i = 0; i < n; i++) open.shift()?.(); await rest(); await rest(); } };
}

test("the more urgent goes first, also when it was asked for later", async () => {
  const s = slow(), line = new Line(s.net), near = line.at(() => 1), far = line.at(() => 5), all: Array<Promise<Response>> = [];
  for (let i = 0; i < 12; i++) all.push(far(`far${i}`));
  assert.equal(s.asked.length, Line.WIDTH, "a store is not flooded");
  all.push(near("near0"), near("near1")); await s.answer(2);
  assert.deepEqual(s.asked.slice(Line.WIDTH), ["near0", "near1"]);
  await s.answer(1); assert.equal(s.asked.length, Line.WIDTH + 2, "nothing less urgent is begun beside it while the line is busy");
  for (let i = 0; i < 20; i++) await s.answer();
  await Promise.all(all); assert.equal(s.asked.length, 14, "and in the end everybody had their turn");
});
test("a job that waits can move up, and one nobody wants any more is dropped unasked", async () => {
  const s = slow(), line = new Line(s.net); let turn = 9, wanted = true;
  const first = Array.from({ length: Line.WIDTH }, (_, i) => line.at(() => 0)(`a${i}`)), b = line.at(() => 5)("b"), c = line.at(() => turn)("c"), d = line.at(() => 1, () => wanted)("d");
  turn = 1; wanted = false; const gone = assert.rejects(d, new RegExp(GONE));
  await s.answer(); await gone;
  for (let i = 0; i < 12; i++) await s.answer();
  await Promise.all([...first, b, c]); assert.deepEqual(s.asked.slice(Line.WIDTH), ["c", "b"]);
});
test("one that fails gives its place back", async () => {
  let n = 0; const line = new Line(async () => { if (++n <= Line.WIDTH) throw new Error("off"); return new Response("ok"); }), g = line.at(() => 0);
  const r = await Promise.allSettled(Array.from({ length: Line.WIDTH + 1 }, () => g("x"))); assert.equal(r.filter((x) => x.status === "rejected").length, Line.WIDTH); assert.equal(r[Line.WIDTH].status, "fulfilled");
});

test("the part of the world in sight is told from the rest, across the date line too", () => {
  const set = { chunk: [1, 793, 1322] }, parts = [0, 793, 1586, 2379].flatMap((y) => [0, 1322, 2644, 3966].map((x) => ({ offset: [0, y, x] })));
  const near = (lon: number, lat: number, deg: number): string[] => parts.filter((c) => touches(c, set, { lon, lat, deg })).map((c) => c.offset.slice(1).join());
  for (const [x, y] of [[0, 0], [2500, 1500], [4998, 2999]]) { const [lon, lat] = mosaicSpot(x, y), b = mosaicAt(lon, lat); assert.ok(Math.abs(b[0] - x) < 1e-6 * MOSAIC.w || x === 0 && b[0] > MOSAIC.w - 2); assert.ok(Math.abs(b[1] - y) < 1e-6); }
  const us = near(-98, 38, 24); assert.ok(us.includes("793,0") && us.length <= 6, us.join(" "));
  const date = near(179, 0, 20); assert.ok(date.includes("793,0") && date.includes("793,3966"), date.join(" "));
  const globe = near(-60, 0, 80); assert.ok(globe.length >= 8 && globe.length < 16);
  assert.equal(near(0, 0, 180).length, 16);
});
test("the first sketch is the size of one of the picture's own halves, the face in sight first", () => {
  for (const b of Object.values(BUDGET)) { const k = Math.log2(b.world / roughOf(b.world)); assert.ok(k > 0 && Number.isInteger(k) && k < Math.floor(Math.log2(b.world)) - 1); }
  assert.equal(facesFrom({ lon: 90, lat: 0, deg: 30 })[0], 2); assert.equal(facesFrom({ lon: 0, lat: 89, deg: 30 })[0], 4);
  assert.deepEqual([...facesFrom({ lon: 10, lat: 20, deg: 30 })].sort(), [0, 1, 2, 3, 4, 5]); assert.deepEqual(facesFrom(), [0, 1, 2, 3, 4, 5]);
});

const grid = (v: number): Float32Array => new Float32Array(NX * NY).fill(v), hour = Date.UTC(2026, 11, 29, 21);
const ground = (low: number, high: number): Ground => ({ runMs: hour, validMs: hour, fields: { tSkin: grid(289), ground: grid(200), land: grid(1), t2: grid(290), td2: grid(285), low: grid(low), mid: grid(0), high: grid(high) } });
test("before the satellites' pictures the forecast's own clouds are drawn: none where it has none", () => {
  const cloudy = new Sky(ground(95, 0), NO_MOSAIC), clear = new Sky(ground(5, 0), NO_MOSAIC), dots = (s: Sky): number => worldFace(s, 0, 16).filter((v, i) => i % 4 === 1 && v > 0).length;
  assert.equal(dots(cloudy), 256); assert.equal(dots(clear), 0); assert.equal(cloudy.world(10, 10).modelled, true);
  assert.equal(cloudy.tops, null); const at = cloudy.heightOf(10, 10, 273.15); assert.ok(at > 2500 && at < 3100, `where it freezes: ${at}`); assert.ok(lowFace(cloudy, 0, 4)[2] > 0);
});
test("the row and a tap say so while it is a forecast, and when the satellites' pictures failed", () => {
  const z = { mode: "zulu" } as const, t = { skyMs: null, modelMs: hour, close: null, rainMs: null, rainLevels: 0, basesMs: null, stations: 0, failed: {} };
  assert.match(cloudNote(t, hour, z), /clouds from NOAA's forecast for 21:00Z, the satellite pictures are loading/);
  assert.match(cloudNote({ ...t, failed: { world: "x" } }, hour, z), /NOAA's forecast.*did not load, trying again/); assert.match(cloudNote({ ...t, close: { name: "GOES-19", atMs: hour } }, hour, z), /here \(GOES-19\), elsewhere NOAA's forecast/);
  const c = cloudCard({ cloud: true, topM: 2000, baseM: 900, depth: 5, from: 1, topBy: "model", early: true, satellite: null, skyAtMs: hour, under: false, rain: null, airport: null, groundM: 0 }, 10, 40, "metric", z, hour), all = JSON.stringify(c);
  assert.match(all, /satellite picture is still loading/); assert.ok(!/[Ss]een from space at|seen 21/.test(c.subtitle + c.peek), c.subtitle + c.peek);
});

test("the worker draws the forecast before the satellites answer, and keeps it when they don't", async () => {
  // a forecast file of three tiny lines is refused, so the model is handed over as if it had been read
  const told: Told[] = [], desk = new CloudDesk((m) => told.push(m), async () => new Response("no", { status: 503 }));
  const draw = desk as unknown as { faces(s: Sky, n: number, look: undefined, still: () => boolean): Promise<boolean>; sky: Sky | null };
  assert.equal(await draw.faces(new Sky(ground(95, 0), NO_MOSAIC), 8, undefined, () => true), true); assert.equal(told.filter((m) => m.type === "face").length, 12);
  assert.equal(await draw.faces(new Sky(ground(95, 0), NO_MOSAIC), 8, undefined, () => false), false, "nobody wants it: it stops after a face");
  draw.sky = new Sky(ground(95, 0), NO_MOSAIC); told.length = 0;
  await desk.hear({ type: "world", atMs: hour, n: 32 }); assert.deepEqual(told.map((m) => m.type), ["failed"]);
  await desk.hear({ type: "spot", id: 1, lon: 10, lat: 40 }); const s = told[1]; assert.ok(s.type === "spot" && s.reading?.topBy === "model" && s.reading.early && s.reading.cloud);
});

test("giving way that changes nothing is taken back at once: it wasn't the clouds", () => {
  const run = (p: Pace, from: number, gap: () => number, frames: number): number => { let t = from; for (let i = 0; i < frames; i++) p.frame(t += gap()); return t; };
  const p = new Pace(); let t = run(p, 0, () => SLOW_MS + 8, 9); assert.equal(p.level, 2);
  t = run(p, t, () => SLOW_MS + 8, 30); assert.equal(p.level, 1, "the map is slow by itself");
  run(p, t, () => SLOW_MS + 8, 100); assert.equal(p.level, 1, "and it isn't tried again right away");
  const q = new Pace(); t = run(q, 0, () => (q.level >= 2 ? 20 : 34), 60); assert.equal(q.level, 2, "where it helps it stays");
  const r = new Pace(); run(r, 0, () => 200, 200); assert.equal(r.level, 3, "hopelessly slow stays down");
});
