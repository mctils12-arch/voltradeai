// Cables at the depth they lie at. Run: npx tsx --test client/src/lib/cableDepth/cableDepth.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { MAX_MARKS, chartedCables, depthFade, depthMarks, depthText, kmBetween, parseCables, runsInView, type DepthMark } from "./cableDepthModel";
import { layoutDepthLabels } from "./cableDepthLabels";
import { FLOOR_CACHE_CAP, SeaFloor, floorLevel, type FloorAnswer } from "./seaFloor";
import { ELEV_TILE_Z, tileCoord } from "../elevation";

const line = (coordinates: number[][], properties: Record<string, unknown> = {}) => ({ type: "Feature", properties: { id: 1, n: "Test", t: "fibre", ...properties }, geometry: { type: "LineString", coordinates } });
const doc = (...features: unknown[]) => ({ features });

test("planned cables, ferry and mooring lines and date-line crossings are not put on the sea floor", () => {
  const got = parseCables(doc(line([[0, 0], [1, 0]]), line([[0, 0], [1, 0]], { st: "planned" }), line([[0, 0], [1, 0]], { t: "other" }), line([[179, 0], [-179, 0]]), line([[0, 0]])));
  assert.equal(got.length, 1);
  assert.deepEqual(got[0].box, [0, 0, 1, 0]);
  assert.deepEqual(got[0].pts, Float64Array.of(0, 0, 1, 0), "one block of numbers, not a list of pairs");
  assert.deepEqual(parseCables(null), []);
});

test("only the part in view is sampled, at the asked spacing, and the count along the cable stays true", () => {
  const [r] = runsInView(parseCables(doc(line([[-5, 0], [5, 0]]))), { lon: 0, lat: 0, radiusKm: 50 }, 5);
  assert.ok(r.lon.length >= 18 && r.lon.length <= 22, `${r.lon.length} points over 100 km`);
  assert.ok(kmBetween(r.lon[0], 0, 0, 0) <= 50);
  assert.ok(Math.abs(r.km[1] - r.km[0] - 5) < 0.1);
  assert.ok(Math.abs(r.km[0] - 506) < 6, "measured from the cable's own start");
  assert.equal(runsInView(parseCables(doc(line([[-5, 0], [5, 0]]))), { lon: 0, lat: 40, radiusKm: 50 }, 5).length, 0);
});

test("a cable that leaves the view and comes back is two pieces, never a chord across", () => {
  const got = runsInView(parseCables(doc(line([[-0.2, 0], [-0.2, 3], [0.2, 3], [0.2, 0]]))), { lon: 0, lat: 0, radiusKm: 60 }, 4);
  assert.equal(got.length, 2);
});

test("the cap holds, and the nearest cables win", () => {
  const far = line([[-3, 0.4], [3, 0.4]], { id: 2, n: "Far" }), near = line([[-3, 0], [3, 0]], { id: 3, n: "Near" });
  const got = runsInView(parseCables(doc(far, near)), { lon: 0, lat: 0, radiusKm: 100 }, 1, 250);
  assert.deepEqual(got.map((r) => r.name), ["Near"]);
  assert.ok(got.reduce((n, r) => n + r.lon.length, 0) <= 250);
});

test("depth is written where it matters: not in the shallows, not where the floor is unknown", () => {
  const runs = runsInView(parseCables(doc(line([[-1, 0], [1, 0]]))), { lon: 0, lat: 0, radiusKm: 100 }, 2);
  const deep = runs.map((r) => Array.from(r.lon, (x) => (x < 0 ? -20 : -3000)));
  const marks = depthMarks(runs, deep, 20);
  assert.ok(marks.length >= 3 && marks.length <= MAX_MARKS);
  assert.ok(marks.every((m) => m.lon >= 0 && m.depthM === 3000));
  assert.equal(depthMarks(runs, runs.map((r) => Array.from(r.lon, () => NaN)), 20).length, 0);
});

test("depth in words", () => {
  assert.equal(depthText(3606, "imperial"), "2.2 mi down");
  assert.equal(depthText(300, "imperial"), "1,000 ft down");
  assert.equal(depthText(3606, "metric"), "3.6 km down");
  assert.equal(depthText(304, "metric"), "300 m down");
  assert.equal(depthFade(5), 0); assert.equal(depthFade(9), 1);
});

test("the served files: each cable once, no hand-drawn routes, and MAYA-1 leaves Grand Cayman as in the pictures", () => {
  const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../public/cables"), read = (f: string) => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
  const osm = read("submarine_cables.json"), extra = read("submarine_cables_extra.json"), all = chartedCables(osm, extra);
  const ids = new Set(all.map((l) => l.id));
  assert.ok(all.length > 5000);
  assert.ok(!extra.superseded.osm.some((id: number) => ids.has(String(id))), "a line another source replaced is not drawn again");
  assert.ok(![...ids].some((id) => id.startsWith("t:")), "no schematic TeleGeography route");
  const near = runsInView(all, { lon: -81.3, lat: 19.1, radiusKm: 60 }, 2);
  assert.ok(near.some((r) => r.name === "MAYA-1"));
  assert.ok(chartedCables(osm, null).length > 1000, "still works without the second file");
});

test("depth labels: a cable named once, none over another, none off the page", () => {
  const mark = (name: string, lon: number, depthM: number) => ({ name, lon, lat: 0, depthM }) as DepthMark;
  const at = (d: DepthMark) => (d.lon < 0 ? null : { top: { x: d.lon, y: 200 }, foot: { x: d.lon, y: 260 } });
  const got = layoutDepthLabels([mark("A", 300, 1000), mark("A", 310, 1100), mark("A", 500, 1200), mark("B", 700, 1300), mark("B", -1, 1), mark("B", 10, 1), mark("", 900, 1400)], at, (d) => `${d.depthM} down`, 1280, 551, (t) => t.length * 7);
  assert.deepEqual(got.map((l) => l.lines), [["A", "1000 down"], ["1200 down"], ["B", "1300 down"], ["1400 down"]]);
  for (const l of got) assert.ok(l.y >= 0 && l.y + l.lines.length * 14 <= l.top.y - 8, "above its dot on the water");
});

const served = () => {
  const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../public/cables"), read = (f: string) => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
  return chartedCables(read("submarine_cables.json"), read("submarine_cables_extra.json"));
};
/** the points the view asks for, as cableDepthView.build does */
const asked = (lines: ReturnType<typeof served>, lon: number, lat: number, zoom: number, w: number, h: number) => {
  const reach = Math.max(w, h) * (40075 * Math.cos((lat * Math.PI) / 180)) / (512 * 2 ** zoom) * 1.6;
  return { reach, pts: runsInView(lines, { lon, lat, radiusKm: reach }, Math.max(0.4, reach / 140)).flatMap((r) => Array.from(r.lon, (x, i) => ({ lon: x, lat: r.lat[i] }))) };
};
const tilesUnder = (pts: Array<{ lon: number; lat: number }>, z: number) => new Set(pts.map((p) => { const t = tileCoord(p.lon, p.lat, z); return `${Math.floor(t.x)}/${Math.floor(t.y)}`; })).size;

test("the floor under every view fits its store with room for the last view: the busiest seas, phone to a large window", () => {
  const lines = served();
  let worst = 0, before = 0;
  for (const [w, h] of [[390, 844], [1280, 551], [1440, 900], [1920, 1080], [2560, 1249]]) for (const [lon, lat] of [[-13.5, 47.6], [-81.15, 19.1], [2.5, 54], [104.5, 1.8], [121.5, 23.5], [139.8, 34.5], [-73.5, 40], [32.6, 30.5], [18, 68.5], [-157.9, 21.2]]) for (const zoom of [6.45, 6.9, 7.4, 8, 8.6, 9.4, 11]) {
    const { reach, pts } = asked(lines, lon, lat, zoom, w, h);
    worst = Math.max(worst, tilesUnder(pts, floorLevel(lat, reach)));
    if (w === 1920) before = Math.max(before, tilesUnder(pts, ELEV_TILE_Z));
  }
  assert.ok(before > FLOOR_CACHE_CAP * 3, `the old way needed ${before} at 1920 x 1080`);
  assert.ok(worst > 5 && worst <= FLOOR_CACHE_CAP * 0.75, `${worst} tiles of ${FLOOR_CACHE_CAP}`);
});

test("west of Ireland at 1440 x 900 every point gets its floor, and stays there; a failed tile ends the wait", () => {
  const { reach, pts } = asked(served(), -13.5, 47.6, 7.4, 1440, 900), level = floorLevel(47.6, reach), center = { lon: -13.5, lat: 47.6 };
  assert.ok(pts.length > 1500);
  const run = (fail: (key: string) => boolean) => {
    const waiting: string[] = [], asks = new Set<string>();
    let answer: (a: FloorAnswer) => void = () => {}, most = 0, twice = 0;
    const floor = new SeaFloor((a) => { answer = a; return { ask: (k) => { if (asks.has(k)) twice++; asks.add(k); waiting.push(k); most = Math.max(most, waiting.length); }, dispose() {} }; });
    const look = () => { floor.want(pts, center, level); return pts.map((p) => floor.at(p.lon, p.lat, level)); };
    look();
    for (let i = 0; i < 400 && waiting.length; i++) { const k = waiting.shift()!; answer(fail(k) ? { key: k, error: "HTTP 404" } : { key: k, size: 1, grid: Int16Array.of(-4000) }); if (i % 7 === 0) look(); }
    return { got: look(), most, twice, landed: floor.landed, again: (look(), waiting.length) };
  };
  const all = run(() => false);
  assert.ok(all.got.every((g) => g.m === -4000 && !g.wait)); assert.equal(all.twice, 0); assert.equal(all.again, 0); assert.ok(all.most <= 8, `${all.most} at once`);
  let n = 0;
  const some = run(() => n++ === 3);
  assert.ok(some.got.every((g) => !g.wait) && some.got.some((g) => g.m === null)); assert.equal(some.again, 0, "not asked for over and over");
});

test("while a finer or coarser floor is on its way the one held answers", () => {
  let answer: (a: FloorAnswer) => void = () => {};
  const floor = new SeaFloor((a) => { answer = a; return { ask() {}, dispose() {} }; }), p = { lon: -13.5, lat: 47.6 }, key = (z: number) => { const t = tileCoord(p.lon, p.lat, z); return `${z}/${Math.floor(t.x)}/${Math.floor(t.y)}`; };
  assert.deepEqual(floor.at(p.lon, p.lat, 6), { m: null, wait: true });
  floor.want([p], p, 6); answer({ key: key(6), size: 1, grid: Int16Array.of(-3000) });
  assert.deepEqual(floor.at(p.lon, p.lat, 6), { m: -3000, wait: false });
  assert.deepEqual(floor.at(p.lon, p.lat, 7), { m: -3000, wait: true }); assert.deepEqual(floor.at(p.lon, p.lat, 5), { m: -3000, wait: true });
});
