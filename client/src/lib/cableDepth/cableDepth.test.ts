// Cables at the depth they lie at. Run: npx tsx --test client/src/lib/cableDepth/cableDepth.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { MAX_MARKS, chartedCables, depthFade, depthMarks, depthText, kmBetween, parseCables, runsInView, type DepthMark } from "./cableDepthModel";
import { layoutDepthLabels } from "./cableDepthLabels";

const line = (coordinates: number[][], properties: Record<string, unknown> = {}) => ({ type: "Feature", properties: { id: 1, n: "Test", t: "fibre", ...properties }, geometry: { type: "LineString", coordinates } });
const doc = (...features: unknown[]) => ({ features });

test("planned cables, ferry and mooring lines and date-line crossings are not put on the sea floor", () => {
  const got = parseCables(doc(line([[0, 0], [1, 0]]), line([[0, 0], [1, 0]], { st: "planned" }), line([[0, 0], [1, 0]], { t: "other" }), line([[179, 0], [-179, 0]]), line([[0, 0]])));
  assert.equal(got.length, 1);
  assert.deepEqual(got[0].box, [0, 0, 1, 0]);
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
