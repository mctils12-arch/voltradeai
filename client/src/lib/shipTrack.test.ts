import test from "node:test";
import assert from "node:assert/strict";
import { ShipTrackBuilder, crossesLand, metresBetween, reachable, trackNote, wayByWater, type Ground, type TrackFix } from "./shipTrack.ts";

// a flat world at 60 N with land where `land` says so; x and y in metres from 10 E 60 N
const mLo = 111_320 * Math.cos((60 * Math.PI) / 180), mLa = 111_132;
const world = (land: (x: number, y: number) => number, sea = 0): Ground => (lon, lat) => land((lon - 10) * mLo, (lat - 60) * mLa) || sea;
const fix = (x: number, y: number, t: number): TrackFix => ({ t, lo: 10 + x / mLo, la: 60 + y / mLa });
const xy = (c: readonly [number, number]): [number, number] => [(c[0] - 10) * mLo, (c[1] - 60) * mLa];
/** a headland: a wall of rock from the north down to y = -800, 600 m thick */
const headland = (x: number, y: number) => (Math.abs(x) < 300 && y > -800 ? 40 : 0);

test("over open water a ship's places are joined as they were: one full line", () => {
  const t = new ShipTrackBuilder(world(() => 0)).build([0, 1, 2, 3].map((i) => fix(i * 3700, i * 200, i * 600)));
  assert.equal(t.legs.length, 1);
  assert.equal(t.legs[0].estimated, false);
  assert.equal(t.legs[0].coords.length, 4);
  assert.deepEqual([t.estimated, t.gaps, t.waiting], [0, 0, 0]);
  assert.equal(trackNote(t), null);
});

test("round a headland: an estimate that stays on the water, longer than the straight line and possible in the time", () => {
  const g = world(headland), a = fix(-1800, 0, 0), b = fix(1800, 0, 600);
  assert.equal(crossesLand(a, b, g), true);
  const t = new ShipTrackBuilder(g).build([fix(-5000, 0, -600), a, b, fix(5000, 0, 1200)]);
  assert.deepEqual(t.legs.map((l) => l.estimated), [false, true, false]);
  assert.equal(t.estimated, 1);
  const way = t.legs[1].coords;
  assert.deepEqual(way[0], [a.lo, a.la]); assert.deepEqual(way[way.length - 1], [b.lo, b.la]);
  let len = 0;
  for (let i = 1; i < way.length; i++) {
    const [x0, y0] = xy(way[i - 1]), [x1, y1] = xy(way[i]); len += metresBetween(way[i - 1][0], way[i - 1][1], way[i][0], way[i][1]);
    for (let k = 0; k <= 50; k++) assert.equal(headland(x0 + ((x1 - x0) * k) / 50, y0 + ((y1 - y0) * k) / 50), 0, "over land");
  }
  assert.ok(len > 3700 && len < 5200, String(len));
  assert.match(trackNote(t)!, /estimate/);
});

test("no way by water, or none a ship could sail in the time: the line stops and goes on", () => {
  const wall = world((x) => (Math.abs(x) < 300 ? 40 : 0));
  const t = new ShipTrackBuilder(wall).build([fix(-5000, 0, -600), fix(-1800, 0, 0), fix(1800, 0, 600), fix(5000, 0, 1200)]);
  assert.deepEqual([t.legs.length, t.gaps, t.estimated], [2, 1, 0]);
  assert.match(trackNote(t)!, /not known/);
  // the way round is there, but 3 minutes and the slack are not enough for 25 km
  const far = world((x, y) => (Math.abs(x) < 300 && y > -12_000 ? 40 : 0));
  assert.equal(wayByWater(fix(-10_000, 0, 0), fix(10_000, 0, 180), far), "none");
});

test("a river or a lake up in the country is water; a berth's own pixel of quay is no land", () => {
  const river = world((_x, y) => (Math.abs(y) > 250 ? 160 : 0), 120);
  assert.equal(crossesLand(fix(-3000, 0, 0), fix(3000, 0, 600), river), false);
  const quay = world((x, y) => (Math.hypot(x, y) < 90 ? 6 : 0));
  assert.equal(crossesLand(fix(0, 0, 0), fix(4000, 0, 600), quay), false);
  assert.equal(crossesLand(fix(-3000, 0, 0), fix(3000, 0, 600), quay), true, "but a skerry on the way is");
});

test("silent for long: an estimate, unless it lay still", () => {
  const b = new ShipTrackBuilder(world(() => 0));
  assert.deepEqual(b.build([fix(0, 0, 0), fix(30_000, 0, 5 * 3600)]).legs.map((l) => l.estimated), [true]);
  assert.deepEqual(b.build([fix(0, 0, 0), fix(300, 0, 5 * 3600)]).legs.map((l) => l.estimated), [false]);
});

test("ground still on its way: what is known is drawn, the rest comes with it; if it never comes, a straight thin line", () => {
  let here = false;
  const g: Ground = (lon) => (lon < 10 || here ? 0 : null);
  const b = new ShipTrackBuilder(g), f = [fix(-8000, 0, 0), fix(-4000, 0, 600), fix(4000, 0, 1200)];
  let t = b.build(f);
  assert.deepEqual([t.legs.length, t.waiting], [1, 1]);
  t = b.build(f, true);
  assert.deepEqual(t.legs.map((l) => l.estimated), [false, true]);
  assert.equal(t.estimated, 0, "it is not called the way by water: nobody looked");
  here = true;
  t = b.build(f);
  assert.deepEqual([t.legs.length, t.waiting, t.estimated], [1, 0, 0]);
});

test("over the date line the line goes on", () => {
  const t = new ShipTrackBuilder(() => 0).build([{ t: 0, lo: 179.98, la: 10 }, { t: 600, lo: -179.99, la: 10 }, { t: 1200, lo: -179.96, la: 10 }]);
  assert.deepEqual(t.legs[0].coords.map((c) => +c[0].toFixed(2)), [179.98, 180.01, 180.04]);
});

test("a new place asks for its own stretch only", () => {
  let asks = 0;
  const b = new ShipTrackBuilder(() => { asks++; return 0; }), f = Array.from({ length: 300 }, (_, i) => fix(i * 3700, 0, i * 600));
  b.build(f);
  const first = asks; asks = 0;
  b.build([...f, fix(300 * 3700, 0, 300 * 600)]);
  assert.ok(asks < first / 100, `${asks} of ${first}`);
});

test("two ships can send one number: the live place joins only when this ship can be there", () => {
  assert.equal(reachable(fix(0, 0, 0), fix(6000, 0, 600)), true);
  assert.equal(reachable(fix(0, 0, 0), fix(900_000, 0, 600)), false);
});
