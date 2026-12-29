import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ShipTrail, endPiece, TRAIL_LINE_LAYER, TRAIL_LAYERS, TRAIL_END_LAYER, type TrailDrawing } from "./shipTrail.ts";

const at = (i: number) => ({ lon: 10 + i * 0.03, lat: 60 }), saved = (n: number) => Array.from({ length: n }, (_, i) => ({ t: 1000 + i * 600, lo: at(i).lon, la: 60 }));
function rig(ground: () => number | null = () => 0) {
  const drawn: TrailDrawing[] = [], due: Array<{ fn: () => void; ms: number } | null> = [];
  const trail = new ShipTrail({ ground, draw: (d) => drawn.push(d), later: (fn, ms) => due.push({ fn, ms }) - 1, cancel: (h) => { due[h as number] = null; } });
  const run = () => { const i = due.findIndex(Boolean); if (i < 0) return null; const d = due[i]!; due[i] = null; d.fn(); return d.ms; };
  /** the last piece, up to the ship where it is drawn */
  const piece = (ship: { lon: number; lat: number }) => { const f = trail.end(ship).features.find((x) => x.geometry.type === "LineString"); return f ? f.geometry.coordinates as [number, number][] : undefined; };
  return { trail, drawn, run, last: () => drawn[drawn.length - 1], ends: (ship = drawn[drawn.length - 1].ship!) => { const c = piece(ship); return c?.[c.length - 1]; }, piece };
}

test("the ring is there at once, and the line ends at the ship, not at its last saved place", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900);
  assert.deepEqual([r.last().ship, r.last().data.features.length], [at(3.4), 0]);
  r.trail.track("1", saved(4));
  assert.deepEqual(r.ends(), [at(3.4).lon, 60]);
  assert.equal(r.last().lastT, null, "the first live place can be minutes old: it says nothing of its age");
});

test("each report takes the line along at once; one that lies still draws nothing", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900); r.trail.track("1", saved(4));
  const n = r.drawn.length;
  assert.equal(r.trail.heard("1", at(3.4), 2920), false);
  assert.equal(r.trail.heard("1", at(3.45), 2940), true);
  assert.equal(r.drawn.length, n + 1);
  assert.deepEqual([r.ends(), r.last().lastT], [[at(3.45).lon, 60], 2940]);
  // the archive has caught up: its places take over, none twice (the last of the five is in the piece that ends at the ship)
  r.trail.track("1", [...saved(4), { t: 2950, lo: at(3.45).lon, la: 60 }]);
  assert.equal(r.last().data.features[0].geometry.coordinates.length, 4);
  assert.deepEqual(r.piece(at(3.5)), [[at(3).lon, 60], [at(3.45).lon, 60], [at(3.5).lon, 60]]);
});

test("another ship's number, another card: neither touches this one", () => {
  const r = rig();
  r.trail.open("1", at(3), 2900); r.trail.track("1", saved(4));
  const n = r.drawn.length;
  r.trail.track("2", saved(9)); r.trail.heard("2", at(9), 3000);
  assert.equal(r.drawn.length, n);
  r.trail.heard("1", { lon: -70, lat: 20 }, 2960); r.run();
  assert.equal(r.piece({ lon: -70, lat: 20 }), undefined, "a second transmitter far away is not joined on");
  r.trail.open("2", at(1), 3000);
  assert.equal(r.last().data.features.length, 0, "the first ship's track does not stay under the second");
});

test("while the ground is on its way it asks again, and gives up after a while", () => {
  const r = rig(() => null);
  r.trail.open("1", at(3), 2900); r.trail.track("1", saved(4));
  assert.equal(r.last().data.features.length, 0);
  let n = 0; while (r.run() != null && n < 200) n++;
  assert.ok(n > 10 && n < 60, String(n));
  assert.equal(r.last().data.features[0].properties.est, true);
  r.trail.track("1", saved(4)); r.trail.close();
  assert.equal(r.run(), null, "a closed card asks for nothing");
});

test("RATCHET: the line is a full one: dashes blend at every zoom level, which flickered", () => {
  assert.doesNotMatch(JSON.stringify(TRAIL_LINE_LAYER), /dash/);
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
  assert.doesNotMatch(page, /id: "trail-line"/);
  assert.match(page, /for \(const l of TRAIL_LAYERS\) if \(map\.getLayer\(l\)\) map\.removeLayer\(l\);/);
  assert.deepEqual([...TRAIL_LAYERS], ["trail-line", "trail-end", "trail-ship"]);
});

// WITH THE SHIPS THAT SAIL ON (lib/vesselMotion): the ship is drawn where it is now, not at its last report
test("the line ends exactly at the ship as drawn: past its report, or still on the way to it", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900); r.trail.track("1", saved(4)); r.trail.heard("1", at(3.6), 2960);
  const line = r.last().data.features[0].geometry.coordinates;
  assert.deepEqual(line[line.length - 1], [at(3.4).lon, 60], "the long line stops one place short");
  assert.deepEqual(r.piece(at(3.9)), [[at(3.4).lon, 60], [at(3.6).lon, 60], [at(3.9).lon, 60]]);
  assert.deepEqual(r.piece(at(3.5)), [[at(3.4).lon, 60], [at(3.5).lon, 60]], "nothing sticks out ahead of the ship");
  const n = r.drawn.length; for (let i = 0; i < 50; i++) r.trail.end(at(3.6 + i / 100));
  assert.equal(r.drawn.length, n, "a sailing ship does not redraw the long line");
});

test("carried on through a gap, the last piece is drawn as an estimate; the ring is always there", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900); r.trail.track("1", saved(4));
  const [line, ring] = r.trail.end(at(3.8), true).features;
  assert.deepEqual([line.properties, ring.geometry], [{ other: false, est: true }, { type: "Point", coordinates: [at(3.8).lon, 60] }]);
  r.trail.open("2", null, 3000);
  assert.deepEqual(r.trail.end(at(1)).features.map((f) => f.geometry.type), ["Point"], "no track yet: the ring alone");
  assert.equal(TRAIL_END_LAYER.source, "trail-ship");
});

test("the last piece over the date line goes on, not back round the world", () => {
  const r = rig();
  r.trail.open("1", { lon: 179.99, lat: 10 }, 2900); r.trail.heard("1", { lon: -179.99, lat: 10 }, 3100);
  const c = r.piece({ lon: -179.98, lat: 10 })!;
  for (let i = 1; i < c.length; i++) assert.ok(Math.abs(c[i][0] - c[i - 1][0]) < 1, JSON.stringify(c));
  assert.deepEqual(endPiece([10, 60], [10, 60.01], [10, 60.02]), [[10, 60], [10, 60.01], [10, 60.02]]);
});
