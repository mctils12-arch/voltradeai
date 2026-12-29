import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ShipTrail, TRAIL_LINE_LAYER, TRAIL_LAYERS, type TrailDrawing } from "./shipTrail.ts";

const at = (i: number) => ({ lon: 10 + i * 0.03, lat: 60 }), saved = (n: number) => Array.from({ length: n }, (_, i) => ({ t: 1000 + i * 600, lo: at(i).lon, la: 60 }));
function rig(ground: () => number | null = () => 0) {
  const drawn: TrailDrawing[] = [], due: Array<{ fn: () => void; ms: number } | null> = [];
  const trail = new ShipTrail({ ground, glideMs: 900, draw: (d) => drawn.push(d), later: (fn, ms) => due.push({ fn, ms }) - 1, cancel: (h) => { due[h as number] = null; } });
  const run = () => { const i = due.findIndex(Boolean); if (i < 0) return null; const d = due[i]!; due[i] = null; d.fn(); return d.ms; };
  return { trail, drawn, run, last: () => drawn[drawn.length - 1], ends: () => { const f = drawn[drawn.length - 1].data.features; const c = f[f.length - 1]?.geometry.coordinates; return c?.[c.length - 1]; } };
}

test("the ring is there at once, and the line ends at the ship, not at its last saved place", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900);
  assert.deepEqual([r.last().ship, r.last().data.features.length], [at(3.4), 0]);
  r.trail.track("1", saved(4));
  assert.deepEqual(r.ends(), [at(3.4).lon, 60]);
  assert.equal(r.last().lastT, null, "the first live place can be minutes old: it says nothing of its age");
});

test("each report takes the line along, after the ship has glided there; one that lies still draws nothing", () => {
  const r = rig();
  r.trail.open("1", at(3.4), 2900); r.trail.track("1", saved(4));
  const n = r.drawn.length;
  assert.equal(r.trail.heard("1", at(3.4), 2920), false);
  assert.equal(r.trail.heard("1", at(3.45), 2940), true);
  assert.equal(r.drawn.length, n, "not before the ship is there");
  assert.equal(r.run(), 900);
  assert.deepEqual([r.ends(), r.last().lastT], [[at(3.45).lon, 60], 2940]);
  // the archive has caught up: its places take over, none twice
  r.trail.track("1", [...saved(4), { t: 2950, lo: at(3.45).lon, la: 60 }]);
  assert.equal(r.last().data.features[0].geometry.coordinates.length, 5);
});

test("another ship's number, another card: neither touches this one", () => {
  const r = rig();
  r.trail.open("1", at(3), 2900); r.trail.track("1", saved(4));
  const n = r.drawn.length;
  r.trail.track("2", saved(9)); r.trail.heard("2", at(9), 3000);
  assert.equal(r.drawn.length, n);
  r.trail.heard("1", { lon: -70, lat: 20 }, 2960); r.run();
  assert.deepEqual(r.ends(), [at(3).lon, 60], "a second transmitter far away is not joined on");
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
  assert.deepEqual([...TRAIL_LAYERS], ["trail-line", "trail-ship"]);
});
