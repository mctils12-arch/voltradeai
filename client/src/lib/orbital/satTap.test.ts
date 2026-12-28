// Run: npx tsx --test client/src/lib/orbital/satTap.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { byEdge, MARK_RADIUS_PX, MINI_RADIUS_PX, satellitesNear } from "./satTap.js";
import { decide, type Candidate } from "../tapPick.js";
import { SAT_STRIDE, lonLatToMercator } from "./satBuffer.js";
import type { SatLayer } from "./satLayer.js";
import type { GpRecord } from "./tle.js";

const W = 1000, H = 800;
/** mercator x,y straight to the screen: enough to place satellites at known pixels */
const at = (px: number, py: number) => [px / W, py / H, 800_000, 0, 0, 0, 0, 0].slice(0, SAT_STRIDE);
const scene = (...sats: number[][]) => ({
  getPositions: () => new Float32Array(sats.flat()), getStride: () => SAT_STRIDE, getGlobalOpacity: () => 1, getTickTime: () => null, getTimeScale: () => 1,
  getGlobeProjection: () => null, getGlobeCamera: () => null, getMercatorProjection: () => [2, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0, -1, 1, 0, 1],
}) as unknown as SatLayer;
const map = { getCanvas: () => ({ clientWidth: W, clientHeight: H }) } as never;
const recs = ["A", "B", "C"].map((name, i) => ({ name, noradId: i + 1 })) as unknown as GpRecord[];
const near = (s: SatLayer, x: number, y: number, focus = -1, focusRadius = 0) =>
  satellitesNear(s, recs, map, { x, y }, 11, 6, (g) => g.name ?? "", { focus, focusRadius, radiusOf: (i) => (i === 1 ? MINI_RADIUS_PX : MARK_RADIUS_PX) });
const bay: Candidate = { kind: "point", layerId: "places", dist: 2, moving: false, key: "bay", label: "Ensenada de Cazones", layer: "Places", height: 0 };
const asCandidates = (h: ReturnType<typeof near>): Candidate[] => h.map((s) => ({ kind: "own", layerId: "orbital_sats", dist: s.dist, moving: true, key: `s${s.index}`, label: s.label, layer: "Satellites", index: s.index, height: s.height }));

test("a tap on the wing of the followed satellite is a tap on it, not on the bay below", () => {
  const s = scene(at(500, 400), at(900, 100), at(100, 700));
  const hit = near(s, 620, 410, 0, 150);
  assert.deepEqual([hit[0]?.label, hit[0]?.dist], ["A", 0]);
  const pick = decide([...asCandidates(hit), bay], false, 2_000_000);
  assert.equal(pick?.kind === "own" && pick.label, "A");
  // before: only the middle counted, so the bay took it
  const middle = decide([bay], false, 2_000_000);
  assert.equal(middle?.kind === "point" && middle.label, "Ensenada de Cazones");
});

test("off its picture the map is free again", () => {
  const s = scene(at(500, 400), at(900, 100), at(100, 700));
  assert.deepEqual(near(s, 700, 400, 0, 150), []);
});

test("small forms and plain marks count to their edge, the nearest first", () => {
  const s = scene(at(500, 400), at(540, 400), at(100, 700));
  assert.deepEqual(near(s, 514, 400).map((h) => [h.label, Math.round(h.dist)]), [["B", 0], ["A", 10]]);
  assert.deepEqual(near(s, 484, 400).map((h) => h.label), [], "16 px from a plain mark is past its edge and the reach");
  assert.deepEqual(near(s, 487, 400).map((h) => h.label), ["A"], "13 px used to be a miss");
});

test("byEdge keeps only what is within reach", () => {
  assert.deepEqual(byEdge([{ index: 0, dist: 30, label: "far" }, { index: 1, dist: 8, label: "near" }], 11, () => 4).map((h) => h.label), ["near"]);
  assert.ok(lonLatToMercator(0, 0).x === 0.5);
});
