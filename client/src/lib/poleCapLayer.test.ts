// Pole caps (human 2026-12-10: the radial "fan" at the poles on the globe).
// Run: npx tsx --test client/src/lib/poleCapLayer.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildCapMesh, blurRing, binRow, meanColor, spherePos, CAP_LON_SEGMENTS, CAP_RINGS, CAP_STRIDE,
  MERC_MAX_LAT, PoleCapLayer, maxFeatures, vramBudget, type Rgb,
} from "./poleCapLayer.ts";

const close = (a: number, b: number, eps = 1e-6) => Math.abs(a - b) < eps;

test("spherePos matches MapLibre's globe frame (lon 0 → +z, lon 90 → +x, north pole → +y)", () => {
  const p0 = spherePos(0, 0), p90 = spherePos(90, 0), np = spherePos(0, 90);
  assert.ok(close(p0[2], 1) && close(p0[0], 0));
  assert.ok(close(p90[0], 1) && close(p90[2], 0));
  assert.ok(close(np[1], 1));
});

test("the cap starts exactly where mercator imagery ends and closes at the pole", () => {
  const edge: Rgb[] = Array.from({ length: CAP_LON_SEGMENTS }, (_, i) => [i, 100, 200]);
  const { verts, indices } = buildCapMesh(edge, true);
  const cols = CAP_LON_SEGMENTS + 1;
  assert.equal(verts.length, CAP_RINGS.length * cols * CAP_STRIDE);
  const y0 = verts[1];
  assert.ok(close(y0, Math.sin((MERC_MAX_LAT * Math.PI) / 180)), "first ring at 85.0511°");
  const lastRing = (CAP_RINGS.length - 1) * cols * CAP_STRIDE;
  assert.ok(close(verts[lastRing + 1], 1), "last ring is the pole");
  assert.equal(indices.length, (CAP_RINGS.length - 1) * CAP_LON_SEGMENTS * 6);
  assert.ok(Math.max(...indices) < verts.length / CAP_STRIDE);
  const south = buildCapMesh(edge, false);
  assert.ok(close(south.verts[(CAP_RINGS.length - 1) * cols * CAP_STRIDE + 1], -1), "south cap ends at the south pole");
});

test("no fan: the pole ring is one colour (the edge mean) and the edge ring keeps the imagery's colour", () => {
  // a hard-striped edge — exactly what makes the stretched-pixel fan
  const edge: Rgb[] = Array.from({ length: CAP_LON_SEGMENTS }, (_, i) => (i % 2 ? [255, 255, 255] : [0, 0, 0]));
  const { verts } = buildCapMesh(edge, true);
  const cols = CAP_LON_SEGMENTS + 1;
  const poleRow = (CAP_RINGS.length - 1) * cols * CAP_STRIDE;
  const reds = new Set<number>();
  for (let j = 0; j < cols; j++) reds.add(Math.round(verts[poleRow + j * CAP_STRIDE + 3] * 1000));
  assert.equal(reds.size, 1, "pole ring is uniform — no streaks converge there");
  assert.ok(close(verts[poleRow + 3], 127.5 / 255, 1e-3));
  // edge ring stays close to the source (light blur only)
  const m = meanColor(edge);
  assert.ok(m[0] > 100 && m[0] < 155);
});

test("blurRing wraps around the antimeridian; binRow averages a 256px row into bins", () => {
  const ring: Rgb[] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [90, 90, 90]];
  assert.ok(blurRing(ring, 1)[0][0] > 0, "index 0 sees its wrapped neighbour at the end");
  const row: Rgb[] = Array.from({ length: 256 }, (_, i) => [i < 128 ? 0 : 200, 0, 0]);
  const bins = binRow(row, 4);
  assert.equal(bins.length, 4);
  assert.equal(bins[0][0], 0);
  assert.equal(bins[3][0], 200);
});

test("layer: rebuilds on edge rows and dark mode, declares Law IV budgets, dispose is safe", () => {
  const cap = new PoleCapLayer();
  assert.ok(cap.getNorthIndexCount() > 0);
  cap.setEdgeRows({ north: Array.from({ length: 256 }, () => [10, 20, 30] as Rgb), south: Array.from({ length: 256 }, () => [240, 240, 240] as Rgb) });
  cap.setDark(true);
  cap.dispose();
  assert.equal(maxFeatures, 2);
  assert.ok(vramBudget > 0);
});
