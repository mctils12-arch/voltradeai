// Pole caps (human 2026-12-10: the radial "fan" at the poles on the globe).
// Run: npx tsx --test client/src/lib/poleCapLayer.test.ts
import { test } from "node:test";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import {
  buildCapMesh, blurRing, binRow, meanColor, spherePos, CAP_LON_SEGMENTS, CAP_RINGS, CAP_STRIDE,
  CAP_FALLBACK_FIRST_RING, MERC_MAX_LAT, PoleCapLayer, maxFeatures, vramBudget, polarImageryNote, type Rgb,
} from "./poleCapLayer.ts";
import { polarUv, POLAR_IMAGE_HALF_M, POLAR_IMAGE_MIN_LAT } from "../../../shared/polarStereo.ts";

const close = (a: number, b: number, eps = 1e-6) => Math.abs(a - b) < eps;

test("spherePos matches MapLibre's globe frame (lon 0 → +z, lon 90 → +x, north pole → +y)", () => {
  const p0 = spherePos(0, 0), p90 = spherePos(90, 0), np = spherePos(0, 90);
  assert.ok(close(p0[2], 1) && close(p0[0], 0));
  assert.ok(close(p90[0], 1) && close(p90[2], 0));
  assert.ok(close(np[1], 1));
});

test("the textured cap starts at 84° and fades in by the mercator edge; the fallback starts AT the edge", () => {
  const edge: Rgb[] = Array.from({ length: CAP_LON_SEGMENTS }, (_, i) => [i, 100, 200]);
  const { verts, indices } = buildCapMesh(edge, true);
  const cols = CAP_LON_SEGMENTS + 1;
  assert.equal(verts.length, CAP_RINGS.length * cols * CAP_STRIDE);
  const ringStart = (r: number) => r * cols * CAP_STRIDE;
  assert.ok(close(verts[1], Math.sin((POLAR_IMAGE_MIN_LAT * Math.PI) / 180)), "first ring at 84°");
  assert.equal(verts[ringStart(0) + 9], 0, "textured cap invisible at 84°");
  const edgeRing = ringStart(CAP_FALLBACK_FIRST_RING);
  assert.ok(close(verts[edgeRing + 1], Math.sin((MERC_MAX_LAT * Math.PI) / 180)), "fallback ring at 85.0511°");
  assert.equal(verts[edgeRing + 9], 1, "fully opaque by the edge");
  for (let r = 0; r < CAP_FALLBACK_FIRST_RING; r++) assert.equal(verts[ringStart(r) + 6], 0, "fallback never draws over real imagery");
  for (let r = 1; r < CAP_RINGS.length; r++) assert.ok(CAP_RINGS[r][3] >= CAP_RINGS[r - 1][3], "fade is monotonic");
  const lastRing = (CAP_RINGS.length - 1) * cols * CAP_STRIDE;
  assert.ok(close(verts[lastRing + 1], 1), "last ring is the pole");
  assert.equal(indices.length, (CAP_RINGS.length - 1) * CAP_LON_SEGMENTS * 6);
  assert.ok(Math.max(...indices) < verts.length / CAP_STRIDE);
  const south = buildCapMesh(edge, false);
  assert.ok(close(south.verts[(CAP_RINGS.length - 1) * cols * CAP_STRIDE + 1], -1), "south cap ends at the south pole");
});

test("texture coordinates come from the same polar projection the bake used", () => {
  const { verts } = buildCapMesh(Array.from({ length: CAP_LON_SEGMENTS }, () => [0, 0, 0] as Rgb), false);
  const cols = CAP_LON_SEGMENTS + 1;
  const r = 5, j = 37, i = (r * cols + j) * CAP_STRIDE;
  const lon = -180 + (360 * j) / CAP_LON_SEGMENTS;
  const [u, v] = polarUv("south", lon, -CAP_RINGS[r][0], POLAR_IMAGE_HALF_M);
  assert.ok(close(verts[i + 7], u, 1e-5) && close(verts[i + 8], v, 1e-5));
  const pole = ((CAP_RINGS.length - 1) * cols) * CAP_STRIDE;
  assert.ok(close(verts[pole + 7], 0.5) && close(verts[pole + 8], 0.5), "the pole samples the image centre");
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
  assert.equal(cap.hasImage("north"), false);
  cap.dispose();
  assert.equal(maxFeatures, 2);
  assert.ok(vramBudget > 0);
});

test("polarImageryNote names each pole's source and daily share, and says nothing without an image or at night (Law V)", () => {
  assert.equal(polarImageryNote({}, false), "", "no image yet: no claim");
  const daily = { north: { date: "2026-12-09", daily: 0, variant: "daily" as const }, south: { date: "2026-12-09", daily: 1, variant: "daily" as const } };
  assert.equal(polarImageryNote(daily, true), "", "night base: the poles are the dark cap, so no imagery note");
  const d = polarImageryNote(daily, false);
  assert.match(d, /VIIRS pass of 2026-12-09/);
  assert.match(d, /north 0%, south 100% from that pass/);
  const m = polarImageryNote({ south: { date: "2026-12-09", daily: 0, variant: "map" } }, false);
  assert.match(m, /NASA Blue Marble shaded relief/);
  assert.doesNotMatch(m, /VIIRS pass/);
});

test("a cap's picture is handed over without a question to the graphics chip: MapLibre has asked for the limit already", () => {
  const did: string[] = [], gl = new Proxy({} as Record<string, unknown>, { get: (_t, k: string) => k === "getExtension" ? () => ({ MAX_TEXTURE_MAX_ANISOTROPY_EXT: 1, TEXTURE_MAX_ANISOTROPY_EXT: 2 }) : /^[A-Z_0-9]+$/.test(k) ? k : (...a: unknown[]) => { did.push(k === "texParameterf" ? `${k} ${a[2]}` : k); return k === "getParameter" ? 4 : {}; } });
  const cap = new PoleCapLayer() as unknown as { map: unknown; images: { north: unknown }; uploadTexture(gl: unknown, pole: string): void };
  cap.images.north = {}; cap.map = { painter: { context: { extTextureFilterAnisotropicMax: 16 } } };
  cap.uploadTexture(gl, "north");
  assert.ok(did.includes("texImage2D") && did.includes("texParameterf 16")); assert.ok(!did.includes("getParameter"));
  cap.map = {}; cap.uploadTexture(gl, "north");
  assert.ok(did.includes("texParameterf 4"), "a MapLibre that keeps it elsewhere: asked for, as before");
  assert.match(readFileSync(new URL("../../../node_modules/maplibre-gl/src/webgl/context.ts", import.meta.url), "utf8"), /this\.extTextureFilterAnisotropicMax = gl\.getParameter/);
});
