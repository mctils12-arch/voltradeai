import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameProjection, mercatorZFromAltitude } from "../glElev.js";
import { craftBox, type CraftItem } from "./craftField.js";
import { satCorners } from "./satMesh.js";
import { SmoothPass, boundsBox, smoothBox } from "./smoothPass.js";
import type { CraftMesh } from "./vtm2.js";

test("the smoothed box is whole pixels, inside the view, or nothing when the craft is off screen", () => {
  assert.deepEqual(smoothBox(500, 300, 100.4, 1000, 600), { x: 399, y: 199, w: 202, h: 202 });
  assert.deepEqual(smoothBox(10, 590, 100, 1000, 600), { x: 0, y: 490, w: 110, h: 110 });
  assert.equal(smoothBox(-200, 300, 100, 1000, 600), null);
  assert.deepEqual(smoothBox(500, 300, 5000, 1000, 600), { x: 0, y: 0, w: 1000, h: 600 });
});

test("off screen, or on a machine already behind, the craft is painted straight to the map", () => {
  const gl = {} as WebGL2RenderingContext; let n = 0; // the fake has no calls: using one throws
  new SmoothPass().draw(gl, null, 0, () => {}, () => { n++; });
  const g = globalThis as { __vtDeviceTier?: unknown }, was = g.__vtDeviceTier;
  g.__vtDeviceTier = { tier: "minimal" };
  try { new SmoothPass().draw(gl, { x: 0, y: 0, w: 9, h: 9 }, 0, () => {}, () => { n++; }); } finally { g.__vtDeviceTier = was; }
  assert.equal(n, 2);
});

test("the box around projected points has room for rounding and stays inside the view", () => {
  assert.deepEqual(boundsBox([100, 50, 300, 90, 200, 70], 1000, 600), { x: 92, y: 42, w: 216, h: 56 });
  assert.equal(boundsBox([-90, 50, -30, 90], 1000, 600), null);
  assert.deepEqual(boundsBox([-90, -50, 3000, 900], 1000, 600), { x: 0, y: 0, w: 1000, h: 600 });
});

// looking straight down on a flat map, 1 m = 10 px, middle of a 1000 x 800 view
const lat = 0.5, down = (h: number) => {
  const f = new FrameProjection(), k = mercatorZFromAltitude(1, lat), M = new Float64Array(16), far = 1e4; // camera far above: next to no perspective
  M[0] = 10 / 500 / k; M[5] = -10 / 400 / k; M[11] = -1 / k / far; M[15] = 1; M[12] = -0.5 * M[0]; M[13] = -lat * M[5]; void h;
  f.main.set(M); f.fallback.set(M); f.t = 0; f.valid = true; return f;
};
const mesh = { bboxMin: [-6, -10, -1], bboxMax: [6, 10, 3], solidMin: [-6, -10, -1], solidMax: [6, 10, 3], lengthM: 20, groundM: 2 } as unknown as CraftMesh;
const item = (o: Partial<CraftItem> = {}): CraftItem => ({ model: "x", mercX: 0.5, mercY: lat, altM: 0, headingDeg: 0, climb: 0, velX: 0, velY: 0, ground: false, scaleX: 1, scaleY: 1, floorPx: 0, band: -1, hi: true, ...o });
const view = { w: 1000, h: 800, ratio: 1, altScale: 1, light: [0.6, 0, 0.8] };

test("one craft's box is its own outline, whichever way it points, and the square around it is no longer paid for", () => {
  const a = craftBox(item(), mesh, down(0), view), b = craftBox(item({ headingDeg: 90 }), mesh, down(0), view);
  assert.ok(a && a !== "off" && b && b !== "off");
  assert.ok(Math.abs(a.w - (120 + 16)) <= 3 && Math.abs(a.h - (200 + 16)) <= 3, JSON.stringify(a));
  assert.ok(Math.abs(b.w - (200 + 16)) <= 3 && Math.abs(b.h - (120 + 16)) <= 3, JSON.stringify(b));
  const big = craftBox(item({ floorPx: 400 }), mesh, down(0), view); // never smaller than its floor size
  assert.ok(big && big !== "off" && Math.abs(big.h - (400 + 24)) <= 4, JSON.stringify(big));
});

test("on the ground the box also holds the shadow; off screen there is none to draw", () => {
  const air = craftBox(item(), mesh, down(0), view), g = craftBox(item({ ground: true }), mesh, down(0), view);
  assert.ok(air && air !== "off" && g && g !== "off");
  assert.ok(g.x < air.x - 20 && g.w > air.w + 20, "the sun is in the east, so the shadow falls west");
  assert.equal(craftBox(item({ mercX: 0.6 }), mesh, down(0), view), "off");
});

test("a satellite's box follows the attitude it is drawn in", () => {
  const m = { bboxMin: [-10, -1, -1], bboxMax: [10, 1, 1] } as const, up = satCorners(m as never, [1, 0, 0, 0, 1, 0, 0, 0, 1], 200), on = satCorners(m as never, [0, 1, 0, -1, 0, 0, 0, 0, 1], 200);
  const ext = (p: number[], k: number) => Math.max(...p.filter((_, i) => i % 2 === k)) - Math.min(...p.filter((_, i) => i % 2 === k));
  assert.deepEqual([ext(up, 0), ext(up, 1), ext(on, 0), ext(on, 1)].map(Math.round), [200, 20, 20, 200]);
});
