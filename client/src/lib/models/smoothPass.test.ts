import { test } from "node:test";
import assert from "node:assert/strict";
import { SmoothPass, smoothBox } from "./smoothPass.js";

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
