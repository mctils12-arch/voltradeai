// Which tiles get arrows, the horizon, and the drawing contract. Run: npx tsx --test client/src/lib/weather/windFlow.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameProjection } from "../glElev.ts";
import { FLOW_SEGS } from "./field.ts";
import { FLOW_FRAG, FLOW_MAX_LEVEL, FLOW_VERT, flowLevel, horizonSide, maxFeatures, visibleTiles, vramBudget } from "./windFlow.ts";

/** a flat, untilted camera over (cx, cy) that shows `span` of the world's width */
function flatView(cx: number, cy: number, span: number): FrameProjection {
  const s = 2 / span, m = new Float32Array(16);
  m[0] = s; m[5] = -s; m[10] = 1; m[12] = -cx * s; m[13] = cy * s; m[15] = 1;
  const fp = new FrameProjection();
  fp.main.set(m); fp.valid = true;
  return fp;
}
const NO_PLANE = [0, 0, 0, 0];

test("the tiles on screen, nearest the centre first, and no others", () => {
  const seen = visibleTiles({ fp: flatView(0.5, 0.5, 0.1), plane: NO_PLANE, centerX: 0.5, centerY: 0.5, level: 5, globe: false });
  assert.ok(seen.length >= 16 && seen.length <= 40, `${seen.length}`);
  for (const t of seen) assert.ok(Math.abs((t.x + 0.5) / 32 - 0.5) < 0.05 + 1 / 32 && Math.abs((t.y + 0.5) / 32 - 0.5) < 0.05 + 1 / 32);
  assert.deepEqual([seen[0].x, seen[0].y], [16, 16]);
  assert.ok(seen.every((t) => t.far === 1), "looking straight down, everything is as near as the centre");
});

test("a flat map keeps going past the date line: tiles outside 0..2^z are the next copy of the world", () => {
  const seen = visibleTiles({ fp: flatView(0.999, 0.4, 0.2), plane: NO_PLANE, centerX: 0.999, centerY: 0.4, level: 4, globe: false });
  assert.ok(seen.some((t) => t.x >= 16) && seen.some((t) => t.x < 16));
  const cap = visibleTiles({ fp: flatView(0.5, 0.5, 1), plane: NO_PLANE, centerX: 0.5, centerY: 0.5, level: 5, globe: false });
  assert.equal(cap.length, 40, "never more than the cap");
});

test("the horizon reads the same at every distance from the globe", () => {
  // looking at lon 0, lat 0: that point is +z in MapLibre's globe frame
  const near = [0, 0, 1, -0.99], far = [0, 0, 1, -0.3];
  for (const plane of [near, far]) {
    assert.ok(Math.abs(horizonSide(0.5, 0.5, plane) - 1) < 1e-6, "1 straight below the camera");
    assert.ok(horizonSide(0, 0.5, plane) < 0, "the far side is behind it");
  }
  assert.equal(horizonSide(0.2, 0.2, NO_PLANE), 1, "a flat map has no horizon");
});

test("levels follow the zoom and stop where the field has nothing more to say", () => {
  assert.equal(flowLevel(-1), 0);
  assert.equal(flowLevel(4.4), 4);
  assert.equal(flowLevel(4.6), 5);
  assert.equal(flowLevel(20), FLOW_MAX_LEVEL);
});

test("hard caps cover the worst case", () => {
  assert.ok(maxFeatures >= 40 * 13 * 13, "every tile full");
  assert.ok((maxFeatures * FLOW_SEGS * 44) / 1e6 <= vramBudget, "and it fits the memory cap");
});

test("the shader lies on MapLibre's own projection, globe and flat, and never draws behind the camera", () => {
  const v = FLOW_VERT("// prelude", "#define GLOBE");
  assert.ok(v.startsWith("#version 300 es\n// prelude\n#define GLOBE"));
  assert.match(v, /vtProject3D\(A, a_ele\)/);
  assert.match(v, /u_projection_clipping_plane/);
  assert.match(v, /cA\.w <= 0\.0 \|\| cB\.w <= 0\.0/);
  assert.match(FLOW_FRAG, /^#version 300 es/);
});
