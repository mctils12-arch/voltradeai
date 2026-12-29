import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { VT_HAZE_GLSL, farWidth, hazeOf, hazeShare } from "./haze.ts";
import { GLOBE_LIMB_SKY } from "./globeAtmosphere.ts";
import { terrainSky } from "./terrainLook.ts";
import { FT_FRAG_SRC, FT_VERT_SRC } from "./air/flightTrackLayer.ts";
import { PC_FRAG_SRC, PC_VERT_SRC } from "./air/planCurtainLayer.ts";

const map = (o: { pitch?: number; terrain?: boolean } = {}) => ({
  getTerrain: () => (o.terrain === false ? null : {}), getPitch: () => o.pitch ?? 75, getSky: () => terrainSky(GLOBE_LIMB_SKY, true),
  transform: { cameraToCenterDistance: 1350, elevation: 200, pixelsPerMeter: 0.02, farZ: 20_000 },
});

test("a far trail takes the ground's haze: only where the ground has it, more with distance, none beside the camera", () => {
  const h = hazeOf(map(), 0)!;
  assert.ok(h.near > 1350 && h.far === 20_000 && h.strength === 1);
  assert.equal(hazeShare(h, 1200), 0);
  assert.equal(hazeShare(h, 1500), 0, "the middle of the view stays clear");
  const at = [2500, 4000, 8000, 20_000].map((w) => hazeShare(h, w));
  assert.ok(at.every((v, i) => i === 0 || v > at[i - 1]) && Math.abs(at[3] - 1) < 1e-9, String(at));
  assert.equal(hazeOf(map({ pitch: 60 }), 0), null, "as MapLibre: from 60 degrees of tilt on");
  assert.equal(hazeOf(map({ pitch: 65 }), 0)!.strength, 0.5);
  assert.equal(hazeOf(map({ terrain: false }), 0), null, "a flat map has no haze");
  assert.equal(hazeOf(map(), 0.4), null, "nor has the globe");
  assert.equal(farWidth(map(), 0), 1350);
  assert.equal(farWidth(map(), 1), 0);
});

test("the sum is still MapLibre's own", () => {
  const theirs = readFileSync(new URL("../../../node_modules/maplibre-gl/src/shaders/glsl/terrain.fragment.glsl", import.meta.url), "utf8").replace(/\s+/g, "");
  assert.ok(theirs.includes("max(v_fog_depth-u_fog_ground_blend,0.0)/(1.0-u_fog_ground_blend)") && theirs.includes("pow(factor_fog,2.0)*u_fog_ground_blend_opacity"), "MapLibre changed its haze: follow it in haze.ts");
  assert.match(VT_HAZE_GLSL, /share = k \* k \* u_haze\.w/);
});

test("the flown track and the filed plan both wear it, and thin out with distance", () => {
  for (const f of [FT_FRAG_SRC, PC_FRAG_SRC]) { assert.match(f, /precision highp float/); assert.match(f, /o = vtHaze\(v_color\)/); }
  for (const v of [FT_VERT_SRC("", ""), PC_VERT_SRC("", "")]) assert.match(v, /if \(u_farW > 0\.0\) widthPx \*= clamp\(u_farW \/ max\(self\.w, 1e-9\), 0\.5, 1\.0\)/);
});
