// Run: npx tsx --test client/src/lib/orbital/starLayer.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as AstronomyNS from "astronomy-engine";
import { skyToGlobe, starOnGlobe } from "../celestial/starSky";
import { decodeStarAsset, raDecToUnitEq, type StarCatalog } from "../celestial/starCatalog";
import { StarLayer, starUniforms, STAR_VERT } from "./starLayer";
import { installGlobeCenterElevation, setGlobeCenterElevationActive } from "./globeCenterElevation";
import { orbitPose } from "./craftPose";
import { GlobeTransform, LngLat } from "./mapTransformForTests";

const Astronomy = ((AstronomyNS as { default?: unknown }).default ?? AstronomyNS) as typeof AstronomyNS;
const WHEN = Date.UTC(2026, 11, 27, 22, 0, 0);
const deg = (a: number[], b: number[]) => Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])) * 180 / Math.PI;

test("the sky stands where astronomy-engine puts it, at any date", () => {
  for (const ms of [WHEN, Date.UTC(2000, 0, 1, 12), Date.UTC(2040, 5, 1, 3)]) {
    const m = skyToGlobe(ms), t = Astronomy.MakeTime(new Date(ms)), rot = Astronomy.Rotation_EQJ_EQD(t), g = Astronomy.SiderealTime(t) * 15 * Math.PI / 180;
    for (const [ra, dec] of [[101.287, -16.716], [37.95, 89.264], [279.23, 38.78], [201.3, -11.16]]) {
      const d = raDecToUnitEq(ra, dec), e = Astronomy.RotateVector(rot, new Astronomy.Vector(d.x, d.y, d.z, t));
      const lonX = Math.cos(g) * e.x + Math.sin(g) * e.y, lonY = Math.cos(g) * e.y - Math.sin(g) * e.x;
      const off = deg(starOnGlobe(m, [d.x, d.y, d.z]), [lonY, e.z, lonX]);
      assert.ok(off < 0.02, `${ra},${dec} at ${new Date(ms).toISOString()}: ${off} deg out`);
    }
  }
});

const scene = (tilt: number, bearing = 0) => {
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 180, renderWorldCopies: false });
  tr.resize(1200, 800); installGlobeCenterElevation(tr); setGlobeCenterElevationActive(true);
  const p = orbitPose({ lonDeg: -80, latDeg: 35, altKm: 420 }, 300, bearing, tilt, { heightPx: 800, fovDeg: tr.fov });
  tr.setCenter(new LngLat(p.lng, p.lat)); tr.setZoom(p.zoom); tr.setElevation(p.elevM); tr.setBearing(p.bearing); tr.setPitch(p.pitch);
  return tr;
};

test("a star overhead is in the middle of the view from below, and behind the Earth from above", () => {
  try {
    // the direction straight up from 80 W 35 N, taken back into the sky
    const m = skyToGlobe(WHEN), lo = -80 * Math.PI / 180, la = 35 * Math.PI / 180;
    const up = [Math.sin(lo) * Math.cos(la), Math.sin(la), Math.cos(lo) * Math.cos(la)];
    const star = [0, 1, 2].map((i) => m[i * 3] * up[0] + m[i * 3 + 1] * up[1] + m[i * 3 + 2] * up[2]);
    const at = (tilt: number) => {
      const u = starUniforms(scene(tilt), WHEN)!, c = [0, 1, 3].map((r) => u.matrix[r] * star[0] + u.matrix[4 + r] * star[1] + u.matrix[8 + r] * star[2]);
      const along = u.camera[0] * star[0] + u.camera[1] * star[1] + u.camera[2] * star[2];
      return { x: c[0] / c[2], y: c[1] / c[2], w: c[2], along };
    };
    const below = at(180); assert.ok(below.w > 0 && Math.hypot(below.x, below.y) < 1e-4 && below.along > 0, JSON.stringify(below));
    assert.ok(at(0).w < 0, "looking down it is behind us");
    const tipped = at(170); assert.ok(tipped.w > 0 && tipped.y > 0.1, "tipped toward the horizon, overhead is up the screen");
  } finally { setGlobeCenterElevationActive(false); }
});

test("the shader hides what the Earth covers", () => assert.ok(/along >= 0\.0 \? 1\.0 : smoothstep\(1\.0, 1\.014, miss\)/.test(STAR_VERT)));

test("nothing is fetched, drawn or repainted off a lock; the catalog comes once, at the first", async () => {
  const cat: StarCatalog = decodeStarAsset(new Uint8Array(readFileSync(new URL("../../../public/space/bsc5.bin", import.meta.url))).buffer);
  assert.equal(cat.count, 9096);
  let loads = 0, paints = 0, draws = 0, now = 0;
  const gl = new Proxy({ drawArrays: (_m: number, _f: number, n: number) => { draws++; assert.equal(n, 9096); }, getShaderParameter: () => true, getProgramParameter: () => true, drawingBufferHeight: 800 } as Record<string, unknown>,
    { get: (t, k: string) => (k in t ? t[k] : /^[A-Z_]+$/.test(k) ? 1 : () => 1) }) as unknown as WebGL2RenderingContext;
  const l = new StarLayer("s", { now: () => now, time: () => WHEN, load: async () => { loads++; return cat; }, wanted: () => true });
  const map = { triggerRepaint: () => { paints++; }, transform: scene(120), getCanvas: () => ({ clientHeight: 800 }) };
  l.onAdd(map as never, gl);
  const frame = () => { now += 16; l.render(gl, {} as never); };
  for (let i = 0; i < 5; i++) frame();
  assert.deepEqual([loads, paints, draws], [0, 0, 0]);
  l.setShown(true); await new Promise((r) => setTimeout(r)); for (let i = 0; i < 60; i++) frame();
  assert.equal(loads, 1); assert.ok(draws > 50);
  const p = paints; frame(); assert.equal(paints, p, "once faded in it asks for no frames of its own");
  l.setShown(false); for (let i = 0; i < 60; i++) frame();
  const d = draws, q = paints; frame(); assert.deepEqual([draws, paints], [d, q], "faded out and silent");
  l.setShown(true); assert.equal(loads, 1);
  setGlobeCenterElevationActive(false);
});
