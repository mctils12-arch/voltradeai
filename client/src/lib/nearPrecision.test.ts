// A plane looked at up close holds still. Run: npx tsx --test client/src/lib/nearPrecision.test.ts
// The shader itself was also run on a software graphics chip, see research/experiments.md.
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameProjection, NearFrame, VT_NEAR_GLSL, inDoubles, projectFrameClip } from "./glElev.ts";
import { CRAFT_ANCHOR_GLSL, CRAFT_VERT_SRC } from "./models/craftField.ts";
import { planeCamera } from "./planeCamera.ts";
import { lonLatToMercator } from "./orbital/satBuffer.ts";
import { GlobeTransform, LngLat, type TestTransform } from "./orbital/mapTransformForTests.ts";

const W = 1280, H = 800, f = Math.fround, R = 6371008.8, PI = Math.PI;
type Pd = { mainMatrix: ArrayLike<number>; fallbackMatrix: ArrayLike<number> };
const tr = new GlobeTransform({}) as TestTransform & { getProjectionDataForCustomLayer(g: boolean): Pd & { projectionTransition: number }; setTransitionState(t: number, e: number): void };
tr.resize(W, H);
const JET = 250 / (111320 * Math.cos(37 * PI / 180));
/** the camera on a jet, `t` = how much of a globe the map still is */
function look(i: number, altM: number, craftZoom: number, t: number) {
  const lng = -77.5 + JET * i / 60, cam = planeCamera({ lng, lat: 37, altM, bearing: 30, pitch: 60, craftZoom, camPx: 1.5 * H });
  tr.setTransitionState(t, 0); tr.setBearing(30); tr.setPitch(60); tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat));
  const m = lonLatToMercator(lng, 37);
  const pd = tr.getProjectionDataForCustomLayer(true);
  return { pd, exact: inDoubles({ transform: tr }, pd as never), x: m.x, y: m.y };
}
const screen = (c: ArrayLike<number>, w: number) => [(c[0] / w + 1) / 2 * W, (1 - c[1] / w) / 2 * H];
const perM = (y: number) => f(f(Math.cosh(f(f(PI) * f(1 - f(2 * y))))) * f(1 / (2 * PI * R)));
/** M * v and the sum, every step in 32 bits as the chip does it */
const mul = (M: ArrayLike<number>, v: number[]) => [0, 1, 3].map((r) => f(f(f(f(f(M[r]) * v[0]) + f(f(M[4 + r]) * v[1])) + f(f(M[8 + r]) * v[2])) + f(f(M[12 + r]) * v[3])));
const add = (a: number[], b: number[]) => a.map((v, i) => f(v + b[i]));
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => f(f(v * f(1 - t)) + f(b[i] * f(t))));
function sphere(x: number, y: number): number[] {
  const l = f(f(x * f(2 * PI)) + f(PI)), p = f(f(2 * f(Math.atan(f(Math.exp(f(f(PI) - f(y * f(2 * PI)))))))) - f(PI / 2)), c = f(Math.cos(p));
  return [f(f(Math.sin(l)) * c), f(Math.sin(p)), f(f(Math.cos(l)) * c)];
}
/** a place projected whole (vtProject3D) */
function whole(pd: Pd, t: number, x: number, y: number, alt: number): number[] {
  x = f(x); y = f(y);
  const s = f(1 + f(alt / R)), g = mul(pd.mainMatrix, [...sphere(x, y).map((v) => f(v * s)), 1]);
  return mix(mul(t > 0 ? pd.fallbackMatrix : pd.mainMatrix, [x, y, f(alt * perM(y)), 1]), g, t);
}
/** vtNear3D: the way from the near point */
function near(n: NearFrame, pd: Pd, t: number, dx: number, dy: number, alt: number): number[] {
  const pick = (v: Float64Array) => [f(v[0]), f(v[1]), f(v[3])], [x, y, e0] = Array.from(n.ref, f);
  const k0 = perM(y), k = dy === 0 ? k0 : perM(f(y + dy)), de = f(alt - e0);
  const flat = add(pick(n.flat), mul(t > 0 ? pd.fallbackMatrix : pd.mainMatrix, [f(dx), f(dy), f(f(de * k) + f(e0 * f(k - k0))), 0]));
  if (t <= 0) return flat;
  const l0 = f(f(f(2 * PI) * x) + f(PI)), dl = f(f(2 * PI) * dx), p0 = f(f(PI) * f(1 - f(2 * y))), dp = f(-f(2 * PI) * dy);
  const c0 = f(1 / f(Math.cosh(p0))), c1 = f(1 / f(Math.cosh(f(p0 + dp)))), h = f(2 * f(Math.sin(f(dl / 2))));
  const dSinLat = f(f(f(Math.sinh(dp)) * c0) * c1), dCosLat = f(-2 * f(f(f(Math.sinh(f(p0 + dp / 2))) * f(Math.sinh(dp / 2))) * f(c0 * c1)));
  const step = [f(f(f(Math.cos(f(l0 + dl / 2)) * h) * c1) + f(f(Math.sin(l0)) * dCosLat)), dSinLat, f(f(f(-Math.sin(f(l0 + dl / 2)) * h) * c1) + f(f(Math.cos(l0)) * dCosLat))];
  const up = sphere(x, y), s = f(1 + f(alt / R)), u = f(de / f(R));
  return mix(flat, add(pick(n.globe), mul(pd.mainMatrix, [...step.map((v, i) => f(f(v * s) + f(up[i] * u))), 0])), t);
}

test("a jet looked at from up close: projected whole it jumps by pixels every frame, near its own point it holds still", () => {
  for (const t of [1, 0.4, 0]) for (const [alt, zoom, was] of [[10668, 17, 1.5], [10668, 20, 10], [600, 20, 10]]) {
    let old = 0, now = 0, a: number[] | null = null, b: number[] | null = null;
    for (let i = 0; i < 90; i++) {
      const { pd, exact, x, y } = look(i, alt, zoom, t), n = new NearFrame().aim(exact, t, x, y, alt), fp = new FrameProjection();
      fp.capture(exact, t);
      const c = projectFrameClip(fp, x, y, alt, new Float64Array(3)), at = screen(c, c[2]);
      const off = (q: number[]) => screen(q, q[2]).map((v, k) => v - at[k]);
      const p = off(whole(pd, t, x, y, alt)), q = off(near(n, pd, t, 0, 0, alt));
      if (a && b) { old = Math.max(old, Math.hypot(p[0] - a[0], p[1] - a[1])); now = Math.max(now, Math.hypot(q[0] - b[0], q[1] - b[1])); }
      a = p; b = q;
    }
    assert.ok(old > was, `globe ${t}, ${alt} m, close ${zoom}: it did jump, ${old.toFixed(1)} px`);
    assert.ok(now < 0.01, `globe ${t}, ${alt} m, close ${zoom}: now ${now} px`);
  }
});

test("points around the near one land where they always did: the same place, only without the rounding", () => {
  for (const t of [1, 0.4, 0]) {
    const { pd, exact, x, y } = look(0, 3000, 15, t), n = new NearFrame().aim(exact, t, x, y, 3000), fp = new FrameProjection();
    fp.capture(exact, t);
    // 40 m, 1 km and 20 km off, higher and lower
    for (const [dx, dy, alt] of [[1e-6, 1e-6, 3010], [-2.5e-5, 1e-5, 2000], [3e-4, -5e-4, 9000], [0, 0, 0]]) {
      const c = projectFrameClip(fp, x + dx, y + dy, alt, new Float64Array(3)), q = near(n, pd, t, dx, dy, alt);
      if (!(c[2] > 0)) continue;
      const p = screen(c, c[2]), s = screen(q, q[2]), far = Math.max(1, Math.hypot(p[0] - W / 2, p[1] - H / 2) / 1000);
      assert.ok(Math.hypot(p[0] - s[0], p[1] - s[1]) < 0.25 * far, `globe ${t} ${dx},${dy},${alt}: ${p} / ${s}`);
    }
  }
});

test("contract with the installed maplibre-gl: the globe's matrix comes in 32 bits, and the transform keeps it in doubles", () => {
  const { pd, exact } = look(0, 10668, 20, 0.4);
  assert.ok(pd.mainMatrix instanceof Float32Array, "else inDoubles is not needed any more");
  assert.ok(exact.mainMatrix instanceof Float64Array && exact.mainMatrix !== pd.mainMatrix);
  assert.equal(exact.fallbackMatrix, pd.fallbackMatrix);
  const flat = look(0, 10668, 20, 0);
  assert.equal(flat.exact, flat.pd, "the flat map's is in doubles already");
  assert.equal(inDoubles(null, pd as never), pd);
});

test("the craft shader places every anchor this way, and nothing in it projects a whole place", () => {
  assert.ok(CRAFT_ANCHOR_GLSL.includes(VT_NEAR_GLSL));
  assert.match(CRAFT_ANCHOR_GLSL, /return vtNear3D\(d, ele\);/);
  assert.doesNotMatch(CRAFT_VERT_SRC("", ""), /vtProject3D|projectTileFor3D/);
  // the shader's own steps, as mirrored above
  assert.match(VT_NEAR_GLSL, /vec4 step3 = vec4\(d, de \* k \+ u_vtRef\.z \* \(k - k0\), 0\.0\);/);
  assert.match(VT_NEAR_GLSL, /u_vtRefGlobe \+ u_projection_matrix \* vec4\(vtSphereStep\(d\) \* \(1\.0 \+ eleMeters \/ GLOBE_RADIUS\) \+ up \* \(de \/ GLOBE_RADIUS\), 0\.0\)/);
  assert.match(VT_NEAR_GLSL, /return vec3\(dSinLon \* c1 \+ sin\(l0\) \* dCosLat, dSinLat, dCosLon \* c1 \+ cos\(l0\) \* dCosLat\);/);
});
