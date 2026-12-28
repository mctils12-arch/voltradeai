// The space radiation cloud: the baked field, the camera, the height scale.
// Run: npx tsx --test client/src/lib/beltCloud/beltCloud.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { mat4 } from "gl-matrix";
import {
  BELT_PEAK_KM, EARTH_R_KM, FIELD, HEIGHT_MARKS, MAG_POLE, beltLevel, beltStatusNote, fieldTexels, fluxAt,
  markText, outerShift, poseFromGlobeMatrix, poseFromSpace, projectPose, scaleAxis, smokeNoise, toMag, uniformsOf, type BeltPose, type V3,
} from "./beltModel";
import { BELT_FRAG, BELT_JOIN, BELT_STEPS } from "./beltShader";

/** a globe matrix like MapLibre's: x to 90E, y north, z to 0E, looking at (lat, lon) */
function globeMatrix(lat: number, lon: number, dist: number, aspect: number): Float64Array {
  const r = Math.PI / 180, c = Math.cos(lat * r);
  const eye: [number, number, number] = [c * Math.sin(lon * r) * dist, Math.sin(lat * r) * dist, c * Math.cos(lon * r) * dist];
  const v = mat4.create(), p = mat4.create(), m = mat4.create();
  mat4.lookAt(v, eye, [0, 0, 0], [0, 1, 0]);
  mat4.perspective(p, 36.87 * r, aspect, 0.1, 100);
  return Float64Array.from(mat4.multiply(m, p, v));
}
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const near = (a: number, b: number, tol: number, what: string): void => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

test("the belts peak where the height scale says they do", () => {
  // up from the magnetic equator, over eight places around the globe
  const x = unit(cross([0, 1, 0], MAG_POLE)), y = cross(MAG_POLE, x);
  const peak = (kind: "electrons" | "protons", lo: number, hi: number): number => {
    let total = 0;
    for (let k = 0; k < 8; k++) {
      const c = Math.cos((k * Math.PI) / 4), s = Math.sin((k * Math.PI) / 4);
      let best = 0, at = 0;
      for (let km = lo; km <= hi; km += 50) { const r = 1 + km / EARTH_R_KM, f = fluxAt([0, 1, 2].map((i) => (x[i] * c + y[i] * s) * r) as unknown as V3)[kind]; if (f > best) { best = f; at = km; } }
      total += at / 8;
    }
    return total;
  };
  near(peak("protons", 500, 12000), BELT_PEAK_KM.inner, 700, "inner belt, km");
  near(peak("electrons", 12000, 40000), BELT_PEAK_KM.outer, 1500, "outer belt, km");
});

test("the field is whole: every byte there, nothing at the ground or past the edge", () => {
  assert.equal(fieldTexels().length, FIELD.nr * FIELD.ns * 2);
  assert.ok(fluxAt([4, 0, 0]).electrons > fluxAt([8.9, 0, 0]).electrons * 10);
  assert.ok(fluxAt([4, 0, 0]).electrons > fluxAt([0, 0, 4]).electrons * 10, "thin over the poles");
});

test("the globe's matrix gives back the camera it was made from", () => {
  for (const [lat, lon, dist] of [[0, 0, 4], [35, -80, 6], [-20, 150, 12]] as const) {
    const p = poseFromGlobeMatrix(globeMatrix(lat, lon, dist, 1.6))!;
    const r = Math.PI / 180;
    near(p.cam[0], Math.cos(lat * r) * Math.cos(lon * r) * dist, 1e-6, "toward 0E");
    near(p.cam[1], Math.cos(lat * r) * Math.sin(lon * r) * dist, 1e-6, "toward 90E");
    near(p.cam[2], Math.sin(lat * r) * dist, 1e-6, "north");
    near(Math.hypot(...p.up), Math.tan(18.435 * r), 1e-4, "half the view's height");
    near(Math.hypot(...p.right), 1.6 * Math.tan(18.435 * r), 1e-4, "half its width");
  }
  assert.equal(poseFromGlobeMatrix(new Float64Array(16)), null);
});

test("a height lands where the camera sees it, and nothing shows through the Earth", () => {
  const p = poseFromGlobeMatrix(globeMatrix(0, 0, 10, 1.6))!;
  const mid = projectPose(p, [1, 0, 0])!;
  near(mid.x, 0, 1e-9, "x"); near(mid.y, 0, 1e-9, "y");
  assert.equal(projectPose(p, [-2, 0, 0]), null, "behind the globe");
  assert.equal(projectPose(p, [20, 0, 0]), null, "behind the camera");
  const out = projectPose(p, [0, 4, 0])!; // 3 radii up, over 90E: to the right
  near(out.x, 0.4 / (1.6 * Math.tan((18.435 * Math.PI) / 180)), 1e-4, "true scale");
});

test("the scale leaves along the magnetic equator, toward the left", () => {
  const p = poseFromGlobeMatrix(globeMatrix(30, -75, 9, 1.6))!, a = scaleAxis(p);
  near(a[0] * MAG_POLE[0] + a[1] * MAG_POLE[1] + a[2] * MAG_POLE[2], 0, 1e-6, "square to the magnetic pole");
  assert.ok(projectPose(p, [a[0] * 4, a[1] * 4, a[2] * 4])!.x < 0);
  assert.equal(markText(HEIGHT_MARKS[1], "imperial"), "Inner belt, fast protons · about 2,900 mi up");
  assert.equal(markText(HEIGHT_MARKS[3], "metric"), "TV and weather satellites · 35,786 km up");
  assert.equal(markText(HEIGHT_MARKS[2], "imperial", true), "Outer belt · 11,900 mi up", "short on a phone");
});

test("the shader's frame is a turn of the real one, not a stretch", () => {
  const v: V3 = [0.3, -0.7, 0.2], m = toMag(v);
  near(Math.hypot(...m), Math.hypot(...v), 1e-6, "length kept");
  near(toMag(MAG_POLE)[2], 1, 1e-6, "z is magnetic north");
  const u = uniformsOf(poseFromGlobeMatrix(globeMatrix(0, 0, 2.5, 1.6)) as BeltPose), wide = uniformsOf(poseFromGlobeMatrix(globeMatrix(0, 0, 14, 1.6)) as BeltPose);
  assert.ok(u.dense < wide.dense, "thinner close in, so the map stays readable");
});

test("today's reading moves the outer belt, within limits, and a missing one leaves the model alone", () => {
  assert.equal(outerShift(null), 0);
  assert.equal(outerShift(0), 0);
  near(outerShift(FIELD.geoElectronPerSr), 0, 1e-9, "the model's own level");
  assert.ok(outerShift(20) < outerShift(300) && outerShift(300) < outerShift(9000));
  assert.ok(outerShift(1e-6) >= -0.3 && outerShift(1e12) <= 0.12);
  assert.deepEqual([null, 5, 60, 500, 1000].map((v) => beltLevel(v)), [null, "quiet", "ordinary", "raised", "high"]);
});

test("the row says what is measured, how old it is, and what is decoration", () => {
  const now = Date.parse("2026-12-28T02:00:00Z"), r = { electrons: 420, latest: 500, at: "2026-12-28T01:50:00Z", satellite: 19 };
  assert.match(beltStatusNote(r, now, null), /raised today \(NOAA GOES-19, 10 min ago\).*NASA's model.*smoke is decoration/);
  assert.match(beltStatusNote({ ...r, at: "2026-12-27T10:00:00Z" }, now, null), /when last measured, 16 h ago/);
  assert.match(beltStatusNote(null, now, null), /not available, drawn at NASA's long-run average/);
  assert.match(beltStatusNote(r, now, "below"), /^zoom out to see it/);
  assert.match(beltStatusNote(r, now, "flat"), /^switch to the globe/);
});

test("the smoke is the same every time, and wraps", () => {
  const a = smokeNoise(16), b = smokeNoise(16);
  assert.deepEqual(a, b);
  assert.ok(Math.max(...a) - Math.min(...a) > 100, "has contrast");
});

test("the walk is bounded, and the Earth is cut out in the full-size pass", () => {
  assert.ok(BELT_STEPS <= 64);
  assert.ok(BELT_FRAG.includes(`i < ${BELT_STEPS}`));
  assert.match(BELT_JOIN, /u_back, uv\) \* \(1\.0 - earth\)/);
});

test("the space view's camera sees the same Earth: right face up front, rolled and slid with it", () => {
  const h = 800, w = 1200, base = { visible: true, dxPx: 0, dyPx: 0, rollDeg: 0, subLatDeg: 20, subLonDeg: -75 };
  const earth = [{ id: "earth", behind: false, layoutDistM: 10 * EARTH_R_KM * 1000 }];
  const flat = poseFromSpace({ anchor: base, bodies: earth }, w, h)!, same = poseFromGlobeMatrix(globeMatrix(20, -75, 10, 1.5))!;
  for (const k of ["cam", "fwd", "right", "up"] as const) for (let i = 0; i < 3; i++) near(flat[k][i], same[k][i], 1e-5, `${k}[${i}] as on the map`);
  const slid = poseFromSpace({ anchor: { ...base, dxPx: 120, dyPx: -60, rollDeg: 20 }, bodies: earth }, w, h)!;
  const mid = projectPose(slid, [slid.cam[0] / 10, slid.cam[1] / 10, slid.cam[2] / 10])!;
  near((mid.x * w) / 2, 120, 1e-3, "px right"); near((-mid.y * h) / 2, -60, 1e-3, "px down");
  const pole = projectPose(slid, [0, 0, 1.6])!, dx = (pole.x * w) / 2 - 120, dy = (-pole.y * h) / 2 + 60;
  near((Math.atan2(dx, -dy) * 180) / Math.PI, 20, 1.5, "north leans clockwise by the roll");
  assert.equal(poseFromSpace({ anchor: base, bodies: [{ ...earth[0], behind: true }] }, w, h), null);
  assert.equal(poseFromSpace(null, w, h), null);
});
