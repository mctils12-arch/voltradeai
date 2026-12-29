// The space radiation cloud: the baked field, the camera, the height scale.
// Run: npx tsx --test client/src/lib/beltCloud/beltCloud.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { mat4 } from "gl-matrix";
import {
  BELT_PEAK_KM, EARTH_R_KM, FIELD, HEIGHT_MARKS, MAG_POLE, NO_GAINS, beltLevel, beltStatusNote, fieldTexels, fluxAt,
  gainsOf, markReading, markText, poseFromGlobeMatrix, poseFromSpace, projectPose, scaleAxis, smokeNoise, toMag, uniformsOf, type BeltPose, type V3,
} from "./beltModel";
import { BeltView } from "./beltView";
import { labelTexts, layoutHeightScale, type ScaleLabel } from "./beltRenderer";
import { seen } from "./beltView";
import { heldGl } from "../glContexts";
import { GlobeTransform, LngLat, type TestTransform } from "../orbital/mapTransformForTests";
import { installGlobeCenterElevation, projectOnGlobe, setGlobeCenterElevationActive } from "../orbital/globeCenterElevation";
import { orbitPose } from "../orbital/craftPose";
import { BELT_COVER, BELT_FRAG, BELT_JOIN, BELT_LIT_R, BELT_STEPS, SMOKE, SMOKE_MEAN } from "./beltShader";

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

test("the cloud keeps the map's camera while a satellite has it: raised centre, tilt, a card at the side, phone and computer", () => {
  setGlobeCenterElevationActive(true);
  let compared = 0;
  try {
    for (const [w, h] of [[1440, 900], [2560, 1249], [412, 915]]) for (const craft of [{ lonDeg: -80, latDeg: 35, altKm: 420 }, { lonDeg: 12, latDeg: -54, altKm: 20200 }, { lonDeg: -101, latDeg: 0.02, altKm: 35786 }]) {
      const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 180, renderWorldCopies: false }) as TestTransform & { getProjectionDataForCustomLayer(): { mainMatrix: ArrayLike<number> } };
      tr.resize(w, h); assert.equal(installGlobeCenterElevation(tr), true);
      for (const range of [1500, 9000, 60000]) for (const tilt of [0, 60]) for (const left of [0, 160]) {
        const at = orbitPose(craft, range, 40, tilt, { heightPx: h, fovDeg: tr.fov });
        tr.setPadding({ left, right: 0, top: 0, bottom: 0 });
        tr.setCenter(new LngLat(at.lng, at.lat)); tr.setZoom(at.zoom); tr.setElevation(at.elevM); tr.setBearing(at.bearing); tr.setPitch(at.pitch);
        const pose = poseFromGlobeMatrix(tr.getProjectionDataForCustomLayer().mainMatrix)!, c = tr.cameraPosition, what = JSON.stringify({ w, craft, range, tilt, left });
        const size = Math.hypot(...c);
        near(pose.cam[0], c[2], size * 1e-3, `camera ${what}`); near(pose.cam[1], c[0], size * 1e-3, `camera ${what}`); near(pose.cam[2], c[1], size * 1e-3, `camera ${what}`);
        for (const [lon, lat, km] of [[craft.lonDeg, craft.latDeg, craft.altKm], [craft.lonDeg + 5, craft.latDeg - 4, craft.altKm * 0.9]]) {
          const r = Math.PI / 180, k = 1 + km / EARTH_R_KM, q: V3 = [Math.cos(lat * r) * Math.cos(lon * r) * k, Math.cos(lat * r) * Math.sin(lon * r) * k, Math.sin(lat * r) * k];
          const map = projectOnGlobe(tr, lon, lat, km * 1000), mine = projectPose(pose, q);
          if (!map || map.hidden || !mine || Math.hypot(map.x - w / 2, map.y - h / 2) > w) continue;
          compared++;
          near((mine.x * 0.5 + 0.5) * w, map.x, 2, `x ${what}`); near((0.5 - mine.y * 0.5) * h, map.y, 2, `y ${what}`);
        }
      }
    }
  } finally { setGlobeCenterElevationActive(false); }
  assert.ok(compared > 120, `${compared} points compared`);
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

const metop = { day: "2026-12-24", satellites: ["MetOp-B", "MetOp-C"], electrons: { inner: 0.72, gap: 0.27, outer: 0.8 }, protons: 1.01, outerRank: 0.4 };
const reading = { electrons: 420, latest: 500, at: "2026-12-28T01:50:00Z", satellite: 19, metop };

test("each belt is moved by its own count, within limits; a missing one leaves the model alone", () => {
  assert.deepEqual(gainsOf(null), NO_GAINS);
  assert.deepEqual(gainsOf({ ...reading, electrons: 0, metop: null }), NO_GAINS);
  near(gainsOf({ ...reading, electrons: FIELD.geoElectronPerSr }).electrons[3], 0, 1e-9, "GOES at the model's own level");
  const g = gainsOf({ ...reading, metop: { ...metop, electrons: { inner: 1, gap: 10 ** 0.4, outer: 0.1 } } });
  near(g.electrons[0], 0, 1e-9, "typical inner belt"); near(g.electrons[1], 0.1, 1e-9, "0.4 of a decade, of the field's four"); near(g.electrons[2], -0.25, 1e-9, "a tenth");
  near(gainsOf(reading).protons, Math.log10(1.01) / (FIELD.proton.hi - FIELD.proton.lo), 1e-9, "protons");
  for (const wild of [1e-9, 1e12]) for (const v of gainsOf({ ...reading, electrons: wild, metop: { ...metop, electrons: { inner: wild, gap: wild, outer: wild } } }).electrons) assert.ok(v >= -0.3 && v <= 0.15);
});

test("the outer belt and its far edge stand in for each other when one is missing", () => {
  const goes = gainsOf({ ...reading, metop: null }).electrons, low = gainsOf({ ...reading, electrons: null }).electrons;
  assert.equal(goes[2], goes[3]); assert.notEqual(goes[3], 0);
  assert.equal(low[3], low[2]); assert.notEqual(low[2], 0);
  assert.deepEqual([null, 5, 60, 500, 1000].map((v) => beltLevel(v)), [null, "quiet", "ordinary", "raised", "high"]);
});

test("the row says what was counted, by whom and when, and what the model fills in", () => {
  const now = Date.parse("2026-12-28T02:00:00Z");
  assert.equal(beltStatusNote(reading, now, null), "outer belt 0.8 times a typical day on Dec 24 (NOAA, MetOp-B and MetOp-C), its far edge raised today (NOAA GOES-19, 10 min ago) · true scale; NASA's model fills in between the satellites");
  assert.match(beltStatusNote({ ...reading, at: "2026-12-27T10:00:00Z", metop: null }, now, null), /^outer belt raised when last measured \(NOAA GOES-19, 16 h ago\)/);
  assert.match(beltStatusNote({ ...reading, electrons: null }, now, null), /^outer belt 0\.8 times a typical day on Dec 24 \(NOAA, MetOp-B and MetOp-C\) ·/);
  assert.match(beltStatusNote(null, now, null), /not available, drawn at NASA's average/);
  assert.match(beltStatusNote(reading, now, "below"), /^zoom out to see it/);
  assert.match(beltStatusNote(reading, now, "flat"), /^switch to the globe/);
});

test("the heights carry the counts made there", () => {
  assert.deepEqual(HEIGHT_MARKS.map((m) => markReading(m, reading)), [null, "typical, Dec 24", "0.8× typical, Dec 24", "radiation raised today"]);
  assert.deepEqual(HEIGHT_MARKS.map((m) => markReading(m, null)), [null, null, null, null]);
});

test("the wisps only move gas around: 1 on average over the outer belt", () => {
  // the shader's own recipe, read on the shader's own noise
  const N = 48, n = smokeNoise(N), wrap = (i: number): number => ((i % N) + N) % N;
  const at = (c: number, p: number[]): number => {
    const q = p.map((v) => v * N - 0.5), k = q.map(Math.floor), f = q.map((v, i) => v - k[i]);
    let s = 0;
    for (let d = 0; d < 8; d++) { const x = [d & 1, (d >> 1) & 1, (d >> 2) & 1]; s += n[(wrap(k[2] + x[2] + c * 17) * N + wrap(k[1] + x[1] + c * 29)) * N + wrap(k[0] + x[0] + c * 11)] * x.reduce((m, b, i) => m * (b ? f[i] : 1 - f[i]), 1); }
    return s / 255;
  };
  const edges = /float n = smoothstep\(([\d.]+), ([\d.]+)/.exec(BELT_FRAG)!.slice(1).map(Number), fold = (v: number): number => 1 - Math.abs(2 * v - 1);
  let sum = 0, count = 0;
  for (let L = 3; L <= 6.5; L += 0.25) for (let k = 0; k < 40; k++) for (let z = -1; z <= 1; z += 0.5) {
    const a = (k * Math.PI) / 20 + L, p = [L * Math.cos(a), L * Math.sin(a), z];
    const s = [0, 1, 2].map((c) => at(c, p.map((v) => v * 0.13))), push = s.map((v) => (v - 0.5) * 2.6), w = p.map((v, i) => v + push[i]);
    const strand = at(0, [Math.cos(a) * 0.62 + push[0] * 0.05, Math.sin(a) * 0.62 + push[1] * 0.05, Math.log(L) * 1.1 + push[2] * 0.05]);
    const m = strand * 0.3 + s[0] * 0.22 + fold(at(0, w.map((v) => v * 0.21 + 0.11))) * 0.3 + fold(at(0, w.map((v) => v * 0.52 + 0.63))) * 0.24;
    const t = Math.min(1, Math.max(0, (m - edges[0]) / (edges[1] - edges[0]))), nn = t * t * (3 - 2 * t);
    sum += 1 - SMOKE + (SMOKE / SMOKE_MEAN) * nn; count++;
  }
  near(sum / count, 1, 0.06, "mean wisp");
});

test("see-through: the cloud covers under a quarter of what is behind it, less over the map", () => {
  assert.ok(BELT_COVER <= 0.25);
  assert.ok(BELT_JOIN.includes(`c.a * ${BELT_COVER.toFixed(2)}`));
  assert.ok(uniformsOf(poseFromGlobeMatrix(globeMatrix(0, 0, 6, 1.6)) as BeltPose).ground < 0.5);
});

test("the smoke is the same every time, and wraps", () => {
  const a = smokeNoise(16), b = smokeNoise(16);
  assert.deepEqual(a, b);
  assert.ok(Math.max(...a) - Math.min(...a) > 100, "has contrast");
});

test("the walk is bounded, and the Earth is cut out in the full-size pass", () => {
  assert.ok(BELT_STEPS <= 64);
  assert.ok(BELT_FRAG.includes(`i < ${BELT_STEPS}`));
  assert.match(BELT_JOIN, /u_back, uv, 0\.0\) \* \(1\.0 - earth\)/);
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

test("height labels never sit on each other, at any turn of the globe, computer or phone", () => {
  let shown = 0;
  for (const [w, h] of [[1280, 529], [1920, 1000], [390, 844]] as const) for (const dist of [5, 9, 17, 30]) for (let lon = -180; lon < 180; lon += 24) for (const lat of [-50, -20, 0, 22, 55]) {
    const l = layoutHeightScale(poseFromGlobeMatrix(globeMatrix(lat, lon, dist, w / h))!, w, h, HEIGHT_MARKS.map((m) => labelTexts(m, "imperial", w < 600, reading)), (t) => t.length * 6.6);
    const boxes = (l?.labels ?? []).filter((b): b is ScaleLabel => b !== null);
    shown += boxes.length;
    for (const b of boxes) for (let x = b.tx; x <= b.tx + b.width; x += 2) { // the scale's own line stays out of the words
      const { from, to } = l!, k = (x - from.x) / (to.x - from.x);
      if (k >= 0 && k <= 1) assert.ok(Math.abs(from.y + k * (to.y - from.y) - b.ty) >= 6.5, `${w}x${h} ${dist} ${lat},${lon}: the line runs through "${b.text}"`);
    }
    for (const [i, a] of boxes.entries()) for (const b of boxes.slice(i + 1)) assert.ok(a.tx + a.width <= b.tx || b.tx + b.width <= a.tx || Math.abs(a.ty - b.ty) >= 12, `${w}x${h} ${dist} ${lat},${lon}: "${a.text}" on "${b.text}"`);
  }
  assert.ok(shown > 600, `${shown} labels placed`);
});

test("no gas is cut off: even on the fullest day it ends inside the walk", () => {
  const t = fieldTexels();
  let far = 0;
  for (let y = 0; y < FIELD.ns; y++) for (let x = 0; x < FIELD.nr; x++) {
    const i = (y * FIELD.nr + x) * 2, r = Math.exp((x / (FIELD.nr - 1)) * Math.log(FIELD.rMax));
    if ((t[i] && t[i] / 255 + 0.15 > 0.42) || (t[i + 1] && t[i + 1] / 255 + 0.15 > 0.35)) far = Math.max(far, r);
  }
  assert.ok(far <= BELT_LIT_R, `gas out to ${far}`);
});

test("on the way into the space view the map is drawn once more, without this cloud: never two of them", () => {
  let repaints = 0, space = false, tick: (dt: number) => void = () => {};
  const map = { getCanvas: () => ({ addEventListener() {}, removeEventListener() {} }), getContainer: () => ({ clientWidth: 1280, clientHeight: 551 }), getLayer: () => null, triggerRepaint: () => { repaints++; } };
  const loop = { register: (f: (dt: number) => void) => { tick = f; return () => {}; } };
  const view = new BeltView({ map: map as never, inSpace: () => space, loop: loop as never });
  tick(16); tick(16); tick(200);
  const before = repaints;
  space = true; tick(16); tick(16); tick(16);
  assert.equal(repaints, before + 1);
  view.dispose();
});

test("the heights go round what stands on the map, and a line with no words isn't drawn", () => {
  const texts = (w: number) => HEIGHT_MARKS.map((m) => labelTexts(m, "imperial", w < 600, reading)), wide = (t: string) => t.length * 6.6;
  const pose = poseFromGlobeMatrix(globeMatrix(0, 0, 14, 1280 / 551))!, free = layoutHeightScale(pose, 1280, 551, texts(1280), wide)!;
  for (const had of free.labels) {
    if (!had) continue;
    const button = { left: had.tx + 40, top: had.ty - 14, right: had.tx + 68, bottom: had.ty + 14 }; // the size of the map's small round one
    const l = layoutHeightScale(pose, 1280, 551, texts(1280), wide, [button]);
    for (const b of l?.labels ?? []) if (b) assert.ok(b.tx > button.right || b.tx + b.width < button.left || b.ty - 8 >= button.bottom || b.ty + 8 <= button.top, `"${b.text}" under the button`);
  }
  let none = 0;
  for (let lon = -180; lon < 180; lon += 20) {
    const l = layoutHeightScale(poseFromGlobeMatrix(globeMatrix(10, lon, 4.4, 390 / 844))!, 390, 844, texts(390), wide); // the globe nearly fills a phone
    if (l) assert.ok(l.labels.some(Boolean)); else none++;
  }
  assert.ok(none > 0);
});

test("at 1280 x 551 the heights show with the legend faded out, and beside it when it is up", () => {
  const legend = { left: 18, top: 234, right: 290, bottom: 487 }, others = [{ left: 279, top: 491, right: 307, bottom: 519 }, { left: 12, top: 12, right: 371, bottom: 55 }]; // the tester's boxes
  const texts = HEIGHT_MARKS.map((m) => labelTexts(m, "imperial", false, reading)), wide = (t: string) => t.length * 6.6;
  let shown = 0, views = 0;
  for (const lat of [-40, 0, 20, 37.5, 60]) for (let lon = -180; lon < 180; lon += 15) {
    const pose = poseFromGlobeMatrix(globeMatrix(lat, lon, 6.45, 1280 / 551))!, free = layoutHeightScale(pose, 1280, 551, texts, wide, others);
    assert.ok(free?.labels.some(Boolean), `legend out, ${lat} ${lon}`);
    const l = layoutHeightScale(pose, 1280, 551, texts, wide, [legend, ...others]);
    views++; if (l) shown++;
    for (const b of l?.labels ?? []) if (b) for (const k of [legend, ...others]) assert.ok(b.tx >= k.right || b.tx + b.width <= k.left || b.ty - 8 >= k.bottom || b.ty + 8 <= k.top, `"${b.text}" under a panel at ${lat} ${lon}`);
  }
  assert.equal(shown, views, "with the legend up");
});

test("a panel that is faded out or put aside takes no room, whatever holds it", () => {
  type E = { parentElement: E | null; opacity: string; visibility: string };
  const el = (opacity: string, visibility = "visible", parentElement: E | null = null): E => ({ opacity, visibility, parentElement });
  const ask = (e: E) => seen(e as unknown as Element, (x) => x as unknown as CSSStyleDeclaration);
  assert.equal(ask(el("1", "visible", el("1"))), true); assert.equal(ask(el("0.4")), true);
  assert.equal(ask(el("0")), false); assert.equal(ask(el("1", "visible", el("0"))), false); assert.equal(ask(el("1", "hidden")), false);
});

/** a graphics context that counts what is made and given back */
function countedGl(builds = true) {
  const live = { Shader: 0, Program: 0, Texture: 0, Framebuffer: 0, VertexArray: 0 } as Record<string, number>, s = { live, lost: 0, gone: false };
  const gl = new Proxy({}, { has: () => true, get: (_t, k) => {
    const name = String(k), made = /^(create|delete)(\w+)$/.exec(name);
    if (name === "getExtension") return () => ({ loseContext: () => { s.lost++; s.gone = true; } });
    if (name === "isContextLost") return () => s.gone;
    if (name === "drawingBufferWidth") return 1280;
    if (name === "drawingBufferHeight") return 551;
    if (made) return (o: unknown) => { if (made[1] === "create") { live[made[2]]++; return {}; } if (o) live[made[2]]--; return undefined; };
    if (name === "getShaderParameter" || name === "getProgramParameter") return () => builds;
    if (name === "getShaderInfoLog" || name === "getProgramInfoLog") return () => "no";
    if (/^[A-Z0-9_]+$/.test(name)) return name;
    return () => ({});
  } }) as WebGL2RenderingContext;
  return Object.assign(s, { gl });
}

test("the cloud gives back every 3D piece: switched off, map closed, out of the space view, and when it can't be built", () => {
  const opened: Array<ReturnType<typeof countedGl> & { onPage: boolean }> = [];
  let builds = true, space = false, tick: (dt: number) => void = () => {}, gone = 0;
  const had = globalThis.document, warn = console.warn;
  console.warn = () => {};
  globalThis.document = { createElement: () => {
    const c: Record<string, unknown> = { style: {}, setAttribute() {}, remove() { if (c.own) (c.own as { onPage: boolean }).onPage = false; } };
    c.getContext = (kind: string) => { if (kind !== "webgl2") return null; const g = Object.assign(countedGl(builds), { onPage: true }); c.own = g; opened.push(g); return g.gl; };
    return c;
  } } as never;
  try {
    const canvas = { addEventListener() {}, removeEventListener() { gone++; }, insertAdjacentElement() {} };
    const map = { getCanvas: () => canvas, getContainer: () => ({ clientWidth: 1280, clientHeight: 551 }), getLayer: () => null, triggerRepaint() {} };
    let roll = 0;
    const spaceState = () => ({ anchor: { visible: true, dxPx: 0, dyPx: 0, rollDeg: roll++, subLatDeg: 20, subLonDeg: -75 }, bodies: [{ id: "earth", behind: false, layoutDistM: 10 * EARTH_R_KM * 1000 }] });
    const make = () => new BeltView({ map: map as never, inSpace: () => space, spaceState: spaceState as never, loop: { register: (f: (dt: number) => void) => { tick = f; return () => { gone++; }; } } as never });
    const run = (n = 20) => { for (let i = 0; i < n; i++) tick(100); };
    const empty = (g: (typeof opened)[number]) => { assert.deepEqual(Object.values(g.live), [0, 0, 0, 0, 0], JSON.stringify(g.live)); assert.equal(g.lost, 1); };

    // three visits to the space view: one surface each, given back on the way in
    let view = make();
    for (let visit = 1; visit <= 3; visit++) {
      space = true; run();
      assert.equal(opened.length, visit); assert.equal(heldGl().length, 1); assert.ok(opened[visit - 1].live.Texture > 3);
      space = false; run(2);
      empty(opened[visit - 1]); assert.equal(opened[visit - 1].onPage, false); assert.equal(heldGl().length, 0);
    }
    // switched off out there
    space = true; run(); view.dispose(); view.dispose();
    assert.equal(opened.length, 4); empty(opened[3]); assert.equal(gone, 2); assert.equal(heldGl().length, 0);

    // a device that can't build it: asked once a visit, and nothing kept
    builds = false; opened.length = 0; view = make(); run(40);
    assert.equal(opened.length, 1, "not one more every frame"); empty(opened[0]); assert.equal(heldGl().length, 0);
    view.dispose(); builds = true;

    // the browser takes it away: let go, and not opened again until the next visit
    opened.length = 0; view = make(); run(); opened[0].gone = true; run();
    assert.equal(opened.length, 1); assert.equal(heldGl().length, 0);
    space = false; run(2); space = true; run(); assert.equal(opened.length, 2);
    view.dispose(); empty(opened[1]);

    // in the map's own picture: everything but the map's context
    space = false; view = make();
    const g = countedGl(), args = { defaultProjectionData: { mainMatrix: globeMatrix(20, -75, 10, 1280 / 551), projectionTransition: 1 } };
    for (let i = 0; i < 20; i++) { view.prerender(g.gl, args as never); tick(100); }
    view.prerender(g.gl, args as never); view.render(g.gl);
    assert.ok(g.live.Program === 4 && g.live.Texture > 3, JSON.stringify(g.live));
    view.dispose();
    assert.deepEqual(Object.values(g.live), [0, 0, 0, 0, 0]); assert.equal(g.lost, 0, "the map keeps its own");
  } finally { globalThis.document = had; console.warn = warn; }
});
