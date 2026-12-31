// Run: npx tsx --test client/src/lib/volume/volumeParts.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { drawnRuns, partsOf, GAP, RUN_TRIANGLES, RUN_WIDTH } from "./volumeParts.ts";
import { FrameProjection, projectFrameClip, mercatorZFromAltitude } from "../glElev.ts";
import { mercatorToSphere } from "../orbital/occlusion.ts";
import { buildColumnGeometry, columnsOf, CLASS_AIRSPACE_STRIDE as STRIDE, type CaDoc } from "../classAirspace/classAirspaceModel.ts";

const doc = JSON.parse(readFileSync(new URL("../../../public/airspace/class_airspace.json", import.meta.url), "utf8")) as CaDoc;
const country = buildColumnGeometry(columnsOf(doc).columns), parts = partsOf(country.verts, country.indices, STRIDE);

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
/** a camera at `eye` looking at `at`: column-major, x y z w as MapLibre hands them to the shader */
function camera(eye: V3, at: V3, up: V3, aspect: number): Float64Array {
  const f = unit(sub(at, eye)), r = unit(cross(f, up)), u = cross(r, f), k = 1 / Math.tan(0.6435 / 2), m = new Float64Array(16);
  const row = (i: number, a: V3, s: number) => { m[i] = a[0] * s; m[4 + i] = a[1] * s; m[8 + i] = a[2] * s; m[12 + i] = -dot(a, eye) * s; };
  row(0, r, k / aspect); row(1, u, k); row(2, f, 1); row(3, f, 1);
  return m;
}
/** the same view on the globe and on the flat map */
function view(lon: number, lat: number, zoom: number, pitch: number, bearing: number, w: number, h: number, t: number): FrameProjection & { clip: number[]; eye: V3 } {
  const mx = (lon + 180) / 360, my = (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2, p = (pitch * Math.PI) / 180, b = (bearing * Math.PI) / 180;
  const away = (h / 2 / Math.tan(0.6435 / 2)) / (512 * 2 ** zoom), aspect = w / h; // in mercator units
  const flatEye: V3 = [mx - Math.sin(p) * Math.sin(b) * away, my + Math.sin(p) * Math.cos(b) * away, Math.cos(p) * away];
  const c = Array.from(mercatorToSphere(mx, my, 0)) as V3, n = Array.from(mercatorToSphere(mx, my - 1e-6, 0)) as V3, up = unit(c), north = unit(sub(n, c)), east = cross(north, up);
  const far = away * 2 * Math.PI * Math.cos((lat * Math.PI) / 180), along = (i: number) => north[i] * Math.cos(b) + east[i] * Math.sin(b);
  const eye = [0, 1, 2].map((i) => c[i] + (up[i] * Math.cos(p) - along(i) * Math.sin(p)) * far) as V3, ahead = [0, 1, 2].map(along) as V3;
  const F = camera(flatEye, [mx, my, 0], pitch < 1 ? [Math.sin(b), -Math.cos(b), 0] : [0, 0, 1], aspect), G = camera(eye, c, pitch < 1 ? ahead : up, aspect);
  // seen from below the flat map's y runs south: mirror as MapLibre does
  if (dot(cross(sub([mx, my, 0], flatEye), [0, 0, 1]), [Math.cos(b), Math.sin(b), 0]) < 0) for (let i = 0; i < 16; i += 4) F[i] = -F[i];
  const fp = new FrameProjection();
  fp.capture({ mainMatrix: t > 0 ? G : F, fallbackMatrix: F, projectionTransition: t > 0 ? 1 : 0 }, t);
  return Object.assign(fp, { eye, clip: [eye[0], eye[1], eye[2], -1] });
}
/** VOLUME_VERT_SRC's own test: the earth is between the eye and the point */
function hidden(p: V3, cam: V3): boolean {
  const v = sub(p, cam), t = -dot(cam, v) / dot(v, v);
  if (!(t > 0 && t < 1)) return false;
  const c: V3 = [cam[0] + t * v[0], cam[1] + t * v[1], cam[2] + t * v[2]];
  return dot(c, c) < 0.998001;
}
/** by the chip's own rule: a triangle is thrown away when its three corners are past the same edge, or behind the earth */
function shown(g: { verts: Float32Array; indices: Uint32Array }, fp: ReturnType<typeof view>): Uint8Array {
  const corners = g.verts.length / STRIDE, past = new Uint8Array(corners), c = new Float64Array(3);
  for (let v = 0; v < corners; v++) {
    projectFrameClip(fp, g.verts[v * STRIDE], g.verts[v * STRIDE + 1], g.verts[v * STRIDE + 2], c);
    past[v] = (c[2] + c[0] < 0 ? 1 : 0) | (c[2] - c[0] < 0 ? 2 : 0) | (c[2] + c[1] < 0 ? 4 : 0) | (c[2] - c[1] < 0 ? 8 : 0)
      | (fp.t > 0 && hidden(mercatorToSphere(g.verts[v * STRIDE], g.verts[v * STRIDE + 1], g.verts[v * STRIDE + 2]) as V3, fp.eye) ? 16 : 0);
  }
  const out = new Uint8Array(g.indices.length / 3);
  for (let i = 0; i < out.length; i++) out[i] = past[g.indices[i * 3]] & past[g.indices[i * 3 + 1]] & past[g.indices[i * 3 + 2]] ? 0 : 1;
  return out;
}
const runsAt = (fp: ReturnType<typeof view>, p = parts) => { const out: number[] = [], n = drawnRuns(p, fp.main, fp.fallback, fp.t, out, fp.clip); return out.slice(0, n * 2); };
const corners = (runs: number[]) => runs.reduce((a, x, i) => (i % 2 ? a + x : a), 0);

test("the runs hold every triangle once, in the order they had, and none is wide", () => {
  assert.equal(parts.starts[0], 0);
  assert.equal(parts.starts[parts.starts.length - 1], country.indices.length);
  for (let r = 0; r + 1 < parts.starts.length; r++) {
    const n = parts.starts[r + 1] - parts.starts[r];
    assert.ok(n > 0 && n % 3 === 0 && n <= RUN_TRIANGLES * 3);
    if (n > 3) assert.ok(parts.boxes[r * 6 + 3] * 2 <= RUN_WIDTH + 1e-9 && parts.boxes[r * 6 + 4] * 2 <= RUN_WIDTH + 1e-9, `run ${r}`);
  }
  assert.ok(parts.starts.length < 12000, `${parts.starts.length} runs`);
});

test("the test cameras put the middle of the view in the middle of the window, on the globe, the flat map and between", () => {
  const c = new Float64Array(3);
  for (const t of [0, 0.4, 1]) for (const pitch of [0, 45, 70]) for (const bearing of [0, 130]) {
    const fp = view(-80.8, 35.2, 10, pitch, bearing, 1280, 551, t);
    projectFrameClip(fp, (180 - 80.8) / 360, (1 - Math.log(Math.tan(Math.PI / 4 + (35.2 * Math.PI) / 360)) / Math.PI) / 2, 0, c);
    assert.ok(c[2] > 0 && Math.abs(c[0] / c[2]) < 1e-6 && Math.abs(c[1] / c[2]) < 1e-6);
    assert.ok(mercatorZFromAltitude(1000, 0.4) > 0);
  }
});

test("nothing that shows is left out: the whole country's airspace, 60 cameras", () => {
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  let some = 0;
  for (let i = 0; i < 60; i++) {
    const zoom = 3 + rnd() * 13, t = [0, 1, 0.5, 0.05, 0.95][i % 5], big = i % 2 === 0;
    const fp = view(-125 + rnd() * 58, 25 + rnd() * 24, zoom, [0, 30, 55, 70, 84][Math.floor(rnd() * 5)], rnd() * 360, big ? 2560 : 393, big ? 1440 : 852, t);
    const runs = runsAt(fp), show = shown(country, fp), drawn = new Uint8Array(show.length);
    let last = -1;
    for (let k = 0; k < runs.length; k += 2) {
      assert.ok(runs[k] > last && runs[k] % 3 === 0 && runs[k + 1] % 3 === 0, "in the order they had");
      last = runs[k] + runs[k + 1] - 1;
      drawn.fill(1, runs[k] / 3, (runs[k] + runs[k + 1]) / 3);
    }
    for (let k = 0; k < show.length; k++) if (show[k] && !drawn[k]) assert.fail(`camera ${i} (zoom ${zoom.toFixed(1)}, t ${t}): triangle ${k} shows and was left out`);
    if (show.includes(1)) some++;
  }
  assert.ok(some > 25, `${some} cameras saw airspace`);
});

test("from far out the other side of the earth is left out", () => {
  const all = runsAt(view(-96, 38, 1, 0, 0, 2560, 1440, 1)), other = runsAt(view(84, -38, 1, 0, 0, 2560, 1440, 1));
  assert.ok(corners(all) > 0 && corners(other) < corners(all) * 0.01, `${corners(all)} ${corners(other)}`);
});

test("over one city the chip gets a small part of the country, over the whole country all of it in one go", () => {
  const all = country.indices.length;
  for (const [w, h] of [[1280, 551], [2560, 1440], [393, 852]]) for (const t of [0, 1]) {
    const city = runsAt(view(-80.8431, 35.2271, 10.5, 55, 0, w, h, t));
    assert.ok(corners(city) > 0 && corners(city) < all * 0.08, `${w}x${h}: ${corners(city)} of ${all}`);
    assert.ok(city.length / 2 < 60, `${city.length / 2} draws`);
  }
  const far = runsAt(view(-96, 38, 3, 0, 0, 2560, 1440, 1));
  assert.deepEqual(far, [0, all]);
});

test("a short run out of view goes along between two in view; a long one splits the draw", () => {
  const quad = (x: number): number[] => [[x, 0.4], [x + 1e-4, 0.4], [x + 1e-4, 0.4001]].flatMap(([a, b]) => [a, b, 0, 1, 1, 1, 1]);
  const at = (between: number) => {
    const xs = [0.27, ...Array.from({ length: between }, () => 0.6), 0.27], verts = new Float32Array(xs.flatMap(quad)), indices = Uint32Array.from({ length: xs.length * 3 }, (_, i) => i);
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * 0.4))) * 180) / Math.PI;
    return runsAt(view(0.27 * 360 - 180, lat, 9, 0, 0, 1000, 800, 0), partsOf(verts, indices, STRIDE));
  };
  assert.deepEqual(at(5), [0, 21]);
  const n = GAP / 3 + 1;
  assert.deepEqual(at(n), [0, 3, (n + 1) * 3, 3]);
});

test("an empty geometry has no runs", () => {
  const p = partsOf(new Float32Array(0), new Uint32Array(0), STRIDE);
  assert.deepEqual(runsAt(view(0, 0, 5, 0, 0, 800, 600, 1), p), []);
});
