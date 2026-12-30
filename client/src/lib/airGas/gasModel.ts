// AIRSPACE AS GAS — the pure half: shelves with a published floor and ceiling
// become closed volumes, and the camera is read out of the map's own matrix.
//
// Mike, 2026-12-29: "the airspace need to be 3d like clouds are". What stood
// there was a very faint wall round each shelf with nothing on top, so from
// above it was a thin outline. A shelf is now filled: the drawing measures how
// far one looks THROUGH the airspace at every pixel (its far side less its near
// side) and tints by that, so a deep core reads darker than a thin outer shelf,
// a stack shows its steps, and from inside it is all around. Nothing is walked
// or guessed: the two sides are the FAA's own limits, so an edge is where the
// file says it is, never softened past it.
//
// One corner of a ring is one vertex (GAS_STRIDE floats). The tops and bottoms
// are triangles over those corners; a wall, an edge line and a corner post are
// drawn from a corner and the one after it, so the walls and lines hold no
// memory of their own.

import earcut from "earcut";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { MAPLIBRE_WORLD_CIRCUMFERENCE_M } from "../glElev.ts";
import { GLOBE_RADIUS_M } from "../orbital/occlusion.ts";

/** floats a corner: mercator x, y, floor (m), ceiling (m), marks */
export const GAS_STRIDE = 5;
/** marks: the kind (0..3) plus these. OPEN: the FAA gives no ceiling, so the gas thins out upward and has no top edge. FAINT: a transition area. */
export const MARK_CORNER = 4, MARK_END = 8, MARK_OPEN = 16, MARK_FAINT = 32;
/** an open shelf's gas is down to a third this many metres above its floor, and to nothing four times as high */
export const OPEN_FADE_M = 260, OPEN_TOP_M = OPEN_FADE_M * 4;
/** a ring that turns by more than this at a corner gets a post there; an arc's many small turns don't */
export const POST_TURN_DEG = 28;

export interface GasShelf {
  /** which of the four colours */
  kind: 0 | 1 | 2 | 3;
  floorM: number;
  /** null: "to the overlying airspace", not a height */
  ceilM: number | null;
  /** a transition area: fainter, and only from close enough for its floor to be told from the ground */
  faint?: boolean;
  /** closed rings [lon, lat]; the first is the outside, the others holes */
  rings: ReadonlyArray<ReadonlyArray<readonly [number, number]>>;
}
/** a run of shelves that lie together: from, to in corners and in indices, and a ball round them (lon, lat, km) */
export interface GasRun { faint: boolean; v0: number; v1: number; i0: number; i1: number; lon: number; lat: number; km: number }
export interface GasGeometry { corners: Float32Array; tops: Uint32Array; count: number; runs: GasRun[] }
/** shelves are grouped by squares of this many degrees, so only those in view are drawn */
export const RUN_DEG = 6;
const ceilingOf = (s: GasShelf): number => s.ceilM ?? s.floorM + OPEN_TOP_M;
const middle = (s: GasShelf): [number, number] => { let x = 0, y = 0; const r = s.rings[0] ?? []; for (const p of r) { x += p[0]; y += p[1]; } return [x / (r.length || 1), y / (r.length || 1)]; };
const runKey = (s: GasShelf): string => { const [x, y] = middle(s); return `${s.faint ? 1 : 0},${Math.floor(x / RUN_DEG)},${Math.floor(y / RUN_DEG)}`; };
/** the order they are kept in: transition areas last, neighbours together */
export function gasOrder(shelves: readonly GasShelf[]): GasShelf[] {
  return shelves.map((s) => ({ s, k: runKey(s) })).sort((a, b) => (a.k < b.k ? -1 : a.k > b.k ? 1 : 0)).map((x) => x.s);
}

const area = (r: ReadonlyArray<readonly [number, number]>): number => {
  let s = 0;
  for (let i = 0; i + 1 < r.length; i++) s += r[i][0] * r[i + 1][1] - r[i + 1][0] * r[i][1];
  return s / 2;
};

/** World-space geometry, built once a file (Law I). Outsides run counter-clockwise and holes clockwise, so every face looks outward. */
export function gasGeometry(shelves: readonly GasShelf[]): GasGeometry {
  const runs: GasRun[] = []; let run: GasRun | null = null, key = "", box = [0, 0, 0, 0];
  const close = (): void => {
    if (!run) return;
    run.v1 = v; run.i1 = tops.length; run.lon = (box[0] + box[2]) / 2; run.lat = (box[1] + box[3]) / 2;
    const c = Math.cos((run.lat * Math.PI) / 180); run.km = (Math.hypot((box[2] - box[0]) * Math.max(c, 0.2), box[3] - box[1]) / 2) * 111.4 * 1.08 + 8;
    if (run.v1 > run.v0) runs.push(run);
  };
  let n = 0;
  for (const s of shelves) for (const r of s.rings) n += r.length;
  const corners = new Float32Array(n * GAS_STRIDE), tops: number[] = [];
  let v = 0;
  for (const s of shelves) {
    const own = runKey(s);
    if (own !== key) { close(); key = own; box = [999, 99, -999, -99]; run = { faint: !!s.faint, v0: v, v1: v, i0: tops.length, i1: tops.length, lon: 0, lat: 0, km: 0 }; }
    for (const [x, y] of s.rings[0] ?? []) { box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y); }
    const flat: number[] = [], holes: number[] = [], at: number[] = [];
    s.rings.forEach((ring, k) => {
      if (ring.length < 4) return;
      const r = (area(ring) > 0) === (k === 0) ? ring : [...ring].reverse(), last = r.length - 1;
      if (k > 0) holes.push(flat.length / 2);
      for (let i = 0; i <= last; i++) {
        const [lon, lat] = r[i], m = lonLatToMercator(lon, lat), o = v * GAS_STRIDE, c = Math.cos((lat * Math.PI) / 180);
        const p = r[i === 0 ? last - 1 : i - 1], q = r[i === last ? 1 : i + 1];
        const a = Math.atan2(lat - p[1], (lon - p[0]) * c), b = Math.atan2(q[1] - lat, (q[0] - lon) * c);
        const turn = Math.abs(((b - a + 3 * Math.PI) % (2 * Math.PI)) - Math.PI) * (180 / Math.PI);
        corners[o] = m.x; corners[o + 1] = m.y; corners[o + 2] = s.floorM; corners[o + 3] = ceilingOf(s);
        corners[o + 4] = s.kind + (turn > POST_TURN_DEG ? MARK_CORNER : 0) + (i === last ? MARK_END : 0) + (s.ceilM == null ? MARK_OPEN : 0) + (s.faint ? MARK_FAINT : 0);
        if (i < last) { flat.push(m.x, -m.y); at.push(v); }
        v++;
      }
    });
    if (flat.length < 6) continue;
    const t = earcut(flat, holes);
    // earcut's triangles all turn one way; make it counter-clockwise as seen from above
    const [i, j, k] = t, cross = t.length ? (flat[j * 2] - flat[i * 2]) * (flat[k * 2 + 1] - flat[i * 2 + 1]) - (flat[k * 2] - flat[i * 2]) * (flat[j * 2 + 1] - flat[i * 2 + 1]) : 0;
    for (let e = 0; e + 2 < t.length; e += 3) if (cross >= 0) tops.push(at[t[e]], at[t[e + 1]], at[t[e + 2]]); else tops.push(at[t[e]], at[t[e + 2]], at[t[e + 1]]);
  }
  close();
  return { corners: corners.subarray(0, v * GAS_STRIDE), tops: Uint32Array.from(tops), count: v, runs };
}

// ── the camera ──────────────────────────────────────────────────────────────

/** One matrix' camera in its own space: a point w (clip w) along the pixel (x, y in -1..1) is eye + w * (fwd + x * right + y * up). */
export interface GasRays { eye: readonly number[]; fwd: readonly number[]; right: readonly number[]; up: readonly number[]; /** km in one unit of that space */ km: number; /** clip z = z0 * w + z1 */ z0: number; z1: number }

/** m: 4x4 by columns. null when it is no camera. */
export function raysOf(m: ArrayLike<number>, kmPerUnit: (eye: readonly number[]) => number): GasRays | null {
  // rows x, y and w of the matrix; z follows w in any perspective
  const a = [m[0], m[4], m[8]], b = [m[1], m[5], m[9]], c = [m[3], m[7], m[11]];
  // even the rows' and columns' sizes out first: the flat map's numbers lie a million times apart
  const cross = (u: number[], v: number[]): number[] => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const bc = cross(b, c), ca = cross(c, a), ab = cross(a, b), det = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
  if (!Number.isFinite(det) || Math.abs(det) < 1e-300) return null;
  const right = bc.map((v) => v / det), up = ca.map((v) => v / det), fwd = ab.map((v) => v / det);
  const eye = [0, 1, 2].map((i) => -(right[i] * m[12] + up[i] * m[13] + fwd[i] * m[15]));
  const zOf = (p: number[]): number => m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  const z1 = zOf(eye), z0 = m[2] * fwd[0] + m[6] * fwd[1] + m[10] * fwd[2];
  return { eye, fwd, right, up, km: kmPerUnit(eye), z0, z1 };
}
export const globeRays = (m: ArrayLike<number>): GasRays | null => raysOf(m, () => GLOBE_RADIUS_M / 1000);
/** a mercator unit is this many km where one looks from; heights use the same measure */
export const flatRays = (m: ArrayLike<number>): GasRays | null => raysOf(m, (eye) => MAPLIBRE_WORLD_CIRCUMFERENCE_M / 1000 / Math.cosh(Math.PI * (1 - 2 * Math.min(1, Math.max(0, eye[1])))));

/** Where the camera is: mercator x, y and metres above the sea. */
export function standOf(r: GasRays, globe: boolean): { x: number; y: number; altM: number } {
  if (!globe) return { x: r.eye[0], y: r.eye[1], altM: r.eye[2] * r.km * 1000 };
  const l = Math.hypot(r.eye[0], r.eye[1], r.eye[2]), lat = Math.asin(r.eye[1] / l), lon = Math.atan2(r.eye[0], r.eye[2]);
  const m = lonLatToMercator((lon * 180) / Math.PI, (lat * 180) / Math.PI);
  return { x: m.x, y: m.y, altM: (l - 1) * GLOBE_RADIUS_M };
}

/** Boxes round the shelves, so asking which hold the camera costs nothing over most of the world. */
export interface GasBoxes { box: Float32Array; ranges: Uint32Array; n: number }
export function gasBoxes(shelves: readonly GasShelf[]): GasBoxes {
  const box = new Float32Array(shelves.length * 6), ranges = new Uint32Array(shelves.length * 2);
  let v = 0;
  shelves.forEach((s, k) => {
    let x0 = 2, y0 = 2, x1 = -1, y1 = -1; const from = v;
    for (const r of s.rings) { if (r.length < 4) continue; for (const [lon, lat] of r) { const m = lonLatToMercator(lon, lat); x0 = Math.min(x0, m.x); x1 = Math.max(x1, m.x); y0 = Math.min(y0, m.y); y1 = Math.max(y1, m.y); v++; } }
    box.set([x0, y0, x1, y1, s.floorM, ceilingOf(s)], k * 6); ranges[k * 2] = from; ranges[k * 2 + 1] = v;
  });
  return { box, ranges, n: shelves.length };
}
/** what an open shelf's gas counts for beside a closed one's, by kind of area */
export const OPEN_WEIGHT = 4.2, FAINT_WEIGHT = 1.5;
/** How many shelves of each kind the camera is inside of: their near side is behind it, so the drawing never meets it.
 *  out[4]: the same for the open ones, as how thick their gas is where the camera is. */
export function insideOf(g: Pick<GasGeometry, "corners">, b: GasBoxes, at: { x: number; y: number; altM: number }, out: Float32Array, faint = 1): Float32Array {
  out.fill(0);
  for (let k = 0; k < b.n; k++) {
    const o = k * 6;
    if (at.altM <= b.box[o + 4] || at.altM >= b.box[o + 5] || at.x < b.box[o] || at.x > b.box[o + 2] || at.y < b.box[o + 1] || at.y > b.box[o + 3]) continue;
    let hit = false;
    for (let v = b.ranges[k * 2]; v + 1 < b.ranges[k * 2 + 1]; v++) {
      const i = v * GAS_STRIDE;
      if (g.corners[i + 4] & MARK_END) continue;
      const ay = g.corners[i + 1], by = g.corners[i + GAS_STRIDE + 1];
      if ((ay > at.y) !== (by > at.y) && at.x < ((g.corners[i + GAS_STRIDE] - g.corners[i]) * (at.y - ay)) / (by - ay) + g.corners[i]) hit = !hit;
    }
    if (!hit) continue;
    const mark = g.corners[b.ranges[k * 2] * GAS_STRIDE + 4];
    if (mark & MARK_OPEN) out[4] += Math.exp(-(at.altM - b.box[o + 4]) / OPEN_FADE_M) * (mark & MARK_FAINT ? FAINT_WEIGHT * faint : OPEN_WEIGHT); else out[mark & 3]++;
  }
  return out;
}

/** Can any of a run show? Its ball against the four sides of the window and the earth's own edge. Generous: a run is only left out when none of it can. */
export function runShows(run: GasRun, r: GasRays, globe: boolean): boolean {
  let c: number[], rad: number;
  if (globe) {
    const la = (run.lat * Math.PI) / 180, lo = (run.lon * Math.PI) / 180;
    c = [Math.sin(lo) * Math.cos(la), Math.sin(la), Math.cos(lo) * Math.cos(la)]; rad = run.km / 6371;
    // behind the horizon: further round than the camera and something 6 km up can see
    const l = Math.hypot(r.eye[0], r.eye[1], r.eye[2]), cos = (c[0] * r.eye[0] + c[1] * r.eye[1] + c[2] * r.eye[2]) / l;
    if (Math.acos(Math.min(1, Math.max(-1, cos))) > Math.acos(Math.min(1, 1 / l)) + 0.045 + rad) return false;
  } else {
    const m = lonLatToMercator(run.lon, run.lat);
    c = [m.x, m.y, 0]; rad = run.km / r.km * 1.6; // a mercator unit is fewer km further north
  }
  const d = [c[0] - r.eye[0], c[1] - r.eye[1], c[2] - r.eye[2]], { fwd, right, up } = r;
  // each side of the window is a plane through the eye, spanned by two of its corner rays
  for (const [x0, y0, x1, y1] of [[-1, -1, -1, 1], [-1, 1, 1, 1], [1, 1, 1, -1], [1, -1, -1, -1]]) {
    const a = [0, 1, 2].map((i) => fwd[i] + x0 * right[i] + y0 * up[i]), b = [0, 1, 2].map((i) => fwd[i] + x1 * right[i] + y1 * up[i]);
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], l = Math.hypot(n[0], n[1], n[2]) || 1;
    const inward = Math.sign(n[0] * fwd[0] + n[1] * fwd[1] + n[2] * fwd[2]) || 1;
    if (((n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / l) * inward < -rad) return false;
  }
  return true;
}

/** Soft noise that repeats, one byte a point, for the gas' own unevenness. The same every time: no chance in it. */
export const NOISE_N = 64;
export function gasNoise(n = NOISE_N): Uint8Array {
  const out = new Float32Array(n ** 3);
  let seed = 20261229;
  const rnd = (): number => { seed = (Math.imul(seed ^ (seed >>> 15), 2246822519) + 0x6d2b79f5) | 0; return ((seed ^ (seed >>> 13)) >>> 0) / 4294967296; };
  for (const [cells, weight] of [[4, 0.56], [8, 0.29], [16, 0.15]]) {
    const at = Float32Array.from({ length: cells ** 3 }, rnd), step = cells / n;
    const lo = new Int32Array(n), hi = new Int32Array(n), f = new Float32Array(n);
    for (let i = 0; i < n; i++) { const x = i * step, k = Math.floor(x), t = x - k; lo[i] = k; hi[i] = (k + 1) % cells; f[i] = t * t * t * (t * (6 * t - 15) + 10); }
    let o = 0;
    for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) {
      const a = (lo[z] * cells + lo[y]) * cells, b = (lo[z] * cells + hi[y]) * cells, c = (hi[z] * cells + lo[y]) * cells, d = (hi[z] * cells + hi[y]) * cells, fy = f[y], fz = f[z];
      for (let x = 0; x < n; x++, o++) {
        const l = lo[x], h = hi[x], t = f[x], p = at[a + l] + (at[a + h] - at[a + l]) * t, q = at[b + l] + (at[b + h] - at[b + l]) * t, r = at[c + l] + (at[c + h] - at[c + l]) * t, s = at[d + l] + (at[d + h] - at[d + l]) * t;
        const u = p + (q - p) * fy, w = r + (s - r) * fy;
        out[o] += (u + (w - u) * fz) * weight;
      }
    }
  }
  let min = 1, max = 0;
  for (const v of out) { if (v < min) min = v; if (v > max) max = v; }
  return Uint8Array.from(out, (v) => Math.round(((v - min) / (max - min)) * 255));
}
