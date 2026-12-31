// camera - the map's own camera, read out of the matrix MapLibre hands a layer,
// in the terms the cloud shader walks in: kilometres, and the direction from
// the Earth's middle. One form for the globe, one for the flat map (which the
// globe also turns into from about zoom 12). Pure.

import { EARTH_KM, RAD, type V3 } from "./geo.ts";

export interface CloudPose {
  flat: boolean;
  /** globe: from the Earth's middle, unit length. Flat: mercator x, y (0..1) and 0. */
  at: V3;
  /** km above the sea */
  heightKm: number;
  /** a pixel at (nx, ny) in -1..1 looks along fwd + nx * right + ny * up. Globe: geographic axes. Flat: east, south, up. */
  fwd: V3; right: V3; up: V3;
  /** clip z and w of a point `cam + ray * km`: [ofCam, ofRay...] so the drawing can stand behind a hill */
  z: readonly [number, number, number, number]; w: readonly [number, number, number, number];
  /** flat: km per mercator unit where the camera is */
  scale: number;
}

export function invert4(m: ArrayLike<number>): Float64Array | null {
  const a = Float64Array.from({ length: 16 }, (_, i) => m[i]), o = new Float64Array(16);
  // even out the rows first: the flat matrix holds numbers a million times apart
  for (let i = 0; i < 4; i++) o[i * 5] = 1;
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[c * 4 + r]) > Math.abs(a[c * 4 + p])) p = r;
    if (!(Math.abs(a[c * 4 + p]) > 1e-300)) return null;
    for (let k = 0; k < 4; k++) for (const x of [a, o]) { const t = x[k * 4 + c]; x[k * 4 + c] = x[k * 4 + p]; x[k * 4 + p] = t; }
    const d = 1 / a[c * 4 + c];
    for (let k = 0; k < 4; k++) { a[k * 4 + c] *= d; o[k * 4 + c] *= d; }
    for (let r = 0; r < 4; r++) if (r !== c) { const f = a[c * 4 + r]; if (f) for (let k = 0; k < 4; k++) { a[k * 4 + r] -= f * a[k * 4 + c]; o[k * 4 + r] -= f * o[k * 4 + c]; } }
  }
  return o;
}

const len = (v: V3): number => Math.hypot(v[0], v[1], v[2]);
/** eye and three rays of a matrix in its own space; null when it is no camera */
function eyeOf(m: ArrayLike<number>): { eye: V3; c: V3; r: V3; u: V3 } | null {
  const inv = invert4(m);
  if (!inv) return null;
  const at = (x: number, y: number, z: number, w: number): V3 | null => {
    const q = [0, 1, 2, 3].map((i) => inv[i] * x + inv[4 + i] * y + inv[8 + i] * z + inv[12 + i] * w);
    return Math.abs(q[3]) > 1e-14 ? [q[0] / q[3], q[1] / q[3], q[2] / q[3]] : null;
  };
  const eye = at(0, 0, 1, 0), p = [at(0, 0, 0, 1), at(1, 0, 0, 1), at(0, 1, 0, 1)];
  if (!eye || p.some((x) => !x)) return null;
  const c = p[0]!, sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  return { eye, c: sub(c, eye), r: sub(p[1]!, c), u: sub(p[2]!, c) };
}
/** what the matrix makes of z and w along a ray, for a step `s` of its own space per km and axes given by `map` */
const lines = (m: ArrayLike<number>, eye: V3, axes: readonly [V3, V3, V3]): { z: CloudPose["z"]; w: CloudPose["w"] } => {
  const of = (r: number): [number, number, number, number] => {
    const row: V3 = [m[r], m[4 + r], m[8 + r]], d = (v: V3): number => row[0] * v[0] + row[1] * v[1] + row[2] * v[2];
    return [d(eye) + m[12 + r], d(axes[0]), d(axes[1]), d(axes[2])];
  };
  return { z: of(2), w: of(3) };
};

/** From the globe's matrix (unit sphere to clip; x to 90E, y to the north pole, z to 0E). */
export function globePose(m: ArrayLike<number>): CloudPose | null {
  const e = eyeOf(m);
  if (!e) return null;
  const geo = (v: V3): V3 => [v[2], v[0], v[1]], l = len(e.c), r = len(e.eye);
  if (!(l > 0) || !(r > 0)) return null;
  const k = (v: V3): V3 => { const g = geo(v); return [g[0] / l, g[1] / l, g[2] / l]; }, g = geo(e.eye), s = 1 / EARTH_KM;
  // one km along geographic x, y, z in the matrix's own axes
  return { flat: false, at: [g[0] / r, g[1] / r, g[2] / r], heightKm: (r - 1) * EARTH_KM, fwd: k(e.c), right: k(e.r), up: k(e.u), scale: 1, ...lines(m, e.eye, [[0, 0, s], [s, 0, 0], [0, s, 0]]) };
}

/** From the flat map's matrix (mercator x, y, z to clip). */
export function flatPose(m: ArrayLike<number>): CloudPose | null {
  const e = eyeOf(m);
  if (!e) return null;
  // a mercator unit is this many km where the camera is; heights use the same measure there
  const scale = 2 * Math.PI * EARTH_KM / Math.cosh(Math.PI * (1 - 2 * e.eye[1])), l = len(e.c);
  if (!(l > 0) || !Number.isFinite(scale)) return null;
  const k = (v: V3): V3 => [v[0] / l, v[1] / l, v[2] / l], s = 1 / scale;
  return { flat: true, at: [e.eye[0], e.eye[1], 0], heightKm: e.eye[2] * scale, fwd: k(e.c), right: k(e.r), up: k(e.u), scale, ...lines(m, e.eye, [[s, 0, 0], [0, s, 0], [0, 0, s]]) };
}

/** lon, lat under the camera */
export function under(p: CloudPose): [number, number] {
  if (!p.flat) return [Math.atan2(p.at[1], p.at[0]) / RAD, Math.asin(p.at[2]) / RAD];
  return [p.at[0] * 360 - 180, Math.atan(Math.sinh(Math.PI * (1 - 2 * p.at[1]))) / RAD];
}
/** Where a ray (nx, ny in -1..1) comes down to sea level: direction from the Earth's middle; null for the sky. */
export function groundAt(p: CloudPose, nx: number, ny: number): V3 | null {
  const d: V3 = [0, 1, 2].map((i) => p.fwd[i] + nx * p.right[i] + ny * p.up[i]) as unknown as V3;
  if (p.flat) {
    if (d[2] >= -1e-9) return null;
    const t = p.heightKm / -d[2] / p.scale, x = p.at[0] + d[0] * t, y = p.at[1] + d[1] * t;
    if (y < 0 || y > 1) return null;
    const c = 1 / Math.cosh(Math.PI * (1 - 2 * y)), lon = (x * 2 - 1) * Math.PI;
    return [c * Math.cos(lon), c * Math.sin(lon), Math.tanh(Math.PI * (1 - 2 * y))];
  }
  const l = len(d), v: V3 = [d[0] / l, d[1] / l, d[2] / l], r = 1 + p.heightKm / EARTH_KM, b = r * (p.at[0] * v[0] + p.at[1] * v[1] + p.at[2] * v[2]), q = b * b - (r * r - 1);
  if (q < 0 || b >= 0) return null;
  const t = -b - Math.sqrt(q);
  return [p.at[0] * r + v[0] * t, p.at[1] * r + v[1] * t, p.at[2] * r + v[2] * t];
}
