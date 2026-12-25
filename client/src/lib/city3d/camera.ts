// The map's camera in metres around a chosen origin (x east, y north, z up), for a renderer that needs the view apart
// from the projection.
import { WEB_MERCATOR_CIRCUMFERENCE_M } from "../lod.ts";

export interface Origin { x: number; y: number; unitsPerM: number }
export function originAt(lon: number, lat: number): Origin {
  const r = (lat * Math.PI) / 180;
  return { x: (lon + 180) / 360, y: 0.5 - Math.log(Math.tan(Math.PI / 4 + r / 2)) / (2 * Math.PI), unitsPerM: 1 / (WEB_MERCATOR_CIRCUMFERENCE_M * Math.cos(r)) };
}

// ── 4x4, column-major, double precision (a Float32 matrix twitches at building scale) ──
export type M4 = Float64Array;
export function mul(a: ArrayLike<number>, b: ArrayLike<number>, out: M4 = new Float64Array(16)): M4 {
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    out[c * 4 + r] = s;
  }
  return out;
}
export function invert(m: ArrayLike<number>): M4 | null {
  const a = Float64Array.from(m), o = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[c * 4 + r]) > Math.abs(a[c * 4 + p])) p = r;
    if (Math.abs(a[c * 4 + p]) < 1e-300) return null;
    for (let k = 0; k < 4; k++) {
      [a[k * 4 + c], a[k * 4 + p]] = [a[k * 4 + p], a[k * 4 + c]];
      [o[k * 4 + c], o[k * 4 + p]] = [o[k * 4 + p], o[k * 4 + c]];
    }
    const d = a[c * 4 + c];
    for (let k = 0; k < 4; k++) { a[k * 4 + c] /= d; o[k * 4 + c] /= d; }
    for (let r = 0; r < 4; r++) {
      const f = a[c * 4 + r];
      if (r === c || f === 0) continue;
      for (let k = 0; k < 4; k++) { a[k * 4 + r] -= f * a[k * 4 + c]; o[k * 4 + r] -= f * o[k * 4 + c]; }
    }
  }
  return o;
}

/**
 * The map's camera in the city's own metres (x east, y north, z up).
 * `mercToClip` takes MercatorCoordinate units to clip space; `proj` is the perspective part of it. The splat
 * renderer needs the two halves apart: the view must be a pure rotation and shift (it sorts by it and projects each
 * splat's shape through it), so the map's pixel scale is moved out of the view and into the projection's depth terms.
 */
export function splitCamera(mercToClip: ArrayLike<number>, proj: ArrayLike<number>, origin: Origin): { projection: M4; view: M4 } | null {
  const u = origin.unitsPerM;
  const model = [u, 0, 0, 0, 0, -u, 0, 0, 0, 0, u, 0, origin.x, origin.y, 0, 1];
  const pi = invert(proj);
  if (!pi) return null;
  const view = mul(pi, mul(mercToClip, model));
  const s = Math.hypot(view[0], view[1], view[2]);
  if (!(s > 0) || !Number.isFinite(s)) return null;
  for (let i = 0; i < 16; i++) if (i % 4 !== 3) view[i] /= s;
  // clip = P * diag(s,s,s,1) * view. Dividing all of clip by s changes nothing on screen.
  const projection = Float64Array.from(proj);
  for (let i = 12; i < 16; i++) projection[i] /= s;
  return { projection, view };
}

