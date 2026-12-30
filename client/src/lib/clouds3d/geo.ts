// geo - where a satellite's dot, a map tile's texel and a radar's cell are.
//
// Everything meets in one frame: the direction from the Earth's middle, x to
// 0E, y to 90E, z to the north pole. The whole world is held as a cube map (no
// seam, no pole, no arc tangent in the shader); a close-up as a square picture
// on the plane that touches the Earth at its middle, so a lookup is three
// multiplications. Pure.

import { EARTH_RADIUS_KM } from "../../../../shared/geodesic.ts";
import { EARTH_EQUATORIAL_RADIUS_KM } from "../orbital/satDerived.ts";

export type V3 = readonly [number, number, number];
export const RAD = Math.PI / 180;
export const EARTH_KM = EARTH_RADIUS_KM;

export const dirOf = (lonDeg: number, latDeg: number): V3 => { const c = Math.cos(latDeg * RAD); return [c * Math.cos(lonDeg * RAD), c * Math.sin(lonDeg * RAD), Math.sin(latDeg * RAD)]; };
export const lonLatOf = (d: V3): [number, number] => [Math.atan2(d[1], d[0]) / RAD, Math.asin(Math.max(-1, Math.min(1, d[2] / Math.hypot(d[0], d[1], d[2])))) / RAD];

// ── the hourly world mosaic: a Mercator picture ─────────────────────────────

/** NOAA's global mosaic (GMGSI): 4999 x 3000 dots, 72.7 S to 72.7 N, read off the files' own lat and lon. */
export const MOSAIC = { w: 4999, h: 3000, lon0: -180.00038, dLon: 0.07202148, y0: 1.887187, dy: 0.00125703, latMax: 72.7 } as const;
export const mercY = (latDeg: number): number => Math.log(Math.tan(Math.PI / 4 + (latDeg * RAD) / 2));
/** ...and back: the place a column and a row stand for */
export const mosaicSpot = (x: number, y: number): [number, number] => [MOSAIC.lon0 + x * MOSAIC.dLon, (2 * Math.atan(Math.exp(MOSAIC.y0 - y * MOSAIC.dy)) - Math.PI / 2) / RAD];
/** column and row (not rounded) in the mosaic; rows outside it mean no satellite looks there */
export const mosaicAt = (lon: number, lat: number): [number, number] => [((((lon - MOSAIC.lon0) % 360) + 360) % 360) / MOSAIC.dLon, (MOSAIC.y0 - mercY(lat)) / MOSAIC.dy];

// ── a geostationary satellite's own grid ────────────────────────────────────

const GEO_H = 42164160, RE = EARTH_EQUATORIAL_RADIUS_KM * 1000, RP = 6356752.31414, E2 = 1 - (RP * RP) / (RE * RE);
/**
 * The scan angles (radians, east and north) under which a satellite over
 * `subLon` sees a point at a height; null when the Earth is in the way. NOAA's
 * published grid (GOES-R Product Users' Guide), with the point's height added:
 * a cloud 12 km up is seen some 15 km away from the ground below it, and only
 * its height tells where it really stands.
 */
export function scanOf(subLon: number, lon: number, lat: number, heightM: number): [number, number] | null {
  const c = Math.atan((RP * RP) / (RE * RE) * Math.tan(lat * RAD)), r = RP / Math.sqrt(1 - E2 * Math.cos(c) ** 2) + heightM, dl = (lon - subLon) * RAD;
  const sx = GEO_H - r * Math.cos(c) * Math.cos(dl), sy = -r * Math.cos(c) * Math.sin(dl), sz = r * Math.sin(c);
  if (GEO_H * (GEO_H - sx) < sy * sy + (RE * RE) / (RP * RP) * sz * sz) return null;
  return [Math.asin(-sy / Math.hypot(sx, sy, sz)), Math.atan(sz / sx)];
}
/**
 * Where on the ground a cloud over (lon, lat) seems to stand from `subLon`:
 * its line of sight, carried on to sea level.
 */
export function seemsAt(subLon: number, lon: number, lat: number, heightM: number): [number, number] {
  const d = dirOf(lon - subLon, lat), k = 1 + heightM / (EARTH_KM * 1000), S = 6.61072;
  const p = [d[0] * k, d[1] * k, d[2] * k], v = [p[0] - S, p[1], p[2]];
  const a = v[0] * v[0] + v[1] * v[1] + v[2] * v[2], b = p[0] * v[0] + p[1] * v[1] + p[2] * v[2], c = k * k - 1, q = b * b - a * c;
  if (q < 0 || b >= 0) return [lon, lat];
  const t = c / (-b + Math.sqrt(q)), o: V3 = [p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t], [x, y] = lonLatOf(o);
  return [x + subLon, y];
}
/** the satellites behind the world mosaic, by the middle of what each sees best */
const RING = [-137.2, -75.2, 0, 45.5, 140.7] as const;
export const nearestSatellite = (lon: number): number => { let best: number = RING[0], d = 999; for (const s of RING) { const e = Math.abs(((lon - s + 540) % 360) - 180); if (e < d) { d = e; best = s; } } return best; };

// ── the cube ────────────────────────────────────────────────────────────────

/** Direction of a cube texel (WebGL's own face order and axes); u, v in -1..1. */
export function cubeDir(face: number, u: number, v: number): V3 {
  const l = 1 / Math.sqrt(1 + u * u + v * v);
  switch (face) {
    case 0: return [l, -v * l, -u * l];
    case 1: return [-l, -v * l, u * l];
    case 2: return [u * l, l, v * l];
    case 3: return [u * l, -l, -v * l];
    case 4: return [u * l, -v * l, l];
    default: return [-u * l, -v * l, -l];
  }
}

// ── a close-up ──────────────────────────────────────────────────────────────

/** A square on the plane touching the Earth at `c`; `half` is its half side as a tangent, so half * 6371 km on the ground near the middle. */
export interface Frame { c: V3; e: V3; n: V3; halfX: number; halfY: number }
export function frameAt(lon: number, lat: number, halfKmX: number, halfKmY = halfKmX): Frame {
  const c = dirOf(lon, lat), a = lon * RAD, e: V3 = [-Math.sin(a), Math.cos(a), 0];
  const n: V3 = [c[1] * e[2] - c[2] * e[1], c[2] * e[0] - c[0] * e[2], c[0] * e[1] - c[1] * e[0]];
  return { c, e, n, halfX: halfKmX / EARTH_KM, halfY: halfKmY / EARTH_KM };
}
/** (u, v) in 0..1 to a direction; v = 0 is the south edge */
export function frameDir(f: Frame, u: number, v: number): V3 {
  const x = (u * 2 - 1) * f.halfX, y = (v * 2 - 1) * f.halfY, l = 1 / Math.sqrt(1 + x * x + y * y);
  return [(f.c[0] + f.e[0] * x + f.n[0] * y) * l, (f.c[1] + f.e[1] * x + f.n[1] * y) * l, (f.c[2] + f.e[2] * x + f.n[2] * y) * l];
}
export function frameUv(f: Frame, d: V3): [number, number] | null {
  const z = d[0] * f.c[0] + d[1] * f.c[1] + d[2] * f.c[2];
  if (z <= 0.05) return null;
  return [((d[0] * f.e[0] + d[1] * f.e[1] + d[2] * f.e[2]) / z / f.halfX + 1) / 2, ((d[0] * f.n[0] + d[1] * f.n[1] + d[2] * f.n[2]) / z / f.halfY + 1) / 2];
}
/** km between two directions along the ground */
export const kmBetween = (a: V3, b: V3): number => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * EARTH_KM;
