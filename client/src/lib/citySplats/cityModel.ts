// CITY SPLATS ON THE 3D MAP: which city, when to load it, and the camera handed to the splat renderer.
// Drawn half: cityRender.ts (three.js + Spark, loaded only when a city is near). Data: scripts/city_splats/.
//
// A city file holds only what stands on the ground (buildings and trees). The ground itself stays the map's own
// terrain and satellite picture, so roads, lines and every other layer still show. Heights in the file are above
// the scan's smoothed ground; the renderer adds that ground back times the map's live terrain exaggeration.

import { WEB_MERCATOR_CIRCUMFERENCE_M } from "../lod.ts";

export const CITY_SPLATS_LAYER_ID = "vt-city-splats";
/** Hard cap on splats drawn a frame (the renderer picks the coarser level of detail beyond it). */
export const maxFeatures = 2_500_000;
export const MAX_FEATURES_PHONE = 1_200_000;
/** MB: 4.6 M splats held at 16 bytes, their level-of-detail tree, and the sorted copy being drawn. */
export const vramBudget = 320;

export interface CityIndex { id: string; name: string; lon: number; lat: number; radiusM: number }
export const CITIES: readonly CityIndex[] = [{ id: "charlotte", name: "Charlotte", lon: -80.8445, lat: 35.2262, radiusM: 4000 }];

export interface CityFile { id: string; lon: number; lat: number; radius_m: number; ground: { n: number; cell_m: number; dm: number[] }; files: string[] }

/** At this zoom and above the map is flat (MapLibre blends from the globe between about 11 and 12). */
export const CITY_MIN_ZOOM = 12.4;
/** Leaving the city this long frees it. */
export const CITY_KEEP_MS = 60_000;

const M_PER_DEG = 111_195;
/** The city in view, or null. `held` widens the edge a little so a camera on the line does not flicker. */
export function cityInView(c: { lng: number; lat: number; zoom: number }, held = false): CityIndex | null {
  if (c.zoom < CITY_MIN_ZOOM - (held ? 0.2 : 0)) return null;
  // half the view's width at this zoom, about 700 px either side
  const reach = Math.min(12_000, (700 * 78_271.5 * Math.cos((c.lat * Math.PI) / 180)) / 2 ** c.zoom) + (held ? 1500 : 0);
  for (const k of CITIES) {
    const dx = (c.lng - k.lon) * M_PER_DEG * Math.cos((k.lat * Math.PI) / 180), dy = (c.lat - k.lat) * M_PER_DEG;
    if (Math.hypot(dx, dy) < k.radiusM + reach) return k;
  }
  return null;
}

/** A place in MapLibre's 0..1 mercator units and the size of a metre there. Written out rather than imported: a value
 *  import of maplibre-gl here would pull the whole map library into the site's first file (chunkStability.test.ts). */
export function cityOrigin(lon: number, lat: number): { x: number; y: number; unitsPerM: number } {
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
export function cityCamera(mercToClip: ArrayLike<number>, proj: ArrayLike<number>, origin: { x: number; y: number; unitsPerM: number }): { projection: M4; view: M4 } | null {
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

export const CITY_PREF_KEY = "vt-3d-city";
/** On unless switched off here, or the browser asks to save data (a city is about 27 MB, kept after the first time). */
export function readCityPref(): boolean {
  let stored: string | null = null;
  try { stored = localStorage.getItem(CITY_PREF_KEY); } catch { stored = null; /* storage blocked: the default */ }
  if (stored) return stored === "on";
  return !(navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;
}
