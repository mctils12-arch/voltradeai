// field — a global 0.25° grid, and everything the map draws from it.
//
//   FieldGrid        one value per grid point; bilinear reads, wraps at 180°
//   renderTile       a colour tile (wind speed or temperature) for one map tile
//   flowTile         the streaks of one map tile: short paths the wind follows
//   latticePoints    evenly spaced points for the number labels
//
// Runs inside fieldWorker.ts, so none of it touches the page's frame time.
// Pure and allocation-light; units are the source's own (m/s, °C). Display
// units are the caller's.

import { M_PER_NM } from "../units.ts";

export const NI = 1440;
export const NJ = 721;
const STEP = 0.25;
export const M_S_TO_KT = 3600 / M_PER_NM;

export class FieldGrid {
  constructor(readonly v: Float32Array) {
    if (v.length !== NI * NJ) throw new Error("weather field has the wrong size");
  }
  /** bilinear value at a longitude/latitude (row 0 is 90° N, column 0 is 0° E) */
  at(lon: number, lat: number): number {
    const x = (((lon % 360) + 360) % 360) / STEP;
    const y = Math.min(NJ - 1, Math.max(0, (90 - lat) / STEP));
    const x0 = Math.floor(x), y0 = Math.min(NJ - 2, Math.floor(y));
    const fx = x - x0, fy = y - y0;
    const c0 = x0 % NI, c1 = (x0 + 1) % NI;
    const r0 = y0 * NI, r1 = r0 + NI, v = this.v;
    return (v[r0 + c0] * (1 - fx) + v[r0 + c1] * fx) * (1 - fy) + (v[r1 + c0] * (1 - fx) + v[r1 + c1] * fx) * fy;
  }
}

export function speedGrid(u: FieldGrid, v: FieldGrid): FieldGrid {
  const s = new Float32Array(NI * NJ);
  for (let i = 0; i < s.length; i++) s[i] = Math.hypot(u.v[i], v.v[i]);
  return new FieldGrid(s);
}

/** A lightly smoothed copy (3x3 mean, `passes` times), for contour lines that do not break up over mountains. */
export function smoothGrid(g: FieldGrid, passes = 2): FieldGrid {
  let a = g.v;
  for (let p = 0; p < passes; p++) {
    const o = new Float32Array(NI * NJ);
    for (let j = 0; j < NJ; j++) {
      const r0 = Math.max(0, j - 1) * NI, r1 = j * NI, r2 = Math.min(NJ - 1, j + 1) * NI;
      for (let i = 0; i < NI; i++) {
        const l = (i + NI - 1) % NI, r = (i + 1) % NI;
        o[r1 + i] = (a[r0 + l] + a[r0 + i] + a[r0 + r] + a[r1 + l] + a[r1 + i] + a[r1 + r] + a[r2 + l] + a[r2 + i] + a[r2 + r]) / 9;
      }
    }
    a = o;
  }
  return new FieldGrid(a);
}

/** Direction the wind comes FROM, degrees clockwise from true north (0-360), as every weather report gives it. */
export function windFromDeg(u: number, v: number): number {
  const d = (Math.atan2(-u, -v) * 180) / Math.PI;
  return (d + 360) % 360;
}

// ── mercator ────────────────────────────────────────────────────────────────

export const mercXToLon = (x: number) => x * 360 - 180;
export const mercYToLat = (y: number) => (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;
export const latToMercY = (lat: number) => {
  const s = Math.sin((lat * Math.PI) / 180);
  return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
};

// ── colour ──────────────────────────────────────────────────────────────────

/** [value, r, g, b, alpha 0-1] */
export type Stop = readonly [number, number, number, number, number];

/** Wind speed, KNOTS. Calm air stays clear so the ground shows; colour and weight grow with the wind. */
export const WIND_STOPS: readonly Stop[] = [
  [0, 96, 165, 250, 0],
  [5, 96, 165, 250, 0.1],
  [10, 56, 189, 248, 0.38],
  [16, 45, 212, 191, 0.55],
  [22, 132, 204, 22, 0.66],
  [28, 250, 204, 21, 0.74],
  [35, 249, 115, 22, 0.8],
  [45, 220, 38, 38, 0.86],
  [60, 190, 24, 160, 0.9],
  [80, 233, 213, 255, 0.94],
];

/** Temperature, °C (stops sit on round °F values: -40, -20, 0, 20, 32, 45, 60, 75, 90, 105, 120). */
export const TEMP_STOPS: readonly Stop[] = [
  [-40, 226, 200, 255, 0.86],
  [-28.9, 150, 90, 214, 0.86],
  [-17.8, 67, 56, 202, 0.86],
  [-6.7, 37, 120, 235, 0.86],
  [0, 125, 211, 252, 0.84],
  [7.2, 45, 190, 160, 0.82],
  [15.6, 120, 200, 70, 0.82],
  [23.9, 250, 205, 50, 0.84],
  [32.2, 245, 125, 35, 0.86],
  [40.6, 205, 35, 35, 0.88],
  [48.9, 110, 10, 45, 0.9],
];

const LUT_N = 512;
export interface Lut { rgba: Uint8ClampedArray; lo: number; hi: number }

export function buildLut(stops: readonly Stop[]): Lut {
  const lo = stops[0][0], hi = stops[stops.length - 1][0];
  const rgba = new Uint8ClampedArray(LUT_N * 4);
  let k = 0;
  for (let i = 0; i < LUT_N; i++) {
    const x = lo + ((hi - lo) * i) / (LUT_N - 1);
    while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
    const a = stops[k], b = stops[k + 1];
    const f = Math.min(1, Math.max(0, (x - a[0]) / (b[0] - a[0])));
    for (let c = 0; c < 3; c++) rgba[i * 4 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * f;
    rgba[i * 4 + 3] = (a[4] + (b[4] - a[4]) * f) * 255;
  }
  return { rgba, lo, hi };
}

/** CSS colour of a value on a ramp (legend chips). */
export function stopCss(s: Stop): string { return `rgb(${s[1]}, ${s[2]}, ${s[3]})`; }

export interface Contours {
  /** lines at offset + k * every, in the ramp's unit; the one at `strong` is drawn heavier */
  every: number;
  offset: number;
  strong: number | null;
}

/**
 * The freezing line (32°F / 0°C), and only that one: it is the contour people
 * act on, and one line stays readable where ten would tangle. Not on the
 * whole-Earth view.
 */
export function freezingLine(z: number): Contours | null {
  return z < 3 ? null : { every: 1e4, offset: 0, strong: 0 };
}

/** the grid read onto a tile's pixels, with one pixel of margin on every side */
function tileValues(grid: FieldGrid, z: number, x: number, y: number, size: number, scale: number): Float32Array {
  const n = 2 ** z;
  const w = size + 2, vals = new Float32Array(w * w);
  const cx = new Int32Array(w), wx = new Float32Array(w * 4);
  const need = new Uint8Array(NI);
  for (let i = 0; i < w; i++) {
    const lon = mercXToLon((x + (i - 0.5) / size) / n);
    const gx = (((lon % 360) + 360) % 360) / STEP;
    cx[i] = Math.floor(gx);
    cubic(gx - cx[i], wx, i * 4);
    for (let k = -1; k < 3; k++) need[(cx[i] + k + NI) % NI] = 1;
  }
  const wy = new Float32Array(4), cols = new Float32Array(NI), g = grid.v;
  for (let j = 0; j < w; j++) {
    const my = Math.min(1, Math.max(0, (y + (j - 0.5) / size) / n));
    const gy = Math.min(NJ - 1.001, Math.max(0, (90 - mercYToLat(my)) / STEP));
    const y0 = Math.floor(gy);
    cubic(gy - y0, wy, 0);
    const r0 = Math.max(0, y0 - 1) * NI, r1 = y0 * NI, r2 = Math.min(NJ - 1, y0 + 1) * NI, r3 = Math.min(NJ - 1, y0 + 2) * NI;
    for (let c = 0; c < NI; c++) if (need[c]) cols[c] = g[r0 + c] * wy[0] + g[r1 + c] * wy[1] + g[r2 + c] * wy[2] + g[r3 + c] * wy[3];
    for (let i = 0; i < w; i++) {
      const c = cx[i], o = i * 4;
      vals[j * w + i] = scale * (cols[(c - 1 + NI) % NI] * wx[o] + cols[c % NI] * wx[o + 1] + cols[(c + 1) % NI] * wx[o + 2] + cols[(c + 2) % NI] * wx[o + 3]);
    }
  }
  return vals;
}

/**
 * One colour tile, RGBA (not premultiplied). The grid is read with a
 * Catmull-Rom curve, so close in the colours stay round instead of showing
 * the grid's diamonds; `scale` converts the grid's unit to the ramp's.
 * `lines` adds contour lines, read from their own (smoothed) grid.
 */
export function renderTile(
  grid: FieldGrid, z: number, x: number, y: number, size: number, lut: Lut, scale = 1,
  lines: { grid: FieldGrid; contours: Contours } | null = null,
): Uint8ClampedArray {
  const w = size + 2;
  const vals = tileValues(grid, z, x, y, size, scale);
  const lv = lines ? tileValues(lines.grid, z, x, y, size, scale) : null;
  const out = new Uint8ClampedArray(size * size * 4);
  const k = (LUT_N - 1) / (lut.hi - lut.lo), L = lut.rgba;
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const p = (j + 1) * w + i + 1, o = (j * size + i) * 4;
      const li = Math.min(LUT_N - 1, Math.max(0, Math.round((vals[p] - lut.lo) * k))) * 4;
      out[o] = L[li]; out[o + 1] = L[li + 1]; out[o + 2] = L[li + 2]; out[o + 3] = L[li + 3];
      if (!lines || !lv) continue;
      const c = lines.contours, v = lv[p];
      const slope = Math.max(1e-6, Math.hypot(lv[p + 1] - lv[p - 1], lv[p + w] - lv[p - w]) / 2);
      const q = (v - c.offset) / c.every, level = Math.round(q) * c.every + c.offset;
      const strong = c.strong !== null && Math.abs(level - c.strong) < 1e-6;
      const a = Math.max(0, Math.min(1, (strong ? 1.5 : 0.7) + 0.5 - Math.abs(v - level) / slope)) * (strong ? 0.95 : 0.42);
      if (a <= 0) continue;
      for (let ch = 0; ch < 3; ch++) out[o + ch] += (255 - out[o + ch]) * a;
      out[o + 3] = Math.max(out[o + 3], a * 235);
    }
  }
  return out;
}

/** Catmull-Rom weights for a fraction */
function cubic(t: number, out: Float32Array, o: number): void {
  const t2 = t * t, t3 = t2 * t;
  out[o] = -0.5 * t3 + t2 - 0.5 * t;
  out[o + 1] = 1.5 * t3 - 2.5 * t2 + 1;
  out[o + 2] = -1.5 * t3 + 2 * t2 + 0.5 * t;
  out[o + 3] = 0.5 * t3 - 0.5 * t2;
}

// ── streaks ─────────────────────────────────────────────────────────────────

/** segments per streak path */
export const FLOW_SEGS = 14;
/** floats per segment instance: ax ay bx by (mercator, relative to the tile's corner) · along-A · along-B · phase · hash · speed kt · seed row */
export const FLOW_STRIDE = 10;
/** below this the air is calm: no streak is drawn, and the blank says so */
export const CALM_KT = 2;

/** four small integers -> [0, 1) (FNV-1a with a final mix); same tile, same seeds, on every visit */
function hash01(a: number, b: number, c: number, d: number): number {
  let h = 0x811c9dc5;
  for (const v of [a, b, c, d]) h = Math.imul(h ^ v, 0x01000193) ^ (v >>> 8);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) / 2 ** 32;
}

/** streak length on screen (px at the tile's own scale) for a speed: grows with the wind, levels off in a storm */
export function streakPx(kt: number): number {
  return 26 + 120 * (1 - Math.exp(-kt / 26));
}

/** Number labels the streaks keep off: `perSide`² points per tile at `shift` into each cell, clear for `px` around. */
export interface Clearing { perSide: number; shift: number; px: number }

function inClearing(tx: number, ty: number, clear: readonly Clearing[], tilePx: number): boolean {
  for (const c of clear) {
    const gx = tx * c.perSide - c.shift, gy = ty * c.perSide - c.shift;
    if (Math.hypot(gx - Math.round(gx), gy - Math.round(gy)) * (tilePx / c.perSide) < c.px) return true;
  }
  return false;
}

export interface FlowTile { data: Float32Array; seeds: Float32Array; count: number }

/**
 * The streaks of tile z/x/y: `perSide`² seeds, jittered but fixed for the
 * tile, each carried along the wind both ways so the path is centred on it.
 * Coordinates are relative to the tile's corner in units of ONE TILE, so they
 * keep full precision at any zoom. `seeds` holds each path's middle as
 * lon, lat (for the ground height under it).
 */
export function flowTile(u: FieldGrid, v: FieldGrid, z: number, x: number, y: number, perSide: number, clear: readonly Clearing[] = [], tilePx = 512): FlowTile {
  const n = 2 ** z, tmp: number[] = [], seeds: number[] = [];
  const half = FLOW_SEGS / 2;
  const path = new Float64Array((FLOW_SEGS + 1) * 2);
  const dir = [0, 0];
  const unit = (tx: number, ty: number, stepTiles: number) => {
    const my = (y + ty) / n;
    if (my <= 0.0005 || my >= 0.9995) return false;
    const lon = mercXToLon((x + tx) / n), lat = mercYToLat(my);
    const a = u.at(lon, lat), b = v.at(lon, lat), s = Math.hypot(a, b);
    if (s < 0.3) return false;
    // mercator keeps angles, so east/north map straight to +x/-y
    dir[0] = (a / s) * stepTiles; dir[1] = (-b / s) * stepTiles;
    return true;
  };
  let count = 0;
  for (let j = 0; j < perSide; j++) {
    for (let i = 0; i < perSide; i++) {
      const h1 = hash01(x, y, z, j * perSide + i), h2 = hash01(y, x, z + 91, j * perSide + i), h3 = hash01(x, y, z + 173, j * perSide + i);
      const sx = (i + 0.08 + 0.84 * h1) / perSide, sy = (j + 0.08 + 0.84 * h2) / perSide;
      const my = (y + sy) / n;
      if (my <= 0.001 || my >= 0.999) continue;
      const lon = mercXToLon((x + sx) / n), lat = mercYToLat(my);
      const kt = Math.hypot(u.at(lon, lat), v.at(lon, lat)) * M_S_TO_KT;
      if (kt < CALM_KT) continue;
      const step = streakPx(kt) / FLOW_SEGS / tilePx;
      path[half * 2] = sx; path[half * 2 + 1] = sy;
      let ok = true;
      for (const sign of [1, -1]) {
        let px = sx, py = sy;
        for (let k = 1; k <= half && ok; k++) {
          if (!unit(px, py, step)) { ok = false; break; }
          const mx = px + (dir[0] * sign) / 2, my2 = py + (dir[1] * sign) / 2; // midpoint step
          if (!unit(mx, my2, step)) { ok = false; break; }
          px += dir[0] * sign; py += dir[1] * sign;
          const at = (half + k * sign) * 2;
          path[at] = px; path[at + 1] = py;
        }
      }
      for (let k = 0; k <= FLOW_SEGS && ok; k++) ok = !inClearing(path[k * 2], path[k * 2 + 1], clear, tilePx);
      if (!ok) continue;
      const row = count++;
      seeds.push(lon, lat);
      for (let k = 0; k < FLOW_SEGS; k++) {
        tmp.push(path[k * 2], path[k * 2 + 1], path[k * 2 + 2], path[k * 2 + 3], k / FLOW_SEGS, (k + 1) / FLOW_SEGS, h3, (h1 * 7.3 + h2 * 3.1) % 1, kt, row);
      }
    }
  }
  return { data: new Float32Array(tmp), seeds: new Float32Array(seeds), count };
}

// ── labels ──────────────────────────────────────────────────────────────────

export interface Lattice { z: number; x0: number; x1: number; y0: number; y1: number; perSide: number; shift: number }

/** Points fixed to the world (they do not crawl when the map moves), `perSide`² to a tile. */
export function latticePoints(l: Lattice): Array<[number, number]> {
  const n = 2 ** l.z, out: Array<[number, number]> = [];
  for (let ty = Math.max(0, l.y0); ty <= Math.min(n - 1, l.y1); ty++) {
    for (let tx = l.x0; tx <= l.x1; tx++) {
      for (let j = 0; j < l.perSide; j++) for (let i = 0; i < l.perSide; i++) {
        const my = (ty + (j + l.shift) / l.perSide) / n;
        const lat = mercYToLat(my);
        if (Math.abs(lat) > 80) continue;
        let lon = mercXToLon((tx + (i + l.shift) / l.perSide) / n);
        lon = ((lon + 540) % 360) - 180;
        out.push([lon, lat]);
      }
    }
  }
  return out;
}
