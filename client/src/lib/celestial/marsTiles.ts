// marsTiles: where Mars's pictures and heights come from, and how one drawn tile is made out of them. Pure; the fetching
// is marsTileWorker.ts, the drawing marsGlobe.ts.
//
// THE SOURCES (2026-12-29, owner: "can we build off of all the info to build a better map? All that's available").
//   heights   MESA Mars DEM v1: the whole planet at 18 m a pixel. A network predicted them from the pictures and they were
//             then levelled to the MOLA laser heights, so they are estimates and the credits say so.
//   pictures  the MESA CTX mosaic v1: the whole planet at 6 m, 57,945 orbiter pictures side by side, each as it was taken.
//             Their brightness jumps from one strip to the next. levels.bin (scripts/mars_bake.py) holds what takes each
//             picture to the one tone of the planet-wide Viking map, and the mosaic's own index says which picture a pixel
//             came from, so a tile is evened out here, before anybody sees it.
//   Both are on AWS Open Data (registry.opendata.aws/mesa-mars-dem), CC BY 4.0, as single files of 2.4 and 4.2 TB made to be
//   read a block at a time: a tile costs two or three blocks of 0.15 to 0.4 MB, shared with its neighbours.
//   colour    the Viking mosaic, as NASA Trek tiles (lroc.ts), down to level 7.
import { toHalf } from "./moonRelief.ts";
import type { TileId } from "../../render/tileCore.ts";

export const MARS_RADIUS_M = 3_396_190;

// ── the big files ───────────────────────────────────────────────────────────

/** One Cloud Optimized GeoTIFF: 512 pixel blocks, level 0 the finest, each level half the one before. `at` = where each
 *  level's list of block positions starts (eight bytes a block, row by row). */
export interface BlockFile { url: string; w: number; h: number; at: readonly number[] }
export const BLOCK = 512;
const MESA = "https://planetarydems.s3.us-west-2.amazonaws.com/mars/mesa/v1/";
export const CTX_FILE: BlockFile = {
  url: `${MESA}ctx_image/mesa_ctx_image_6m_v1.tif`, w: 3_556_482, h: 1_778_241,
  at: [616, 289_608_652, 362_021_024, 380_134_780, 384_671_280, 385_809_556, 386_095_016],
};
export const DEM_FILE: BlockFile = {
  url: `${MESA}dem/mesa_mars_dem_18m_v1.tif`, w: 1_185_494, h: 592_747,
  at: [616, 32_185_652, 40_231_752, 42_246_988, 42_751_904, 42_879_244, 42_911_976],
};
/** Which picture each pixel of the mosaic came from: one file for ten degrees, 18 m a pixel, numbered from 0 in each. */
export const INDEX_AT = [3434, 54_134, 67_202, 70_670, 71_642, 71_942] as const;
export const INDEX_HEAD_BYTES = 72_100;
const INDEX_PX = 1_185_494 / 36;
export const indexStart = (k: number): number => Math.round(k * INDEX_PX);
export function indexFile(col: number, row: number): BlockFile {
  const lon = col * 10 - 180, lat = 80 - row * 10;       // named after its south-west corner
  const s = (v: number, n: number): string => (v < 0 ? "-" : "p") + String(Math.abs(v)).padStart(n, "0");
  const name = `E${s(lon, 3)}_N${s(lat, 2)}`;
  return { url: `${MESA}footprints/tiles/${name}/${name}_image_index.tif`, w: indexStart(col + 1) - indexStart(col), h: indexStart(row + 1) - indexStart(row), at: INDEX_AT };
}
export const blocksWide = (f: BlockFile, level: number): number => Math.ceil(Math.max(1, f.w >> level) / BLOCK);
export const blocksHigh = (f: BlockFile, level: number): number => Math.ceil(Math.max(1, f.h >> level) / BLOCK);

/** Metres per texel of the finest picture there is at a place. */
export const marsMetresPerTexel = (_lonDeg: number, _latDeg: number): number => (((180 / 2 ** CTX_MAX_LEVEL) * Math.PI) / 180) * MARS_RADIUS_M / TILE_PX;
/** Lowest useful camera height over a place, metres: the finest texel spans about three screen pixels there. */
export const marsMinAltitudeM = (lonDeg: number, latDeg: number, k: number): number => Math.max(400, (marsMetresPerTexel(lonDeg, latDeg) * Math.max(1, k)) / 3);

// ── which level serves a tile ───────────────────────────────────────────────

/** Tiles are NASA Trek's: level z spans 180 / 2^z degrees, 256 pixels. */
export const TILE_PX = 256;
export const COLOUR_MAX_LEVEL = 7;
export const CTX_MAX_LEVEL = 13;
/** Heights come at every other level, a file level being 0.4 MB a block; a tile between two uses the coarser one's part. */
export const HEIGHT_LEVELS = [5, 7, 9, 11] as const;
export const HEIGHT_MAX_LEVEL = 11;
/** The height tile level a drawn tile uses, or 0 where the planet-wide grid is fine enough. */
export function heightLevelFor(z: number): number {
  let best = 0;
  for (const l of HEIGHT_LEVELS) if (l < z) best = l;
  return best;
}

/** A rectangle of file pixels at one level, and how output pixels fall on it: file x = x0 + i * step. */
export interface Window { level: number; x0: number; y0: number; step: number; n: number }
/** `n` output pixels of a tile (with `pad` more on every side), as centres in file pixels at the file level that serves it. */
export function tileWindow(f: BlockFile, finest: number, t: TileId, n: number, pad: number): Window {
  const level = Math.max(0, finest - t.level), perDeg = f.w / 360 / 2 ** level, span = 180 / 2 ** t.level, step = (span / n) * perDeg;
  return { level, step, n: n + 2 * pad, x0: (t.x * span) * perDeg + (0.5 - pad) * step - 0.5, y0: (t.y * span) * perDeg + (0.5 - pad) * step - 0.5 };
}
/** the blocks a window touches, both neighbours of every pixel included; columns may run past the file: it goes round. */
export function windowBlocks(f: BlockFile, w: Window): { bx: number; by: number }[] {
  const W = f.w >> w.level, H = f.h >> w.level, out: { bx: number; by: number }[] = [], end = w.step * (w.n - 1);
  const xs = new Set<number>();
  const mark = (x: number): void => { xs.add(Math.floor((((x % W) + W) % W) / BLOCK)); };
  for (let x = Math.floor(w.x0); x <= Math.floor(w.x0 + end) + 1; x += BLOCK / 2) mark(x);
  mark(Math.floor(w.x0 + end) + 1);
  const y0 = Math.max(0, Math.min(H - 1, Math.floor(w.y0))), y1 = Math.max(0, Math.min(H - 1, Math.floor(w.y0 + end) + 1));
  for (let by = Math.floor(y0 / BLOCK); by <= Math.floor(y1 / BLOCK); by++) for (const bx of Array.from(xs)) out.push({ bx, by });
  return out;
}

export type Blocks<T> = (bx: number, by: number) => T | null;
/** a file pixel at a level, round the planet and clamped at the poles. */
function reader<T extends { [i: number]: number }>(f: BlockFile, level: number, get: Blocks<T>, none: number): (x: number, y: number) => number {
  const W = f.w >> level, H = f.h >> level;
  let bx = -1, by = -1, b: T | null = null;
  return (x, y) => {
    const px = x < 0 ? x + W : x >= W ? x - W : x, py = y < 0 ? 0 : y >= H ? H - 1 : y, cx = px >> 9, cy = py >> 9;
    if (cx !== bx || cy !== by) { bx = cx; by = cy; b = get(cx, cy); }
    return b ? b[((py & 511) << 9) + (px & 511)] : none;
  };
}

// ── the levels of the 57,945 pictures ───────────────────────────────────────

/** levels.bin: where each ten degree file's pictures start (649 numbers), the lowest and highest gain and offset (4), then
 *  one byte a picture for each. The gain also brings back contrast the Viking map is too coarse to have. */
export interface PictureLevels { start: Uint32Array; gain: Float32Array; offset: Float32Array }
export function parseLevels(buf: ArrayBuffer): PictureLevels {
  const start = new Uint32Array(buf.slice(0, 649 * 4)), n = start[648], lim = new Float32Array(buf.slice(649 * 4, 653 * 4)), b = new Uint8Array(buf, 653 * 4);
  if (b.length !== n * 2) throw new Error(`levels.bin: ${b.length} bytes for ${n} pictures`);
  const col = (k: number): Float32Array => Float32Array.from(b.subarray(k * n, (k + 1) * n), (v) => lim[k * 2] + (v / 255) * (lim[k * 2 + 1] - lim[k * 2]));
  return { start, gain: col(0), offset: col(1) };
}
/** levels/<col>_<row>.bin, one for ten degrees: every 2.3 km, which picture covers the cell (255 = none) and what is still
 *  missing between it, gain and offset applied, and the Viking map, averaged over that picture's own ground only. Two
 *  pictures side by side so end on one brightness, however different the days they were taken on. */
export const LEVEL_CELLS = 258;
/** a cell is four of the 576 m pixels the levels were measured on, 1029 to ten degrees. */
const CELLS_PER_DEG = 1029 / 40;
export interface LevelCells { id: Uint8Array; more: Float32Array }
export const levelFile = (col: number, row: number): string => `levels/${col}_${row}.bin`;
export function parseLevelCells(raw: Uint8Array): LevelCells {
  const N = LEVEL_CELLS;
  if (raw.length !== 2 * N * N) throw new Error(`a level file of ${raw.length} bytes`);
  const id = raw.slice(0, N * N), d = raw.slice(N * N), more = new Float32Array(N * N);
  // each is stored as the change from the cell to the left, the second also from the row above
  for (let y = 0, i = 0; y < N; y++) for (let x = 0; x < N; x++, i++) {
    if (y) d[i] = (d[i] + d[i - N]) & 255;
  }
  for (let y = 0; y < N; y++) for (let x = 1, i = y * N + 1; x < N; x++, i++) { id[i] = (id[i] + id[i - 1]) & 255; d[i] = (d[i] + d[i - 1]) & 255; }
  for (let i = 0; i < more.length; i++) more[i] = ((d[i] << 24) >> 24) * 3;
  return { id, more };
}
/** what is missing at a place (cells, from the file's corner) for picture `id`: between the cells that picture covers. Not a number
 *  for a sliver of a picture that no cell nearby belongs to: how bright it should be is not known. */
export function moreAt(c: LevelCells, id: number, x: number, y: number): number {
  const N = LEVEL_CELLS, fx = Math.max(0, Math.min(N - 1, x - 0.5)), fy = Math.max(0, Math.min(N - 1, y - 0.5)), x0 = Math.min(N - 2, Math.floor(fx)), y0 = Math.min(N - 2, Math.floor(fy)), a = fx - x0, b = fy - y0, i = y0 * N + x0;
  let s = 0, v = 0;
  if (c.id[i] === id) { const w = (1 - a) * (1 - b) + 1e-4; s += w; v += w * c.more[i]; }
  if (c.id[i + 1] === id) { const w = a * (1 - b) + 1e-4; s += w; v += w * c.more[i + 1]; }
  if (c.id[i + N] === id) { const w = (1 - a) * b + 1e-4; s += w; v += w * c.more[i + N]; }
  if (c.id[i + N + 1] === id) { const w = a * b + 1e-4; s += w; v += w * c.more[i + N + 1]; }
  if (s) return v / s;
  let best = 1e9, m = NaN;                 // else the nearest cell of the same picture
  for (let j = Math.max(0, y0 - 3); j <= Math.min(N - 1, y0 + 4); j++) for (let k = Math.max(0, x0 - 3); k <= Math.min(N - 1, x0 + 4); k++) {
    if (c.id[j * N + k] !== id) continue;
    const d = (k - fx) ** 2 + (j - fy) ** 2;
    if (d < best) { best = d; m = c.more[j * N + k]; }
  }
  return m;
}

export interface IndexCell { col: number; row: number }
/** the ten degree files a tile reaches into, a pixel of the index beyond it included. */
export function indexCells(t: TileId): IndexCell[] {
  const span = 180 / 2 ** t.level, e = 0.02, out: IndexCell[] = [];
  const c0 = Math.floor((t.x * span - e) / 10), c1 = Math.floor(((t.x + 1) * span + e) / 10);
  const r0 = Math.max(0, Math.floor((t.y * span - e) / 10)), r1 = Math.min(17, Math.floor(((t.y + 1) * span + e) / 10));
  for (let row = r0; row <= r1; row++) for (let c = c0; c <= c1; c++) out.push({ col: (c + 36) % 36, row });
  return out;
}
/** the index level read for a picture level: about as fine as the picture's own pixels, never finer than it is made. */
export const indexLevelFor = (pictureLevel: number): number => Math.min(INDEX_AT.length - 1, Math.max(0, pictureLevel - 1));

/** One evened-out tile: two bytes a pixel, the grey (in the Viking map's own scale) and 255 where there is a picture.
 *  `idBlock(col, row, bx, by)` gives a block of that ten degree file's index at `indexLevelFor(level)`. */
export function levelTile(t: TileId, picture: Blocks<Uint8Array>, idBlock: (col: number, row: number, bx: number, by: number) => Int16Array | null,
  cells: (col: number, row: number) => LevelCells | null, L: PictureLevels): Uint8Array {
  const N = TILE_PX, w = tileWindow(CTX_FILE, CTX_MAX_LEVEL, t, N, 0), px = reader(CTX_FILE, w.level, picture, 0), out = new Uint8Array(N * N * 2);
  const il = indexLevelFor(w.level), ratio = (2 ** w.level) / (3 * 2 ** il);     // file pixels of the picture to those of the index
  // the picture under one index pixel, as a row of `L`: -1 where there is none
  const IW = Math.floor(1_185_494 / 2 ** il), cellOf = (v: number): number => Math.floor(((v + 0.5) * 2 ** il) / INDEX_PX);
  let here: LevelCells | null = null, west = 0, north = 0;
  let hc = -1, hr = -1, hbx = -1, hby = -1, blk: Int16Array | null = null, sx = 0, sy = 0, base = 0;
  const nameAt = (gx: number, gy: number): number => {
    const x = gx < 0 ? gx + IW : gx >= IW ? gx - IW : gx, c = Math.min(35, cellOf(x)), r = Math.max(0, Math.min(17, cellOf(gy)));
    if (c !== hc || r !== hr) { hc = c; hr = r; hbx = -1; sx = indexStart(c) / 2 ** il; sy = indexStart(r) / 2 ** il; base = L.start[r * 36 + c]; here = cells(c, r); west = c * 10; north = r * 10; }
    const lx = Math.max(0, Math.floor(x + 0.5 - sx)), ly = Math.max(0, Math.floor(gy + 0.5 - sy)), bx = lx >> 9, by = ly >> 9;
    if (bx !== hbx || by !== hby) { hbx = bx; hby = by; blk = idBlock(c, r, bx, by); }
    const v = blk ? blk[((ly & 511) << 9) + (lx & 511)] : -1;
    return v < 0 ? -1 : base + v;
  };
  const perPx = (360 * 2 ** w.level) / CTX_FILE.w;                       // degrees
  const hole: number[] = [];
  for (let j = 0, k = 0; j < N; j++) {
    const fy = w.y0 + j * w.step, y0 = Math.floor(fy), b = fy - y0, gy = (fy + 0.5) * ratio - 0.5, iy = Math.round(gy), south = (fy + 0.5) * perPx;
    for (let i = 0; i < N; i++, k += 2) {
      const fx = w.x0 + i * w.step, x0 = Math.floor(fx), a = fx - x0;
      const p00 = px(x0, y0), p10 = px(x0 + 1, y0), p01 = px(x0, y0 + 1), p11 = px(x0 + 1, y0 + 1);
      if (!p00 || !p10 || !p01 || !p11) continue;                        // 0 = no picture
      const ix = Math.round((fx + 0.5) * ratio - 0.5), id = nameAt(ix, iy);
      // where two pictures meet, the index can name one and the pixel be the other's, or a mix: levelled so, it is a
      // speck of white or black. Leave it out and close the gap from both sides below
      if (nameAt(ix - 2, iy) !== id || nameAt(ix + 2, iy) !== id || nameAt(ix, iy - 1) !== id || nameAt(ix, iy + 1) !== id || nameAt(ix, iy) < 0) { hole.push(k); continue; }
      const east = (((fx + 0.5) * perPx) % 360 + 360) % 360, grey = (p00 * (1 - a) + p10 * a) * (1 - b) + (p01 * (1 - a) + p11 * a) * b;
      const g = L.gain[id] * grey + L.offset[id] + (here ? moreAt(here, id - base, (east - west) * CELLS_PER_DEG, (south - north) * CELLS_PER_DEG) : 0);
      if (Number.isNaN(g)) { hole.push(k); continue; }
      out[k] = g < 1 ? 1 : g > 255 ? 255 : g + 0.5;
      out[k + 1] = 255;
    }
  }
  closeSeams(out, hole);
  return out;
}
/** Fills the listed pixels from the nearest good ones left, right, above and below, the nearer the more; one with none
 *  within reach stays empty. */
function closeSeams(out: Uint8Array, hole: readonly number[]): void {
  const N = TILE_PX, R = 9, fill: number[] = [];
  for (const k of hole) {
    const i = (k >> 1) % N, j = (k >> 1) / N | 0;
    let s = 0, v = 0;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) for (let r = 1; r <= R; r++) {
      const x = i + dx * r, y = j + dy * r;
      if (x < 0 || y < 0 || x >= N || y >= N) break;
      const q = (y * N + x) * 2;
      if (out[q + 1]) { s += 1 / (r * r); v += out[q] / (r * r); break; }
    }
    fill.push(s ? v / s : 0);
  }
  hole.forEach((k, n) => { if (fill[n]) { out[k] = fill[n]; out[k + 1] = 255; } });
}

// ── a height tile ───────────────────────────────────────────────────────────

/** the ring of pixels round a height tile, so that two tiles agree along the edge they share. */
export const HEIGHT_PAD = 2;
export const HEIGHT_PX = TILE_PX + 2 * HEIGHT_PAD;
export interface HeightTile {
  /** metres above the 3396.19 km sphere, HEIGHT_PX squared. */
  grid: Float32Array;
  /** the same less `baseM`, in Mars radii, as half floats, with every smaller level the vertices read. */
  levels: { w: number; d: Uint16Array }[];
  baseM: number;
  /** two bytes a pixel, dh/dEast and dh/dSouth, encoded as slope_4k.webp is. */
  slope: Uint8Array;
  lowM: number; highM: number;
}
const NO_HEIGHT = -9000;
const slopeByte = (g: number): number => Math.round(127.5 + 127.5 * Math.sign(g) * Math.sqrt(Math.min(Math.abs(g), 1)));

/** Null where the file has no heights at all (the middle of either pole). */
export function heightTile(t: TileId, blocks: Blocks<Float32Array>): HeightTile | null {
  const N = HEIGHT_PX, M = N + 2, w = tileWindow(DEM_FILE, HEIGHT_MAX_LEVEL, t, TILE_PX, HEIGHT_PAD + 1), at = reader(DEM_FILE, w.level, blocks, -9999);
  const h = new Float32Array(M * M);
  let sum = 0, good = 0;
  for (let j = 0, k = 0; j < M; j++) {
    const fy = w.y0 + j * w.step, y0 = Math.floor(fy), b = fy - y0;
    for (let i = 0; i < M; i++, k++) {
      const fx = w.x0 + i * w.step, x0 = Math.floor(fx), a = fx - x0;
      let s = 0, v = 0;
      const add = (m: number, q: number): void => { if (m > NO_HEIGHT) { s += q; v += m * q; } };
      add(at(x0, y0), (1 - a) * (1 - b)); add(at(x0 + 1, y0), a * (1 - b)); add(at(x0, y0 + 1), (1 - a) * b); add(at(x0 + 1, y0 + 1), a * b);
      if (s > 0) { h[k] = v / s; sum += h[k]; good++; } else h[k] = NaN;
    }
  }
  if (good < (M * M) / 2) return null;
  const mean = sum / good;
  if (good < M * M) for (let k = 0; k < h.length; k++) if (Number.isNaN(h[k])) h[k] = mean;
  return finishHeights(h, t);
}

/** `h` = HEIGHT_PX + 2 squared, metres: the slopes, the smaller levels and the packing. */
export function finishHeights(h: Float32Array, t: TileId): HeightTile {
  const N = HEIGHT_PX, M = N + 2, grid = new Float32Array(N * N), slope = new Uint8Array(N * N * 2);
  const span = 180 / 2 ** t.level, dS = ((span / TILE_PX) * Math.PI) / 180 * MARS_RADIUS_M;
  let lowM = Infinity, highM = -Infinity;
  for (let j = 0; j < N; j++) {
    const lat = 90 - t.y * span - ((j - HEIGHT_PAD + 0.5) * span) / TILE_PX, dE = dS * Math.max(0.02, Math.cos((lat * Math.PI) / 180));
    for (let i = 0; i < N; i++) {
      const c = (j + 1) * M + i + 1, k = j * N + i, m = (grid[k] = h[c]);
      if (m < lowM) lowM = m;
      if (m > highM) highM = m;
      slope[k * 2] = slopeByte((h[c + 1] - h[c - 1]) / (2 * dE));
      slope[k * 2 + 1] = slopeByte((h[c + M] - h[c - M]) / (2 * dS));
    }
  }
  const baseM = Math.round(grid[(N >> 1) * N + (N >> 1)]);
  const pack = (a: Float32Array): Uint16Array => { const d = new Uint16Array(a.length); for (let i = 0; i < a.length; i++) d[i] = toHalf((a[i] - baseM) / MARS_RADIUS_M); return d; };
  const levels = [{ w: N, d: pack(grid) }];
  for (let cur = grid, cw = N; cw > 1;) {
    const nw = cw >> 1, next = new Float32Array(nw * nw);
    for (let y = 0; y < nw; y++) for (let x = 0; x < nw; x++) { const i = y * 2 * cw + x * 2; next[y * nw + x] = (cur[i] + cur[i + 1] + cur[i + cw] + cur[i + cw + 1]) / 4; }
    cur = next; cw = nw;
    levels.push({ w: cw, d: pack(cur) });
  }
  return { grid, levels, baseM, slope, lowM, highM };
}

/** where a place falls in a height tile, 0..1 of its own ground (x east, y south); null outside it. */
export function inTile(t: TileId, lonDeg: number, latDeg: number): { x: number; y: number } | null {
  const span = 180 / 2 ** t.level, x = ((((lonDeg + 180) % 360) + 360) % 360) / span - t.x, y = (90 - latDeg) / span - t.y;
  return x >= 0 && x < 1 && y >= 0 && y < 1 ? { x, y } : null;
}
export const tileAt = (level: number, lonDeg: number, latDeg: number): TileId => {
  const span = 180 / 2 ** level;
  return { level, x: Math.floor(((((lonDeg + 180) % 360) + 360) % 360) / span), y: Math.max(0, Math.min(2 ** level - 1, Math.floor((90 - latDeg) / span))) };
};
/** Bilinear height in a tile, metres; `as` = how the chip holds a number. */
export function sampleTileM(h: Pick<HeightTile, "grid" | "baseM">, x: number, y: number, as?: (m: number) => number): number {
  const N = HEIGHT_PX, fx = x * TILE_PX + HEIGHT_PAD - 0.5, fy = y * TILE_PX + HEIGHT_PAD - 0.5;
  const x0 = Math.max(0, Math.min(N - 2, Math.floor(fx))), y0 = Math.max(0, Math.min(N - 2, Math.floor(fy))), a = fx - x0, b = fy - y0;
  const g = (i: number): number => (as ? h.baseM + as(h.grid[i] - h.baseM) : h.grid[i]), i = y0 * N + x0;
  return (g(i) * (1 - a) + g(i + 1) * a) * (1 - b) + (g(i + N) * (1 - a) + g(i + N + 1) * a) * b;
}

// ── unpacking a block ───────────────────────────────────────────────────────

/** Undo the "difference from the pixel to the left" that makes the file smaller. */
export function undoDelta8(b: Uint8Array): Uint8Array {
  for (let y = 0; y < BLOCK; y++) for (let i = y * BLOCK + 1, e = (y + 1) * BLOCK; i < e; i++) b[i] = (b[i] + b[i - 1]) & 255;
  return b;
}
/** The same for heights: each row holds the four bytes of its numbers apart, highest first, as differences. */
export function undoDeltaFloat(b: Uint8Array): Float32Array {
  const out = new Uint8Array(BLOCK * BLOCK * 4), row = BLOCK * 4;
  for (let y = 0; y < BLOCK; y++) {
    const o = y * row;
    for (let i = o + 1; i < o + row; i++) b[i] = (b[i] + b[i - 1]) & 255;
    for (let x = 0; x < BLOCK; x++) for (let k = 0; k < 4; k++) out[o + x * 4 + k] = b[o + (3 - k) * BLOCK + x];     // little endian out
  }
  return new Float32Array(out.buffer);
}
