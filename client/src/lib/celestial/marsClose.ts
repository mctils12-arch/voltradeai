// marsClose: the sharpest pictures and heights there are of the ground round Mars's rovers and landers, 0.3 m and 2.5 m a
// cell against 5 and 18 for the rest of the planet (2026-12-29, owner: "can we build off of all the info to build a better
// map? All that's available"). Pure; marsTileWorker.ts fetches, marsGlobe.ts draws.
//
// FROM HiRISE, the big camera on Mars Reconnaissance Orbiter (NASA/JPL-Caltech/University of Arizona, public domain), as
// USGS put it on maps (astrogeo-ard on AWS). A picture there lies up to 1.5 km off the planet-wide mosaic and has its own
// brightness, so scripts/mars_close_bake.py lays each on the mosaic by the ground they share, evens it to it and runs it
// out into it at the edge: a patch is a finished piece of the map, and nothing here has to blend.
//
// A PATCH is two by two tiles of level 14, 1.3 km a side, round one craft: 7 MB for all of them, fetched a piece at a time.
import { CTX_MAX_LEVEL, HEIGHT_LEVELS, HEIGHT_MAX_LEVEL, HEIGHT_PX, TILE_PX, finishHeights, heightLevelFor, levelMetres, tileAt, type HeightTile } from "./marsTiles.ts";
import type { TileId } from "../../render/tileCore.ts";

export interface ClosePatch {
  site: string;
  /** the corner the four level 14 tiles share: x-1 to x, y-1 to y. */
  x: number; y: number;
  /** measured from two pictures (stereo). Without them the ground keeps the planet-wide estimate. */
  heights: boolean;
}
export const CLOSE_PATCHES: readonly ClosePatch[] = [
  { site: "curiosity", x: 28890, y: 8632, heights: true }, { site: "perseverance", x: 23414, y: 6514, heights: false }, { site: "ingenuity", x: 23422, y: 6508, heights: false },
  { site: "insight", x: 28728, y: 7782, heights: true }, { site: "zhurong", x: 26390, y: 5910, heights: true }, { site: "opportunity", x: 15897, y: 8404, heights: true },
  { site: "spirit", x: 32361, y: 9521, heights: true }, { site: "beagle2", x: 24615, y: 7142, heights: false }, { site: "pathfinder", x: 13357, y: 6454, heights: true },
  { site: "viking1", x: 12020, y: 6165, heights: true }, { site: "viking2", x: 28606, y: 3853, heights: true },
];
/** the level a patch begins at, the finest its pictures have, and the one its heights are kept at. */
export const CLOSE_FROM = 14, CLOSE_TO = 17, CLOSE_HEIGHT_LEVEL = 14;

/** half a patch's side and its middle, radians. */
export const CLOSE_HALF = Math.PI / 2 ** CLOSE_FROM;
export const closeMiddle = (p: ClosePatch): { lon: number; lat: number } => ({ lon: p.x * CLOSE_HALF - Math.PI, lat: Math.PI / 2 - p.y * CLOSE_HALF });

const byTile = new Map<string, ClosePatch>();
for (const p of CLOSE_PATCHES) for (const x of [p.x - 1, p.x]) for (const y of [p.y - 1, p.y]) {
  byTile.set(`${x}/${y}`, p);
}
const above = new Set<string>();
for (const k of Array.from(byTile.keys())) { const [x, y] = k.split("/").map(Number); for (let l = CLOSE_FROM - 1; l >= 0; l--) above.add(`${l}/${x >> (CLOSE_FROM - l)}/${y >> (CLOSE_FROM - l)}`); }

/** the patch a tile lies in: null for one coarser than a patch, and for all other ground. */
export function patchOf(t: TileId): ClosePatch | null {
  if (t.level < CLOSE_FROM) return null;
  const s = t.level - CLOSE_FROM;
  return byTile.get(`${t.x >> s}/${t.y >> s}`) ?? null;
}
export const patchAt = (lonDeg: number, latDeg: number): ClosePatch | null => patchOf(tileAt(CLOSE_FROM, lonDeg, latDeg));
/** does a patch lie inside this coarser tile, so that it is worth cutting on toward it? */
export const leadsToPatch = (t: TileId): boolean => above.has(`${t.level}/${t.x}/${t.y}`);

/** the finest picture level a tile can show: its own, inside a patch down to 17, elsewhere no finer than the mosaic. */
export const pictureLevelOf = (t: TileId): number => Math.min(t.level, patchOf(t) ? CLOSE_TO : CTX_MAX_LEVEL);
/** the height level a drawn tile uses, 0 where the planet-wide grid is fine enough. */
export const heightLevelOf = (t: TileId): number => (t.level > CLOSE_HEIGHT_LEVEL && patchOf(t)?.heights ? CLOSE_HEIGHT_LEVEL : heightLevelFor(t.level));
/** the level kept under those while they load, 0 for none. */
export const coarserHeights = (level: number): number => (level === CLOSE_HEIGHT_LEVEL ? HEIGHT_MAX_LEVEL : level > HEIGHT_LEVELS[0] ? level - 2 : 0);
/** may the ground be cut finer for the sake of its picture? */
export const marsCanSplit = (t: TileId): boolean => t.level < CTX_MAX_LEVEL || (t.level < CLOSE_FROM ? leadsToPatch(t) : t.level < CLOSE_TO && !!patchOf(t));

/** Metres per texel of the finest picture there is at a place. */
export const marsMetresPerTexel = (lonDeg: number, latDeg: number): number => levelMetres(patchAt(lonDeg, latDeg) ? CLOSE_TO : CTX_MAX_LEVEL);
/** Lowest useful camera height over a place, metres: the finest texel spans about three screen pixels there. */
export const marsMinAltitudeM = (lonDeg: number, latDeg: number, k: number): number => Math.max(patchAt(lonDeg, latDeg) ? 60 : 400, (marsMetresPerTexel(lonDeg, latDeg) * Math.max(1, k)) / 3);

// ── the files ───────────────────────────────────────────────────────────────

/** Each picture file is SHEET pixels square: `<site>.webp` the whole patch at level 15, `<site>_<col><row>.webp` one of its
 *  sixteen level 15 tiles at level 17. */
export const SHEET = 1024;
/** where a tile is in the files: which one, how many of its pixels make one of the tile's, and where the tile begins. */
export function sheetFor(p: ClosePatch, t: TileId): { file: string; step: number; x: number; y: number } {
  const n = t.level - CLOSE_FROM, tx = t.x - ((p.x - 1) << n), ty = t.y - ((p.y - 1) << n);      // tiles from the patch's corner
  if (t.level <= 15) { const step = 1 << (15 - t.level); return { file: `close/${p.site}.webp`, step, x: tx * TILE_PX * step, y: ty * TILE_PX * step }; }
  const col = tx >> (t.level - 15), row = ty >> (t.level - 15), step = 1 << (CLOSE_TO - t.level), one = 1 << (t.level - 15);
  return { file: `close/${p.site}_${col}${row}.webp`, step, x: (tx % one) * TILE_PX * step, y: (ty % one) * TILE_PX * step };
}
/** One tile in the form marsTiles.ts's levelTile makes: the grey, and 255 for "there is a picture". */
export function closeTile(sheet: Uint8Array, at: { step: number; x: number; y: number }): Uint8Array {
  const N = TILE_PX, out = new Uint8Array(N * N * 2), { step } = at, area = step * step;
  for (let j = 0, k = 0; j < N; j++) for (let i = 0; i < N; i++, k += 2) {
    let s = 0;
    for (let b = 0; b < step; b++) for (let a = 0, q = (at.y + j * step + b) * SHEET + at.x + i * step; a < step; a++) s += sheet[q + a];
    out[k] = Math.max(1, Math.round(s / area));
    out[k + 1] = 255;
  }
  return out;
}

/** `<site>.bin`, inflated: the base in metres, then for every cell the change from the one to its west in tenths of a metre,
 *  all the low bytes and then all the high ones. The patch is two tiles a side and three cells more all round. */
export const CLOSE_GRID = 2 * TILE_PX + 6;
export const CLOSE_BYTES = 2 + 2 * CLOSE_GRID * CLOSE_GRID;
export function parseCloseHeights(raw: Uint8Array): Float32Array {
  const G = CLOSE_GRID, n = G * G, out = new Float32Array(n);
  if (raw.length !== CLOSE_BYTES) throw new Error(`a height file of ${raw.length} bytes`);
  const i16 = (lo: number, hi: number): number => ((lo | (hi << 8)) << 16) >> 16, base = i16(raw[0], raw[1]);
  for (let y = 0, i = 0; y < G; y++) for (let x = 0, v = 0; x < G; x++, i++) { v += i16(raw[2 + i], raw[2 + n + i]); out[i] = base + v / 10; }
  return out;
}
/** one level 14 tile out of the patch's heights. */
export function closeHeightTile(p: ClosePatch, t: TileId, grid: Float32Array): HeightTile {
  const M = HEIGHT_PX + 2, h = new Float32Array(M * M), ox = (t.x - p.x + 1) * TILE_PX, oy = (t.y - p.y + 1) * TILE_PX;
  for (let j = 0; j < M; j++) h.set(grid.subarray((oy + j) * CLOSE_GRID + ox, (oy + j) * CLOSE_GRID + ox + M), j * M);
  return finishHeights(h, t);
}
