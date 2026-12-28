// THE WORLD GRID behind the 3D map: every built place is cut into web-mercator z15 tiles (about 1 km), so an area can
// be added, widened or rebuilt one tile at a time. Files are content-named: a rebuilt tile is a new name.
//
// index.json: { base, tiles: { "x/y": { b?: [file, buildings, bytes], o?: [same], s?: [same], r?: [roof photo], t?: [trees, cells, bytes] } } }
// "o" holds buildings whose outline or height comes from OpenStreetMap (ODbL, share-alike), kept apart from the rest;
// "s" the shapes of famous buildings that upright blocks cannot give (scripts/city3d/landmarks.py), beside the same tile's "o".
// Buildings are solid shapes (meshTile.ts); trees are grown as splats from a height grid (treeTile.ts); the ground is the map's own terrain.

export const TILE_Z = 15;
export type Kind = "b" | "o" | "s" | "r" | "t";
export type TileFile = [file: string, count: number, bytes: number];
export interface GridIndex { base: string; tiles: Record<string, Partial<Record<Kind, TileFile>>> }

/** Below this zoom a building is a few pixels: the map itself is the better picture. */
export const MIN_ZOOM = 12.6;

/** What one device draws at one quality step. The governor (quality.ts) picks the step from measured frame times. */
export type RoofPx = 224 | 448 | 896;
export interface Quality { radiusM: number; tiles: number; treeM: number; treeSplats: number; roofPx: RoofPx; sharpRoofM: number }
export const STEPS: readonly Quality[] = [
  { radiusM: 2500, tiles: 10, treeM: 0, treeSplats: 0, roofPx: 448, sharpRoofM: 500 },
  { radiusM: 4500, tiles: 26, treeM: 900, treeSplats: 300_000, roofPx: 448, sharpRoofM: 900 },
  { radiusM: 6500, tiles: 52, treeM: 1700, treeSplats: 600_000, roofPx: 896, sharpRoofM: 900 },
  { radiusM: 9000, tiles: 90, treeM: 2800, treeSplats: 1_100_000, roofPx: 896, sharpRoofM: 1600 },
  { radiusM: 13_000, tiles: 150, treeM: 4500, treeSplats: 2_000_000, roofPx: 896, sharpRoofM: 2600 },
];

export interface Want { key: string; x: number; y: number; dist: number; trees: boolean; roofPx: RoofPx }
export interface View { x: number; y: number; zoom: number; unitsPerM: number; mercToClip?: ArrayLike<number> }

/** Is any part of the tile (ground to 550 m up) inside the picture, with a margin so a small turn finds it ready? */
export function tileInView(m: ArrayLike<number>, x: number, y: number, unitsPerM: number, margin = 1.35): boolean {
  const w = 1 / 2 ** TILE_Z; let l = 0, r = 0, b = 0, t = 0, back = 0;
  for (let i = 0; i < 8; i++) {
    const px = (x + (i & 1)) * w, py = (y + ((i >> 1) & 1)) * w, pz = i & 4 ? 550 * unitsPerM : 0;
    const cx = m[0] * px + m[4] * py + m[8] * pz + m[12], cy = m[1] * px + m[5] * py + m[9] * pz + m[13], cw = m[3] * px + m[7] * py + m[11] * pz + m[15];
    if (cw <= 0) back++;
    if (cx < -margin * cw) l++; if (cx > margin * cw) r++; if (cy < -margin * cw) b++; if (cy > margin * cw) t++;
  }
  return !(l === 8 || r === 8 || b === 8 || t === 8 || back === 8);
}

/** What the picture is about. The map counts from the point in the middle of the screen, and a low camera that looks along
 *  the streets puts that point miles past the buildings it stands among: never further ahead than twice the camera's height. */
export function lookedAt(c: { lng: number; lat: number }, zoom: number, eye?: { lng: number; lat: number; altM: number }): { lng: number; lat: number; zoom: number } {
  if (!eye || !(eye.altM > 0)) return { lng: c.lng, lat: c.lat, zoom };
  const k = 111_320, away = Math.hypot((c.lng - eye.lng) * Math.cos((c.lat * Math.PI) / 180), c.lat - eye.lat) * k, most = Math.max(800, eye.altM * 2);
  if (!(away > most)) return { lng: c.lng, lat: c.lat, zoom };
  const f = most / away;
  return { lng: eye.lng + (c.lng - eye.lng) * f, lat: eye.lat + (c.lat - eye.lat) * f, zoom: zoom + Math.log2(Math.hypot(away, eye.altM) / Math.hypot(most, eye.altM)) };
}

/** The tiles this picture needs, nearest first, inside the quality step's limits. Nothing off screen is asked for. */
export function wanted(index: GridIndex, v: View, q: Quality): Want[] {
  if (v.zoom < MIN_ZOOM) return [];
  const world = 2 ** TILE_Z, tx = v.x * world, ty = v.y * world, edge = 1 / world / v.unitsPerM, r = Math.ceil(q.radiusM / edge), out: Want[] = [];
  for (let y = Math.floor(ty) - r; y <= Math.floor(ty) + r; y++) for (let x = Math.floor(tx) - r; x <= Math.floor(tx) + r; x++) {
    const key = `${x}/${y}`, t = index.tiles[key];
    if (!t) continue;
    const dist = Math.hypot(Math.max(x - tx, tx - x - 1, 0), Math.max(y - ty, ty - y - 1, 0)) * edge;
    if (dist > q.radiusM || (v.mercToClip && !tileInView(v.mercToClip, x, y, v.unitsPerM))) continue;
    out.push({ key, x, y, dist, trees: !!t.t && dist < q.treeM, roofPx: dist < q.sharpRoofM ? q.roofPx : dist < q.sharpRoofM * 3 ? 448 : 224 });
  }
  return out.sort((a, b) => a.dist - b.dist || (a.key < b.key ? -1 : 1)).slice(0, q.tiles);
}

export const CITY_PREF_KEY = "vt-3d-city";
/** On unless switched off here, or the browser asks to save data. */
export function readCityPref(): boolean {
  let stored: string | null = null;
  try { stored = localStorage.getItem(CITY_PREF_KEY); } catch { stored = null; /* storage blocked: the default */ }
  if (stored) return stored === "on";
  return !(navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;
}
