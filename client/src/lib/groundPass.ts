// groundPass — the 3D ground on the screen for less work, the picture the same.
//
// WHY (owner, 2026-12-28: "the 3D terrain is a huge issue … from the beginning").
// Every frame the camera moves, the graphics chip draws every ground tile twice:
// for the depths the labels fade behind, and as you see it. On the owner's laptop
// that is about 19 of 27 ms. Two parts of it are for nothing:
//   1. MapLibre draws the tiles in no order. A far tile drawn first is painted
//      over by a nearer one, and so are the curtains that hang from each edge
//      of a tile to close cracks (13 km deep at zoom 9).
//   2. a tile is drawn whole when a corner of it is in view: 74,000 triangles.
//
// WHAT THIS DOES.
//   A. frontFirst: the nearest tile first. The chip then skips what is hidden.
//   B. inViewOnly: each tile's triangles are stored in 8 by 8 blocks, and only
//      the blocks in view are handed over. The same triangles, in another order.
//
// It reads MapLibre internals, pinned by groundPass.test.ts; if one is missing
// that part stays as MapLibre has it.

import { GLOBE_RADIUS_M } from "./orbital/occlusion";

type Restore = () => void;
const EXTENT = 8192, EARTH_M = GLOBE_RADIUS_M;
/** blocks along a tile's side */
export const BLOCKS = 8;
/** cells of a band inside a block: the chip still remembers a corner when the next row needs it */
const BAND = 8;

interface TileIDLike { key: string; canonical: { z: number; x: number; y: number }; wrap: number }
interface TileLike { tileID: TileIDLike }
export interface ProjectionLike {
  mainMatrix: ArrayLike<number>; fallbackMatrix: ArrayLike<number>;
  tileMercatorCoords: ArrayLike<number>; projectionTransition: number;
}
interface TransformLike { modelViewProjectionMatrix?: ArrayLike<number>; getProjectionData(p: object): ProjectionLike }
interface Segment { vertexOffset: number; primitiveOffset: number; vertexLength: number; primitiveLength: number; vaos: Record<string, unknown> }
interface MeshLike { vertexBuffer: unknown; indexBuffer: { buffer?: unknown }; segments: { get(): Segment[] }; destroy(): void }
interface PainterLike {
  transform: TransformLike;
  style?: { projection?: { transitionState?: number } };
  context: {
    gl: { ELEMENT_ARRAY_BUFFER: number; bufferSubData(target: number, at: number, data: Uint16Array): void };
    unbindVAO?(): void; bindElementBuffer?: { set(b: unknown): void };
  };
}
export interface TerrainLike {
  painter: PainterLike; meshSize: number;
  tileManager: { getRenderableTiles(): TileLike[] };
  getTerrainMesh(id: TileIDLike): MeshLike;
  getMinMaxElevation(id: TileIDLike): { minElevation: number | null; maxElevation: number | null };
}

const none: Restore = () => undefined;
/** put a method over an object's own or its class's, and give it back as it was */
function over<T extends object, K extends keyof T>(o: T, k: K, f: T[K]): Restore {
  const own = Object.prototype.hasOwnProperty.call(o, k), stock = o[k];
  o[k] = f;
  return () => { if (o[k] !== f) return; if (own) o[k] = stock; else delete (o as Partial<T>)[k]; };
}
const projectionOf = (t: TerrainLike, id: TileIDLike) => t.painter.transform.getProjectionData({ overscaledTileID: id, applyTerrainMatrix: false, applyGlobeMatrix: true });

/** Where MapLibre's ground shader puts points of a tile, as clip x, y, w. A grid of
 *  (n+1) by (n+1) points at one height. */
export function gridOnScreen(p: ProjectionLike, n: number, elevation: number, out: Float64Array): Float64Array {
  const t = p.projectionTransition, m = p.mainMatrix, f = t > 0 ? p.fallbackMatrix : m, [mx, my, sx, sy] = Array.from(p.tileMercatorCoords);
  for (let j = 0, i = 0; j <= n; j++) {
    const y = (j / n) * EXTENT, s = 2 * Math.atan(Math.exp(Math.PI - (my + sy * y) * Math.PI * 2)) - Math.PI / 2;
    const sin = Math.sin(s), cos = Math.cos(s), r = 1 + elevation / EARTH_M;
    for (let k = 0; k <= n; k++, i += 3) {
      const x = (k / n) * EXTENT;
      let cx = f[0] * x + f[4] * y + f[8] * elevation + f[12], cy = f[1] * x + f[5] * y + f[9] * elevation + f[13], cw = f[3] * x + f[7] * y + f[11] * elevation + f[15];
      if (t > 0) {
        const a = (mx + sx * x) * Math.PI * 2 + Math.PI, X = Math.sin(a) * cos * r, Y = sin * r, Z = Math.cos(a) * cos * r;
        cx += (m[0] * X + m[4] * Y + m[8] * Z + m[12] - cx) * t; cy += (m[1] * X + m[5] * Y + m[9] * Z + m[13] - cy) * t; cw += (m[3] * X + m[7] * Y + m[11] * Z + m[15] - cw) * t;
      }
      out[i] = cx; out[i + 1] = cy; out[i + 2] = cw;
    }
  }
  return out;
}

// ── A. the nearest tile first ───────────────────────────────────────────────

const nearGrid = new Float64Array(27);
/** How near the camera a tile comes, for sorting. */
function nearness(p: ProjectionLike): number {
  gridOnScreen(p, 2, 0, nearGrid);
  let w = Infinity, all = 0;
  for (let i = 2; i < 27; i += 3) { w = Math.min(w, nearGrid[i]); all += nearGrid[i]; }
  return Math.max(0, w) + all * 1e-6; // the tiles around the camera itself: the closer middle first
}

export function frontFirst(terrain: TerrainLike | null | undefined): Restore {
  const tm = terrain?.tileManager, stock = tm?.getRenderableTiles;
  if (!terrain || !tm || typeof stock !== "function" || typeof terrain.painter?.transform?.getProjectionData !== "function") return none;
  let kept: { sig: string; order: Map<string, number> } | null = null;
  const sorted = function (this: unknown): TileLike[] {
    const tiles = stock.call(tm);
    if (tiles.length < 2) return tiles;
    const m = terrain.painter.transform.modelViewProjectionMatrix, sig = `${m ? Array.from(m).join() : ""}|${terrain.painter.style?.projection?.transitionState}|${tiles.length}|${tiles[0].tileID.key}`;
    if (!m || kept?.sig !== sig || !tiles.every((t) => kept!.order.has(t.tileID.key))) {
      const near = tiles.map((t) => [t.tileID.key, nearness(projectionOf(terrain, t.tileID))] as const).sort((a, b) => a[1] - b[1]);
      kept = { sig, order: new Map(near.map(([k], i) => [k, i])) };
    }
    const { order } = kept!;
    return tiles.slice().sort((a, b) => order.get(a.tileID.key)! - order.get(b.tileID.key)!);
  };
  return over(tm, "getRenderableTiles", sorted);
}

// ── B. only the blocks in view ──────────────────────────────────────────────

/** The ground mesh's cells, n by n, block by block. The corners of each triangle are MapLibre's. */
export function blockedCells(n: number, blocks = BLOCKS): Uint16Array {
  const row = n + 1, side = n / blocks, out = new Uint16Array(6 * n * n);
  let i = 0;
  for (let by = 0; by < blocks; by++) for (let bx = 0; bx < blocks; bx++)
    for (let x0 = bx * side; x0 < (bx + 1) * side; x0 += BAND) for (let y = by * side; y < (by + 1) * side; y++)
      for (let x = x0; x < Math.min((bx + 1) * side, x0 + BAND); x++) {
        const q = y * row + x;
        out[i++] = q; out[i++] = q + row; out[i++] = q + row + 1;
        out[i++] = q; out[i++] = q + row + 1; out[i++] = q + 1;
      }
  return out;
}

const LOW = new Float64Array(3 * (BLOCKS + 1) ** 2), HIGH = new Float64Array(3 * (BLOCKS + 1) ** 2);
/** A block just outside the picture still counts as in it: the grid is straight between its points, the ground is not. */
const EDGE = 1.03;

/** Which blocks can show, row by row. A block is left out only when all eight of its
 *  corners (its ground at the tile's lowest and highest) are off the same side. */
export function blocksInView(p: ProjectionLike, low: number, high: number, out: Uint8Array = new Uint8Array(BLOCKS * BLOCKS)): Uint8Array {
  gridOnScreen(p, BLOCKS, low, LOW); gridOnScreen(p, BLOCKS, high, HIGH);
  for (let by = 0; by < BLOCKS; by++) for (let bx = 0; bx < BLOCKS; bx++) {
    let l = 0, r = 0, b = 0, t = 0, behind = 0;
    for (const g of [LOW, HIGH]) for (const c of [0, 1, BLOCKS + 1, BLOCKS + 2]) {
      const i = (by * (BLOCKS + 1) + bx + c) * 3, x = g[i], y = g[i + 1], w = g[i + 2] * EDGE;
      if (x < -w) l++; if (x > w) r++; if (y < -w) b++; if (y > w) t++; if (w <= 0) behind++;
    }
    out[by * BLOCKS + bx] = l === 8 || r === 8 || b === 8 || t === 8 || behind === 8 ? 0 : 1;
  }
  return out;
}

export function inViewOnly(terrain: TerrainLike | null | undefined): Restore {
  const stock = terrain?.getTerrainMesh, ctx = terrain?.painter?.context, n = terrain?.meshSize ?? 0;
  if (!terrain || typeof stock !== "function" || typeof terrain.getMinMaxElevation !== "function" || typeof terrain.painter?.transform?.getProjectionData !== "function"
    || typeof ctx?.unbindVAO !== "function" || typeof ctx.bindElementBuffer?.set !== "function" || !n) return none;
  const blocked = new WeakMap<MeshLike, number>();
  let sig = "", kept = new Map<string, MeshLike>();
  const seen = new Uint8Array(BLOCKS * BLOCKS);
  const part = function (this: TerrainLike, id: TileIDLike): MeshLike {
    const mesh = stock.call(this, id), whole = mesh.segments.get()[0], size = this.meshSize;
    if (!Number.isInteger(size / BLOCKS) || !mesh.indexBuffer.buffer || !whole) return mesh;
    if (!blocked.has(mesh)) {
      const c = this.painter.context;
      c.unbindVAO!(); // the buffer in use belongs to whichever mesh is bound
      c.bindElementBuffer!.set(mesh.indexBuffer.buffer);
      c.gl.bufferSubData(c.gl.ELEMENT_ARRAY_BUFFER, 0, blockedCells(size));
      blocked.set(mesh, size);
    }
    const m = this.painter.transform.modelViewProjectionMatrix, now = m ? `${Array.from(m).join()}|${this.painter.style?.projection?.transitionState}` : "";
    if (!m || now !== sig) { sig = now; kept = new Map(); }
    const { minElevation: lo, maxElevation: hi } = this.getMinMaxElevation(id), key = `${id.key}|${lo}|${hi}`;
    let r = kept.get(key);
    if (r) return r;
    blocksInView(projectionOf(this, id), Math.min(0, lo ?? 0), Math.max(0, hi ?? 0), seen);
    const segs: Segment[] = [], per = (size / BLOCKS) ** 2 * 2, all = 2 * size * size;
    // one set of vertex settings for all of them: the buffers are the same
    const add = (from: number, count: number) => { const l = segs[segs.length - 1]; if (l && l.primitiveOffset + l.primitiveLength === from) l.primitiveLength += count; else segs.push({ ...whole, primitiveOffset: from, primitiveLength: count, vaos: whole.vaos }); };
    for (let i = 0; i < seen.length; i++) if (seen[i]) add(i * per, per);
    if (segs.length) add(all, whole.primitiveLength - all); // the curtains along the edges
    r = Object.create(mesh, { segments: { value: { get: () => segs } } }) as MeshLike;
    kept.set(key, r);
    return r;
  };
  return over(terrain, "getTerrainMesh", part);
}

// ── both, on a map ──────────────────────────────────────────────────────────

/** Each switch of the terrain makes a new object, so this is asked before every frame. */
export function installGroundPass(map: { terrain?: unknown } | null | undefined): { look(): void; restore: Restore } {
  let on: unknown = null, undo: Restore[] = [];
  const restore = () => { undo.forEach((f) => f()); undo = []; on = null; };
  return {
    look() {
      const t = map?.terrain ?? null;
      if (t === on) return;
      restore();
      on = t;
      if (t) undo = [frontFirst(t as TerrainLike), inViewOnly(t as TerrainLike)];
    },
    restore,
  };
}
