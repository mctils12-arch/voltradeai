// groundFill — new ground is a softer picture for a moment, never a hole or a green sheet.
//
// WHY (owner 2026-12-28, photo of the tilted map following a plane: "It need to
// render way faster and not show tiles"). Where a photo tile has not arrived,
// MapLibre shows a coarser one only if that one happens to be on the map
// already: it neither asks for one nor looks in its own cache of tiles seen a
// moment ago. Ground that comes into view has none, so what showed was the
// pinned level 5 copy under it: one of its pixels is 5 km wide, a flat green
// sheet that ends in a staircase of sharp tiles. The same happened when one of
// several tiles under a coarser one had finished fading in: the coarser one was
// then taken away from all of them.
//
// WHAT THIS DOES, for the photo source only.
//   1. COARSE FIRST. For the tiles in view, two coarser levels are asked for
//      before them (`anchorLevels`), the coarsest reaching past the edge of the
//      view. They stay while the camera moves.
//   2. A missing tile shows the closest coarser one there is, on the map or in
//      the cache, until it arrives. A coarser one nothing needs is not drawn.
//   3. FAR GROUND, FEWER TILES. A map tilted between 30 and 60 degrees without
//      3D terrain asked for full-size tiles up to the horizon, 272 at 60 degrees
//      in a large window. Ground further away now takes larger ones, at the same
//      sharpness on the screen: 123. A phone's view stays as it was.
//   4. GROUND AHEAD. While the camera moves, the tiles it reaches in the next
//      second and a half are asked for after those in view, not drawn.
//   5. GROUND ABOVE. The coarse ground a zoom out will show is there before the
//      zoom out: at each of those levels, a view around the centre. 30 to 50
//      small pictures on a large screen, about 15 on a phone, last in the queue.
//   6. ASK AGAIN. MapLibre never asks again for a tile that failed, so a short
//      refusal by the photo server (seen on the live map that day: a whole view
//      of 267) left the green sheet until the camera went elsewhere.
//
// It reads MapLibre internals, pinned by groundFill.test.ts against the
// installed source; if one is missing the map behaves as stock.

export interface TileIDLike {
  key: string; overscaledZ: number; wrap: number;
  canonical: { x: number; y: number; z: number };
  scaledTo(z: number): TileIDLike;
}
interface TileLike { tileID: TileIDLike; state?: string; hasData(): boolean; isRenderable(symbolLayer?: boolean): boolean; fadeOpacity?: number; resetFadeLogic?(): void }
type Retained = Record<string, TileIDLike>;
export interface PhotoManagerLike {
  _inViewTiles: { getTileById(key: string): TileLike | undefined; getAllTiles(): TileLike[] };
  _outOfViewCache: { has(id: TileIDLike): boolean };
  _source: { minzoom: number; calculateTileZoom?: unknown };
  _addTile(id: TileIDLike): TileLike;
  _updateRetainedTiles(ideal: TileIDLike[], zoom: number): Retained;
  update(transform: unknown, terrain?: unknown): void;
  getTile(id: TileIDLike): TileLike | undefined;
  _reloadTile?(key: string, state: string): Promise<void>;
}

/** Coarse ground is kept at every third level, from this one on. */
export const FIRST_LEVEL = 9;
const STEP = 3;
/** The coarsest ground reaches this far past every tile in view, in tiles of its own size. */
const REACH = 0.35;

/** The coarser level that stands in for a tile of level `z`: two to four up. */
export const anchorLevel = (z: number): number => Math.floor((z - 2) / STEP) * STEP;

/** The coarser levels asked for before a tile of level `z`, coarsest first: every
 *  one down to FIRST_LEVEL (each tile takes its tone from the one above,
 *  photoTone.ts), and never fewer than two. */
export function anchorLevels(z: number, minzoom: number): number[] {
  const out: number[] = [];
  for (let a = anchorLevel(z); a >= Math.max(minzoom, 0) && (out.length < 2 || a >= FIRST_LEVEL); a -= STEP) out.unshift(a);
  return out;
}

/** The coarse tiles for these tiles, coarsest first. */
export function anchorsFor(ideal: readonly TileIDLike[], minzoom: number, idAt: (like: TileIDLike, x: number, y: number) => TileIDLike | null = neighbour): TileIDLike[] {
  const out = new Map<string, TileIDLike>();
  for (const id of ideal) {
    const levels = anchorLevels(id.canonical.z, minzoom);
    levels.forEach((a, i) => {
      const at = id.scaledTo(a);
      if (!out.has(at.key)) out.set(at.key, at);
      if (i > 0 || levels.length < 2) return;
      const size = 2 ** (id.canonical.z - a), px = (id.canonical.x + 0.5) / size, py = (id.canonical.y + 0.5) / size;
      for (const dy of [-REACH, REACH]) for (const dx of [-REACH, REACH]) {
        const x = Math.floor(px + dx), y = Math.floor(py + dy);
        if (x === at.canonical.x && y === at.canonical.y) continue;
        const next = idAt(at, x, y);
        if (next && !out.has(next.key)) out.set(next.key, next);
      }
    });
  }
  return [...out.values()].sort((a, b) => a.canonical.z - b.canonical.z);
}

/** The tile beside `like` at the same level, or null past the edge of the world. */
function neighbour(like: TileIDLike, x: number, y: number): TileIDLike | null {
  const { z } = like.canonical, n = 2 ** z;
  if (x < 0 || y < 0 || x >= n || y >= n) return null;
  const C = like.constructor as new (oz: number, wrap: number, z: number, x: number, y: number) => TileIDLike;
  return new C(z, like.wrap, z, x, y);
}

/** Ground this far ahead of a moving camera is asked for, in ms at its present speed. */
export const AHEAD_MS = 1500;
/** ... at most this many tiles, nearest first. */
const AHEAD_MOST = 48;
/** A camera that crosses more view widths a second than this has jumped. */
const JUMP = 6;

interface CameraLike { center?: { lng: number; lat: number }; width?: number; height?: number; worldSize?: number }
/** Where the camera is going: its way over the last half second, as a share of the world per AHEAD_MS. */
export function createHeading(): { see(tr: CameraLike | null | undefined, now: number): void; ahead(): [number, number] } {
  let seen: { x: number; y: number; t: number }[] = [], way: [number, number] = [0, 0];
  return {
    ahead: () => way,
    see(tr, now) {
      const c = tr?.center;
      way = [0, 0];
      if (!c || !tr?.worldSize || !tr.width) return;
      const s = Math.sin((c.lat * Math.PI) / 180);
      const at = { x: c.lng / 360 + 0.5, y: 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI), t: now };
      const last = seen[seen.length - 1], view = tr.width / tr.worldSize;
      if (last && Math.hypot(at.x - last.x, at.y - last.y) > view * JUMP * Math.max(0.05, (now - last.t) / 1000)) seen = [];
      seen.push(at);
      while (seen.length > 2 && now - seen[1].t >= 500) seen.shift();
      const from = seen[0], dt = now - from.t;
      if (dt < 100 || dt > 3000) { if (dt > 3000) seen = [at]; return; }
      const k = AHEAD_MS / dt, x = (at.x - from.x) * k, y = (at.y - from.y) * k;
      const cut = Math.min(1, (0.75 * view) / (Math.hypot(x, y) || 1)); // never more than most of a view
      way = [x * cut, y * cut];
    },
  };
}

/** The tiles that will be in view once these have moved on by `way`, without those that are:
 *  ground not in view yet first, then ground that is there in a larger tile. */
export function tilesAhead(ideal: readonly TileIDLike[], [dx, dy]: readonly [number, number], idAt: (like: TileIDLike, x: number, y: number) => TileIDLike | null = neighbour): TileIDLike[] {
  if (!dx && !dy) return [];
  const here = new Set(ideal.map((i) => i.key)), levels = [...new Set(ideal.map((i) => i.canonical.z))], fresh = new Map<string, TileIDLike>(), finer = new Map<string, TileIDLike>();
  for (const id of ideal) {
    const { x, y, z } = id.canonical, n = 2 ** z;
    // the edge that goes first, moved on: any tile it reaches will show
    const nx = Math.floor(x + dx * n + (dx > 0 ? 0.999 : 0)), ny = Math.floor(y + dy * n + (dy > 0 ? 0.999 : 0));
    if (nx === x && ny === y) continue;
    const next = idAt(id, nx, ny);
    if (!next || here.has(next.key)) continue;
    (levels.some((l) => l < z && here.has(next.scaledTo(l).key)) ? finer : fresh).set(next.key, next);
  }
  return [...fresh.values(), ...finer.values()].slice(0, AHEAD_MOST);
}

/** The coarsest level kept for a zoom out; below it the pinned level 5 photo is as good. */
export const ABOVE_FROM = 6;
/** What a zoom out will show, before it happens: for every zoom above this one, the coarse
 *  tiles that stand in for a view of this size around the centre. Nearest zoom first. */
export function tilesAbove(like: TileIDLike | undefined, cam: CameraLike | null | undefined, minzoom: number, idAt: (like: TileIDLike, x: number, y: number) => TileIDLike | null = neighbour): TileIDLike[] {
  const c = cam?.center, out: TileIDLike[] = [];
  if (!like || !c || !cam?.width || !cam.height) return out;
  const s = Math.sin((c.lat * Math.PI) / 180), mx = c.lng / 360 + 0.5, my = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
  for (let a = anchorLevel(like.canonical.z); a >= Math.max(ABOVE_FROM, minzoom); a -= STEP) {
    // the widest view this level stands in for is two levels finer; a tile there is at least 181 pixels wide
    const at = like.scaledTo(a), n = 2 ** a, rx = cam.width / (2 * 181 * 4), ry = cam.height / (2 * 181 * 4);
    for (let y = Math.floor(my * n - ry); y <= Math.floor(my * n + ry); y++) for (let x = Math.floor(mx * n - rx); x <= Math.floor(mx * n + rx); x++) {
      const id = idAt(at, x, y);
      if (id) out.push(id);
    }
  }
  return out;
}

export interface GroundFill {
  /** every tile the view wants of the photo over this ground tile has arrived (or never will) */
  whole(ground: GroundIDLike): boolean;
  undo(): void;
}
export interface GroundIDLike { equals(o: never): boolean; isChildOf(o: never): boolean }

/** Patch the photo source's tile manager. Null when a piece is missing. */
export function fillCoarseFirst(tm: PhotoManagerLike | null | undefined, now: () => number = () => performance.now()): GroundFill | null {
  if (!tm || typeof tm._updateRetainedTiles !== "function" || typeof tm._addTile !== "function" || typeof tm.getTile !== "function"
    || typeof tm._inViewTiles?.getTileById !== "function" || typeof tm._outOfViewCache?.has !== "function") return null;
  const stock = tm._updateRetainedTiles, stockUpdate = tm.update;
  const heading = createHeading();
  let cam: CameraLike | null = null;
  const update = function (this: PhotoManagerLike, transform: unknown, terrain?: unknown): void {
    cam = transform as CameraLike;
    heading.see(cam, now());
    stockUpdate.call(this, transform, terrain);
  };
  if (typeof stockUpdate === "function") tm.update = update;
  let view: TileIDLike[] = [];
  const ruled = new Set<TileLike>(); // tiles whose drawing is decided here, not by MapLibre
  const rule = (t: TileLike, shown: boolean) => { t.isRenderable = shown ? () => t.hasData() : () => false; ruled.add(t); };
  const free = () => { for (const t of ruled) delete (t as Partial<TileLike>).isRenderable; ruled.clear(); };

  const patched = function (this: PhotoManagerLike, ideal: TileIDLike[], zoom: number): Retained {
    free();
    view = ideal;
    const next = tilesAhead(ideal, heading.ahead());
    const first = anchorsFor([...ideal, ...next], this._source.minzoom), have = new Set(first.map((id) => id.key));
    const finest = ideal.reduce<TileIDLike | undefined>((a, b) => (a && a.canonical.z >= b.canonical.z ? a : b), undefined);
    const anchors = [...first, ...tilesAbove(finest, cam, this._source.minzoom).filter((id) => !have.has(id.key))];
    for (const id of first) this._addTile(id); // asked for first: the queue is first come, first served
    const retain = stock.call(this, ideal, zoom);
    for (const id of next) { rule(this._addTile(id), false); retain[id.key] = id; } // after everything in view
    for (let i = first.length; i < anchors.length; i++) this._addTile(anchors[i]);

    // 5. A tile that had faded out for sharper ones on the flat map, and is wanted again, is shown again. MapLibre
    //    does this itself, but not over 3D terrain: there it stayed away though loaded, a flat square of the pinned
    //    copy (seen southeast of Charlotte, 2026-12-28, after going from close up and flat to far off and 3D).
    for (const id of ideal) { const t = this._inViewTiles.getTileById(id.key); if (t?.fadeOpacity === 0) t.resetFadeLogic?.(); }

    const wanted = new Set(ideal.map((id) => id.key));
    const standIn = new Set<string>();
    for (const id of ideal) {
      if (this._inViewTiles.getTileById(id.key)?.hasData()) continue;
      for (let z = id.overscaledZ - 1; z >= this._source.minzoom; z--) {
        const up = id.scaledTo(z);
        if (standIn.has(up.key)) break;
        const t = this.getTile(up) ?? (this._outOfViewCache.has(up) ? this._addTile(up) : undefined);
        if (!t?.hasData()) continue;
        standIn.add(up.key);
        retain[up.key] = up;
        if (!wanted.has(up.key)) rule(t, true);
        break;
      }
    }
    for (const id of anchors) {
      const t = this._inViewTiles.getTileById(id.key);
      if (t && !standIn.has(id.key) && !wanted.has(id.key)) rule(t, false);
      retain[id.key] = id;
    }
    return retain;
  };
  tm._updateRetainedTiles = patched;
  const undo = () => { if (tm._updateRetainedTiles === patched) { delete (tm as Partial<PhotoManagerLike>)._updateRetainedTiles; if (tm._updateRetainedTiles !== stock) tm._updateRetainedTiles = stock; }
    if (tm.update === update) { delete (tm as Partial<PhotoManagerLike>).update; if (tm.update !== stockUpdate) tm.update = stockUpdate; }
    free(); };
  const whole = (ground: GroundIDLike) => {
    for (const id of view as (TileIDLike & GroundIDLike)[]) {
      if (!ground.equals(id as never) && !ground.isChildOf(id as never) && !id.isChildOf(ground as never)) continue;
      const t = tm._inViewTiles.getTileById(id.key);
      if (!t || (!t.hasData() && t.state !== "errored")) return false;
    }
    return true;
  };
  return { whole, undo };
}

/** Tilt from which far ground takes larger tiles. */
export const FAR_TILES_FROM_PITCH = 30;
/** ... in a window of at least this many CSS pixels. A phone asks for 40 tiles as it
 *  is, and there the softer distance shows more than ten tiles save. */
export const FAR_TILES_FROM_AREA = 1_000_000;

const log2cos = (a: number) => Math.log2(Math.max(1e-6, Math.cos(a)));
/** The level for ground at a distance, in MapLibre's terms: as many pixels on the
 *  screen as in the middle, and half a step less for ground seen at a slant
 *  (MapLibre's own rule takes a whole one, which left the distance soft). Never
 *  above the middle's: one level up is often another year's photo. */
export function farLevel(middle: number, along: number, up: number, toMiddle: number, fovDeg: number): number {
  const slack = Math.max(0.5, Math.cos((fovDeg * Math.PI) / 360));
  return middle + Math.min(0, Math.log2(toMiddle / Math.hypot(along, up) / slack) + 0.25 * log2cos(Math.atan(along / up)));
}

interface ProviderLike { allowVariableZoom(tr: { pitch?: number }, o: unknown): boolean }
interface TransformLike { pitch?: number; width?: number; height?: number; getCoveringTilesDetailsProvider?(): ProviderLike }

/** While this source works out its tiles, far ground may be larger from 30 degrees on.
 *  Where MapLibre does so itself (over terrain, above 60 degrees, on the globe) nothing changes. */
export function fewerFarTiles(tm: PhotoManagerLike | null | undefined): (() => void) | null {
  if (!tm || typeof tm.update !== "function") return null;
  const stock = tm.update;
  const patched = function (this: PhotoManagerLike, transform: TransformLike, terrain?: unknown): void {
    const p = transform?.getCoveringTilesDetailsProvider?.(), src = this._source;
    if (!p || typeof p.allowVariableZoom !== "function" || !((transform.pitch ?? 0) >= FAR_TILES_FROM_PITCH)
      || !((transform.width ?? 0) * (transform.height ?? 0) >= FAR_TILES_FROM_AREA) || p.allowVariableZoom(transform, { terrain })) return stock.call(this, transform, terrain);
    const own = Object.prototype.hasOwnProperty.call(p, "allowVariableZoom"), was = p.allowVariableZoom, level = src.calculateTileZoom;
    p.allowVariableZoom = () => true;
    src.calculateTileZoom = farLevel;
    try { stock.call(this, transform, terrain); }
    finally { src.calculateTileZoom = level; if (own) p.allowVariableZoom = was; else delete (p as Partial<ProviderLike>).allowVariableZoom; }
  };
  tm.update = patched as PhotoManagerLike["update"];
  return () => { if (tm.update === patched) { delete (tm as Partial<PhotoManagerLike>).update; if (tm.update !== stock) tm.update = stock; } };
}

/** How long to wait before a failed tile is asked for again, in ms; after the last one it stays failed. */
export const ASK_AGAIN_MS = [1500, 4000, 10_000, 30_000, 60_000] as const;

/** Ask again for tiles that failed, as long as they are in view. A tile the server
 *  does not have (404) is not asked for again. Up to half the wait is added at
 *  random, so that a whole view does not come back in one burst. */
export function askAgain(tm: PhotoManagerLike | null | undefined, wait: (f: () => void, ms: number) => void = (f, ms) => { setTimeout(f, ms); }): (() => void) | null {
  const src = tm?._source as { loadTile?(t: TileLike): Promise<unknown> } | undefined;
  if (!tm || typeof src?.loadTile !== "function" || typeof tm._reloadTile !== "function") return null;
  const stock = src.loadTile, own = Object.prototype.hasOwnProperty.call(src, "loadTile");
  const failed = new WeakMap<TileLike, number>();
  const patched = async function (this: unknown, tile: TileLike): Promise<unknown> {
    try { const r = await stock.call(this ?? src, tile); failed.delete(tile); return r; }
    catch (e) {
      const n = failed.get(tile) ?? 0, ms = ASK_AGAIN_MS[n];
      if (ms !== undefined && (e as { status?: number } | undefined)?.status !== 404) {
        failed.set(tile, n + 1);
        wait(() => { if (tile.state === "errored" && tm._inViewTiles.getTileById(tile.tileID.key) === tile) void tm._reloadTile!(tile.tileID.key, "loading"); }, ms * (1 + Math.random() / 2));
      }
      throw e;
    }
  };
  src.loadTile = patched;
  return () => { if (src.loadTile !== patched) return; if (own) src.loadTile = stock; else delete src.loadTile; };
}

interface MapLike { style?: { tileManagers?: Record<string, PhotoManagerLike | undefined> }; on(ev: string, fn: () => void): unknown }

/** Install all of it, and `also`, on the photo source as soon as the map has it. What comes back
 *  answers the terrain's question "is the photo over this ground complete?". */
export function installGroundFill(map: unknown, source: string, also?: (tm: PhotoManagerLike) => void): { source: string; whole(ground: GroundIDLike): boolean } {
  const m = map as MapLike;
  let on: PhotoManagerLike | undefined, fill: GroundFill | null = null;
  const attach = () => {
    const tm = m.style?.tileManagers?.[source];
    if (!tm || tm === on) return;
    on = tm;
    fill = fillCoarseFirst(tm);
    fewerFarTiles(tm);
    askAgain(tm);
    also?.(tm);
  };
  m.on("style.load", attach);
  attach();
  return { source, whole: (ground) => fill ? fill.whole(ground) : true };
}
