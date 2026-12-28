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
//      3D terrain asked for full-size tiles up to the horizon. It now takes the
//      sizes MapLibre itself uses above 60 degrees and over terrain: a third as
//      many tiles for the same sharpness on the screen.
//
// It reads MapLibre internals, pinned by groundFill.test.ts against the
// installed source; if one is missing the map behaves as stock.

export interface TileIDLike {
  key: string; overscaledZ: number; wrap: number;
  canonical: { x: number; y: number; z: number };
  scaledTo(z: number): TileIDLike;
}
interface TileLike { tileID: TileIDLike; state?: string; hasData(): boolean; isRenderable(symbolLayer?: boolean): boolean }
type Retained = Record<string, TileIDLike>;
export interface PhotoManagerLike {
  _inViewTiles: { getTileById(key: string): TileLike | undefined; getAllTiles(): TileLike[] };
  _outOfViewCache: { has(id: TileIDLike): boolean };
  _source: { minzoom: number };
  _addTile(id: TileIDLike): TileLike;
  _updateRetainedTiles(ideal: TileIDLike[], zoom: number): Retained;
  update(transform: unknown, terrain?: unknown): void;
  getTile(id: TileIDLike): TileLike | undefined;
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

export interface GroundFill {
  /** every tile the view wants of the photo over this ground tile has arrived (or never will) */
  whole(ground: GroundIDLike): boolean;
  undo(): void;
}
export interface GroundIDLike { equals(o: never): boolean; isChildOf(o: never): boolean }

/** Patch the photo source's tile manager. Null when a piece is missing. */
export function fillCoarseFirst(tm: PhotoManagerLike | null | undefined): GroundFill | null {
  if (!tm || typeof tm._updateRetainedTiles !== "function" || typeof tm._addTile !== "function" || typeof tm.getTile !== "function"
    || typeof tm._inViewTiles?.getTileById !== "function" || typeof tm._outOfViewCache?.has !== "function") return null;
  const stock = tm._updateRetainedTiles;
  let view: TileIDLike[] = [];
  const ruled = new Set<TileLike>(); // tiles whose drawing is decided here, not by MapLibre
  const rule = (t: TileLike, shown: boolean) => { t.isRenderable = shown ? () => t.hasData() : () => false; ruled.add(t); };
  const free = () => { for (const t of ruled) delete (t as Partial<TileLike>).isRenderable; ruled.clear(); };

  const patched = function (this: PhotoManagerLike, ideal: TileIDLike[], zoom: number): Retained {
    free();
    view = ideal;
    const anchors = anchorsFor(ideal, this._source.minzoom);
    for (const id of anchors) this._addTile(id); // asked for first: the queue is first come, first served
    const retain = stock.call(this, ideal, zoom);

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
  const undo = () => { if (tm._updateRetainedTiles === patched) { delete (tm as Partial<PhotoManagerLike>)._updateRetainedTiles; if (tm._updateRetainedTiles !== stock) tm._updateRetainedTiles = stock; } free(); };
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

interface ProviderLike { allowVariableZoom(tr: { pitch?: number }, o: unknown): boolean }
interface TransformLike { pitch?: number; getCoveringTilesDetailsProvider?(): ProviderLike }

/** While this source works out its tiles, far ground may be larger from 30 degrees on. */
export function fewerFarTiles(tm: PhotoManagerLike | null | undefined): (() => void) | null {
  if (!tm || typeof tm.update !== "function") return null;
  const stock = tm.update;
  const patched = function (this: PhotoManagerLike, transform: TransformLike, terrain?: unknown): void {
    const p = transform?.getCoveringTilesDetailsProvider?.();
    if (!p || typeof p.allowVariableZoom !== "function" || !((transform.pitch ?? 0) >= FAR_TILES_FROM_PITCH)) return stock.call(this, transform, terrain);
    const own = Object.prototype.hasOwnProperty.call(p, "allowVariableZoom"), was = p.allowVariableZoom;
    p.allowVariableZoom = () => true;
    try { stock.call(this, transform, terrain); }
    finally { if (own) p.allowVariableZoom = was; else delete (p as Partial<ProviderLike>).allowVariableZoom; }
  };
  tm.update = patched as PhotoManagerLike["update"];
  return () => { if (tm.update === patched) { delete (tm as Partial<PhotoManagerLike>).update; if (tm.update !== stock) tm.update = stock; } };
}

interface MapLike { style?: { tileManagers?: Record<string, PhotoManagerLike | undefined> }; on(ev: string, fn: () => void): unknown }

/** Install both, and `also`, on the photo source as soon as the map has it. What comes back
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
    also?.(tm);
  };
  m.on("style.load", attach);
  attach();
  return { source, whole: (ground) => fill ? fill.whole(ground) : true };
}
