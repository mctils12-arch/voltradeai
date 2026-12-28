// wideTiles — after a fast zoom out the lines, borders and names are there, not on their way.
//
// WHY (owner on a call, 2026-12-28: "when I zoom back out really fast, it
// populates everything else"). Zoom out from a street to a country and every
// layer starts from nothing. Two causes in MapLibre 5.24:
//   1. it keeps no wider tile than the ones on the screen, and it doesn't look in
//      its own cache for one: a tile that is missing is a hole until it arrives.
//   2. a zoom out crosses nine levels in a second. At each one every layer asks
//      for a full view of tiles and gives them up a moment later. With 100 layers
//      that is thousands of requests in front of the ones the view ends on.
//
// WHAT THIS DOES, for layers made of points, lines and areas.
//   A. KEPT WIDE. While the map is still, each layer's tiles for two wider views
//      around the centre are prepared and put in MapLibre's own cache, the widest
//      first. They are not drawn, and nothing on the screen moves for them. A layer
//      whose data changed in the last minute (planes, ships) is left alone.
//   B. SHOWN AT ONCE. A tile that is missing shows the closest wider one there is,
//      on the map or in the cache, until it arrives.
//   C. NO STOPS ON THE WAY. While the zoom crosses more than five levels a second,
//      tiles that are not there are not asked for. The moment it slows they are.
//
// The photo has its own: groundFill.ts. NOTHING IS LEFT OUT: the same tiles end up
// on the screen. It reads MapLibre internals, pinned by wideTiles.test.ts; a
// source where one is missing behaves as stock.

interface TileIDLike {
  key: string; overscaledZ: number; wrap: number;
  canonical: { x: number; y: number; z: number };
  scaledTo(z: number): TileIDLike;
  overscaleFactor(): number;
}
interface TileLike { tileID: TileIDLike; state?: string; aborted?: boolean; hasData(): boolean; getExpiryTimeout?(): number | undefined }
interface SourceLike { type: string; minzoom: number; maxzoom: number; tileSize: number; hasTile?(id: TileIDLike): boolean; loadTile(t: TileLike): Promise<unknown>; abortTile?(t: TileLike): unknown; unloadTile?(t: TileLike): unknown }
interface CacheLike { max: number; has(id: TileIDLike): boolean; get(id: TileIDLike): TileLike | null; add(id: TileIDLike, t: TileLike, expires?: number): unknown; reset(): unknown }
type Kept = Record<string, TileIDLike>;
export interface ManagerLike {
  used?: boolean; _sourceLoaded?: boolean; _source: SourceLike;
  _inViewTiles: { getTileById(key: string): TileLike | undefined; getAllTiles(): TileLike[] };
  _outOfViewCache: CacheLike;
  _addTile(id: TileIDLike): TileLike;
  _retainLoadedChildren(keep: Kept, missing: Set<TileIDLike>): Set<TileIDLike>;
  _updateRetainedTiles(ideal: TileIDLike[], zoom: number): Kept;
}
interface CameraLike { zoom: number; width: number; height: number; center: { lng: number; lat: number } }
interface MapLike {
  style?: { tileManagers?: Record<string, ManagerLike | undefined> };
  transform?: CameraLike;
  _update?(): unknown;
  isMoving?(): boolean;
  on(ev: string, f: () => void): unknown; off(ev: string, f: () => void): unknown;
}

/** Levels a second from which a tile on the way is not worth asking for: it takes longer to come than it would show. */
export const FAST_LEVELS_S = 5;
/** Wider views kept: this many levels apart. */
export const LEVELS_APART = 5;
/** Tiles kept at most, all layers together, on a large screen and on a small one. */
export const WIDE_MOST = 1800, WIDE_MOST_SMALL = 500;
/** A layer whose data changed this recently is a live one. */
const LIVE_MS = 60_000;
/**
 * Going at once, and the next one only when the page has time to spare. Six at
 * once kept every worker busy, and a still map with 43 layers fell from 59 to 43
 * to 49 frames a second for as long as it took (owner's PC, 2026-12-28).
 */
const AT_ONCE = 2;
/** A page without time to spare gets one all the same, this seldom. */
const SPARE_MS = 400;
const whenSpare = (f: () => void): unknown => typeof requestIdleCallback === "function" ? requestIdleCallback(() => f(), { timeout: SPARE_MS }) : setTimeout(f, 50);

/** The screen's own tiles come first: this long after the last movement. */
const REST_MS = 1500;

type Restore = () => void;
type IdAt = (like: TileIDLike, x: number, y: number) => TileIDLike | null;
const idAt: IdAt = (like, x, y) => {
  const { z } = like.canonical, n = 2 ** z;
  if (x < 0 || y < 0 || x >= n || y >= n) return null;
  return new (like.constructor as new (oz: number, wrap: number, z: number, x: number, y: number) => TileIDLike)(z, like.wrap, z, x, y);
};

/** The levels kept for a view at `z`, widest first. */
export function wideLevels(z: number, minzoom: number): number[] {
  const out: number[] = [];
  for (let a = Math.floor(z) - LEVELS_APART; a >= minzoom && out.length < 2; a -= LEVELS_APART) out.unshift(a);
  return out;
}

/** A layer's tiles for a view of this size at level `a`, those around the centre first. */
export function tilesAround(like: TileIDLike, cam: CameraLike, a: number, size: number, at: IdAt = idAt): TileIDLike[] {
  const s = Math.sin((cam.center.lat * Math.PI) / 180), n = 2 ** a, from = like.scaledTo(a);
  const x = (cam.center.lng / 360 + 0.5) * n, y = (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n, rx = cam.width / size / 2, ry = cam.height / size / 2;
  const out: [number, TileIDLike][] = [];
  for (let ty = Math.floor(y - ry); ty <= Math.floor(y + ry); ty++) for (let tx = Math.floor(x - rx); tx <= Math.floor(x + rx); tx++) {
    const id = at(from, tx, ty);
    if (id) out.push([Math.hypot(tx + 0.5 - x, ty + 0.5 - y), id]);
  }
  return out.sort((p, q) => p[0] - q[0]).map(([, id]) => id);
}

/** How fast the zoom goes, in levels a second, over the last tenth of a second or so. */
export function createPace(): { see(zoom: number, now: number): void; at(now: number): number } {
  let seen: [number, number][] = [];
  return {
    see(zoom, now) {
      if (seen.length && now - seen[seen.length - 1][1] > 250) seen = [];
      seen.push([zoom, now]);
      while (seen.length > 2 && now - seen[1][1] >= 80) seen.shift();
    },
    at(now) {
      const [z0, t0] = seen[0] ?? [0, 0], last = seen[seen.length - 1];
      if (seen.length < 2 || now - last[1] > 100) return 0;
      return Math.abs(last[0] - z0) / Math.max(0.016, (last[1] - t0) / 1000);
    },
  };
}

const usable = (tm: ManagerLike | undefined): tm is ManagerLike => !!tm && (tm._source?.type === "geojson" || tm._source?.type === "vector")
  && typeof tm._updateRetainedTiles === "function" && typeof tm._addTile === "function" && typeof tm._retainLoadedChildren === "function"
  && typeof tm._inViewTiles?.getTileById === "function" && typeof tm._outOfViewCache?.get === "function" && typeof tm._source.loadTile === "function";

/** B and C on one source. `skipped` is told when tiles were not asked for. */
export function showWideTiles(tm: ManagerLike, fast: () => boolean, skipped: () => void = () => undefined): Restore {
  const stock = tm._updateRetainedTiles, own = Object.prototype.hasOwnProperty.call(tm, "_updateRetainedTiles");
  const patched = function (this: ManagerLike, ideal: TileIDLike[], zoom: number): Kept {
    const view = this._inViewTiles, cache = this._outOfViewCache;
    const ask = fast() ? ideal.filter((id) => view.getTileById(id.key) || cache.has(id)) : ideal;
    const keep = stock.call(this, ask, zoom);
    if (ask.length < ideal.length) skipped();
    const missing = ideal.filter((id) => !view.getTileById(id.key)?.hasData());
    if (!missing.length) return keep;
    const looked = new Set<string>();
    // a tile whose finer ones are all there needs nothing wider
    for (const id of this._retainLoadedChildren(keep, new Set(missing))) for (let z = id.overscaledZ - 1; z >= this._source.minzoom; z--) {
      const up = id.scaledTo(z);
      if (looked.has(up.key)) break;
      looked.add(up.key);
      const t = view.getTileById(up.key) ?? (cache.get(up)?.hasData() ? this._addTile(up) : undefined);
      if (!t?.hasData()) continue;
      keep[up.key] = up;
      break;
    }
    return keep;
  };
  tm._updateRetainedTiles = patched;
  return () => { if (tm._updateRetainedTiles !== patched) return; if (own) tm._updateRetainedTiles = stock; else delete (tm as Partial<ManagerLike>)._updateRetainedTiles; };
}

/** A for one source: prepares wide tiles straight into the cache, without the map hearing of it. */
export function keepWideTiles(tm: ManagerLike, now: () => number): { changedAt(): number; wanted(cam: CameraLike): TileIDLike[]; load(id: TileIDLike): Promise<void>; undo: Restore } {
  const cache = tm._outOfViewCache, stock = cache.reset, own = Object.prototype.hasOwnProperty.call(cache, "reset");
  const going = new Map<string, TileLike>();
  let changed = -Infinity, first = true;
  const drop = (t: TileLike) => { t.aborted = true; void tm._source.abortTile?.(t); void tm._source.unloadTile?.(t); };
  const giveUp = () => { going.forEach(drop); going.clear(); };
  const reset = function (this: CacheLike): unknown { // the source has new data: what is prepared is of no use
    changed = first ? changed : now(); first = false;
    giveUp();
    return stock.call(this);
  };
  cache.reset = reset;
  return {
    changedAt: () => changed,
    wanted(cam) {
      const src = tm._source, one = tm._inViewTiles.getAllTiles()[0]?.tileID;
      if (!tm.used || !tm._sourceLoaded || !one) return [];
      const deepest = tm._inViewTiles.getAllTiles().reduce((a, t) => Math.max(a, t.tileID.canonical.z), 0);
      const out: TileIDLike[] = [];
      for (const a of wideLevels(Math.min(deepest, src.maxzoom), src.minzoom)) for (const id of tilesAround(one, cam, a, src.tileSize || 512)) {
        if (!cache.has(id) && !tm._inViewTiles.getTileById(id.key) && !going.has(id.key) && (src.hasTile?.(id) ?? true)) out.push(id);
      }
      return out;
    },
    async load(id) {
      const like = tm._inViewTiles.getAllTiles()[0];
      if (!like || going.has(id.key)) return;
      const src = tm._source, t = new (like.constructor as new (id: TileIDLike, size: number) => TileLike)(id, src.tileSize * id.overscaleFactor());
      going.set(id.key, t);
      try {
        await src.loadTile(t);
        if (t.aborted) return;
        if (!t.hasData() || cache.has(id) || tm._inViewTiles.getTileById(id.key)) drop(t);
        else cache.add(id, t, t.getExpiryTimeout?.());
      } catch { t.aborted = true; } // it is asked for the ordinary way when the view gets there
      finally { if (going.get(id.key) === t) going.delete(id.key); }
    },
    undo() { giveUp(); if (cache.reset !== reset) return; if (own) cache.reset = stock; else delete (cache as Partial<CacheLike>).reset; },
  };
}

type Job = [ReturnType<typeof keepWideTiles>, TileIDLike];

/** All of it, on every such source the map has or gets. */
export function installWideTiles(map: unknown, opts: { now?: () => number; later?: (f: () => void, ms: number) => unknown; spare?: (f: () => void) => unknown; most?: number } = {}): { stats(): { kept: number; skipped: number; sources: number }; undo: Restore } {
  const m = map as MapLike | null, now = opts.now ?? (() => performance.now()), later = opts.later ?? ((f, ms) => setTimeout(f, ms)), spare = opts.spare ?? whenSpare;
  const pace = createPace(), on = new Map<ManagerLike, { show: Restore; keep: ReturnType<typeof keepWideTiles> }>();
  let kept = 0, skipped = 0, waiting = false, stopped = false, round = 0;
  if (!m || typeof m.on !== "function") return { stats: () => ({ kept, skipped, sources: 0 }), undo: () => undefined };
  // tiles not asked for on the way are asked for as soon as the zoom has slowed, also when no frame follows
  const catchUp = () => { waiting = false; if (stopped) return; if (pace.at(now()) >= FAST_LEVELS_S) return owe(); m._update?.(); };
  const owe = () => { skipped++; if (!waiting) { waiting = true; later(catchUp, 110); } };
  const attach = () => {
    const all = m.style?.tileManagers ?? {}, here = new Set(Object.values(all));
    for (const [tm, x] of on) if (!here.has(tm)) { x.keep.undo(); x.show(); on.delete(tm); }
    for (const tm of here) if (usable(tm) && !on.has(tm)) on.set(tm, { show: showWideTiles(tm, () => pace.at(now()) >= FAST_LEVELS_S, owe), keep: keepWideTiles(tm, now) });
  };
  const zoomed = () => { if (m.transform) pace.see(m.transform.zoom, now()); };
  /** The map is at rest: one tile after another, until it moves again. */
  const warm = () => {
    attach();
    const cam = m.transform, mine = ++round;
    if (stopped || !cam || m.isMoving?.()) return;
    const most = opts.most ?? (cam.width * cam.height >= 600_000 ? WIDE_MOST : WIDE_MOST_SMALL), lists: Job[][] = [];
    let again = false; // a live layer, or one that has just arrived: looked at once more in a minute
    const still = (k: Job[0]): boolean => {
      if (now() - k.changedAt() > LIVE_MS) return true;
      if (!again) { again = true; later(() => { if (mine === round) warm(); }, LIVE_MS + 1); }
      return false;
    };
    for (const { keep } of on.values()) if (still(keep)) lists.push(keep.wanted(cam).map((id) => [keep, id]));
    const todo: Job[] = [];
    for (let i = 0; todo.length < most && lists.some((l) => i < l.length); i++) for (const l of lists) if (i < l.length && todo.length < most) todo.push(l[i]);
    const next = (): void => {
      let job = mine === round && !stopped ? todo.shift() : undefined;
      while (job && !still(job[0])) job = todo.shift();
      if (job) void job[0].load(job[1]).then(() => { kept++; spare(next); });
    };
    for (let i = 0; i < AT_ONCE; i++) spare(next);
  };
  const moving = () => { round++; };
  const rest = () => { const mine = ++round; later(() => { if (mine === round) warm(); }, REST_MS); };
  let soon = false;
  const heard = () => { if (soon || stopped) return; soon = true; later(() => { soon = false; if (!stopped) attach(); }, 250); };
  m.on("zoom", zoomed); m.on("movestart", moving); m.on("moveend", rest); m.on("sourcedata", heard);
  attach(); rest();
  return {
    stats: () => ({ kept, skipped, sources: on.size }),
    undo() {
      stopped = true;
      m.off("zoom", zoomed); m.off("movestart", moving); m.off("moveend", rest); m.off("sourcedata", heard);
      for (const x of on.values()) { x.keep.undo(); x.show(); }
      on.clear();
    },
  };
}
