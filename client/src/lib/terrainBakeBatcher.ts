// TERRAIN BAKE BATCHER — terrain re-bakes are budgeted per frame and
// deferred while the camera moves or tiles stream, on EVERY machine.
//
// WHY (Mike, 2026-12-15, a RECURRENCE: the map "fixed" repeatedly and still
// frozen on his computer with many layers on). With 3D terrain on, MapLibre
// draws every draped layer (imagery, fills, lines, rasters) into one texture
// per terrain tile — the bake — and reuses it until something invalidates it.
// Two things invalidate it, and with every layer on both fire constantly:
//   (a) `Map._terrainDataCallback`: every tile arriving for a draped source
//       calls `terrain.tileManager.freeRtt(tileID)` (lib/terrainBakeKeeper.ts
//       already drops the arrivals of sources that draw nothing into it);
//   (b) `RenderToTexture.prepareForRender`: each frame, a terrain tile whose
//       per-source fingerprint (the source tiles covering it + the source's
//       feature-state revision) changed gets `tile.rtt = []`.
// Either way the next frame re-draws EVERY draped layer into that tile.
// Measured before this module (bench, all layers + terrain, real data):
// 6.2 re-bakes per frame with the camera STILL and 12.1 per frame moving, of
// 14 terrain tiles — the map spent its frames re-baking. #2073 only shrank
// the bake on software renderers; capable machines were untouched.
//
// WHAT THIS DOES. It stands between those invalidations and the bake:
//   * (a) arrives here as markDirty(tileID) instead of an immediate free (the
//     keeper routes it), and (b) is caught right after prepareForRender: a
//     tile that HAD a valid bake and just lost it gets that bake back and is
//     queued instead.
//   * A queued tile keeps showing its previous bake — slightly older data,
//     never a blank — until it is granted a re-bake. Grants: at most
//     BAKE_BATCH.PER_FRAME per frame, oldest first, only once the camera has
//     been still and no new invalidation has arrived for QUIET_MS ("re-bake
//     once settled"), or when a tile has waited MAX_DEFER_MS (so a long pan
//     or a feed that never goes quiet still shows new data within ~2 s), and
//     never the same tile twice within MIN_REBAKE_MS.
//   * Style changes (each layer added, removed, restyled — with every layer
//     on, the map adds layers for tens of seconds after load, and MapLibre
//     re-bakes ALL terrain tiles after each one) arrive as markAllDirty():
//     every tile is queued as a FULL re-bake and all of them are re-baked
//     together once the camera is still and no style change has come for
//     STYLE_QUIET_MS (a slider or a toggle lands within ~0.15 s of the last
//     change), or tile by tile once overdue while changes keep coming.
//   * A previous bake is only kept if it can be trusted: same bake pool and
//     the same number of render stacks as this frame (a style change that
//     splits or merges stacks re-bakes at once).
//   * A terrain tile with NO bake (new in view) is never left empty. As many as
//     fit in the frame are baked at once; the others show a copy of what was at
//     their place, or the photo alone, until their turn a few frames later
//     (groundStandIn.ts). With nothing to stand in it is baked at once.
//   * Image-source frees and a rebuilt bake pool pass straight through.
//   * THE PHOTO IS NOT LATE DATA (2026-12-28, owner: "render way faster and not
//     show tiles"). The rules above also held back the ground itself: a photo
//     tile that had arrived waited for the camera to stop, or 2 s, and then for
//     its turn at one tile every 4 frames. Following a plane the camera never
//     stops. A ground tile whose whole photo is there is now re-baked on the
//     next frame, moving or not, nearest first, PHOTO_PER_FRAME a frame; one
//     whose photo is still coming in shows what there is every PHOTO_PART_MS.
//   * While anything is queued it asks for one more frame, so a map that is
//     otherwise idle still drains the queue.
// Nothing is dropped: every invalidation ends in a re-bake with the newest
// data; layers may sharpen a beat late.
//
// HOW IT ATTACHES. One prototype wrap of RenderToTexture.prepareForRender
// (setTerrain and the bake-quality switch both build new instances of the
// same class, so an instance wrap would be lost), dispatched per painter
// through a WeakMap so a second map is untouched. Called by MapLibre inside
// its own render — per frame, never from a map event (Law I). It reads the
// MapLibre internals pinned by terrainBakeBatcher.test.ts against the
// installed build; if any is missing the map behaves as stock.

import { bump, setGauge } from '../render/perfMetrics.js';
import { createStandIns, newPictures, planNew, type GroundTile, type NewPiece } from './groundStandIn.js';

/** Budget constants. PER_FRAME caps settled re-bakes in one frame; an
 *  OVERDUE re-bake (the stream never went quiet) is one tile at most every
 *  OVERDUE_EVERY_FRAMES frames, so the share of frames spent re-baking does
 *  not grow on a machine whose frames are slow — there each tile simply
 *  refreshes less often. Mandatory bakes (tiles with no bake at all) are
 *  never capped. */
export const BAKE_BATCH = {
  PER_FRAME: 2,
  QUIET_MS: 300,
  MAX_DEFER_MS: 2000,
  MIN_REBAKE_MS: 1000,
  OVERDUE_EVERY_FRAMES: 4,
  STYLE_QUIET_MS: 150,
  /** "quiet" must also span this many drawn frames: on a machine whose
   *  frames take 300+ ms, 150 ms of silence is less than one frame and every
   *  style change would still re-bake everything (measured on the weak tier) */
  QUIET_FRAMES: 4,
  /** ground tiles re-baked for their photo in one frame, camera moving or not */
  PHOTO_PER_FRAME: 2,
  /** a tile whose photo is still arriving is re-baked this often */
  PHOTO_PART_MS: 400,
} as const;

/** The slice of MapLibre's OverscaledTileID the batcher reads. */
export interface TileIDLike {
  key: string;
  equals(o: TileIDLike): boolean;
  isChildOf(o: TileIDLike): boolean;
}
/** The slice of MapLibre's terrain Tile the batcher reads and writes. */
export interface TerrainTileLike {
  tileID: TileIDLike;
  rtt: unknown[];
  rttFingerprint?: Record<string, string | undefined>;
}

export interface Queued {
  since: number;
  last: number;
  /** queued by a style change: re-baked with every other full tile at once */
  full?: boolean;
  /** new in view and shown by a copy or by its photo alone: its own picture is due */
  fresh?: 'copy' | 'light';
}

export interface PlanInput {
  now: number;
  /** last time the camera moved (performance.now domain) */
  lastMoveMs: number;
  /** last time a new tile invalidation arrived */
  lastInvalidationMs: number;
  /** last time a style change arrived */
  lastStyleMs?: number;
  /** frames drawn since the camera last moved / a tile was invalidated / the style changed */
  framesSinceMove?: number;
  framesSinceInvalidation?: number;
  framesSinceStyle?: number;
  /** stale tiles that still hold a usable bake: key -> queued state */
  stale: Map<string, Queued>;
  /** key -> when that tile was last baked */
  lastBake: Map<string, number>;
  /** frames drawn since the last overdue re-bake was granted */
  framesSinceOverdue: number;
  budget?: typeof BAKE_BATCH;
}

/** Which stale tiles get a re-bake this frame (pure; oldest first).
 *  Style settled (camera still, no style change for STYLE_QUIET_MS): every
 *  FULL tile at once. Tiles settled (camera still, no tile invalidation for
 *  QUIET_MS): up to PER_FRAME of the others. Otherwise only an overdue tile,
 *  one per OVERDUE_EVERY_FRAMES frames. */
export function planRebakes(p: PlanInput): { keys: string[]; overdue: boolean } {
  const B = p.budget ?? BAKE_BATCH;
  const F = B.QUIET_FRAMES;
  const still = p.now - p.lastMoveMs >= B.QUIET_MS && (p.framesSinceMove ?? F) >= F;
  const quietTiles = still && p.now - p.lastInvalidationMs >= B.QUIET_MS && (p.framesSinceInvalidation ?? F) >= F;
  const quietStyle = still && p.now - (p.lastStyleMs ?? -Infinity) >= B.STYLE_QUIET_MS && (p.framesSinceStyle ?? F) >= F;
  const order = [...p.stale.entries()].sort((a, b) => a[1].since - b[1].since);
  const out: string[] = [];
  const recent = (key: string) => { const lb = p.lastBake.get(key); return lb != null && p.now - lb < B.MIN_REBAKE_MS; };
  if (quietStyle) for (const [key, q] of order) if (q.full) out.push(key);
  if (quietTiles) {
    let n = 0;
    for (const [key, q] of order) {
      if (n >= B.PER_FRAME) break;
      if (q.full || recent(key)) continue;
      out.push(key); n++;
    }
  }
  if (out.length) return { keys: out, overdue: false };
  if (p.framesSinceOverdue < B.OVERDUE_EVERY_FRAMES) return { keys: [], overdue: false };
  for (const [key, q] of order) {
    if (p.now - q.since < B.MAX_DEFER_MS || recent(key)) continue;
    return { keys: [key], overdue: true };
  }
  return { keys: [], overdue: false };
}

/** Whether a ground picture painted from these photo tiles still has all it should show. MapLibre names what goes on a
 *  piece of ground as "tile,tile,tile#revision", and counts a tile that slid out of view at the edge as a change. What
 *  was painted of it is still right, and still there when it comes back; only a tile that isn't in the picture is news. */
export function nothingNew(wanted: string, painted: string | undefined): boolean {
  if (wanted === painted) return true;
  if (!painted) return false;
  const a = wanted.lastIndexOf('#'), b = painted.lastIndexOf('#');
  if (a < 0 || b < 0 || wanted.slice(a) !== painted.slice(b)) return false;
  const has = new Set(painted.slice(0, b).split(','));
  return wanted.slice(0, a).split(',').every((id) => has.has(id));
}

/** Tiles whose baked photo is out of date, nearest first, as this frame's
 *  re-bakes: those with their whole photo there, then those overdue for a part. */
export function planPhoto(tiles: readonly { key: string; whole: boolean }[], lastBake: ReadonlyMap<string, number>, now: number, budget: typeof BAKE_BATCH = BAKE_BATCH): string[] {
  const part = tiles.filter((t) => !t.whole && now - (lastBake.get(t.key) ?? -Infinity) >= budget.PHOTO_PART_MS);
  return [...tiles.filter((t) => t.whole), ...part].slice(0, budget.PHOTO_PER_FRAME).map((t) => t.key);
}

/** The photo source, and whether everything of it that covers a ground tile has arrived. */
export interface PhotoState { source: string; whole(tileID: TileIDLike): boolean }

/** How many render stacks MapLibre's renderLayer will build this frame: the
 *  runs of draped layer types in the renderable layer order (mirrors
 *  render_to_texture.ts renderLayer: a new stack starts at a draped layer
 *  that follows a non-draped one). A kept bake must have this many. */
export function countStacks(renderableIds: readonly string[], typeOf: (id: string) => string | undefined): number {
  let n = 0; let prevDraped = false;
  for (const id of renderableIds) {
    const d = DRAPED.has(typeOf(id) ?? '');
    if (d && !prevDraped) n++;
    prevDraped = d;
  }
  return n;
}
const DRAPED = new Set(['background', 'fill', 'line', 'raster', 'hillshade', 'color-relief']);

interface TransformLike { zoom?: number; pitch?: number; bearing?: number; center?: { lng: number; lat: number } }
interface TerrainTileManagerLike {
  _tiles?: Record<string, TerrainTileLike>;
  getRenderableTiles(): TerrainTileLike[];
}
interface RttLike {
  painter: unknown;
  pool?: unknown;
  terrain: { tileManager: TerrainTileManagerLike };
  _renderableLayerIds?: string[];
  _coordsAscending?: Record<string, Record<string, unknown> | undefined>;
  _rttFingerprints?: Record<string, Record<string, string | undefined> | undefined>;
  prepareForRender(style: unknown, zoom: number): void;
}
interface StyleLike { _layers?: Record<string, { type?: string; source?: string; paint?: { get(name: string): unknown } } | undefined> }
interface BatcherMapLike {
  painter?: { renderToTexture?: RttLike | null; transform?: TransformLike } | null;
  on(ev: string, fn: () => void): unknown;
  off(ev: string, fn: () => void): unknown;
  triggerRepaint(): void;
}

export interface BakeBatchStats {
  /** frames seen with terrain */
  frames: number;
  /** bakes this module let through: mandatory (no bake at all) + granted re-bakes */
  mandatory: number;
  /** of those, tiles that had been baked before and lost it outside the
   *  batcher's control (a full free, a pool slot reused) */
  lost: number;
  granted: number;
  /** new tiles that waited for their turn behind a copy, or behind their photo */
  copied: number;
  light: number;
  /** what one new bake costs here, ms (null: not measured yet) */
  each: number | null;
  /** invalidations held back (per tile per frame) */
  deferred: number;
  /** tiles queued right now */
  queued: number;
  wrapped: boolean;
}

export interface TerrainBakeBatcher {
  /** a draped source's tile changed: queue the terrain tiles under it */
  markDirty(tileID: TileIDLike): void;
  /** the style changed: queue every terrain tile for a full re-bake */
  markAllDirty(): void;
  /** the wrap is in place (terrain on, MapLibre internals found) */
  active(): boolean;
  stats(): BakeBatchStats;
  dispose(): void;
}

type Ctl = {
  after(rtt: RttLike, saved: Map<TerrainTileLike, unknown[]>, style: StyleLike | null): void;
  /** bakes MapLibre will draw in this frame, and the time they took so far */
  baking: number; ms: number; clock(): number;
};
const CONTROLLERS = new WeakMap<object, Ctl>();
const WRAPPED = Symbol.for('vt.terrainBakeBatcher.wrapped');
/** On the wrapped function: `{ stock }`, what it runs before it decides. A module that
 *  finishes MapLibre's own work (which ground tile shows what: loadedMap.ts J) goes in
 *  there. Put around it instead, it would clear the pictures kept back here. */
export const BEFORE_BATCHER = Symbol.for('vt.terrainBakeBatcher.before');

/** Wrap RenderToTexture.prototype.prepareForRender once (idempotent). */
function wrapPrototype(rtt: RttLike): boolean {
  const proto = Object.getPrototypeOf(rtt) as Record<string | symbol, unknown> | null;
  if (!proto || typeof proto.prepareForRender !== 'function') return false;
  if (proto[WRAPPED]) return true;
  const orig = { stock: proto.prepareForRender as (this: RttLike, style: unknown, zoom: number) => void };
  proto.prepareForRender = function (this: RttLike, style: unknown, zoom: number) {
    const ctl = this.painter ? CONTROLLERS.get(this.painter as object) : undefined;
    if (!ctl) return orig.stock.call(this, style, zoom);
    // bakes that exist going in: a tile that loses one inside prepareForRender
    // (fingerprint change) can be given it back
    const saved = new Map<TerrainTileLike, unknown[]>();
    for (const t of this.terrain.tileManager.getRenderableTiles()) {
      if (t && Array.isArray(t.rtt) && t.rtt.length > 0) saved.set(t, t.rtt);
    }
    orig.stock.call(this, style, zoom);
    try { ctl.after(this, saved, style as StyleLike | null); } catch (e) { void e; /* never break MapLibre's frame */ }
  };
  Object.assign(proto.prepareForRender as object, { [BEFORE_BATCHER]: orig });
  const draw = proto.renderLayer as ((this: RttLike, ...a: unknown[]) => unknown) | undefined;
  if (typeof draw === 'function') proto.renderLayer = function (this: RttLike, ...a: unknown[]) {
    const ctl = this.painter ? CONTROLLERS.get(this.painter as object) : undefined;
    if (!ctl?.baking) return draw.apply(this, a);
    const t = ctl.clock();
    try { return draw.apply(this, a); } finally { ctl.ms += ctl.clock() - t; }
  };
  proto[WRAPPED] = true;
  return true;
}

/** What a bake of the photo alone costs next to a full one, about. */
const LIGHT = 0.2;

/** The photo is on and fully opaque: alone, it covers what it has arrived for. */
function hasPhoto(rtt: RttLike, style: StyleLike | null, source: string | undefined): boolean {
  if (!source || !rtt._coordsAscending) return false;
  return (rtt._renderableLayerIds ?? []).some((id) => {
    const l = style?._layers?.[id];
    return l?.type === 'raster' && l.source === source && l.paint?.get('raster-opacity') === 1;
  });
}

/** the photo, and the coarse one pinned under it (imagery-pin) */
const ofPhoto = (id: string, source: string) => id === source || id === `${source}-pin`;
const photoHere = (rtt: RttLike, key: string, source: string) => !!(rtt._coordsAscending?.[source]?.[key] as unknown[] | undefined)?.length;

/** Have MapLibre draw only the photo into these tiles' bakes in this frame: the tiles of
 *  the other sources are taken off its lists, and with them the note that they were drawn. */
function photoAlone(rtt: RttLike, keys: readonly string[], source: string): void {
  if (keys.length) for (const lists of [rtt._coordsAscending, rtt._rttFingerprints]) for (const id in lists) {
    const list = lists[id];
    if (ofPhoto(id, source) || !list || !keys.some((k) => k in list)) continue;
    // a new list, never the one at hand: that is kept from frame to frame (loadedMap.ts J)
    const left = { ...list };
    for (const k of keys) delete left[k];
    lists[id] = left as never;
  }
}

const matches = (a: TileIDLike, b: TileIDLike) => a.equals(b) || a.isChildOf(b) || b.isChildOf(a);

/** Install the batcher on a map. Safe before terrain exists. */
export function installTerrainBakeBatcher(map: BatcherMapLike, budget: typeof BAKE_BATCH = BAKE_BATCH, clock: () => number = () => performance.now(), photo: PhotoState | null = null): TerrainBakeBatcher {
  const pending: TileIDLike[] = [];
  const queue = new Map<string, Queued>();
  const lastBake = new Map<string, number>();
  let lastMoveMs = -Infinity;
  let lastInvalidationMs = -Infinity;
  let lastStyleMs = -Infinity;
  let pendingAll = false;
  let lastPool: unknown = null;
  let fMove = 0, fInval = 0, fStyle = 0; // frames since each
  let cam = '';
  let framesSinceOverdue = 0;
  const standIns = createStandIns();
  let each: number | null = null; // ms of one full bake here, smoothed
  const st: BakeBatchStats = { frames: 0, mandatory: 0, lost: 0, granted: 0, copied: 0, light: 0, each: null, deferred: 0, queued: 0, wrapped: false };
  let repaintAsked = false;

  const ctl: Ctl = {
    baking: 0, ms: 0, clock,
    after(rtt, saved, style) {
      const now = clock();
      st.frames++;
      if (this.baking > 0) { const ms = this.ms / this.baking; each = each === null ? ms : each + (ms - each) * 0.2; st.each = each; }
      this.baking = 0; this.ms = 0;
      // a rebuilt pool (bake quality switch) invalidates every saved bake
      const poolSame = rtt.pool === lastPool;
      lastPool = rtt.pool;
      if (!poolSame) { standIns.forget(); queue.clear(); pendingAll = false; pending.length = 0; }
      const stacks = countStacks(rtt._renderableLayerIds ?? [], (id) => style?._layers?.[id]?.type);
      const tr = map.painter?.transform;
      const c = tr ? `${tr.zoom}|${tr.pitch}|${tr.bearing}|${tr.center?.lng}|${tr.center?.lat}` : '';
      fMove++; fInval++; fStyle++;
      if (c !== cam) { cam = c; lastMoveMs = now; fMove = 0; }
      const tm = rtt.terrain.tileManager;
      // resolve queued tile frees against the terrain tiles they cover
      if (pending.length) {
        const all = Object.values(tm._tiles ?? {});
        for (const id of pending.splice(0)) {
          for (const t of all) {
            if (!matches(t.tileID, id)) continue;
            const q = queue.get(t.tileID.key);
            if (q) q.last = now; else queue.set(t.tileID.key, { since: now, last: now });
            lastInvalidationMs = now; fInval = 0;
          }
        }
      }
      const tiles = tm.getRenderableTiles();
      // a new pool: no bake from the old one may be drawn (MapLibre frees them
      // itself when it rebuilds; this is the safety net if it ever does not)
      if (!poolSame) for (const t of tiles) if (t && t.rtt.length > 0) { t.rtt = []; saved.delete(t); }
      if (pendingAll) {
        pendingAll = false;
        fStyle = 0;
        for (const t of tiles) {
          if (!t) continue;
          const q = queue.get(t.tileID.key);
          if (q) { q.last = now; q.full = true; } else queue.set(t.tileID.key, { since: now, last: now, full: true });
        }
      }
      const live = new Set<string>();
      const bare: TerrainTileLike[] = []; // no bake at all: new in view
      const fresh: { key: string; q: Queued; whole: boolean }[] = [];
      const whole = (t: TerrainTileLike) => !photo || photo.whole(t.tileID);
      const stale = new Map<string, Queued>();
      for (const t of tiles) {
        if (!t) continue;
        const key = t.tileID.key;
        live.add(key);
        const had = saved.get(t);
        if (!had) {
          if (t.rtt.length === 0) bare.push(t);
          queue.delete(key);
          continue;
        }
        if (t.rtt.length === 0 && !queue.has(key)) {
          // MapLibre's fingerprint just invalidated it: queue it
          queue.set(key, { since: now, last: now });
          lastInvalidationMs = now; fInval = 0;
        }
        const q = queue.get(key);
        if (!q) continue;
        // a queued tile's old bake is only kept if it can be shown: same pool,
        // same number of render stacks (unknown count -> trust MapLibre's)
        if (!poolSame || (stacks > 0 && had.length !== stacks)) {
          t.rtt = [];
          queue.delete(key);
          st.mandatory++; st.lost++; lastBake.set(key, now);
          continue;
        }
        stale.set(key, q);
        if (q.fresh) fresh.push({ key, q, whole: whole(t) });
      }
      // how many bakes fit in this frame; the new tiles take theirs first
      let room = newPictures(each, now - lastMoveMs >= budget.QUIET_MS);
      const look = String(stacks);
      if (bare.length) {
        const byKey = new Map(bare.map((t) => [t.tileID.key, t]));
        const canCopy = stacks > 0 && poolSame;
        const pieces: NewPiece[] = bare.map((t) => ({ key: t.tileID.key, whole: whole(t), copy: canCopy && standIns.has(rtt.pool, t as GroundTile, look) }));
        const plan = planNew(pieces, room, canCopy && hasPhoto(rtt, style, photo?.source));
        const got = plan.copy.length ? standIns.give(rtt.pool, plan.copy.map((k) => byKey.get(k) as GroundTile), look) : new Set<GroundTile>();
        for (const key of plan.copy) {
          if (!got.has(byKey.get(key) as GroundTile)) { plan.draw.push(key); continue; }
          queue.set(key, { since: now, last: now, fresh: 'copy' });
          st.copied++;
        }
        const light = plan.light.filter((key) => photoHere(rtt, key, photo!.source) || (plan.draw.push(key), false));
        photoAlone(rtt, light, photo?.source ?? '');
        for (const key of light) { queue.set(key, { since: now, last: now, fresh: 'light' }); st.light++; }
        // baked now: with nothing to stand in for them, whatever it costs (never a hole)
        for (const key of plan.draw) { st.mandatory++; if (lastBake.has(key)) st.lost++; lastBake.set(key, now); room--; }
      }
      framesSinceOverdue++;
      const plan = planRebakes({
        now, lastMoveMs, lastInvalidationMs, lastStyleMs, stale, lastBake, framesSinceOverdue, budget,
        framesSinceMove: fMove, framesSinceInvalidation: fInval, framesSinceStyle: fStyle,
      });
      if (plan.overdue) framesSinceOverdue = 0;
      const grant = new Set(plan.keys);
      // the turn of the new tiles: without their lines first, then those whose photo is
      // there, then those that waited for it long enough
      const turn = [...fresh.filter((f) => f.q.fresh === 'light'), ...fresh.filter((f) => f.q.fresh === 'copy' && f.whole),
        ...fresh.filter((f) => f.q.fresh === 'copy' && !f.whole && now - f.q.since >= 2 * budget.PHOTO_PART_MS)];
      for (const f of turn) { if (room <= 0) break; grant.add(f.key); room--; }
      const drawn = photo ? rtt._rttFingerprints?.[photo.source] : undefined;
      if (photo && drawn) {
        const late: { key: string; whole: boolean }[] = [];
        for (const t of tiles) {
          const key = t?.tileID.key;
          if (!key || !stale.has(key) || stale.get(key)?.fresh || !drawn[key] || nothingNew(drawn[key]!, t.rttFingerprint?.[photo.source])) continue;
          late.push({ key, whole: photo.whole(t.tileID) });
        }
        for (const key of planPhoto(late, lastBake, now, budget)) { if (room <= 0) break; grant.add(key); room--; }
      }
      for (const t of tiles) {
        if (!t) continue;
        const key = t.tileID.key;
        if (!stale.has(key)) continue;
        if (grant.has(key)) {
          t.rtt = [];
          queue.delete(key);
          lastBake.set(key, now);
          st.granted++;
        } else {
          const had = saved.get(t);
          if (had && t.rtt.length === 0) t.rtt = had; // keep the previous bake on screen
          st.deferred++;
        }
      }
      this.baking = tiles.reduce((n, t) => n + (t && t.rtt.length === 0 ? queue.get(t.tileID.key)?.fresh === 'light' ? LIGHT : 1 : 0), 0);
      if (stacks > 0) standIns.remember(tiles.filter((t) => t && !queue.get(t.tileID.key)?.fresh) as GroundTile[], look);
      // queued tiles that left the view: they re-bake as new tiles if they return
      for (const key of [...queue.keys()]) if (!live.has(key)) queue.delete(key);
      for (const key of [...lastBake.keys()]) if (!live.has(key) && now - (lastBake.get(key) ?? 0) > budget.MAX_DEFER_MS) lastBake.delete(key);
      st.queued = queue.size;
      // the ?perf=1 HUD: how many terrain tiles wait, and bakes this module let through
      setGauge('terrain.bakeQueued', queue.size);
      bump('terrain.rebakes', grant.size);
      if (queue.size > 0 && !repaintAsked) {
        // drain the queue on an otherwise idle map — one frame at a time
        repaintAsked = true;
        queueMicrotask(() => { repaintAsked = false; try { map.triggerRepaint(); } catch (e) { void e; } });
      }
    },
  };

  const attach = () => {
    const p = map.painter;
    const rtt = p?.renderToTexture;
    if (!p || !rtt) return;
    if (wrapPrototype(rtt)) { CONTROLLERS.set(p as object, ctl); st.wrapped = true; }
  };
  const onTerrain = () => { queue.clear(); pending.length = 0; pendingAll = false; attach(); };
  map.on('terrain', onTerrain);
  attach();

  return {
    markDirty(tileID) { pending.push(tileID); },
    markAllDirty() { pendingAll = true; lastStyleMs = clock(); },
    active: () => st.wrapped && !!map.painter?.renderToTexture,
    stats: () => ({ ...st }),
    dispose() {
      map.off('terrain', onTerrain);
      const p = map.painter;
      if (p && CONTROLLERS.get(p as object) === ctl) CONTROLLERS.delete(p as object);
      queue.clear(); pending.length = 0; standIns.forget(); st.wrapped = false;
    },
  };
}
