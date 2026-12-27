// TERRAIN BAKE KEEPER — a data tick on a source that draws nothing into the
// terrain bake no longer throws the bake away.
//
// WHY (measured on production v1.0.1611, 2026-12-07, after the one-stack fix
// in lib/drapeOrder.ts). With 3D terrain on, MapLibre bakes the draped layer
// types (DRAPED_TYPES) into one texture per terrain tile and reuses it until
// something frees it. maplibre-gl 5.24 frees it far more often than it has
// to: `Map.setTerrain` installs `_terrainDataCallback` on the style's 'data'
// event, and for EVERY source tile event it calls
// `terrain.tileManager.freeRtt(e.tile.tileID)` — whichever source the tile
// belongs to. A source that only feeds icons (aircraft, vessels, trains,
// fires, gauges…) draws nothing into the bake, yet each of its data ticks
// re-tiles it, fires one event per tile, and frees the bake of every terrain
// tile under it. The next frame then re-renders imagery and every fill and
// line into those tiles. Counted with 25 layers on: 3.9-5.1 per-tile frees a
// second, i.e. one full re-bake per data tick per live layer — a cost that
// grows with every live layer added, which is exactly what the owner asked
// to rule out ("future proof the system when evenmore is added to it so the
// speed doesnt drop more when other things are added").
//
// WHAT THE KEEPER DOES. It stands in front of that one callback and drops
// the events that cannot change the bake: a source tile event whose source
// (a) is not the terrain's own DEM source, (b) is not an image source, and
// (c) feeds no draped layer. Everything else reaches MapLibre's callback
// untouched — style events, the DEM source (elevation updates), image
// sources, and every source with a fill, line, raster, hillshade or
// background layer on it. MapLibre's own per-frame fingerprint check
// (render_to_texture.ts prepareForRender) only ever looked at sources with
// draped layers, so nothing it relies on is skipped.
//
// HOW IT ATTACHES. `setTerrain` builds a fresh callback each time and ends
// by firing the map's 'terrain' event, so the keeper re-wraps on 'terrain'
// (not a camera event — Rendering & Motion Law I is about camera and data
// ticks driving visuals; this drives none). It reads two MapLibre
// internals, `map._terrainDataCallback` and `map.style`; if either is
// missing (a future MapLibre) it does nothing and the map behaves as stock.
// terrainBakeKeeper.test.ts pins both internals against the installed
// maplibre-gl source so an upgrade that moves them fails the build instead
// of silently losing this.

import { DRAPED_TYPES } from './drapeOrder.js';

/** What the keeper needs of a style layer. */
export interface BakeLayer { type: string; source?: string }

/** The `data` event fields the decision reads (MapLibre's MapSourceDataEvent
 *  / MapStyleDataEvent, structurally). */
export interface BakeDataEvent {
  dataType?: string;
  sourceId?: string;
  tile?: unknown;
  source?: { type?: string } | null;
}

/** Ids of the sources that draw into the terrain bake: every source with at
 *  least one draped layer on it. Hidden layers count — a layer shown later
 *  must not find its source being ignored. */
export function sourcesFeedingBake(layers: Iterable<BakeLayer>): Set<string> {
  const out = new Set<string>();
  for (const l of layers) {
    if (l.source && DRAPED_TYPES.has(l.type)) out.add(l.source);
  }
  return out;
}

/** True when this event cannot change what is baked into the terrain
 *  textures, so MapLibre's free-the-bake callback need not see it. Anything
 *  the keeper cannot identify is NOT skipped. */
export function bakeUnaffected(e: BakeDataEvent, terrainSourceId: string | null, feedsBake: ReadonlySet<string>): boolean {
  if (e.dataType !== 'source' || !e.tile || !e.sourceId) return false;
  if (terrainSourceId == null || e.sourceId === terrainSourceId) return false;
  if (e.source?.type === 'image') return false;
  return !feedsBake.has(e.sourceId);
}

type DataHandler = (e: BakeDataEvent) => void;

interface StyleLike {
  _order?: string[];
  _layers?: Record<string, BakeLayer | undefined>;
  on(ev: string, fn: DataHandler): unknown;
  off(ev: string, fn: DataHandler): unknown;
}

interface KeeperMapLike {
  style?: StyleLike;
  _terrainDataCallback?: DataHandler;
  getTerrain?(): { source?: string } | null;
  on(ev: string, fn: () => void): unknown;
  off(ev: string, fn: () => void): unknown;
}

/** True when a draped source's tile event only has to free the bake of the
 *  terrain tiles under it — no elevation update (not the DEM source), no
 *  whole-bake free (not an image source). Those frees are what the bake
 *  batcher (lib/terrainBakeBatcher.ts) may queue instead of applying at once;
 *  everything else must reach MapLibre's callback immediately. */
export function bakeFreeDeferrable(e: BakeDataEvent, terrainSourceId: string | null): boolean {
  if (e.dataType !== 'source' || !e.tile || !e.sourceId) return false;
  if (terrainSourceId == null || e.sourceId === terrainSourceId) return false;
  return e.source?.type !== 'image';
}

export interface TerrainBakeKeeper {
  /** tile events dropped / passed / handed to the batcher since install (the
   *  ?perf=1 reading and the harness read these) */
  stats(): { skipped: number; passed: number; deferred: number; wrapped: boolean };
  dispose(): void;
}

/** Install the keeper. Safe before terrain exists and across setTerrain
 *  calls and style swaps. */
export function installTerrainBakeKeeper(
  map: KeeperMapLike,
  /** the bake batcher's queue: given a deferrable tile free, takes it and
   *  returns true (MapLibre's callback is then not called for it) */
  deferFree?: (tileID: unknown) => boolean,
  /** the batcher's full-re-bake queue for a style change (MapLibre's callback
   *  only frees every bake on a style event); true = taken */
  deferStyleFree?: () => boolean,
): TerrainBakeKeeper {
  let skipped = 0;
  let passed = 0;
  let deferred = 0;
  let stock: DataHandler | null = null; // MapLibre's callback we stand in front of
  let ours: DataHandler | null = null;
  let onStyle: StyleLike | null = null;  // the style `ours` is registered on
  let feeds: Set<string> | null = null;  // null = recompute (style changed)

  const feedsBake = (): ReadonlySet<string> => {
    if (feeds) return feeds;
    const st = map.style;
    const layers: BakeLayer[] = [];
    for (const id of st?._order ?? []) {
      const l = st?._layers?.[id];
      if (l) layers.push(l);
    }
    feeds = sourcesFeedingBake(layers);
    return feeds;
  };

  const unwrap = () => {
    if (ours && onStyle) {
      // put MapLibre's own callback back, if ours is still the one in place
      if (stock && map._terrainDataCallback === ours) {
        onStyle.off('data', ours);
        onStyle.on('data', stock);
        map._terrainDataCallback = stock;
      } else {
        onStyle.off('data', ours);
      }
    }
    stock = null; ours = null; onStyle = null;
  };

  const wrap = () => {
    const cb = map._terrainDataCallback;
    const st = map.style;
    feeds = null;
    if (typeof cb !== 'function' || !st || typeof st.on !== 'function') { stock = null; ours = null; onStyle = null; return; }
    if (cb === ours) return; // already in front of the current callback
    const inner = cb;
    const outer: DataHandler = (e) => {
      if (e.dataType === 'style') {
        feeds = null; // layers may have changed which sources feed the bake
        if (deferStyleFree && deferStyleFree()) { deferred++; return; }
      }
      const demId = map.getTerrain?.()?.source ?? null;
      if (bakeUnaffected(e, demId, feedsBake())) { skipped++; return; }
      if (deferFree && bakeFreeDeferrable(e, demId)) {
        const id = (e.tile as { tileID?: unknown }).tileID;
        if (id && deferFree(id)) { deferred++; return; }
      }
      if (e.dataType === 'source' && e.tile) passed++;
      inner(e);
    };
    st.off('data', inner);
    st.on('data', outer);
    map._terrainDataCallback = outer;
    stock = inner; ours = outer; onStyle = st;
  };

  const onTerrain = () => wrap();
  map.on('terrain', onTerrain);
  wrap(); // terrain may already be on

  return {
    stats: () => ({ skipped, passed, deferred, wrapped: !!ours && map._terrainDataCallback === ours }),
    dispose() {
      map.off('terrain', onTerrain);
      unwrap();
    },
  };
}
