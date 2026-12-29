// terrainCoordCache — one frame's "which photo tile lies on which piece of
// ground" answer is kept for the next frame.
//
// WHY (measured on the live site 2026-12-27, v1.0.1793, rotating over the
// Grand Canyon with planes on, Intel Iris Xe): the largest single piece of
// JavaScript in a 3D terrain frame was RenderToTexture.prepareForRender,
// 5.7-8.5 ms of 17-23 ms. Every frame it asks the terrain tile manager, for
// every tile of every source, which terrain tiles it touches, and
// maplibre-gl 5.24 answers by cloning a tile id and allocating a matrix for
// EVERY pair before it looks whether the two touch. The answer depends only
// on the two tile ids, and between frames the set of terrain tiles is nearly
// always the same.
//
// WHAT IT DOES. It stands in front of _getTerrainCoordsForRegularTile and
// returns the previous answer while the list of terrain tiles is unchanged;
// any change drops everything kept. The maths stays MapLibre's own. Image
// sources (tile ranges) keep going to the stock method.
//
// A fresh Terrain is built by every setTerrain, so the caller attaches again
// after it; attaching is per tile manager and idempotent. If the internals are
// not there it does nothing. terrainCoordCache.test.ts pins them.

type Coords = Record<string, unknown>;
interface TileIdLike { key: string }
export interface CoordTileManagerLike {
  _renderableTilesKeys?: string[];
  _getTerrainCoordsForRegularTile?: (id: TileIdLike) => Coords;
}

export interface CoordCacheStats { hits: number; misses: number }

const INSTALLED = new WeakMap<object, CoordCacheStats>();
/** Kept answers per set of terrain tiles: far above any real view (a view has
 *  a few hundred source tiles), only a stop against growth. */
export const COORD_CACHE_CAP = 4096;

/** Attach to a terrain's tile manager. Returns its counters, or null when the
 *  installed MapLibre has no such method. */
export function installTerrainCoordCache(tm: CoordTileManagerLike | null | undefined): CoordCacheStats | null {
  if (!tm || typeof tm._getTerrainCoordsForRegularTile !== "function" || !Array.isArray(tm._renderableTilesKeys)) return null;
  const known = INSTALLED.get(tm);
  if (known) return known;
  // the class's own method is looked up on each call: loadedMap.ts puts a cheaper one there once it sees the terrain,
  // which can be after this
  const own = Object.prototype.hasOwnProperty.call(tm, "_getTerrainCoordsForRegularTile") ? tm._getTerrainCoordsForRegularTile : null;
  const stock = (): NonNullable<typeof own> => own ?? (Object.getPrototypeOf(tm) as Required<CoordTileManagerLike>)._getTerrainCoordsForRegularTile;
  const stats: CoordCacheStats = { hits: 0, misses: 0 };
  const kept = new Map<string, Coords>();
  let keysRef: string[] | undefined;
  let signature = "";
  tm._getTerrainCoordsForRegularTile = function (this: CoordTileManagerLike, id: TileIdLike): Coords {
    const keys = tm._renderableTilesKeys;
    if (keys !== keysRef) { // MapLibre builds a new list every frame
      keysRef = keys;
      const s = keys ? keys.join() : "";
      if (s !== signature) { signature = s; kept.clear(); }
    }
    const hit = kept.get(id.key);
    if (hit) { stats.hits++; return hit; }
    stats.misses++;
    const fresh = stock().call(tm, id);
    if (kept.size >= COORD_CACHE_CAP) kept.clear();
    kept.set(id.key, fresh);
    return fresh;
  };
  INSTALLED.set(tm, stats);
  return stats;
}
