// terrainBakeQuality — the resolution of the 3D terrain bake follows the
// device budget.
//
// SCALE program, human directive 2026-12-14 ("every layer on, plus 3D
// terrain, still pans and zooms smoothly … on a normal laptop and a weak
// machine"; spec Part 15.2: "each layer degrades gracefully instead of
// stalling the whole map").
//
// WHAT COSTS (measured 2026-12-14, research/scale_program.md). With terrain
// on, MapLibre draws every draped layer (imagery, fills, lines, rasters)
// into one texture per terrain tile — the bake — and the terrain shows that
// texture. Each newly arrived tile of any draped source frees the bake of
// the terrain tile under it (lib/terrainBakeKeeper.ts already drops the
// frees that cannot change it), and the next frame re-draws EVERY draped
// layer into that tile. With all layers on, tiles keep arriving for tens of
// seconds after load and on every pan or zoom, so the map re-bakes almost
// every frame. The bake is `tileSize x qualityFactor` square: 512 x 2 =
// 1024 px, a million pixels per terrain tile per draped layer per re-bake.
// The cost is fill, which is why shrinking the window did not help and why
// weak GPUs stall here.
//
// THE LEVER. On a machine the governor already judges unable to keep up —
// a software renderer (tier "minimal") or a sustained-overload reading —
// the bake drops to qualityFactor 1 (512 px, a quarter of the pixels). On
// the all-layers benchmark this took frame p50 from 2.6 s to 0.93 s. Every
// layer, the elevation and the data are unchanged; what is draped on the 3D
// terrain is drawn at half the texture resolution, so fine lines and
// imagery on the relief look softer. A capable machine keeps MapLibre's 2
// (no visible change), and an overloaded one gets 2 back when the overload
// clears. Every switch is surfaced in the device notice (lib/deviceTier.ts
// honesty contract).
//
// MapLibre has no option for this. It is `terrain.qualityFactor`, read when
// MapLibre builds the bake pool (`new RenderToTexture(painter, terrain)` —
// what Map.setTerrain itself does). terrainBakeQuality.test.ts pins those
// internals against the installed build, so an upgrade that moves them
// fails CI instead of leaving the lever silently inert.

import type { DeviceTier } from "./deviceTier.ts";

export const TERRAIN_BAKE = {
  /** MapLibre's own default: 1024 px per terrain tile */
  full: 2,
  /** the reduced-budget bake: 512 px per terrain tile */
  lean: 1,
} as const;

/** the bake quality factor for this machine right now */
export function terrainBakeQuality(tier: DeviceTier | null | undefined, overloaded: boolean): number {
  return tier === "minimal" || overloaded ? TERRAIN_BAKE.lean : TERRAIN_BAKE.full;
}

/** the slices of MapLibre's Map, Terrain and RenderToTexture this touches */
export interface BakeTerrainLike {
  qualityFactor?: unknown;
  tileManager?: { freeRtt?: () => void };
}
export interface BakeRttLike {
  destruct?: () => void;
  constructor: new (painter: unknown, terrain: unknown) => unknown;
}
export interface BakeMapLike {
  terrain?: BakeTerrainLike | null;
  painter?: { renderToTexture?: BakeRttLike | null } | null;
}

export type BakeApply = "applied" | "unchanged" | "unsupported";

/**
 * Set the bake quality on a live map with terrain: rebuild the bake pool at
 * the new size exactly as Map.setTerrain does, and free every tile's bake so
 * the next frame draws into the new pool. No terrain, or a MapLibre without
 * these internals → "unsupported" (the map behaves as stock). The terrain
 * effect calls this again after every setTerrain, which builds a fresh
 * Terrain at MapLibre's default.
 */
export function applyTerrainBakeQuality(map: BakeMapLike | null | undefined, q: number): BakeApply {
  const terrain = map?.terrain;
  const painter = map?.painter;
  const rtt = painter?.renderToTexture;
  if (!terrain || !painter || !rtt || typeof terrain.qualityFactor !== "number" || typeof rtt.constructor !== "function") {
    return "unsupported";
  }
  if (q !== TERRAIN_BAKE.full && q !== TERRAIN_BAKE.lean) return "unsupported";
  if (terrain.qualityFactor === q) return "unchanged";
  terrain.qualityFactor = q;
  const Rtt = rtt.constructor;
  try { rtt.destruct?.(); } catch (e) { void e; /* a lost context already freed the pool */ }
  painter.renderToTexture = new Rtt(painter, terrain) as BakeRttLike;
  try { terrain.tileManager?.freeRtt?.(); } catch (e) { void e; /* no tiles yet: nothing baked to free */ }
  return "applied";
}

/** the device-notice wording for a bake change (null = say nothing) */
export function bakeNotice(q: number): string | null {
  return q < TERRAIN_BAKE.full
    ? "3D terrain draws its draped layers at half resolution on this device to keep the map moving (every layer, the elevation and all data stay on)"
    : null;
}
