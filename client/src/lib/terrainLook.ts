// terrainLook — how the 3D terrain is lit, coloured and detailed.
//
// OWNER ASK 2026-12-27: "I want the 3d terrain to look very realistic … like
// its Google Earth but crazy quality". Measured on the live site the same day
// (v1.0.1793, Rainier and the Grand Canyon, Intel Iris Xe):
//   · the sky over a daylight photo was near-black (#0a1a33) and distant
//     mountains ended in a hard edge. MapLibre draws the sky and the distance
//     haze ONLY on its flat ("mercator") side, and the "globe" projection does
//     not reach that side until zoom 12, so every regional mountain view
//     (zoom 9 to 12) had neither;
//   · slopes had no light of their own: the photo alone was draped on them, so
//     relief facing the camera read as a flat smear;
//   · the mesh had 128 cells across a 1024 px terrain tile while the elevation
//     tile under it holds 256 samples there, so half of the elevation detail
//     that was already downloaded was thrown away;
//   · Esri's 256 px tiles were stretched 1.5-2x on high-density screens.
//
// Everything here is presentation of the same measured data: the photo, the
// elevation and the user's exaggeration are untouched. The relief light is a
// fixed south-east sun, the side Esri's (mid-morning) photos of the northern
// hemisphere are lit from, so the drawn shade agrees with the photographed
// shade instead of fighting it. It is not a time-of-day claim.
//
// Pure values and small functions; terrainLook.test.ts pins the MapLibre
// internals `terrain.meshSize` and `source.tileSize` it leans on.

import type { SkySpecification } from "maplibre-gl";
import type { DeviceTier } from "./deviceTier.ts";
import { GLOBE_LIMB_SKY } from "./globeAtmosphere.ts";

// ── projection ─────────────────────────────────────────────────────────────

/** Zoom band in which the globe flattens while 3D terrain is on. MapLibre's
 *  own "globe" preset uses 11 to 12; earlier here so that a regional mountain
 *  view gets the sky and the distance haze. At zoom 9 the view is ~150 km
 *  across, where the globe's curvature is already a few pixels. */
export const TERRAIN_FLATTEN_ZOOM = [9, 10] as const;
const flatten = (from: number, to: number) =>
  ["interpolate", ["linear"], ["zoom"], from, "vertical-perspective", to, "mercator"] as const;

/** The projection spec for the 2D/3D choice and the terrain toggle. */
export function projectionFor(globeOn: boolean, terrainOnPhoto: boolean): { type: unknown } {
  if (!globeOn) return { type: "mercator" };
  return terrainOnPhoto ? { type: flatten(TERRAIN_FLATTEN_ZOOM[0], TERRAIN_FLATTEN_ZOOM[1]) } : { type: "globe" };
}

export interface ProjectionMapLike {
  getProjection?: () => { type?: unknown } | undefined;
  setProjection?: (p: never) => unknown;
}

/** Put the map on `want` when it is not there already. MapLibre ignores a
 *  change between two globe-class projections (Style.setProjection returns
 *  early: both are named "globe"), so that step goes through "mercator" in the
 *  same task: nothing is drawn in between. Returns whether
 *  anything was set. */
export function applyProjection(map: ProjectionMapLike, want: { type: unknown }): boolean {
  const cur = map.getProjection?.()?.type ?? "mercator";
  if (JSON.stringify(cur) === JSON.stringify(want.type)) return false;
  if (cur !== "mercator" && want.type !== "mercator") map.setProjection?.({ type: "mercator" } as never);
  map.setProjection?.(want as never);
  return true;
}

// ── sky and haze ───────────────────────────────────────────────────────────

/** Daylight sky for photo bases: blue overhead, pale at the horizon, and a
 *  haze that starts at the middle distance so far ridges recede one behind
 *  another. Dark bases (night, minimal) keep globeAtmosphere's dark sky. */
export const DAYLIGHT_SKY: SkySpecification = {
  ...GLOBE_LIMB_SKY,
  "sky-color": "#3f78bd",
  "horizon-color": "#d6e4f1",
  "fog-color": "#b4c9df",
  "sky-horizon-blend": 0.75,
  "horizon-fog-blend": 0.5,
  "fog-ground-blend": 0.15,
};

/** The sky while 3D terrain is on. `base` is what this renderer gets
 *  otherwise (globeAtmosphere.skyForRenderer): its atmosphere pass is kept, so
 *  a software renderer still skips it. */
export function terrainSky(base: SkySpecification, photoBase: boolean): SkySpecification {
  return photoBase ? { ...DAYLIGHT_SKY, "atmosphere-blend": base["atmosphere-blend"] } : base;
}

/** Tilt when terrain is switched on from a top-down view. MapLibre's haze is
 *  absent at pitch 60 and full at 70, so 58 (the old landing) never showed
 *  it. Steeper is safe now that the camera is kept above the ground
 *  (lib/terrainCamera.ts). */
export const TERRAIN_LANDING_PITCH = 66;

// ── relief light and photo tone ────────────────────────────────────────────

/** Relief light over the photo: MapLibre's "igor" shading touches only slopes
 *  (flat ground keeps the photo's own colour). */
export const PHOTO_RELIEF_PAINT = {
  "hillshade-method": "igor",
  "hillshade-exaggeration": 0.5,
  "hillshade-illumination-direction": 150,
  "hillshade-illumination-anchor": "map",
  "hillshade-shadow-color": "rgba(14,22,46,0.55)",
  "hillshade-highlight-color": "rgba(255,238,208,0.22)",
  "hillshade-accent-color": "rgba(18,26,52,0)",
} as const;

/** Presets whose base is a daylight photo. */
export function isPhotoBase(preset: string): boolean {
  return preset === "natural" || preset === "terrain" || preset === "daily";
}

const near = (far: number, close: number) => ["interpolate", ["linear"], ["zoom"], 9, far, 12, close] as const;
/** The photo's tone. "map" is the boost the flat map has always had from far
 *  out; under a relief light the same boost crushed forests to black, so 3D uses
 *  less. Close in the photo carries the deeper tone of the far picture
 *  (lib/photoTone.ts), so most of the boost goes away between zoom 9 and 12. */
export const PHOTO_TONE = {
  map: { "raster-saturation": near(0.18, 0.12), "raster-contrast": near(0.12, 0.04), "raster-brightness-min": near(0, 0.05) },
  relief: { "raster-saturation": near(0.05, 0.05), "raster-contrast": near(0.05, 0), "raster-brightness-min": near(0.04, 0.05) },
} as const;

// ── detail, by device budget ───────────────────────────────────────────────

export interface DetailBudget {
  tier: DeviceTier | null | undefined;
  overloaded: boolean;
  /** the map's current pixel ratio (after the governor's cap) */
  pixelRatio: number;
  /** a GPU that shares the system's memory with everything else */
  sharedMemoryGpu: boolean;
}

/** MapLibre's default mesh cells per terrain tile side. */
export const MESH_STOCK = 128;
/** The finest mesh MapLibre's 16-bit indices can hold with its edge skirts,
 *  rounded down: (n+1)² + 6(n+1) must stay under 65,536. It uses nearly every
 *  sample of the elevation tile that is already on the GPU (256 a side), so
 *  it costs no download. */
export const MESH_FINE = 240;

/** Between the two, for a GPU that shares the system's memory: 2.25x the
 *  stock triangles instead of 3.5x. */
export const MESH_SHARED = 192;

export function terrainMeshSize(b: DetailBudget): number {
  if (b.tier !== "full" || b.overloaded) return MESH_STOCK;
  return b.sharedMemoryGpu ? MESH_SHARED : MESH_FINE;
}

/** Declared size of Esri's 256 px tiles. Declaring them smaller makes MapLibre
 *  fetch a deeper level, i.e. a sharper photo on a high-density screen, for
 *  (256/size)² as many tiles. Only while the 3D terrain is on. */
export function photoTileSize(b: DetailBudget): number {
  if (b.tier !== "full" || b.overloaded || b.pixelRatio < 1.5) return 256;
  return b.sharedMemoryGpu ? 192 : 160;
}

interface MeshLike { destroy?: () => void }
export interface MeshTerrainLike { meshSize?: unknown; _meshCache?: Record<string, MeshLike> }

/** Set the mesh density of a live terrain. MapLibre builds the mesh on first
 *  use and keeps it, so built ones are dropped. */
export function applyMeshSize(terrain: MeshTerrainLike | null | undefined, n: number): boolean {
  if (!terrain || typeof terrain.meshSize !== "number" || !terrain._meshCache || terrain.meshSize === n) return false;
  terrain.meshSize = n;
  for (const k of Object.keys(terrain._meshCache)) {
    terrain._meshCache[k]?.destroy?.();
    delete terrain._meshCache[k];
  }
  return true;
}

interface PaintMapLike {
  getLayer(id: string): unknown;
  setPaintProperty(id: string, name: never, value: never): unknown;
}

/** Give the photo layers one of the two tones. */
export function applyPhotoTone(map: PaintMapLike, layerIds: readonly string[], tone: keyof typeof PHOTO_TONE): void {
  for (const id of layerIds) {
    if (!map.getLayer(id)) continue;
    for (const [k, v] of Object.entries(PHOTO_TONE[tone])) map.setPaintProperty(id, k as never, v as never);
  }
}

export interface PhotoMapLike {
  getSource(id: string): unknown;
  _update?(): unknown;
}

/** Set the declared tile size of the photo source on a live map. The pinned
 *  low-zoom copy under it (imagery-pin) keeps its own size, so the ground is
 *  never blank while the deeper level arrives. */
export function applyPhotoTileSize(map: PhotoMapLike, sourceId: string, size: number): boolean {
  const src = map.getSource(sourceId) as { tileSize?: unknown } | undefined;
  if (!src || typeof src.tileSize !== "number" || src.tileSize === size) return false;
  src.tileSize = size;
  map._update?.(); // sources are re-planned on the next frame
  return true;
}
