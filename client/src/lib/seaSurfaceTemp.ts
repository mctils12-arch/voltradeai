// seaSurfaceTemp — the /data map's sea-surface-temperature field (RAW raster
// overlay): NASA GIBS "GHRSST_L4_MUR_Sea_Surface_Temperature" (JPL MUR L4,
// a daily gap-free 0.01° analysis of satellite SST), drawn through the shared
// gibs.ts factory and MapLibre's raster tile path exactly like the other GIBS
// fields (vegetation, soil moisture, floods…) — no tile cache of our own.
//
// Verified live 2026-12-16 against the GIBS EPSG:3857 capabilities document:
// tile matrix set GoogleMapsCompatible_Level7 (native max z7), PNG, Default
// date 2026-12-14 on 2026-12-16 => ~2-day processing lag (SST_LATENCY_DAYS).
// The card-free layer has NO value read-out: GIBS publishes no value
// endpoint for this layer (WMTS imagery only), so the map shows the colour
// scale, and the legend below is GIBS's own published colour map.
//
// Pure + hermetic (no DOM, no map) so the legend math tests without a browser.

import type { GibsLayerSpec } from "./gibs.ts";
import { fmtCelsius, getUnits, type UnitSystem } from "./units.ts";

export const GIBS_SST: GibsLayerSpec & { product: string } = {
  layer: "GHRSST_L4_MUR_Sea_Surface_Temperature",
  tileMatrixSet: "GoogleMapsCompatible_Level7",
  ext: "png",
  product: "GHRSST L4 MUR (JPL), daily 0.01°",
};
/** Native max zoom of the tile matrix set above (Level7). */
export const SST_MAX_ZOOM = 7;
/** Typical lag of the newest published day (capabilities Default 2026-12-14
 *  read on 2026-12-16). The layer also asks GIBS for its real newest date. */
export const SST_LATENCY_DAYS = 2;

export const SST_SOURCE = "gibs-sst";
export const SST_LAYER = "gibs-sst";

// ── Law IV declaration ──────────────────────────────────────────────────────
/** Raster tiles MapLibre may hold for this source at once (a 1440 px globe
 *  view needs ~40; the cap is MapLibre's own cache, not ours). */
export const maxFeatures = 512;
/** 512 tiles × 256² × 4 B ≈ 128 MB worst case; MapLibre evicts well below. */
export const vramBudget = 128;
let mapForDispose: { getLayer(id: string): unknown; removeLayer(id: string): void; getSource(id: string): unknown; removeSource(id: string): void } | null = null;
export function bindDisposeMap(m: typeof mapForDispose): void { mapForDispose = m; }
/** Explicit teardown on toggle-off (Law IV). Idempotent. */
export function dispose(): void {
  const m = mapForDispose;
  if (!m) return;
  try {
    if (m.getLayer(SST_LAYER)) m.removeLayer(SST_LAYER);
    if (m.getSource(SST_SOURCE)) m.removeSource(SST_SOURCE);
  } catch (e) { void e; /* style already torn down — nothing left to free */ }
}

/** GIBS's published colour map for this layer, sampled every 2 °C
 *  (gibs.earthdata.nasa.gov/colormaps/v1.3/GHRSST_Sea_Surface_Temperature.xml,
 *  read 2026-12-16: 215 classes of 0.15 °C from "< 0" to "≥ 32 °C"; each stop
 *  below is the RGB of the class containing that temperature). */
export const SST_STOPS_C: ReadonlyArray<readonly [number, string]> = [
  [0, "#2d001c"], [2, "#550249"], [4, "#7a0677"], [6, "#490a5e"], [8, "#1e124e"],
  [10, "#1f2e76"], [12, "#214ea1"], [14, "#2878c8"], [16, "#2ea3ef"], [18, "#1ba548"],
  [20, "#78d300"], [22, "#f8f500"], [24, "#ffaf00"], [26, "#fa6d00"], [28, "#e03e00"],
  [30, "#ab1900"], [32, "#6b0200"],
];
export const SST_MIN_C = 0;
export const SST_MAX_C = 32;

/** CSS gradient for the legend bar (left = cold). */
export function sstGradientCss(): string {
  const span = SST_MAX_C - SST_MIN_C;
  return `linear-gradient(90deg, ${SST_STOPS_C.map(([c, hex]) => `${hex} ${(((c - SST_MIN_C) / span) * 100).toFixed(2)}%`).join(", ")})`;
}

/** Tick labels under the bar, in the viewer's unit system (°F | °C). The
 *  ends say what GIBS's legend says: "< 0" and "≥ 32" (°C) are open classes. */
export function sstTicks(system: UnitSystem = getUnits()): Array<{ pct: number; label: string }> {
  const span = SST_MAX_C - SST_MIN_C;
  // four ticks: five crowded a 240 px phone legend ("≤ 32 °F46 °F")
  return [0, 10, 20, 32].map((c) => {
    const t = fmtCelsius(c, 0, system);
    const label = c === SST_MIN_C ? `≤ ${t}` : c === SST_MAX_C ? `≥ ${t}` : t;
    return { pct: ((c - SST_MIN_C) / span) * 100, label };
  });
}

/** The status-line text: product, the date drawn and its lag, honest about
 *  being a colour scale only. */
export function sstStatus(dateISO: string, clamped: boolean): string {
  return `Sea surface temperature ${dateISO} (UTC daily analysis, ~${SST_LATENCY_DAYS}-day lag) · ` +
    `${GIBS_SST.product} via NASA GIBS/ESDIS — colour scale only (no per-pixel value service)` +
    (clamped ? " · newest day GIBS has published" : "");
}
