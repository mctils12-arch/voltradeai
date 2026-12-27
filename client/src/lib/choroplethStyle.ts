// ── Shared choropleth style rule (2026-12-16, Mike's item 1: "STEEL OVERLAY
// BURIES THE MAP") ──────────────────────────────────────────────────────────
//
// A choropleth paints a whole country / county / admin region with ONE colour
// standing for a statistic. Rendered opaque, it buries the satellite imagery
// and terrain underneath — the steel_raw_materials country fill (dense greens
// over every country) made the owner think the map was broken. This module is
// the ONE rule every per-region statistic fill on /data follows:
//
//   1. CAP — fill opacity never exceeds CHOROPLETH_MAX_OPACITY, at any zoom,
//      for any feature, at the default setting OR at the slider's maximum.
//   2. NO FULL-GLOBE FILLS — features that carry no positive reading (no
//      record / reports zero) get a weight < 1 (or 0 = outline only), so
//      "every country on Earth" is never one solid sheet of colour.
//   3. FADE TO OUTLINES — the fill fades to 0 between fade.start and
//      fade.end zoom; past that the region keeps only a coloured outline, so
//      zoomed-in imagery is never covered by a statistic about the whole
//      region.
//   4. HONEST LEGEND — every choropleth's legend carries choroplethLegendNote
//      ("COUNTRY-LEVEL STATISTIC …"): one figure for the whole region, never a
//      claim about any place inside it.
//   5. ORDER — choroplethBeforeId() mounts the fill under every point / line /
//      label layer, so it tints the imagery but never hides another overlay.
//
// The opacity is a MapLibre zoom expression evaluated by the renderer each
// frame — no map-event handler recomputes anything (RENDERING & MOTION LAW,
// Law I). choroplethStyle.test.ts is the ratchet: it fails if any registered
// choropleth can exceed the cap, and it scans datamap.tsx so an UNREGISTERED
// per-region fill cannot ship either.

/** Hard ceiling on choropleth fill opacity (0..1). Changing it is a design
 *  decision, not a tune — the ratchet test pins every choropleth under it. */
export const CHOROPLETH_MAX_OPACITY = 0.35;

/** The slider's percent scale for a choropleth: 0..CHOROPLETH_MAX_PCT, and
 *  the default sits AT the cap (the cap is already the translucent setting). */
export const CHOROPLETH_MAX_PCT = Math.round(CHOROPLETH_MAX_OPACITY * 100);

type Expr = unknown[];

export type ChoroplethLevel = "country" | "county" | "state/province";

export interface ChoroplethSpec {
  /** datacore/layers.json layer id (the toggle). */
  layerId: string;
  /** MapLibre fill layer id. */
  fillId: string;
  /** MapLibre outline (line) layer id. */
  outlineId: string;
  /** What one polygon's value describes — drives the legend note. */
  level: ChoroplethLevel;
  /** Zoom band over which the fill fades from its peak to 0 (outline only). */
  fade: { start: number; end: number };
  /** Optional per-feature weight expression in [0,1] multiplying the peak —
   *  how a choropleth keeps "no record" / "reports zero" regions from
   *  painting the globe (0 = outline only at every zoom). */
  weight?: Expr;
}

/** EVERY per-region statistic fill on the /data map. A new choropleth adds a
 *  row here (the datamap.tsx scan in the test refuses unregistered ones). */
export const CHOROPLETHS: Record<string, ChoroplethSpec> = {
  // Natural Earth 1:110m countries — country-scale fade: gone by zoom 5.5
  // (a regional view), where the country outline alone remains.
  steel_raw_materials: {
    layerId: "steel_raw_materials", fillId: "steelraw-fill", outlineId: "steelraw-outline",
    level: "country", fade: { start: 2.5, end: 5.5 },
    // positive reading full weight; reported ZERO a faint tint (distinct from
    // no data, but most countries mine no iron ore, so it must not paint the
    // globe); NO GEM RECORD outline only
    weight: [
      "case",
      ["==", ["get", "has_data"], false], 0,
      ["==", ["get", "iron_ore_mined_ttpa"], null], 0,
      ["==", ["get", "iron_ore_mined_ttpa"], 0], 0.3,
      1,
    ],
  },
  // US counties are ~30-100 km across — the fade starts once a few states
  // fill the screen and is outline-only by metro scale.
  cancerrates: {
    layerId: "cancerrates", fillId: "cancerrates-fill", outlineId: "cancerrates-outline",
    level: "county", fade: { start: 5, end: 8 },
    // suppressed / no-NCI-record counties faint (never a "low rate" look)
    weight: ["case", ["==", ["get", "incidence_rate"], null], 0.4, 1],
  },
  // customers without power (lib/powerOutages.ts): only counties with an outage are drawn at all. Everyday
  // outages (b 0, under 1% of customers) and a share that is not known (b -1) stay fainter than the real ones.
  power_outages: {
    layerId: "power_outages", fillId: "power-outages-fill", outlineId: "power-outages-line",
    level: "county", fade: { start: 5, end: 8 },
    weight: ["case", ["<", ["coalesce", ["get", "b"], 1], 1], 0.55, 1],
  },
};

/** Fill layers in datamap.tsx that are NOT per-region statistics, each with
 *  the reason — the test requires every `type: "fill"` layer there to be in
 *  CHOROPLETHS or here, so a new statistic fill can't slip past the cap. */
export const NON_CHOROPLETH_FILLS: Record<string, string> = {
  "daynight-shade": "solar terminator night polygon — a physical shading, not a statistic",
  "nuke-ring-fill": "blast-radius rings around a test site — geometry, not a region statistic",
  "radiation-area-fill": "contaminated-area footprints — the polygon IS the feature",
  "coalmine-fill": "mine boundary polygons — the polygon IS the feature",
  "mil-inst-fill": "installation footprints — the polygon IS the feature",
  "alerts-fill": "NWS warning polygons — the polygon IS the warning area",
};

/** Clamp a slider/session percent to the choropleth scale. A stale stored
 *  value from before this rule (e.g. 60) can never exceed the cap. */
export function clampChoroplethPct(pct: number | null | undefined): number {
  if (pct == null || !Number.isFinite(pct)) return CHOROPLETH_MAX_PCT;
  return Math.max(0, Math.min(CHOROPLETH_MAX_PCT, pct));
}

/** Peak (zoomed-out) opacity for a slider percent, always ≤ the cap. */
export function choroplethPeakOpacity(pct: number | null | undefined): number {
  return Math.min(CHOROPLETH_MAX_OPACITY, clampChoroplethPct(pct) / 100);
}

/** The fill-opacity expression: `peak × spec.weight` at fade.start, 0 at
 *  fade.end. Also what the opacity slider re-applies (setPaintProperty). */
export function choroplethFillOpacity(spec: ChoroplethSpec, pct?: number | null): Expr {
  const peak = choroplethPeakOpacity(pct);
  const weight = spec.weight;
  const atPeak = weight ? ["*", peak, weight] : peak;
  return ["interpolate", ["linear"], ["zoom"], spec.fade.start, atPeak, spec.fade.end, 0];
}

/** Outline paint: same colour expression as the fill, thin and faint while
 *  the fill carries the reading, firmer once the fill has faded out. */
export function choroplethOutlinePaint(spec: ChoroplethSpec, color: unknown): Record<string, unknown> {
  return {
    "line-color": color,
    "line-width": ["interpolate", ["linear"], ["zoom"], spec.fade.start, 0.5, spec.fade.end, 1.6],
    "line-opacity": ["interpolate", ["linear"], ["zoom"], spec.fade.start, 0.35, spec.fade.end, 0.85],
  };
}

/** Mount point: directly under the first point / line / label layer, so a
 *  choropleth tints imagery but never hides another overlay. */
export function choroplethBeforeId(layers: ReadonlyArray<{ id: string; type: string }>): string | undefined {
  const own = new Set(Object.values(CHOROPLETHS).flatMap((s) => [s.fillId, s.outlineId]));
  return layers.find((l) => !own.has(l.id) && ["symbol", "circle", "line", "heatmap", "fill-extrusion"].includes(l.type))?.id;
}

const LEVEL_LABEL: Record<ChoroplethLevel, string> = {
  country: "COUNTRY-LEVEL STATISTIC",
  county: "COUNTY-LEVEL STATISTIC",
  "state/province": "STATE/PROVINCE-LEVEL STATISTIC",
};

/** Legend note every choropleth renders. */
export function choroplethLegendNote(spec: ChoroplethSpec): string {
  return `${LEVEL_LABEL[spec.level]} — one figure for the whole ${spec.level}, not a location. ` +
    `Translucent so imagery shows through; outline only when zoomed in.`;
}

/** Evaluate the opacity a fill would draw at `zoom` for a feature of `weight`
 *  — the pure-math twin of choroplethFillOpacity (used by the ratchet). */
export function choroplethOpacityAt(spec: ChoroplethSpec, zoom: number, pct?: number | null, weight = 1): number {
  const peak = choroplethPeakOpacity(pct) * weight;
  if (zoom <= spec.fade.start) return peak;
  if (zoom >= spec.fade.end) return 0;
  return peak * (1 - (zoom - spec.fade.start) / (spec.fade.end - spec.fade.start));
}
