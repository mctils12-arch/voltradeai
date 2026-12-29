// HURRICANES / TROPICAL STORMS layer (2026-12-16, /data map item 8): the
// National Hurricane Center's live advisory products, drawn as published —
// forecast cone (translucent fill + outline), forecast track (dashed) and past
// track (solid) through the shared line hierarchy, current / forecast / past
// positions as SYMBOLS by storm class, and the current wind field as NHC's own
// 34/50/64-kt radii polygons BY QUADRANT (never circles).
//
// Data: GET /api/data/hurricanes (server/nhcStorms.ts — one NHC poll per
// server, 15 min). RAW overlay. Off-season the layer says "No active tropical
// cyclones (NHC, checked <time>)" — the empty state is a real answer.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/hurricanes.test.ts`.

import { fmtKm, fmtKmh, getUnits, KM_PER_NM, type UnitSystem } from "./units.ts";
import { fmtClock, fmtClockDay, fmtRelative, type ClockOpts } from "./timeDisplay.ts";
import { registerLineStyle, lineWidthExpression, type LineStyleSpec } from "./lineHierarchy.ts";

export type StormGlyph = "hurricane" | "storm" | "depression" | "other";
export type Intensity = "td" | "ts" | "c1" | "c2" | "c3" | "c4" | "c5" | "other";

export interface StormSummary {
  id: string; bin: string | null; name: string; classification: string | null; classLabel: string; glyph: StormGlyph;
  category: number | null; maxWindKt: number | null; gustKt: number | null; pressureMb: number | null;
  movementDirDeg: number | null; movementSpeedKt: number | null; lat: number | null; lon: number | null;
  advisoryNum: string | null; advisoryText: string | null; advisoryIso: string | null; advisoryUrl: string | null;
  graphicsUrl: string | null; basin: string | null;
  windRadiiNm: Array<{ kt: number; ne: number | null; se: number | null; sw: number | null; nw: number | null }>;
}
export interface StormsPayload {
  kind?: string; source?: string; checked_at?: string | null; ok?: boolean; error?: string; fixture?: string;
  warming_up?: boolean; storms?: StormSummary[];
  features?: { type: "FeatureCollection"; features: Array<{ type: "Feature"; geometry: unknown; properties: Record<string, unknown> }> };
}

// ── Law IV: declared caps ─────────────────────────────────────────────────────
/** Max rendered features (cones, radii, track lines and positions of every active storm; ~40 per storm). */
export const HURRICANES_MAX_FEATURES = 2000;
/** Declared VRAM budget in MB (GeoJSON vector buffers only; no textures). */
export const HURRICANES_VRAM_MB = 4;

export const HURRICANES_SOURCE_ID = "hurricanes";
export const HURRICANE_LAYER = {
  cone: "hurricanes-cone",
  coneLine: "hurricanes-cone-line",
  wind: "hurricanes-wind",
  windLine: "hurricanes-wind-line",
  past: "hurricanes-past",
  track: "hurricanes-track",
  points: "hurricanes-points",
} as const;
/** Bottom to top. */
export const HURRICANE_LAYER_ORDER: readonly string[] = [
  HURRICANE_LAYER.cone, HURRICANE_LAYER.coneLine, HURRICANE_LAYER.wind, HURRICANE_LAYER.windLine,
  HURRICANE_LAYER.past, HURRICANE_LAYER.track, HURRICANE_LAYER.points,
];
/** Every layer a click opens the storm card from. */
export const HURRICANE_CLICK_LAYERS: readonly string[] = [HURRICANE_LAYER.points, HURRICANE_LAYER.track, HURRICANE_LAYER.past, HURRICANE_LAYER.wind, HURRICANE_LAYER.cone];
export const HURRICANES_ATTRIBUTION = "NOAA National Hurricane Center / Central Pacific Hurricane Center";

// ── symbols (SYMBOLS NOT DOTS): glyph = storm class, colour = intensity ─────────
export const STORM_GLYPH_ORDER: readonly StormGlyph[] = ["hurricane", "storm", "depression", "other"];
export const STORM_GLYPH_ICON: Readonly<Record<StormGlyph, string>> = {
  hurricane: "vt-tc-hurricane", storm: "vt-tc-storm", depression: "vt-tc-depression", other: "vt-tc-other",
};
export const STORM_GLYPH_LABEL: Readonly<Record<StormGlyph, string>> = {
  hurricane: "Hurricane / major hurricane",
  storm: "Tropical / subtropical storm",
  depression: "Tropical / subtropical depression",
  other: "Post-tropical, potential cyclone, low or disturbance",
};
/** Saffir-Simpson colours (the scale's widely used convention, darkest = strongest). */
export const INTENSITY_ORDER: readonly Intensity[] = ["td", "ts", "c1", "c2", "c3", "c4", "c5", "other"];
export const INTENSITY_COLOR: Readonly<Record<Intensity, string>> = {
  td: "#5ebaff", ts: "#00faf4", c1: "#ffffcc", c2: "#ffe775", c3: "#ffc140", c4: "#ff8f20", c5: "#ff6060", other: "#a8b3c4",
};
export const INTENSITY_LABEL: Readonly<Record<Intensity, string>> = {
  td: "Depression (<34 kt)", ts: "Storm (34-63 kt)", c1: "Category 1 (64-82 kt)", c2: "Category 2 (83-95 kt)",
  c3: "Category 3 (96-112 kt)", c4: "Category 4 (113-136 kt)", c5: "Category 5 (137+ kt)", other: "Not tropical / not rated",
};
/** NHC wind-field convention: 34 kt (tropical-storm force), 50 kt, 64 kt (hurricane force). */
export const WIND_RADII_COLOR: Readonly<Record<number, string>> = { 34: "#facc15", 50: "#fb923c", 64: "#ef4444" };
export const CONE_COLOR = "#f8fafc";

/** Intensity bucket of one position: the class decides depression/storm, the category the hurricane colour. */
export function intensityOf(glyph: unknown, cat: unknown, kt: unknown): Intensity {
  if (glyph === "other") return "other";
  const c = Number(cat);
  if (glyph === "hurricane" || (Number.isFinite(c) && c >= 1)) {
    if (c >= 1 && c <= 5) return (`c${c}`) as Intensity;
    const k = Number(kt);
    return k >= 137 ? "c5" : k >= 113 ? "c4" : k >= 96 ? "c3" : k >= 83 ? "c2" : "c1";
  }
  if (glyph === "storm") return "ts";
  if (glyph === "depression") return "td";
  return "other";
}

/** The source's GeoJSON: the server's features (capped), each point stamped with its intensity bucket. */
export function stormFeatures(p: StormsPayload | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const all = p?.features?.features || [];
  const kept = all.slice(0, HURRICANES_MAX_FEATURES);
  return {
    type: "FeatureCollection",
    features: kept.map((f) => f.properties?.part === "point"
      ? { ...f, properties: { ...f.properties, ik: intensityOf(f.properties.glyph, f.properties.cat, f.properties.kt) } }
      : f),
  };
}

/** The track lines go through the shared line hierarchy (one style system for every line layer). */
export const STORM_TRACK_STYLE: LineStyleSpec = registerLineStyle(/^hurricanes-(track|past)$/, {
  family: "storm", label: "Storm track",
  importance: { kind: "const", value: 1 },
  trace: { keys: ["storm"] },
  width: { zooms: [2, 6, 10], minor: [1.6, 2.4, 3.4], major: [1.6, 2.4, 3.4] },
});

const iconExpr = () => ["match", ["get", "glyph"], ...STORM_GLYPH_ORDER.flatMap((g) => [g, STORM_GLYPH_ICON[g]]), STORM_GLYPH_ICON.other];
const colorExpr = () => ["match", ["get", "ik"], ...INTENSITY_ORDER.flatMap((k) => [k, INTENSITY_COLOR[k]]), INTENSITY_COLOR.other];
const radiiColor = () => ["match", ["get", "kt"], 64, WIND_RADII_COLOR[64], 50, WIND_RADII_COLOR[50], WIND_RADII_COLOR[34]];

/** Every style layer, bottom to top (each filtered from the one source). */
export function hurricaneLayerDefs(): Array<Record<string, unknown>> {
  const src = HURRICANES_SOURCE_ID;
  return [
    { id: HURRICANE_LAYER.cone, type: "fill", source: src, filter: ["==", ["get", "part"], "cone"],
      paint: { "fill-color": CONE_COLOR, "fill-opacity": 0.16 } },
    { id: HURRICANE_LAYER.coneLine, type: "line", source: src, filter: ["==", ["get", "part"], "cone"],
      paint: { "line-color": CONE_COLOR, "line-width": 1.4, "line-opacity": 0.85 } },
    { id: HURRICANE_LAYER.wind, type: "fill", source: src, filter: ["==", ["get", "part"], "wind"],
      paint: { "fill-color": radiiColor(), "fill-opacity": 0.2 } },
    { id: HURRICANE_LAYER.windLine, type: "line", source: src, filter: ["==", ["get", "part"], "wind"],
      paint: { "line-color": radiiColor(), "line-width": 1.2, "line-opacity": 0.9 } },
    { id: HURRICANE_LAYER.past, type: "line", source: src, filter: ["==", ["get", "part"], "past"],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: { "line-color": "#cbd5e1", "line-width": lineWidthExpression(STORM_TRACK_STYLE), "line-opacity": 0.85 } },
    { id: HURRICANE_LAYER.track, type: "line", source: src, filter: ["==", ["get", "part"], "track"],
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: { "line-color": "#f8fafc", "line-width": lineWidthExpression(STORM_TRACK_STYLE), "line-dasharray": [2, 1.5], "line-opacity": 0.95 } },
    { id: HURRICANE_LAYER.points, type: "symbol", source: src, filter: ["==", ["get", "part"], "point"],
      layout: {
        "icon-image": iconExpr(),
        // the current position reads first; past positions are small
        "icon-size": ["match", ["get", "when"], "current", 0.95, "forecast", 0.62, 0.38],
        "icon-allow-overlap": true, "icon-ignore-placement": true,
        "symbol-sort-key": ["match", ["get", "when"], "current", 0, "forecast", 1, 2],
      },
      paint: { "icon-color": colorExpr(), "icon-halo-color": "#0b1220", "icon-halo-width": 1.2 } },
  ];
}

export interface HurricaneMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** Add (or refresh) the layer; returns the feature count drawn. */
export function addHurricaneLayers(map: HurricaneMap, p: StormsPayload): number {
  const data = stormFeatures(p);
  const src = map.getSource(HURRICANES_SOURCE_ID) as { setData?: (d: unknown) => void } | undefined;
  if (src && typeof src.setData === "function") src.setData(data);
  else map.addSource(HURRICANES_SOURCE_ID, { type: "geojson", data, attribution: HURRICANES_ATTRIBUTION });
  for (const def of hurricaneLayerDefs()) if (!map.getLayer(String(def.id))) map.addLayer(def);
  return data.features.length;
}

/** Teardown on toggle-off (Law IV): layers then source; false when the style is already gone. */
export function removeHurricaneLayers(map: HurricaneMap): boolean {
  try {
    for (const id of [...HURRICANE_LAYER_ORDER].reverse()) if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(HURRICANES_SOURCE_ID)) map.removeSource(HURRICANES_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card + status ─────────────────────────────────────────────────────────────

/** "25 min ago" / "2 h 5 min ago" under two days, then whole days ("799 d ago"). */
export function ageWords(ms: number, now: number): string {
  if (!Number.isFinite(ms)) return "time not published";
  return now - ms >= 48 * 3_600_000 ? `${Math.round((now - ms) / 86_400_000)} d ago` : fmtRelative(ms, now);
}

/** One tap can hit the point, a track, the wind field and the cone at once: the card names the
 *  most specific (position > forecast track > past track > wind radii > cone), whichever
 *  layer's handler runs last. */
const PART_PRIORITY: Readonly<Record<string, number>> = { point: 0, track: 1, past: 2, wind: 3, cone: 4 };
export function pickStormHit<T extends { properties?: Record<string, unknown> | null }>(hits: readonly T[] | null | undefined): T | null {
  let best: T | null = null;
  for (const h of hits || []) {
    const pr = PART_PRIORITY[String(h?.properties?.part)] ?? 9;
    if (best == null || pr < (PART_PRIORITY[String(best.properties?.part)] ?? 9)) best = h;
  }
  return best;
}

/** The feature a tap on a storm means: the most specific of what is painted at that pixel and what the tap picker handed
 *  over (`handed`). A finger beside a thin track line hits nothing at the exact pixel, or only the wide cone under it. */
export function stormHitForTap<T extends { properties?: Record<string, unknown> | null }>(atPixel: readonly T[] | null | undefined, handed: readonly T[] | null | undefined): T | null {
  return pickStormHit([...(handed ?? []), ...(atPixel ?? [])]);
}

const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
export function compass(deg: number | null | undefined): string | null {
  if (deg == null || !Number.isFinite(deg)) return null;
  return COMPASS[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16];
}

export function stormTitle(s: StormSummary): string {
  const cat = s.category != null && s.category >= 1 ? ` (Category ${s.category})` : "";
  return `${s.classLabel} ${s.name}${cat}`;
}

export interface StormCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[];
  facts: { label: string; value: string }[]; links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card for the storm a feature belongs to; `clicked` adds the clicked feature's own facts. */
export function stormCard(stormId: string, p: StormsPayload | null | undefined, clicked: Record<string, unknown> | null = null,
  now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): StormCard | null {
  const s = (p?.storms || []).find((x) => x.id === stormId);
  if (!s) return null;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const kt = (v: number | null) => (v == null ? null : `${v} kt (${fmtKmh(v * KM_PER_NM, units)})`);
  add("Classification", `${s.classLabel}${s.classification ? ` (NHC code ${s.classification})` : ""}`);
  add("Max sustained wind", kt(s.maxWindKt) ?? "not published");
  add("Gusts", kt(s.gustKt));
  add("Central pressure", s.pressureMb != null ? `${s.pressureMb} hPa (mb)` : "not published");
  const dir = compass(s.movementDirDeg);
  add("Movement", dir && s.movementSpeedKt != null ? `${dir} (${s.movementDirDeg}°) at ${s.movementSpeedKt} kt (${fmtKmh(s.movementSpeedKt * KM_PER_NM, units)})`
    : s.movementSpeedKt === 0 ? "Stationary" : "not published");
  if (s.lat != null && s.lon != null) add("Center", `${Math.abs(s.lat).toFixed(1)}°${s.lat >= 0 ? "N" : "S"} ${Math.abs(s.lon).toFixed(1)}°${s.lon >= 0 ? "E" : "W"}`);
  const advMs = s.advisoryIso ? Date.parse(s.advisoryIso) : NaN;
  const advWhen = Number.isFinite(advMs) ? `${fmtClock(advMs, clock)}, ${ageWords(advMs, now)}` : null;
  add("Advisory", [s.advisoryNum ? `#${s.advisoryNum.replace(/^0+(?=\d)/, "")}` : null, s.advisoryText, advWhen ? `(${advWhen})` : null].filter(Boolean).join(" · ") || "not published");
  for (const w of s.windRadiiNm) {
    const q = [["NE", w.ne], ["SE", w.se], ["SW", w.sw], ["NW", w.nw]] as const;
    const max = Math.max(...q.map(([, v]) => v ?? 0));
    add(`${w.kt}-kt winds extend`, `${q.map(([k, v]) => `${k} ${v ?? "—"}`).join(", ")} n mi (farthest ${fmtKm(max * KM_PER_NM, 0, units)})`);
  }
  if (clicked?.part === "point") {
    const when = String(clicked.when || "");
    const pk = clicked.kt != null && clicked.kt !== "" ? Number(clicked.kt) : null;
    if (when === "forecast") add("This forecast point", `${clicked.valid || clicked.label || `+${clicked.tau} h`}: ${pk != null ? `${pk} kt` : "wind not published"}`);
    if (when === "past") {
      const t = clicked.t ? Date.parse(String(clicked.t)) : NaN;
      add("This past position", `${Number.isFinite(t) ? fmtClockDay(t, now, clock) : "time not published"}: ${pk != null ? `${pk} kt` : "wind not published"}${clicked.mb != null && clicked.mb !== "" ? `, ${clicked.mb} hPa` : ""}`);
    }
  }
  if (clicked?.part === "cone") add("The cone", "Where the CENTER will probably track (about two-thirds of historical official forecast errors fall inside it). Hazards such as storm surge, wind and rain extend well outside it.");
  if (clicked?.part === "wind") add("This polygon", `NHC's ${clicked.kt}-kt wind radii at advisory time, by quadrant as published`);
  if (p?.fixture) add("Fixture", "Archived advisory replayed for tests, not a live storm");
  const stats: { label: string; value: string }[] = [];
  if (s.category != null && s.category >= 1) stats.push({ label: "Category", value: String(s.category) });
  stats.push({ label: "Max wind kt", value: s.maxWindKt != null ? String(s.maxWindKt) : "—" });
  stats.push({ label: "Pressure hPa", value: s.pressureMb != null ? String(s.pressureMb) : "—" });
  if (Number.isFinite(advMs)) stats.push({ label: "Advisory", value: ageWords(advMs, now) });
  const links: { label: string; href: string }[] = [];
  if (s.advisoryUrl) links.push({ label: "Public advisory", href: s.advisoryUrl });
  if (s.graphicsUrl) links.push({ label: "NHC graphics", href: s.graphicsUrl });
  links.push({ label: "hurricanes.gov", href: "https://www.nhc.noaa.gov/" });
  return {
    title: stormTitle(s),
    subtitle: `${s.basin === "CP" ? "CPHC" : "NHC"} advisory${s.advisoryNum ? ` ${s.advisoryNum.replace(/^0+(?=\d)/, "")}` : ""}${advWhen ? ` · ${ageWords(advMs, now)}` : ""}`,
    body: "Official National Hurricane Center products displayed as published: forecast cone, forecast track (dashed), past track (solid), " +
      "positions by class, and the current wind field by quadrant. Not for safety-of-life use: follow hurricanes.gov and local officials.",
    stats, facts, links,
    sourceTag: s.basin === "CP" ? "NOAA CPHC" : "NOAA NHC",
    sourceUrl: "https://www.nhc.noaa.gov/",
  };
}

/** Layers-panel line: the storms now, or the honest empty state with the time we checked. */
export function hurricaneStatusNote(p: StormsPayload | null | undefined, now: number = Date.now(), clock: ClockOpts = {}): string {
  const checkedMs = p?.checked_at ? Date.parse(p.checked_at) : NaN;
  const checked = Number.isFinite(checkedMs) ? `checked ${fmtClock(checkedMs, clock)}` : "not checked yet";
  const stale = p?.ok === false ? ` · last NHC poll failed${Number.isFinite(checkedMs) ? `, showing data ${ageWords(checkedMs, now)}` : ""}` : "";
  const storms = p?.storms || [];
  if (!storms.length) return `No active tropical cyclones (NHC, ${checked})${stale}`;
  const names = storms.map((s) => `${s.classLabel} ${s.name}${s.category != null && s.category >= 1 ? ` (Cat ${s.category})` : ""}`).join(", ");
  const newest = Math.max(...storms.map((s) => (s.advisoryIso ? Date.parse(s.advisoryIso) : NaN)).filter(Number.isFinite));
  return `${p?.fixture ? "FIXTURE (archived advisory): " : ""}${names} · latest advisory ${ageWords(newest, now)} (NHC, ${checked})${stale}`;
}

export const HURRICANE_LEGEND_NOTE =
  "NHC advisories as published: white cone = probable path of the CENTER (hazards extend outside it); dashed = forecast track, solid = past track; " +
  "shaded = 34/50/64-kt wind radii by quadrant. Not for safety-of-life use.";
