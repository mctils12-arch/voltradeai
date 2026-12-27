// Oil and gas wells layer (offshore registers): symbol per PURPOSE, colour per
// STATUS, the Legend tables, the click card and the MapLibre add/remove for the
// `wells` layer (RAW reference geography; no predictive claim).
//
// Data: the `wells` tileset (tileset contract v1.1; scripts/wells_build.py from
// BOEM's borehole register, the Norwegian Offshore Directorate's wellbores and
// the NSTA's UKCS top holes), served with the site from client/public/tiles
// (about 12 MB, read a tile at a time, only while the layer is on) with a meta
// file of counts and dates beside it.
//
// One source of truth: the map's icon-image and icon-color expressions, the
// Legend rows and the card words come from the tables below, the shared status
// registry (lib/assetStatus.ts, wells-only `completed` class included) and the
// icon registry (lib/mapIcons.ts, SYMBOLS NOT DOTS).
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/wells.test.ts`.

import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";
import { tokenColor } from "./designTokens.ts";
import { WELL_STATUS_COLOR, WELL_STATUS_LABEL, WELL_STATUS_ORDER, isWellStatus, statusIconExpression, statusIconName, type WellStatus } from "./assetStatus.ts";

export type WellKind = "exploration" | "development" | "injection" | "other" | "unstated";
export type WellSource = "boem" | "sodir" | "nsta";

export const WELL_KIND_ORDER: readonly WellKind[] = ["exploration", "development", "injection", "other", "unstated"];
export const WELL_KIND_LABEL: Readonly<Record<WellKind, string>> = {
  exploration: "Exploration / appraisal well",
  development: "Development / production well",
  injection: "Injection well",
  other: "Other purpose (relief, test, observation …)",
  unstated: "Well, purpose not stated",
};
export const WELL_KIND_ICON: Readonly<Record<WellKind, string>> = {
  exploration: "vt-well-exploration", development: "vt-well-development", injection: "vt-well-injection",
  other: "vt-well-other", unstated: "vt-well-unstated",
};
export const WELL_SOURCE_LABEL: Readonly<Record<WellSource, string>> = {
  boem: "BOEM borehole register (US OCS; public information)",
  sodir: "Norwegian Offshore Directorate FactPages (NLOD 2.0)",
  nsta: "North Sea Transition Authority (NSTA Open User Licence)",
};

/** Declared cap (RENDERING & MOTION LAW IV): equals the build's MAX_FEATURES. */
export const WELL_MAX_FEATURES = 200000;
/** Zoom gates baked into the tileset (spec lod): wells being drilled or permitted from z0; producing,
 *  completed and shut-in from z6; abandoned and status-not-stated from z8. */
export const WELL_ZOOMS = { active: 0, standing: 6, all: 8, max: 10 } as const;
export const WELL_TILESET_ID = "wells";
export const WELL_TILES = "wells.pmtiles";
export const WELL_META = "wells.meta.json";
export const WELL_SOURCE_ID = "wells";
export const WELL_SOURCE_LAYER = "wells";
export const WELL_LAYER_ID = "wells-points";
export const WELL_ATTRIBUTION = "BOEM · Norwegian Offshore Directorate (NLOD) · Contains information provided by the OGA (NSTA)";
export const WELL_DECLUTTER_BELOW_ZOOM = 9;
export const WELL_NOT_SHOWN_NOTE =
  "Offshore registers only (US federal waters, Norway, UK). Onshore wells and other countries are not in these sources yet. Production volumes are not shown.";

export function isKind(v: unknown): v is WellKind {
  return typeof v === "string" && (WELL_KIND_ORDER as readonly string[]).includes(v);
}

export function wellIconExpression(): unknown[] {
  return ["match", ["get", "kind"], ...WELL_KIND_ORDER.flatMap((k) => [k, WELL_KIND_ICON[k]]), WELL_KIND_ICON.unstated];
}
export function wellColorExpression(): unknown[] {
  return ["match", ["get", "status"], ...WELL_STATUS_ORDER.filter((s) => s !== "unknown").flatMap((s) => [s, WELL_STATUS_COLOR[s]]),
    WELL_STATUS_COLOR.unknown];
}

export function wellLayerDef(): Record<string, unknown> {
  return {
    id: WELL_LAYER_ID, type: "symbol", source: WELL_SOURCE_ID, "source-layer": WELL_SOURCE_LAYER,
    layout: {
      "icon-image": statusIconExpression(wellIconExpression(), WELL_STATUS_ORDER),   // purpose mark + status mark
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.22, 8, 0.3, 12, 0.42, 15, 0.55],
      "icon-allow-overlap": ["step", ["zoom"], false, WELL_DECLUTTER_BELOW_ZOOM, true],
      "icon-ignore-placement": ["step", ["zoom"], false, WELL_DECLUTTER_BELOW_ZOOM, true],
      // active work first, then wells in service, then the rest (the declutter rule's priority)
      "symbol-sort-key": ["match", ["get", "status"], "construction", 0, "proposed", 1, "operating", 2, "completed", 3, "shut_in", 4, 5],
    },
    paint: { "icon-color": wellColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface WellMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

// ── the aggregate at z0-z5 (sublayer `wells_agg`, scripts/wells_build.py AGG_LEVELS) ──
/** (first zoom, cell degrees) of each aggregate level; level zl is drawn from its zoom up to the next level's. */
export const WELL_AGG_LEVELS: readonly (readonly [number, number])[] = [[0, 10], [2, 5], [4, 2], [5, 1]];
export const WELL_AGG_ICON = "vt-agg-cell";
export const WELL_AGG_COLOR = WELL_STATUS_COLOR.unknown;   // neutral: an aggregate has no single status
export const WELL_AGG_LAYER_PREFIX = "wells-agg-";
export const WELL_AGG_LEGEND_LABEL = "Wells counted per area (zoomed out; zoom in for each well)";

export function wellAggLayerDefs(): Record<string, unknown>[] {
  return WELL_AGG_LEVELS.map(([zl], i) => ({
    id: `${WELL_AGG_LAYER_PREFIX}${zl}`, type: "symbol", source: WELL_SOURCE_ID, "source-layer": "wells_agg",
    minzoom: zl, maxzoom: i + 1 < WELL_AGG_LEVELS.length ? WELL_AGG_LEVELS[i + 1][0] : WELL_ZOOMS.standing,
    filter: ["==", ["get", "zl"], zl],
    layout: {
      "icon-image": WELL_AGG_ICON,
      "icon-size": ["interpolate", ["linear"], ["get", "point_count"], 1, 0.45, 100, 0.7, 5000, 1.1],
      // far out the cells crowd onto a globe a few hundred pixels wide: the biggest counts win
      "icon-allow-overlap": zl >= 2, "text-allow-overlap": zl >= 2, "symbol-sort-key": ["-", 0, ["get", "point_count"]],
      "text-field": ["case", [">=", ["get", "point_count"], 1000],
        ["concat", ["to-string", ["/", ["round", ["/", ["get", "point_count"], 100]], 10]], "k"], ["to-string", ["get", "point_count"]]],
      "text-font": ["Open Sans Semibold"], "text-size": 11,
    },
    paint: { "icon-color": WELL_AGG_COLOR, "icon-opacity": 0.85, "text-color": tokenColor("--text-secondary"), "text-halo-color": "#0b1220", "text-halo-width": 1.2 },
  }));
}

export function wellAggDetail(p: WellProps): WellCard {
  const n = Number(p.point_count) || 0;
  const deg = Number(p.cell_deg);
  const facts: { label: string; value: string }[] = [];
  for (const s of WELL_STATUS_ORDER) {
    const c = Number(p[`c_${s}`]);
    if (Number.isFinite(c) && c > 0) facts.push({ label: WELL_STATUS_LABEL[s].split(" (")[0], value: c.toLocaleString("en-US") });
  }
  facts.push({ label: "Area", value: Number.isFinite(deg) ? `a ${deg}° × ${deg}° cell; the mark is the cell's centre, not a well` : "a grid cell" });
  facts.push({ label: "Source", value: "Count of the BOEM, Sodir and NSTA registers' wells (derived)" });
  return {
    title: `${n.toLocaleString("en-US")} wells in this area; zoom in for each well`,
    subtitle: "Aggregate · derived count",
    body: "Wells being drilled or permitted now are drawn individually at every zoom and are not in this count.",
    facts, sourceTag: "AGGREGATE", sourceUrl: "https://www.data.boem.gov/Well/Borehole/Default.aspx",
  };
}

// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
/** Feature cap = the build's MAX_FEATURES (the bake refuses more). */
export const maxFeatures = WELL_MAX_FEATURES;
/** VRAM budget in MB: vector tiles in view (largest tile 491 KB at z8) plus the symbol atlas; MapLibre's tile
 *  cache, not this layer, holds the tiles, so the budget is the share this layer can add on screen. */
export const vramBudget = 24;
let attached: WellMap | null = null;
/** Teardown on toggle-off: removes this layer's style layers and source from the map it was added to. Idempotent. */
export function dispose(): void {
  if (attached) removeWellLayer(attached);
  attached = null;
}

/** `source` = the tileset's vector source spec (wellSource below). */
export function addWellLayer(map: WellMap, source: Record<string, unknown>): void {
  attached = map;
  if (!map.getSource(WELL_SOURCE_ID)) map.addSource(WELL_SOURCE_ID, { ...source, attribution: WELL_ATTRIBUTION });
  for (const def of wellAggLayerDefs()) if (!map.getLayer(def.id as string)) map.addLayer(def);
  if (!map.getLayer(WELL_LAYER_ID)) map.addLayer(wellLayerDef());
}

/** The vector source for an archive at `url` (an absolute http address, without the pmtiles scheme). */
export function wellSource(url: string): Record<string, unknown> {
  return { type: "vector", url: `pmtiles://${url}`, minzoom: 0, maxzoom: WELL_ZOOMS.max };
}

export function removeWellLayer(map: WellMap): boolean {
  try {
    for (const [zl] of WELL_AGG_LEVELS) if (map.getLayer(`${WELL_AGG_LAYER_PREFIX}${zl}`)) map.removeLayer(`${WELL_AGG_LAYER_PREFIX}${zl}`);
    if (map.getLayer(WELL_LAYER_ID)) map.removeLayer(WELL_LAYER_ID);
    if (map.getSource(WELL_SOURCE_ID)) map.removeSource(WELL_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** Legend rows, from the same tables the map draws. */
export function wellLegendRows(): { kinds: { kind: WellKind; icon: string; label: string }[]; statuses: { status: WellStatus; icon: string; color: string; label: string }[] } {
  return {
    kinds: WELL_KIND_ORDER.map((k) => ({ kind: k, icon: WELL_KIND_ICON[k], label: WELL_KIND_LABEL[k] })),
    statuses: WELL_STATUS_ORDER.map((s) => ({ status: s, icon: statusIconName("vt-well-unstated", s), color: WELL_STATUS_COLOR[s], label: WELL_STATUS_LABEL[s] })),
  };
}

// ── card ────────────────────────────────────────────────────────────────────
export type WellProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));

export interface WellCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}

export function wellDetail(p: WellProps, units: UnitSystem = getUnits()): WellCard {
  const kind: WellKind = isKind(p.kind) ? p.kind : "unstated";
  const status: WellStatus = isWellStatus(p.status) ? p.status : "unknown";
  const src: WellSource = p.source === "sodir" || p.source === "nsta" ? p.source : "boem";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  add("What it is", `${WELL_KIND_LABEL[kind]}${str(p.purpose) ? ` (${str(p.purpose)})` : ""}`);
  const since = str(p.since);
  const words = str(p.code);
  add("Status", status === "completed"
    ? `${words || "Completed"}; the register does not say whether it is producing`
    : `${WELL_STATUS_LABEL[status]}${words ? `: ${words}` : ""}`);
  add("Status since", since ? `${since} (as the register states)` : null);
  add("Operator", str(p.op) ? `${str(p.op)} (as the register names it)` : "not in our sources");
  add("Spud / entry", str(p.spud));
  add("Total depth reached / completed", str(p.end));
  const td = Number(p.td_m), tvd = Number(p.tvd_m), wd = Number(p.wd_m);
  const ft = src === "boem" ? " (BOEM, published in feet)" : "";
  if (Number.isFinite(td) && td > 0) add("Measured depth", `${fmtMeters(td, 0, units)}${ft}`);
  if (Number.isFinite(tvd) && tvd > 0) add("True vertical depth", `${fmtMeters(tvd, 0, units)}${ft}`);
  if (Number.isFinite(wd) && wd > 0) add("Water depth", `${fmtMeters(wd, 0, units)}${ft}`);
  add("Field", str(p.fd));
  add("Found", str(p.content) ? `${str(p.content)} (Sodir)` : null);
  add("Drilled by", str(p.rig) ? `${str(p.rig)}${str(p.rigtype) ? ` (${str(p.rigtype)})` : ""}, as the register names it` : null);
  add("Lease / licence", str(p.lease));
  add("Region", str(p.region));
  add("Production volume", "not in our sources");
  add("Source", WELL_SOURCE_LABEL[src]);

  const sid = str(p.sid)?.split("#")[0] ?? null;
  const sourceUrl = str(p.u) || (src === "boem" ? "https://www.data.boem.gov/Well/Borehole/Default.aspx" : "https://factpages.sodir.no/");
  const title = str(p.n) || WELL_KIND_LABEL[kind];
  const subtitle = [WELL_KIND_LABEL[kind].split(" (")[0], WELL_STATUS_LABEL[status].split(" (")[0]].join(" · ");
  const body = [
    sid ? `Register id: ${sid}` : null,
    src !== "boem" ? null : p.datum === "wgs84" ? "Position from BOEM's map service, which converts it to WGS84."
      : "BOEM publishes Gulf positions on NAD27 (tens of metres from WGS84); shown as published.",
    src === "boem" ? "Source: BOEM Data Center (public information)." : src === "sodir"
      ? "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by the Norwegian Offshore Directorate."
      : "Contains information provided by the OGA (North Sea Transition Authority), NSTA Open User Licence.",
    WELL_NOT_SHOWN_NOTE,
  ].filter(Boolean).join("\n\n");
  return { title, subtitle, body, facts, sourceTag: src.toUpperCase(), sourceUrl };
}

/** The served tileset entry, as lib/tileset.ts's TilesetEntryView gives it (only the fields read here). */
export interface WellTilesetEntry {
  manifest: {
    built_at: string;
    source_date?: string | null;
    sources?: Array<{ name: string; as_of?: string | null }>;
    tileset: { sublayers: Array<{ id: string; feature_count: number }> };
  };
  held: { since: number; reason: string } | null;
}
const DAY_MS = 86_400_000;
const ago = (iso: string | null | undefined, nowMs: number): string | null => {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const d = Math.max(0, Math.floor((nowMs - t) / DAY_MS));
  return d === 0 ? "today" : d === 1 ? "1 day ago" : `${d} days ago`;
};
/** The layer's status line (Law V) from the tileset entry the server serves and the clock: how many wells, the
 *  registers' data date, the build date, and when the server is holding an older version. */
export function wellStatusLine(e: WellTilesetEntry | null | undefined, nowMs: number): string {
  if (!e) return "Offshore oil and gas wells: no tileset is served yet.";
  const wells = e.manifest.tileset.sublayers.filter((s) => s.id === "wells").reduce((n, s) => n + (s.feature_count || 0), 0);
  const src = ago(e.manifest.source_date, nowMs), built = ago(e.manifest.built_at, nowMs);
  return [
    `Offshore oil and gas wells: ${wells.toLocaleString("en-US")} (BOEM, Sodir, NSTA)`,
    src ? `registers as of ${String(e.manifest.source_date).slice(0, 10)} (${src})` : "the registers' dates are not stated",
    built ? `built ${built}` : null,
    e.held ? "the server could not re-read the published version; this is the last one it read" : null,
    "symbol = purpose + status mark, colour = status; zoomed out, counts per area",
  ].filter(Boolean).join(" · ");
}

/** Status line from the served manifest: counts by source and each register's age (Law V). */
export function wellStatusNote(manifest: { sources?: { id: string; as_of?: string; feature_count?: number }[] } | null): string {
  const srcs = manifest?.sources || [];
  const name: Record<string, string> = { boem: "BOEM", sodir: "Sodir", nsta: "NSTA" };
  const parts = srcs.map((s) => `${name[s.id] || s.id} ${(s.feature_count || 0).toLocaleString("en-US")} (as of ${(s.as_of || "n/a").slice(0, 10)})`);
  return `Offshore oil and gas wells: ${parts.join(", ") || "no tileset served"}. Symbol = purpose, colour = status. Being drilled or permitted from z0, in service from z6, all from z8.`;
}
