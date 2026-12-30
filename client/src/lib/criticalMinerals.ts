// US critical-mineral deposits and mines layer: symbol per COMMODITY CLASS,
// colour per the USGS release's production/resources category, the legend
// tables, the click card and the MapLibre add/remove for the
// `critical_minerals` layer (RAW reference geography; no predictive claim).
//
// One source of truth: the map's icon-image and icon-color expressions, the
// legend rows and the card labels are all built from the tables below and the
// shared icon registry (lib/mapIcons.ts, SYMBOLS NOT DOTS). Same facilities
// family as the GEM Iron Ore Mines layer (iron ore is not on the 2025 critical
// minerals list, so the two layers do not overlap).
//
// Data: client/public/minerals/critical_minerals.json, built by
// scripts/critical_minerals_build.py from the USGS data release "Critical
// mineral deposits of the United States" (ver. 3.0, Sept 2026,
// doi:10.5066/P9K1HBNT, CC0). Every card value is a column of that table.
// The release has no operator column and no current operating status: the
// card says "not in this release" for the operator and explains that "recent
// producer" means production reported since 2015.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/criticalMinerals.test.ts`.

import { fixedSource } from "./leanPoints.ts";
import { dropShapes, SHAPES_LAYER } from "./leanShapes.ts";

export type MineralClass = "ree" | "battery" | "pgm" | "uranium" | "alloy" | "industrial" | "base" | "other";
export type MineralCategory = "recent" | "past_res" | "resources" | "past_noncm" | "past" | "unknown";

export const MINERAL_CLASS_ORDER: readonly MineralClass[] = ["ree", "battery", "pgm", "uranium", "alloy", "industrial", "base", "other"];
export const MINERAL_CATEGORY_ORDER: readonly MineralCategory[] = ["recent", "past_res", "past", "past_noncm", "resources", "unknown"];

export const MINERAL_CLASS_LABEL: Readonly<Record<MineralClass, string>> = {
  ree: "Rare earths (REE, yttrium, scandium)",
  battery: "Battery metals (lithium, cobalt, nickel, graphite, manganese)",
  pgm: "Platinum-group metals",
  uranium: "Uranium",
  alloy: "Alloy and tech metals (tungsten, tin, chromium, vanadium, titanium, antimony…)",
  industrial: "Industrial minerals (fluorspar, barite, phosphate, potash, magnesium…)",
  base: "Copper, lead, zinc, silver",
  other: "Other critical minerals",
};
/** Chip-width class names for the card's stat row (the long labels ellipsize at 390). */
export const MINERAL_CLASS_SHORT: Readonly<Record<MineralClass, string>> = {
  ree: "REE", battery: "Battery", pgm: "PGM", uranium: "Uranium", alloy: "Alloy/tech", industrial: "Industrial", base: "Cu-Pb-Zn-Ag", other: "Other",
};
export const MINERAL_CLASS_ICON: Readonly<Record<MineralClass, string>> = {
  ree: "vt-cm-ree", battery: "vt-cm-battery", pgm: "vt-cm-pgm", uranium: "vt-cm-uranium",
  alloy: "vt-cm-alloy", industrial: "vt-cm-industrial", base: "vt-cm-base", other: "vt-oremine",
};
/** The release's own five categories (its Explanation sheet), worded for the legend. */
export const MINERAL_CATEGORY_LABEL: Readonly<Record<MineralCategory, string>> = {
  recent: "Production reported since 2015, with resources",
  past_res: "Past producer (before 2015), with resources",
  past: "Past producer, no critical-mineral resources reported",
  past_noncm: "Past producer of other minerals, critical-mineral resources reported",
  resources: "Resources reported, no production (prospect / deposit)",
  unknown: "Category not stated",
};
export const MINERAL_CATEGORY_COLOR: Readonly<Record<MineralCategory, string>> = {
  recent: "#22c55e", past_res: "#f59e0b", past: "#94a3b8", past_noncm: "#a78bfa", resources: "#38bdf8", unknown: "#64748b",
};

/** Declared feature cap (RENDERING & MOTION LAW IV); equals the build's MAX_FEATURES. */
export const MINERAL_MAX_FEATURES = 3000;
/** ~1,300 points drawing shared atlas icons; the GeoJSON is ~0.8 MB. */
export const MINERAL_VRAM_BUDGET_BYTES = 2 * 1024 * 1024;
/** Below this zoom symbols collide and the higher-ranked deposit wins (the declutter rule). */
export const MINERAL_DECLUTTER_BELOW_ZOOM = 6;
export const MINERAL_SOURCE_ID = "critical-minerals";
export const MINERAL_LAYER_ID = "critical-minerals";
export const MINERAL_DATA_URL = "/minerals/critical_minerals.json";
export const MINERAL_ATTRIBUTION = "USGS Critical mineral deposits of the United States (CC0)";
export const MINERAL_SOURCE_URL = "https://doi.org/10.5066/P9K1HBNT";
export const NOT_IN_RELEASE = "not in this USGS release";
export const MINERAL_NOT_SHOWN_NOTE =
  "No operator and no live operating status: the USGS release publishes neither. Coal and iron ore are not on the critical minerals list.";

export function isClass(v: unknown): v is MineralClass {
  return typeof v === "string" && (MINERAL_CLASS_ORDER as readonly string[]).includes(v);
}
export function isCategory(v: unknown): v is MineralCategory {
  return typeof v === "string" && (MINERAL_CATEGORY_ORDER as readonly string[]).includes(v);
}

export function mineralIconExpression(): unknown[] {
  return ["match", ["get", "cls"], ...MINERAL_CLASS_ORDER.flatMap((c) => [c, MINERAL_CLASS_ICON[c]]), MINERAL_CLASS_ICON.other];
}
export function mineralColorExpression(): unknown[] {
  return ["match", ["get", "cat"], ...MINERAL_CATEGORY_ORDER.flatMap((c) => [c, MINERAL_CATEGORY_COLOR[c]]), MINERAL_CATEGORY_COLOR.unknown];
}

export function mineralLayerDef(): Record<string, unknown> {
  return {
    id: MINERAL_LAYER_ID, type: "symbol", source: MINERAL_SOURCE_ID, "source-layer": SHAPES_LAYER,
    layout: {
      "icon-image": mineralIconExpression(),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 6, 0.44, 10, 0.62, 14, 0.78],
      "icon-allow-overlap": ["step", ["zoom"], false, MINERAL_DECLUTTER_BELOW_ZOOM, true],
      "icon-ignore-placement": ["step", ["zoom"], false, MINERAL_DECLUTTER_BELOW_ZOOM, true],
      // the release's rank (5 = recent producer + resources) wins a collision
      "symbol-sort-key": ["-", 0, ["coalesce", ["get", "rk"], 0]],
    },
    paint: { "icon-color": mineralColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface MineralMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** A symbol layer: lib/drapeOrder.ts keeps it above every line and fill, so no beforeId. */
export function addMineralLayer(map: MineralMap, data: unknown): void {
  if (!map.getSource(MINERAL_SOURCE_ID)) map.addSource(MINERAL_SOURCE_ID, { ...fixedSource(MINERAL_SOURCE_ID, data), attribution: MINERAL_ATTRIBUTION });
  if (!map.getLayer(MINERAL_LAYER_ID)) map.addLayer(mineralLayerDef());
}

/** Teardown on toggle-off (Law IV); false when the style is already gone (page leaving). */
export function removeMineralLayer(map: MineralMap): boolean {
  try {
    if (map.getLayer(MINERAL_LAYER_ID)) map.removeLayer(MINERAL_LAYER_ID);
    if (map.getSource(MINERAL_SOURCE_ID)) map.removeSource(MINERAL_SOURCE_ID);
    dropShapes(MINERAL_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type MineralProps = Record<string, unknown>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
/** MapLibre stringifies array feature properties; accept both forms. */
function list(v: unknown): string[] {
  if (Array.isArray(v)) return v.map(String);
  if (typeof v === "string" && v.startsWith("[")) {
    try { const x = JSON.parse(v); return Array.isArray(x) ? x.map(String) : []; } catch { return []; }
  }
  return typeof v === "string" && v ? [v] : [];
}

export interface MineralCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; stats: { label: string; value: string }[];
  sourceTag: string; sourceUrl: string;
}

export function mineralDetail(p: MineralProps, release: { release_version?: string | null; version_date?: string | null } | null = null): MineralCard {
  const cls: MineralClass = isClass(p.cls) ? p.cls : "other";
  const cat: MineralCategory = isCategory(p.cat) ? p.cat : "unknown";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const mins = list(p.cm);
  const ver = release?.release_version ? `ver. ${release.release_version}${release.version_date ? `, ${release.version_date}` : ""}` : null;

  add("Critical minerals", mins.length ? mins.join(", ") : NOT_IN_RELEASE);
  add("Status", MINERAL_CATEGORY_LABEL[cat]);
  if (cat === "recent") add("What \"recent\" means", "critical-mineral production reported since 2015; not a statement that the mine runs today");
  add("Operator", NOT_IN_RELEASE);
  add("State", str(p.st));
  add("Mineral system", str(p.ms));
  add("Deposit type", str(p.dt));
  add("Latest year cited in the record", str(p.yr) || "no year in the record's text");
  add("Source", `USGS, Critical mineral deposits of the United States${ver ? ` (${ver})` : ""}, CC0`);

  const stats: { label: string; value: string }[] = [];
  stats.push({ label: "Class", value: MINERAL_CLASS_SHORT[cls] });
  if (str(p.yr)) stats.push({ label: "Data year", value: String(p.yr) });
  if (str(p.st)) stats.push({ label: "State", value: String(p.st) });

  const url = str(p.url);
  const body = [
    str(p.pr) ? `Production (as reported in the source documents):\n${str(p.pr)}` : "Production: none reported in this release.",
    str(p.rs) ? `Resources / reserves (as reported; may be estimated or industry-compliant):\n${str(p.rs)}` : null,
    str(p.co) ? `Comments: ${str(p.co)}` : null,
    str(p.ref) ? `References: ${str(p.ref)}` : null,
    url && /^https?:\/\//.test(url) ? `Record: ${url}` : null,
    "Point = the deposit location as published (WGS84); for underground mines it can sit off the surface plant.",
    MINERAL_NOT_SHOWN_NOTE,
    "Source: U.S. Geological Survey data release, doi:10.5066/P9K1HBNT (CC0 1.0).",
  ].filter(Boolean).join("\n\n");

  return {
    title: str(p.n) || "Critical-mineral deposit",
    subtitle: [MINERAL_CLASS_LABEL[cls].split(" (")[0], MINERAL_CATEGORY_LABEL[cat].split(",")[0]].join(" · "),
    body, facts, stats, sourceTag: "USGS", sourceUrl: url && /^https?:\/\//.test(url) ? url : MINERAL_SOURCE_URL,
  };
}

/** Status line: count, release version and revision date (RENDERING & MOTION LAW V). */
export function mineralStatusNote(doc: { meta?: { release_version?: string | null; last_revision?: string | null; counts?: { deposits?: number; by_category?: Record<string, number> } } } | null): string {
  const m = doc?.meta || {};
  const n = m.counts?.deposits ?? 0;
  const recent = m.counts?.by_category?.recent ?? 0;
  return `US critical-mineral deposits: ${n.toLocaleString("en-US")} (USGS release ver. ${m.release_version || "n/a"}, revised ${m.last_revision || "n/a"}); ${recent} with production reported since 2015. Symbol = commodity class, colour = USGS production/resources category.`;
}
