// Wind turbines layer: every utility-scale wind turbine in the United States as
// the U.S. Wind Turbine Database (USWTDB: USGS, Lawrence Berkeley National
// Laboratory, American Clean Power Association) publishes it. RAW reference
// geography, no predictive claim.
//
// Data: client/public/tiles/wind_turbines.pmtiles (source-layer
// "wind_turbines") and client/public/tiles/wind_turbines.meta.json, built by
// scripts/wind_turbines_build.py from the public USWTDB API (public domain).
// Vector tiles: every turbine is present from zoom 10; below it tippecanoe
// thins the points (about 1 in 2.2 survives per zoom step), so the national
// view draws a representative sample and never 78k symbols (Law IV).
//
// SYMBOLS NOT DOTS: the glyph is the drawn KIND (onshore turbine, offshore
// turbine, or a hollow turbine where USWTDB has NOT confirmed the turbine in
// imagery); colour is the turbine's rated capacity class. The legend reads the
// same tables. Every length goes through lib/units.ts; nothing is inferred
// beyond the build's decode tables. Position check against the satellite
// basemap: research/wind_turbines_alignment_2026-12-16.md.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/windTurbines.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";

export type TurbineKind = "onshore" | "offshore" | "unconfirmed";
export type CapClass = "lt1" | "1to2" | "2to3" | "3to4" | "4to6" | "ge6" | "unk";

export const TURBINE_KIND_ORDER: readonly TurbineKind[] = ["onshore", "offshore", "unconfirmed"];
export const TURBINE_KIND_ICON: Readonly<Record<TurbineKind, string>> = {
  onshore: "vt-wind-turbine",
  offshore: "vt-wind-turbine-offshore",
  unconfirmed: "vt-wind-turbine-unconfirmed",
};
export const TURBINE_KIND_LABEL: Readonly<Record<TurbineKind, string>> = {
  onshore: "Wind turbine (location confirmed in imagery)",
  offshore: "Offshore wind turbine",
  unconfirmed: "Wind turbine, location NOT confirmed in imagery (outline)",
};

export const CAP_CLASS_ORDER: readonly CapClass[] = ["lt1", "1to2", "2to3", "3to4", "4to6", "ge6", "unk"];
export const CAP_CLASS_LABEL: Readonly<Record<CapClass, string>> = {
  lt1: "Under 1 MW",
  "1to2": "1 to 2 MW",
  "2to3": "2 to 3 MW",
  "3to4": "3 to 4 MW",
  "4to6": "4 to 6 MW",
  ge6: "6 MW and over",
  unk: "Capacity not published",
};
export const CAP_CLASS_COLOR: Readonly<Record<CapClass, string>> = {
  lt1: "#bae6fd",   // pale sky: small / early machines
  "1to2": "#38bdf8", // sky
  "2to3": "#34d399", // green: the bulk of the fleet
  "3to4": "#facc15", // yellow
  "4to6": "#fb923c", // orange
  ge6: "#f43f5e",    // rose: the largest (mostly offshore)
  unk: "#94a3b8",    // slate: not published
};

/** Declared cap (RENDERING & MOTION LAW IV); equals the build script's MAX_FEATURES (the build refuses more). */
export const WIND_TURBINES_MAX_FEATURES = 120000;
/** Tile zooms baked by the build: thinned below `allFrom`, every turbine from it, overzoomed past `max`. */
export const WIND_TURBINES_ZOOMS = { min: 2, allFrom: 10, max: 12 } as const;
export const WIND_TURBINES_SOURCE_ID = "wind-turbines";
export const WIND_TURBINES_LAYER_ID = "wind-turbines";
export const WIND_TURBINES_SOURCE_LAYER = "wind_turbines";
export const WIND_TURBINES_TILES = "wind_turbines.pmtiles";
export const WIND_TURBINES_META = "wind_turbines.meta.json";
export const WIND_TURBINES_ATTRIBUTION = "U.S. Wind Turbine Database (USGS · LBNL · ACP), public domain";
export const NOT_IN_SOURCES = "not in our sources";
export const USWTDB_URL = "https://energy.usgs.gov/uswtdb/";
export const USWTDB_DOI = "https://doi.org/10.5066/F7TX3DN0";
export const WIND_TURBINES_COVERAGE_NOTE =
  "United States only (states, Puerto Rico and Guam, plus federal offshore waters). Turbines outside the US are not shown: no openly licensed turbine-level source for them was added.";

// USWTDB's own definitions (metadata uswtdb_V9_1_20260928.xml, t_conf_loc / t_conf_atr)
export const LOC_CONFIDENCE_WORDS: Readonly<Record<number, string>> = {
  1: "No confidence: nothing on the image, the image has clouds, never built, previously removed, or needs newer imagery",
  2: "Partial confidence: the image shows a developed pad with base and/or turbine parts on the ground",
  3: "Full confidence: the image shows an installed turbine (or a tower under construction)",
};
export const ATTR_CONFIDENCE_WORDS: Readonly<Record<number, string>> = {
  1: "No confidence: no information found",
  2: "Partial confidence: incomplete information or discrepancies across sources",
  3: "Full confidence: consistent information across multiple sources",
};

export function isKind(v: unknown): v is TurbineKind {
  return typeof v === "string" && (TURBINE_KIND_ORDER as readonly string[]).includes(v);
}
export function isCapClass(v: unknown): v is CapClass {
  return typeof v === "string" && (CAP_CLASS_ORDER as readonly string[]).includes(v);
}

/** Capacity class from rated kW (mirrors scripts/wind_turbines_build.py cap_class). */
export function capClassOf(kw: number | null | undefined): CapClass {
  if (kw == null || !Number.isFinite(kw) || kw < 0) return "unk";
  if (kw < 1000) return "lt1";
  if (kw < 2000) return "1to2";
  if (kw < 3000) return "2to3";
  if (kw < 4000) return "3to4";
  if (kw < 6000) return "4to6";
  return "ge6";
}

export function turbineIconExpression(): unknown[] {
  return ["match", ["get", "k"], ...TURBINE_KIND_ORDER.flatMap((k) => [k, TURBINE_KIND_ICON[k]]), TURBINE_KIND_ICON.onshore];
}
export function turbineColorExpression(): unknown[] {
  return ["match", ["get", "c"], ...CAP_CLASS_ORDER.flatMap((c) => [c, CAP_CLASS_COLOR[c]]), CAP_CLASS_COLOR.unk];
}

/** One symbol layer. Below z9 symbols may not overlap (the tile thinning already drops most), so a dense
 *  farm reads as a scatter of turbines, not a blob; from z9 every turbine in the tile draws. */
export function turbineLayerDef(): Record<string, unknown> {
  return {
    id: WIND_TURBINES_LAYER_ID, type: "symbol", source: WIND_TURBINES_SOURCE_ID, "source-layer": WIND_TURBINES_SOURCE_LAYER,
    layout: {
      "icon-image": turbineIconExpression(),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.3, 7, 0.42, 11, 0.6, 14, 0.8],
      "icon-allow-overlap": ["step", ["zoom"], false, 9, true],
      "icon-ignore-placement": ["step", ["zoom"], false, 9, true],
      "icon-anchor": "bottom",
      // confirmed turbines place before unconfirmed ones where they collide
      "symbol-sort-key": ["match", ["get", "k"], "unconfirmed", 2, 1],
    },
    paint: { "icon-color": turbineColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface TurbineMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** `tileUrl` is the page's absolute URL for the file (datamap.tsx tilePath()). */
export function addTurbineLayer(map: TurbineMap, tileUrl: string): void {
  if (!map.getSource(WIND_TURBINES_SOURCE_ID)) {
    map.addSource(WIND_TURBINES_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: WIND_TURBINES_ATTRIBUTION });
  }
  if (!map.getLayer(WIND_TURBINES_LAYER_ID)) map.addLayer(zoomedInOnly(turbineLayerDef()));
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeTurbineLayer(map: TurbineMap): boolean {
  try {
    if (map.getLayer(WIND_TURBINES_LAYER_ID)) map.removeLayer(WIND_TURBINES_LAYER_ID);
    if (map.getSource(WIND_TURBINES_SOURCE_ID)) map.removeSource(WIND_TURBINES_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type TurbineProps = Record<string, string | number | boolean | null | undefined>;
export interface TurbineMeta {
  built?: string; as_of?: string; release?: string | null; release_date?: string | null; citation?: string;
  summary?: { count?: number; by_kind?: Partial<Record<TurbineKind, number>>; states?: number; rated_capacity_mw?: number; year_min?: number; year_max?: number };
}
export interface TurbineCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[];
  facts: { label: string; value: string }[]; links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

const str = (v: unknown): string | null => (v == null || String(v).trim() === "" ? null : String(v).trim());
const pos = (v: unknown): number | null => { const n = Number(v); return v != null && v !== "" && Number.isFinite(n) && n > 0 ? n : null; };

/** "2,300 kW (2.3 MW)" */
export function fmtCapacity(kw: number | null): string | null {
  if (kw == null) return null;
  const mw = kw / 1000;
  return `${kw.toLocaleString("en-US")} kW (${mw >= 10 ? mw.toFixed(0) : mw.toFixed(mw < 1 ? 2 : 1)} MW)`;
}

/** USWTDB names a project it cannot identify "unknown <area>": say so instead of showing it as a name. */
export function projectName(n: string | null): { name: string | null; unknownArea: string | null } {
  if (!n) return { name: null, unknownArea: null };
  const m = /^unknown\s+(.+)$/i.exec(n);
  if (!m) return { name: n, unknownArea: null };
  return { name: null, unknownArea: m[1].trim().toUpperCase() === "NA" ? "federal offshore waters" : m[1] };
}

/** The click card, from the clicked tile feature's properties and its point. */
export function turbineDetail(p: TurbineProps, lonLat: [number, number] | null, meta: TurbineMeta | null = null,
                              units: UnitSystem = getUnits()): TurbineCard {
  const kind: TurbineKind = isKind(p.k) ? p.k : "onshore";
  const kw = pos(p.kw);
  const cap: CapClass = isCapClass(p.c) ? p.c : capClassOf(kw);
  const hh = pos(p.hh), rd = pos(p.rd), th = pos(p.th);
  const cl = pos(p.cl), ca = pos(p.ca);
  const year = pos(p.y);
  const { name, unknownArea } = projectName(str(p.n));
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  if (kind === "unconfirmed") {
    add("Position", "NOT confirmed: USWTDB has not seen an installed turbine at this point in imagery, so it may not stand here (drawn in outline)");
  }
  const model = [str(p.mf), str(p.md)].filter(Boolean).join(" ");
  add("Turbine", model || NOT_IN_SOURCES);
  add("Rated capacity", fmtCapacity(kw) || NOT_IN_SOURCES);
  add("Hub height", hh ? fmtMeters(hh, 0, units) : NOT_IN_SOURCES);
  add("Rotor diameter", rd ? fmtMeters(rd, 0, units) : NOT_IN_SOURCES);
  add("Total height (to blade tip)", th ? `${fmtMeters(th, 0, units)}${hh && rd ? "" : " (FAA filing; a maximum height)"}` : NOT_IN_SOURCES);
  add("Year online", year ? `${year} (project year; may be estimated from the year the turbine went up)` : NOT_IN_SOURCES);
  const pn = pos(p.pn), pc = pos(p.pc);
  add("Project", name
    ? `${name}${pn ? `, ${pn.toLocaleString("en-US")} turbines` : ""}${pc ? `, ${pc.toLocaleString("en-US")} MW` : ""}`
    : unknownArea ? `Not identified by USWTDB (no project name; area: ${unknownArea})` : NOT_IN_SOURCES);
  add("Where", [str(p.co), str(p.st)].filter(Boolean).join(", ") || (kind === "offshore" || Number(p.of) === 1 ? "Federal offshore waters (no state)" : null));
  if (kind === "offshore") add("Offshore", "Yes. The satellite basemap has no imagery at sea, so this point cannot be checked against the map's own picture");
  if (Number(p.rf) === 1) add("Retrofit", `Yes, partly retrofitted after construction (rotor and/or nacelle)${pos(p.ry) ? ` in ${pos(p.ry)}` : ""}`);
  add("Location confidence", cl ? `${cl} of 3. ${LOC_CONFIDENCE_WORDS[cl] || ""}`.trim() : NOT_IN_SOURCES);
  add("Attribute confidence", ca ? `${ca} of 3. ${ATTR_CONFIDENCE_WORDS[ca] || ""}`.trim() : NOT_IN_SOURCES);
  const img = str(p.im);
  add("Checked in imagery", img ? `${img}${str(p.is) ? ` (${str(p.is)})` : ""}${str(p.is) === "NAIP" ? "; NAIP dates are set to 1 January" : ""}` : "no image date published");
  add("Position", lonLat ? `${lonLat[1].toFixed(5)}, ${lonLat[0].toFixed(5)} (base of the tower; USWTDB tolerance about 10 m)` : null);
  const ids = [str(p.id) ? `USWTDB case ${str(p.id)}` : null, pos(p.eia) ? `EIA plant ${pos(p.eia)}` : null, str(p.faa) ? `FAA obstacle ${str(p.faa)}` : null].filter(Boolean);
  add("Identifiers", ids.length ? ids.join(" · ") : null);
  const release = meta?.release ? `${meta.release}${meta.release_date ? ` (${meta.release_date})` : ""}` : null;
  add("Source", `U.S. Wind Turbine Database${release ? ` ${release}` : ""}, USGS / LBNL / ACP, public domain${meta?.as_of ? `; read ${meta.as_of}` : ""}`);

  const stats: { label: string; value: string }[] = [];
  if (kw) stats.push({ label: "Rated", value: `${(kw / 1000).toFixed(kw < 1000 ? 2 : 1)} MW` });
  if (hh) stats.push({ label: "Hub", value: fmtMeters(hh, 0, units) });
  if (th) stats.push({ label: "Tip", value: fmtMeters(th, 0, units) });
  if (year) stats.push({ label: "Online", value: String(year) });

  const title = name ? `${name} wind turbine` : "Wind turbine";
  const subtitle = [TURBINE_KIND_LABEL[kind], CAP_CLASS_LABEL[cap]].join(" · ");
  const body = [
    `Hoen, B.D., et al., United States Wind Turbine Database: U.S. Geological Survey, American Clean Power Association, and Lawrence Berkeley National Laboratory data release (${USWTDB_DOI}). Public domain.`,
    "Technical details come from the turbine's make and model as USWTDB assigns them; positions are hand-placed on aerial imagery, not field-surveyed.",
  ].join("\n\n");
  const links = [{ label: "USWTDB", href: USWTDB_URL }, { label: "Dataset DOI", href: USWTDB_DOI }];
  if (pos(p.eia)) links.push({ label: "EIA plant (Form 860 ID)", href: `https://www.eia.gov/electricity/data/browser/#/plant/${pos(p.eia)}` });
  return { title, subtitle, body, stats, facts, links, sourceTag: "USWTDB", sourceUrl: USWTDB_URL };
}

/** Layers-panel status line from wind_turbines.meta.json: count, release and read date (Law V). */
export function turbineStatusNote(meta: TurbineMeta | null): string {
  const s = meta?.summary;
  const n = s?.count ? s.count.toLocaleString("en-US") : "?";
  const unconf = s?.by_kind?.unconfirmed ? `, ${s.by_kind.unconfirmed.toLocaleString("en-US")} not confirmed in imagery (outline)` : "";
  const off = s?.by_kind?.offshore ? `, ${s.by_kind.offshore.toLocaleString("en-US")} offshore` : "";
  const rel = meta?.release ? `USWTDB ${meta.release}${meta.release_date ? ` of ${meta.release_date}` : ""}` : "USWTDB";
  return `${n} US wind turbines${off}${unconf}; ${rel}, read ${meta?.as_of || "unknown date"}. Symbol = kind, colour = rated capacity; thinned below zoom ${WIND_TURBINES_ZOOMS.allFrom}, every turbine from it. ${WIND_TURBINES_COVERAGE_NOTE}`;
}
