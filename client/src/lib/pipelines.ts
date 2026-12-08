// Oil and gas pipelines layer: colour per substance, dash per status, the
// legend table, the click card and the MapLibre add/remove for the
// `pipelines` layer (RAW reference geography; no predictive claim).
//
// Data: client/public/tiles/pipelines.pmtiles (source-layer "pipelines") and
// client/public/tiles/pipelines.meta.json, built by scripts/pipelines_build.py
// from US EIA pipeline layers (public domain), the Norwegian Offshore
// Directorate's transport pipelines (NLOD 2.0) and OpenStreetMap (ODbL).
// Vector tiles, zoom-gated: major lines from zoom 0, other trunk lines from z4, local lines from z7,
// distribution from z9 (research/scale_program.md: a world line set is never
// one GeoJSON drawn at every zoom). One LINE layer with data-driven colour,
// width and dash, so it drapes on the terrain with the other lines
// (lib/drapeOrder.ts keeps every line beneath every symbol).
//
// Every card value comes from the tile feature's own properties; the fields
// the owner asked for (owner, where it runs from and to, design capacity)
// read "not in our sources" when no source states them, and the card says
// plainly that live flow is not public for almost every pipeline.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/pipelines.test.ts`.

import { fmtKm, fmtMillimeters, getUnits, type UnitSystem } from "./units.ts";

export type PipeSubstance = "crude" | "oil" | "products" | "gas" | "ngl" | "oil_gas" | "co2" | "hydrogen";
export type PipeStatus = "operating" | "inactive" | "planned";
export type PipeSource = "eia" | "sodir" | "osm";

export const PIPE_SUBSTANCE_ORDER: readonly PipeSubstance[] = ["crude", "oil", "products", "gas", "ngl", "oil_gas", "co2", "hydrogen"];
export const PIPE_STATUS_ORDER: readonly PipeStatus[] = ["operating", "inactive", "planned"];

export const PIPE_SUBSTANCE_LABEL: Readonly<Record<PipeSubstance, string>> = {
  crude: "Crude oil",
  oil: "Oil (crude or not stated)",
  products: "Refined products (fuel, petrol, diesel, jet)",
  gas: "Natural gas",
  ngl: "NGL / HGL / LPG / condensate",
  oil_gas: "Oil and gas (mixed, as tagged)",
  co2: "CO₂",
  hydrogen: "Hydrogen",
};
export const PIPE_SUBSTANCE_COLOR: Readonly<Record<PipeSubstance, string>> = {
  crude: "#b45309",    // dark amber
  oil: "#f59e0b",      // amber
  products: "#ef4444", // red
  gas: "#38bdf8",      // sky
  ngl: "#a78bfa",      // violet
  oil_gas: "#fb923c",  // orange
  co2: "#94a3b8",      // slate
  hydrogen: "#34d399", // green
};
export const PIPE_STATUS_LABEL: Readonly<Record<PipeStatus, string>> = {
  operating: "Operating or no lifecycle tag (solid)",
  inactive: "Disused, decommissioned or abandoned (dashed)",
  planned: "Planned or under construction (dotted)",
};
export const PIPE_STATUS_DASH: Readonly<Record<PipeStatus, number[]>> = {
  operating: [1, 0],
  inactive: [2, 2],
  planned: [0.6, 1.8],
};
export const PIPE_SOURCE_LABEL: Readonly<Record<PipeSource, string>> = {
  eia: "US EIA pipeline layers (public domain)",
  sodir: "Norwegian Offshore Directorate FactMaps (NLOD 2.0)",
  osm: "OpenStreetMap (ODbL)",
};
const EIA_LAYER_WORDS: Readonly<Record<string, string>> = {
  "0": "EIA layer: Hydrocarbon Gas Liquids (HGL) Pipelines",
  "1": "EIA layer: Petroleum Products Pipelines",
  "2": "EIA layer: Crude Oil Trunk Pipelines",
  "3": "EIA layer: Natural Gas Interstate and Intrastate Pipelines",
};

/** Declared cap (RENDERING & MOTION LAW IV): the build refuses more lines. */
export const PIPELINE_MAX_FEATURES = 400000;
/** Zoom gates baked into the tiles (tippecanoe -j on each line's "zg"): major lines from 0, other trunk from 4, local from 7, distribution from 9; deepest tile zoom 9, overzoomed beyond. */
export const PIPELINE_ZOOMS = { major: 0, trunk: 4, local: 7, distribution: 9, max: 9 } as const;
export const PIPELINE_SOURCE_ID = "pipelines";
export const PIPELINE_LAYER_ID = "pipelines-line";
export const PIPELINE_SOURCE_LAYER = "pipelines";
export const PIPELINE_TILES = "pipelines.pmtiles";
export const PIPELINE_ATTRIBUTION = "US EIA · Norwegian Offshore Directorate (NLOD) · © OpenStreetMap contributors (ODbL)";
export const NOT_IN_SOURCES = "not in our sources";
export const PIPELINE_FLOW_NOTE =
  "Not public for this pipeline in our sources. Live flows are published for very few pipelines in the world (mainly EU gas border points); none are shown here.";

export function isSubstance(v: unknown): v is PipeSubstance {
  return typeof v === "string" && (PIPE_SUBSTANCE_ORDER as readonly string[]).includes(v);
}
export function isStatus(v: unknown): v is PipeStatus {
  return typeof v === "string" && (PIPE_STATUS_ORDER as readonly string[]).includes(v);
}

export function pipeColorExpression(): unknown[] {
  return ["match", ["get", "c"], ...PIPE_SUBSTANCE_ORDER.flatMap((s) => [s, PIPE_SUBSTANCE_COLOR[s]]), PIPE_SUBSTANCE_COLOR.oil_gas];
}
export function pipeDashExpression(): unknown[] {
  return ["match", ["get", "st"], "inactive", ["literal", PIPE_STATUS_DASH.inactive], "planned", ["literal", PIPE_STATUS_DASH.planned],
    ["literal", PIPE_STATUS_DASH.operating]];
}

export function pipelineLayerDef(): Record<string, unknown> {
  // trunk lines (tr=1) heavier; zoom may only drive a top-level interpolate (style-spec rule)
  const stop = (major: number, trunk: number, local: number) => ["match", ["get", "tr"], 2, major, 1, trunk, local];
  return {
    id: PIPELINE_LAYER_ID, type: "line", source: PIPELINE_SOURCE_ID, "source-layer": PIPELINE_SOURCE_LAYER,
    layout: { "line-cap": "butt", "line-join": "round" },
    paint: {
      "line-color": pipeColorExpression(),
      "line-width": ["interpolate", ["linear"], ["zoom"], 2, stop(1.1, 0.7, 0.4), 7, stop(2.2, 1.6, 0.9), 12, stop(3.4, 2.8, 1.8)],
      "line-opacity": 0.85,
      "line-dasharray": pipeDashExpression(),
    },
  };
}

export interface PipelineMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** `tileUrl` is the page's own path for the file (datamap.tsx tilePath()). */
export function addPipelineLayer(map: PipelineMap, tileUrl: string): void {
  if (!map.getSource(PIPELINE_SOURCE_ID)) {
    map.addSource(PIPELINE_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: PIPELINE_ATTRIBUTION });
  }
  if (!map.getLayer(PIPELINE_LAYER_ID)) map.addLayer(pipelineLayerDef());
}

export function removePipelineLayer(map: PipelineMap): boolean {
  try {
    if (map.getLayer(PIPELINE_LAYER_ID)) map.removeLayer(PIPELINE_LAYER_ID);
    if (map.getSource(PIPELINE_SOURCE_ID)) map.removeSource(PIPELINE_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type PipeProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));

export interface PipeCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}

export function pipelineDetail(p: PipeProps, units: UnitSystem = getUnits()): PipeCard {
  const c: PipeSubstance = isSubstance(p.c) ? p.c : "oil_gas";
  const st: PipeStatus = isStatus(p.st) ? p.st : "operating";
  const src: PipeSource = p.s === "eia" || p.s === "sodir" ? p.s : "osm";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  const from = src === "eia" ? (EIA_LAYER_WORDS[String(p.el)] || "EIA layer")
    : src === "sodir" ? `Sodir medium: ${str(p.sm) || "as listed"}` : `OSM substance=${str(p.sub) || ""}`;
  add("What it carries", `${PIPE_SUBSTANCE_LABEL[c]} (${from})`);
  add("Operator", str(p.op) ? `${str(p.op)} (${src === "eia" ? "EIA" : src === "sodir" ? "Sodir" : "OSM"})` : NOT_IN_SOURCES);
  add("Owners", str(p.ow) ? `${str(p.ow)} (OSM)` : NOT_IN_SOURCES);
  const fr = str(p.fr), to = str(p.to);
  add("Runs from / to", fr && to ? `${fr} to ${to}` : fr ? `from ${fr}` : to ? `to ${to}` : NOT_IN_SOURCES);
  const d = Number(p.d);
  add("Diameter", Number.isFinite(d) && d > 0 ? `${fmtMillimeters(d, units)}${src === "sodir" ? " (Sodir, published in inches)" : ""}` : NOT_IN_SOURCES);
  add("Design capacity", str(p.cap) ? `${str(p.cap)} (as tagged in OSM; design, not flow)` : NOT_IN_SOURCES);
  add("Flow", PIPELINE_FLOW_NOTE);
  const statusWords = src === "sodir" && str(p.ph) ? `${str(p.ph)} (Sodir)`
    : src === "eia" ? "In EIA's operating set (EIA publishes operating lines only)"
    : st === "operating" ? "No lifecycle tag (OSM)" : `${PIPE_STATUS_LABEL[st].split(" (")[0]} (OSM tag)`;
  add("Status", statusWords);
  add("Use", str(p.us) ? `${str(p.us)} (OSM usage tag)` : null);
  add("Interstate / intrastate", str(p.ty));
  const km = Number(p.km);
  if (Number.isFinite(km) && km > 0) add("Mapped length of this line", fmtKm(km, km < 10 ? 1 : 0, units));
  add("Source", PIPE_SOURCE_LABEL[src]);

  const id = str(p.id);
  const sourceUrl = src === "osm" && id ? `https://www.openstreetmap.org/way/${id}`
    : src === "sodir" ? (str(p.u) || "https://factpages.sodir.no/")
    : "https://atlas.eia.gov/";
  const title = str(p.n) || `${PIPE_SUBSTANCE_LABEL[c]} pipeline`;
  const subtitle = [PIPE_SUBSTANCE_LABEL[c], PIPE_STATUS_LABEL[st].split(" (")[0]].join(" · ");
  const body = [
    src === "eia" ? "Source: U.S. Energy Information Administration pipeline layers (public domain), via DOE NETL's federal copy. EIA's layers are generalised trunk routes." : null,
    src === "sodir" ? "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by the Norwegian Offshore Directorate." : null,
    src === "osm" ? "© OpenStreetMap contributors (ODbL)." : null,
    "Routes are drawn only where a source gives them; a line repeated by two sources is drawn once.",
  ].filter(Boolean).join("\n\n");
  return { title, subtitle, body, facts, sourceTag: src.toUpperCase(), sourceUrl };
}

/** Status line from pipelines.meta.json: counts by source, km, and data age (Law V). */
export function pipelineStatusNote(meta: { summary?: { count?: number; total_km?: number; by_source?: Record<string, number> }; as_of?: Record<string, string | null> } | null, units: UnitSystem = getUnits()): string {
  const s = meta?.summary;
  const bs = s?.by_source || {};
  const parts = [bs.eia ? `EIA ${bs.eia.toLocaleString("en-US")}` : null, bs.sodir ? `Sodir ${bs.sodir.toLocaleString("en-US")}` : null,
    bs.osm ? `OSM ${bs.osm.toLocaleString("en-US")}` : null].filter(Boolean).join(", ");
  const osmAsOf = (meta?.as_of?.osm || "").slice(0, 10);
  const builtAsOf = (meta?.as_of?.eia || "").slice(0, 10);
  const km = s?.total_km ? `, ${fmtKm(s.total_km, 0, units)} mapped` : "";
  return `Oil and gas pipelines (${parts}${km}); EIA/Sodir read ${builtAsOf || "n/a"}, OSM as of ${osmAsOf || "n/a"}. Colour = what it carries; major lines at every zoom, other trunk from z${PIPELINE_ZOOMS.trunk}, local from z${PIPELINE_ZOOMS.local}. No live flow shown.`;
}
