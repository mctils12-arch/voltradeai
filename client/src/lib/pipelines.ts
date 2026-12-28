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
import { tokenColor } from "./designTokens.ts";
import {
  ASSET_STATUS_DASH, ASSET_STATUS_LABEL, ASSET_STATUS_LEGEND_BORDER, ASSET_STATUS_LINE_OPACITY, ASSET_STATUS_ORDER, APPROXIMATE_DASH,
  isAssetStatus, sodirPhaseExpression, sodirPhaseStatus, dashSwatch, type AssetStatus,
} from "./assetStatus.ts";
import { SERVICE_COLOR, type LineColorMode, type ServiceState } from "./serviceState.ts";
import { PIPELINE_LINE_STYLE, DARK_PIPE_CLASSES, lineWidthExpression, lineOpacityExpression, haloLayerDef, lineLabelLayerDef } from "./lineHierarchy.ts";

export type PipeSubstance = "crude" | "oil" | "products" | "gas" | "ngl" | "oil_gas" | "co2" | "hydrogen";
export type PipeStatus = "operating" | "inactive" | "planned";
export type PipeSource = "eia" | "sodir" | "osm" | "nsta" | "ga" | "bc";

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
  crude: "#1c1917",    // near-black: crude reads as oil at a glance (human-directed 2026-12-14)
  oil: "#6b3f1d",      // dark oil brown (human-directed 2026-12-14)
  products: "#ef4444", // red
  gas: "#f97316",      // orange (Part 15.1 "gas amber/orange"; was sky, which read as the grid's 100–230 kV class, and amber read as its ≥230 kV yellow — line hierarchy 2026-12-16)
  ngl: "#a78bfa",      // violet
  oil_gas: "#c2410c",  // burnt orange: between oil brown and gas amber (was #fb923c, too close to the new gas amber)
  co2: "#94a3b8",      // slate
  hydrogen: "#34d399", // green
};
/** The current tile build's own status codes (pipelines.meta.json status_order). Decoded to a
 *  drawn status class by pipeStatusClass / pipeStatusClassExpression. */
export const PIPE_STATUS_LABEL: Readonly<Record<PipeStatus, string>> = {
  operating: "No lifecycle tag in the source (EIA, OSM) or in service (Sodir)",
  inactive: "Inactive (shut in or abandoned; this build does not say which)",
  planned: "Planned (proposed or under construction; this build does not say which)",
};
/** A drawn status class: the six shared classes (lib/assetStatus.ts), used wherever the source field
 *  decodes to one, plus the two merged codes of the current tile build, kept as their own honest
 *  classes until the rebuilt tileset (which carries `status`) is served. Never split by a guess. */
export type PipeStatusClass = AssetStatus | "inactive_unsplit" | "planned_unsplit";
export const PIPE_STATUS_CLASS_ORDER: readonly PipeStatusClass[] = [...ASSET_STATUS_ORDER, "inactive_unsplit", "planned_unsplit"];
export const PIPE_STATUS_CLASS_LABEL: Readonly<Record<PipeStatusClass, string>> = {
  ...ASSET_STATUS_LABEL,
  inactive_unsplit: PIPE_STATUS_LABEL.inactive,
  planned_unsplit: PIPE_STATUS_LABEL.planned,
};
export const PIPE_STATUS_CLASS_DASH: Readonly<Record<PipeStatusClass, number[]>> = {
  ...ASSET_STATUS_DASH,
  inactive_unsplit: [3, 1.5, 0.6, 1.5, 0.6, 1.5],
  planned_unsplit: [3, 3],
};
export const PIPE_STATUS_CLASS_OPACITY: Readonly<Record<PipeStatusClass, number>> = {
  ...ASSET_STATUS_LINE_OPACITY,
  inactive_unsplit: 0.55,
  planned_unsplit: 0.8,
};
export const PIPE_STATUS_CLASS_BORDER: Readonly<Record<PipeStatusClass, string>> = {
  ...ASSET_STATUS_LEGEND_BORDER,
  inactive_unsplit: "dashed",
  planned_unsplit: "dashed",
};
/** Legacy code -> drawn class when the source is not Sodir (Sodir decodes from its own phase). */
export const PIPE_LEGACY_STATUS_CLASS: Readonly<Record<PipeStatus, PipeStatusClass>> = {
  operating: "unknown",          // EIA publishes no per-line status; OSM had no lifecycle tag
  inactive: "inactive_unsplit",
  planned: "planned_unsplit",
};
export const PIPE_STATUS_DASH: Readonly<Record<PipeStatus, number[]>> = {
  operating: PIPE_STATUS_CLASS_DASH[PIPE_LEGACY_STATUS_CLASS.operating],
  inactive: PIPE_STATUS_CLASS_DASH[PIPE_LEGACY_STATUS_CLASS.inactive],
  planned: PIPE_STATUS_CLASS_DASH[PIPE_LEGACY_STATUS_CLASS.planned],
};
export const PIPE_SOURCE_LABEL: Readonly<Record<PipeSource, string>> = {
  eia: "US EIA pipeline layers (public domain)",
  sodir: "Norwegian Offshore Directorate FactMaps (NLOD 2.0)",
  osm: "OpenStreetMap (ODbL)",
  nsta: "North Sea Transition Authority, UKCS pipelines (NSTA Open User Licence)",
  ga: "Geoscience Australia, Oil and Gas Pipelines (CC BY 4.0)",
  bc: "BC Energy Regulator pipeline segment permits (Open Government Licence - British Columbia)",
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
/** Whether the file the page serves is the contract tileset. The legacy file is served today: false. The commit that
 *  switches the source to tilesetSource("pipelines") sets this true, which flips the map expression AND the Legend. */
export const PIPELINE_TILES_ARE_CONTRACT = false;
export const PIPELINE_ATTRIBUTION = "US EIA · Norwegian Offshore Directorate (NLOD) · Contains information provided by the OGA (NSTA) · Geoscience Australia (CC BY 4.0) · © OpenStreetMap contributors (ODbL) · Global Energy Monitor (CC BY 4.0)";
export const NOT_IN_SOURCES = "not in our sources";
export const PIPELINE_FLOW_NOTE =
  "Not public for this pipeline in our sources. Live flows are published for very few pipelines in the world (mainly EU gas border points); none are shown here.";

export function isSubstance(v: unknown): v is PipeSubstance {
  return typeof v === "string" && (PIPE_SUBSTANCE_ORDER as readonly string[]).includes(v);
}
export function isStatus(v: unknown): v is PipeStatus {
  return typeof v === "string" && (PIPE_STATUS_ORDER as readonly string[]).includes(v);
}

/** A line whose source states no commodity (BC Energy Regulator's segments carry no such field): its own class,
 *  in a neutral token colour, never inferred from the line type. Only tiles built to the contract carry it, so it is
 *  kept out of PIPE_SUBSTANCE_ORDER (the current tiles' meta lists that order). */
export const PIPE_SUBSTANCE_UNSTATED = "unstated";
export const PIPE_SUBSTANCE_UNSTATED_LABEL = "Commodity not stated by the source";
export const PIPE_SUBSTANCE_UNSTATED_COLOR = tokenColor("--text-tertiary");
/** THE commodity classes the served tiles can carry, in order: the ONE table both the map's colour expression and
 *  the Legend read, so they cannot disagree. The legacy file (client/public/tiles/pipelines.pmtiles, served today) has
 *  the eight classes; the contract tileset adds "not stated". The page passes `contractTiles` true only once it loads
 *  the contract tileset, which flips the map and the Legend together. */
export function pipeSubstanceRows(contractTiles = false): { c: string; label: string; color: string }[] {
  return [...PIPE_SUBSTANCE_ORDER.map((c) => ({ c: c as string, label: PIPE_SUBSTANCE_LABEL[c], color: PIPE_SUBSTANCE_COLOR[c] })),
    ...(contractTiles ? [{ c: PIPE_SUBSTANCE_UNSTATED, label: PIPE_SUBSTANCE_UNSTATED_LABEL, color: PIPE_SUBSTANCE_UNSTATED_COLOR }] : [])];
}
/** Legend rows for the commodity dimension (the same table as the map). */
export function pipeSubstanceLegendRows(contractTiles = false): { c: string; label: string; color: string }[] {
  return pipeSubstanceRows(contractTiles);
}

export function pipeColorExpression(contractTiles = false): unknown[] {
  return ["match", ["get", "c"], ...pipeSubstanceRows(contractTiles).flatMap((r) => [r.c, r.color]), PIPE_SUBSTANCE_COLOR.oil_gas];
}
/** Status class of a tile feature, as an expression. A tile built to the tileset contract carries
 *  `status` (a shared class); the current tiles carry the build's code `st`, and Sodir lines their
 *  phase `ph`. Mirrors pipeStatusClass(). */
export function pipeStatusClassExpression(): unknown[] {
  return ["case",
    ["has", "status"], ["case", ["has", "gs"], ["get", "gs"], ["get", "status"]],
    ["has", "gs"], ["get", "gs"],
    ["==", ["get", "s"], "sodir"], sodirPhaseExpression("ph"),
    ["==", ["get", "st"], "inactive"], PIPE_LEGACY_STATUS_CLASS.inactive,
    ["==", ["get", "st"], "planned"], PIPE_LEGACY_STATUS_CLASS.planned,
    PIPE_LEGACY_STATUS_CLASS.operating];
}
export function pipeStatusClass(p: Record<string, unknown>): PipeStatusClass {
  // `gs`: Global Energy Monitor's status, written by scripts/pipelines_gem.py only where the drawn source states none
  if (isAssetStatus(p.gs)) return p.gs;
  if (p.status !== undefined && p.status !== null) return isAssetStatus(p.status) ? p.status : "unknown";
  if (p.s === "sodir") return sodirPhaseStatus(p.ph);
  return isStatus(p.st) ? PIPE_LEGACY_STATUS_CLASS[p.st] : "unknown";
}
/** The four-way service state of a drawn status class (lib/serviceState.ts). */
export const PIPE_SERVICE_OF: Readonly<Record<PipeStatusClass, ServiceState>> = {
  operating: "in", construction: "planned", proposed: "planned", planned_unsplit: "planned",
  shut_in: "out", abandoned: "out", inactive_unsplit: "out", unknown: "unstated",
};
export function pipeServiceColorExpression(): unknown[] {
  return classMatch(PIPE_SERVICE_OF, (v) => SERVICE_COLOR[v]);
}

function classMatch<T>(table: Readonly<Record<PipeStatusClass, T>>, wrap: (v: T) => unknown): unknown[] {
  return ["match", pipeStatusClassExpression(),
    ...PIPE_STATUS_CLASS_ORDER.filter((s) => s !== "unknown").flatMap((s) => [s, wrap(table[s])]), wrap(table.unknown)];
}
/** Dash = status; approximate geometry (contract confidence "approximate") is fine-dashed whatever its status. */
export function pipeDashExpression(): unknown[] {
  return ["case", ["==", ["get", "confidence"], "approximate"], ["literal", [...APPROXIMATE_DASH]],
    classMatch(PIPE_STATUS_CLASS_DASH, (d) => ["literal", d])];
}
export function pipeOpacityExpression(): unknown[] {
  return classMatch(PIPE_STATUS_CLASS_OPACITY, (v) => v);
}
/** Legend rows for the status dimension, from the same tables as the map (CLAUDE.md SYMBOLS NOT DOTS).
 *  The two merged codes of the current build are listed only while such tiles are served. */
export function pipeStatusLegendRows(legacyTiles = true): { status: PipeStatusClass; label: string; border: string; opacity: number; swatch: string }[] {
  return PIPE_STATUS_CLASS_ORDER.filter((s) => legacyTiles || (s !== "inactive_unsplit" && s !== "planned_unsplit"))
    .map((st) => ({ status: st, label: PIPE_STATUS_CLASS_LABEL[st], border: PIPE_STATUS_CLASS_BORDER[st], opacity: PIPE_STATUS_CLASS_OPACITY[st],
      swatch: dashSwatch(PIPE_STATUS_CLASS_DASH[st], "#cbd5e1", PIPE_STATUS_CLASS_OPACITY[st]) }));
}

export const PIPELINE_HALO_LAYER_ID = `${PIPELINE_LAYER_ID}-halo`;
export const PIPELINE_LABEL_LAYER_ID = "pipelines-label";

export function pipelineLayerDef(contractTiles = false): Record<string, unknown> {
  // LINE HIERARCHY (lib/lineHierarchy.ts, 2026-12-16): width by diameter where
  // published, else the build's catalogued trunk class (tr); crude and oil a
  // touch heavier (Part 15.1); minor lines fade below z8 so trunks read first.
  return {
    id: PIPELINE_LAYER_ID, type: "line", source: PIPELINE_SOURCE_ID, "source-layer": PIPELINE_SOURCE_LAYER,
    layout: { "line-cap": "butt", "line-join": "round" },
    paint: {
      "line-color": pipeColorExpression(contractTiles),
      "line-width": lineWidthExpression(PIPELINE_LINE_STYLE),
      "line-opacity": lineOpacityExpression(PIPELINE_LINE_STYLE, pipeOpacityExpression()),
      "line-dasharray": pipeDashExpression(),
    },
  };
}

/** Thin light halo under the DARK classes only (crude near-black, oil brown) so they read over imagery. */
export function pipelineHaloLayerDef(): Record<string, unknown> {
  // dark classes on trunk/major lines only, from z7 (where a line is read against the imagery): below that, and on
  // local hairlines, a halo adds vertices, not legibility (all-line-layers bench 2026-12-16)
  return haloLayerDef({ id: PIPELINE_LAYER_ID, source: PIPELINE_SOURCE_ID, "source-layer": PIPELINE_SOURCE_LAYER, minzoom: 7 }, PIPELINE_LINE_STYLE,
    { filter: ["all", ["match", ["get", "c"], [...DARK_PIPE_CLASSES], true, false], [">=", ["to-number", ["get", "tr"], 0], 1]], extraPx: 1.4, opacity: 0.4 });
}

/** Named major/trunk pipelines, line-placed, collision-culled (a trunk's name wins). */
export function pipelineLabelLayerDef(): Record<string, unknown> | null {
  return lineLabelLayerDef(PIPELINE_LABEL_LAYER_ID, PIPELINE_SOURCE_ID, PIPELINE_LINE_STYLE, { sourceLayer: PIPELINE_SOURCE_LAYER, minzoom: 9, minImportance: 0.5, color: "#fde68a" });
}

export interface PipelineMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** `tileUrl` is the page's own path for the file (datamap.tsx tilePath()). `contractTiles` true only when the served
 *  file is the contract tileset (then the Legend must read pipeSubstanceLegendRows(true) too). */
export function addPipelineLayer(map: PipelineMap, tileUrl: string, contractTiles = false): void {
  if (!map.getSource(PIPELINE_SOURCE_ID)) {
    map.addSource(PIPELINE_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: PIPELINE_ATTRIBUTION });
  }
  if (!map.getLayer(PIPELINE_HALO_LAYER_ID)) map.addLayer(pipelineHaloLayerDef());
  if (!map.getLayer(PIPELINE_LAYER_ID)) map.addLayer(pipelineLayerDef(contractTiles));
  const label = pipelineLabelLayerDef();
  if (label && !map.getLayer(PIPELINE_LABEL_LAYER_ID)) map.addLayer(label);
}

export function removePipelineLayer(map: PipelineMap): boolean {
  try {
    if (map.getLayer(PIPELINE_LABEL_LAYER_ID)) map.removeLayer(PIPELINE_LABEL_LAYER_ID);
    if (map.getLayer(PIPELINE_LAYER_ID)) map.removeLayer(PIPELINE_LAYER_ID);
    if (map.getLayer(PIPELINE_HALO_LAYER_ID)) map.removeLayer(PIPELINE_HALO_LAYER_ID);
    if (map.getSource(PIPELINE_SOURCE_ID)) map.removeSource(PIPELINE_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** Recolour the drawn pipelines in place. The pale halo belongs to the dark commodity colours, so it goes with them. */
export function applyPipelineColorMode(map: { getLayer(id: string): unknown; setPaintProperty(id: string, k: string, v: unknown): void; setLayoutProperty(id: string, k: string, v: unknown): void }, mode: LineColorMode, contractTiles = false): void {
  if (map.getLayer(PIPELINE_LAYER_ID)) map.setPaintProperty(PIPELINE_LAYER_ID, "line-color", mode === "service" ? pipeServiceColorExpression() : pipeColorExpression(contractTiles));
  if (map.getLayer(PIPELINE_HALO_LAYER_ID)) map.setLayoutProperty(PIPELINE_HALO_LAYER_ID, "visibility", mode === "service" ? "none" : "visible");
}

// ── owner and status from Global Energy Monitor (client/public/tiles/pipelines_gem.json) ──
export const PIPELINE_GEM_FILE = "pipelines_gem.json";
/** One row of the side file, reached from a tile line's `gk`. n name in GEM, st class or "mixed", words GEM's own status
 *  words, ow owners, pa parents, upd last updated ([oldest, newest] when rows differ), w wiki page, by "name" | "table". */
export interface PipeGemFact { n: string; st?: string; words?: string[]; ow?: string[]; pa?: string[]; upd?: string | [string, string]; w?: string; by?: string }
export interface PipeGemDoc { facts?: PipeGemFact[] }
const GEM = "Global Energy Monitor";
const OWNER_VARIANTS_MAX = 3;

export function pipeGemFact(p: PipeProps, doc: PipeGemDoc | null | undefined): PipeGemFact | null {
  const i = p.gk == null ? NaN : Number(p.gk);
  return Number.isInteger(i) ? doc?.facts?.[i] ?? null : null;
}
/** One owner list, or the lists its sections carry when they differ (which section this is, GEM does not say). */
function bySection(xs: string[] | undefined): string | null {
  if (!xs?.length) return null;
  if (xs.length === 1) return xs[0];
  const more = xs.length - OWNER_VARIANTS_MAX;
  return `differs by section: ${xs.slice(0, OWNER_VARIANTS_MAX).join(" / ")}${more > 0 ? ` / and ${more} more` : ""}`;
}

// ── card ────────────────────────────────────────────────────────────────────
export type PipeProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));

export interface PipeCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
  links?: { label: string; href: string }[];
}

export function pipelineDetail(p: PipeProps, units: UnitSystem = getUnits(), gemDoc?: PipeGemDoc | null): PipeCard {
  const gem = pipeGemFact(p, gemDoc);
  const unstated = p.c === PIPE_SUBSTANCE_UNSTATED;
  const c: PipeSubstance = isSubstance(p.c) ? p.c : "oil_gas";
  const cLabel = unstated ? PIPE_SUBSTANCE_UNSTATED_LABEL : PIPE_SUBSTANCE_LABEL[c];
  const st: PipeStatus = isStatus(p.st) ? p.st : "operating";
  // current tiles carry `s` and `id`; tiles built to the tileset contract carry `source` and `sid` (the source's own id)
  const s0 = p.s ?? p.source;
  const src: PipeSource = s0 === "eia" || s0 === "sodir" || s0 === "nsta" || s0 === "ga" || s0 === "bc" ? s0 : "osm";
  const srcWord: Record<PipeSource, string> = { eia: "EIA", sodir: "Sodir", osm: "OSM", nsta: "NSTA", ga: "Geoscience Australia", bc: "BC Energy Regulator" };
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  const from = src === "eia" ? (EIA_LAYER_WORDS[String(p.el)] || "EIA layer")
    : src === "sodir" ? `Sodir medium: ${str(p.sm) || "as listed"}` : src === "nsta" ? `NSTA fluid: ${str(p.sm) || "as listed"}`
    : src === "ga" ? "Geoscience Australia layer"
    : src === "bc" ? "the BC Energy Regulator publishes no commodity for its pipeline segments" : `OSM substance=${str(p.sub) || ""}`;
  add("What it carries", `${cLabel} (${from})`);
  const cls = pipeStatusClass(p);
  const statusWords = src === "bc" && str(p.ph)
    ? `BC Energy Regulator status: ${str(p.ph)}${cls === "unknown" ? " (the register does not define it)" : ""}`
    : (src === "sodir" || src === "nsta" || src === "ga") && str(p.ph) ? `${str(p.ph)} (${srcWord[src]})`
    : src === "eia" ? `${PIPE_STATUS_CLASS_LABEL[cls]}: EIA's layers list existing pipelines and publish no per-line status`
    : p.status != null ? `${PIPE_STATUS_CLASS_LABEL[cls]} (OSM lifecycle tag)`
    : st === "operating" ? `${PIPE_STATUS_CLASS_LABEL[cls]}: mapped in OSM with no lifecycle tag`
    : `${PIPE_STATUS_CLASS_LABEL[cls]} (OSM tag)`;
  const upd = gem?.upd ? (Array.isArray(gem.upd) ? `rows updated ${gem.upd[0]} to ${gem.upd[1]}` : `row updated ${gem.upd}`) : null;
  const gemStatus = gem?.words?.length
    ? `${gem.st === "mixed" ? `sections listed as ${gem.words.join(" and ")}; which one this is, the source does not say` : gem.words.join(" or ")} (${GEM}${upd ? `, ${upd}` : ""})`
    : null;
  add("Status", p.gs != null && gemStatus ? gemStatus[0].toUpperCase() + gemStatus.slice(1) : statusWords);
  if (gemStatus && p.gs == null) add(`Status in ${GEM}`, gemStatus);
  add("Operator", str(p.op) ? `${str(p.op)} (${srcWord[src]})` : NOT_IN_SOURCES);
  add("Permit holder", str(p.holder) ? `${str(p.holder)} (BC Energy Regulator)` : null);
  const gemOwners = bySection(gem?.ow);
  add("Owners", str(p.ow) ? `${str(p.ow)} (OSM)` : gemOwners ? `${gemOwners} (${GEM})` : NOT_IN_SOURCES);
  const parents = bySection(gem?.pa);
  add("Parent companies", parents ? `${parents} (${GEM})` : null);
  const fr = str(p.fr), to = str(p.to);
  add("Runs from / to", fr && to ? `${fr} to ${to}` : fr ? `from ${fr}` : to ? `to ${to}` : NOT_IN_SOURCES);
  const d = Number(p.d);
  add("Diameter", Number.isFinite(d) && d > 0 ? `${fmtMillimeters(d, units)}${src === "sodir" ? " (Sodir, published in inches)" : ""}` : NOT_IN_SOURCES);
  add("Design capacity", str(p.cap) ? `${str(p.cap)} (as tagged in OSM; design, not flow)` : NOT_IN_SOURCES);
  add("Flow", PIPELINE_FLOW_NOTE);
  if (gem) add("Matched to", `${gem.n} in ${GEM}, by ${gem.by === "table" ? "a hand-checked name table" : "name"}, country and commodity`);
  add("Status since", str(p.since) ? `${str(p.since)} (as the source states)` : null);
  add("Start date", str(p.start) ? `${str(p.start)} (${src === "nsta" ? "NSTA" : "OSM start_date tag"})` : null);
  if (p.confidence === "approximate") add("Route", "Approximate (drawn fine-dashed): the source does not give this route exactly");
  add("Use", str(p.us) ? `${str(p.us)} (OSM usage tag)` : null);
  add(src === "ga" ? "Onshore / offshore" : src === "bc" ? "Line type (BC Energy Regulator)" : "Interstate / intrastate", str(p.ty));
  add("Permit approved", str(p.approved));
  add("Project / segment (BC Energy Regulator)", str(p.pr));
  const km = Number(p.km);
  if (Number.isFinite(km) && km > 0) add("Mapped length of this line", fmtKm(km, km < 10 ? 1 : 0, units));
  add("Source", PIPE_SOURCE_LABEL[src]);

  const id = (str(p.sid) ?? str(p.id))?.split("#")[0] ?? null;
  const sourceUrl = src === "osm" && id ? `https://www.openstreetmap.org/way/${id}`
    : src === "sodir" ? (str(p.u) || "https://factpages.sodir.no/")
    : src === "nsta" || src === "ga" || src === "bc" ? (str(p.u) || "https://www.nstauthority.co.uk/data-centre/nsta-open-data/")
    : "https://atlas.eia.gov/";
  const title = str(p.n) || (unstated ? "Pipeline segment" : `${PIPE_SUBSTANCE_LABEL[c]} pipeline`);
  const subtitle = [cLabel, PIPE_STATUS_CLASS_LABEL[cls].split(" (")[0]].join(" · ");
  const body = [
    src === "eia" ? "Source: U.S. Energy Information Administration pipeline layers (public domain), via DOE NETL's federal copy. EIA's layers are generalised trunk routes." : null,
    src === "sodir" ? "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by the Norwegian Offshore Directorate." : null,
    src === "osm" ? "© OpenStreetMap contributors (ODbL)." : null,
    src === "nsta" ? "Contains information provided by the OGA (North Sea Transition Authority)." : null,
    src === "ga" ? "© Commonwealth of Australia (Geoscience Australia), CC BY 4.0; data by Petrosys GPinfo." : null,
    src === "bc" ? "Contains information licensed under the Open Government Licence - British Columbia." : null,
    gem ? `Facts marked ${GEM} are from its pipeline trackers (CC BY 4.0). They describe the whole named pipeline, not this stretch alone.` : null,
    "Routes are drawn only where a source gives them; a line repeated by two sources is drawn once.",
  ].filter(Boolean).join("\n\n");
  const links = gem?.w ? [{ label: `${GEM} page`, href: gem.w }] : undefined;
  return { title, subtitle, body, facts, links, sourceTag: gem ? `${src.toUpperCase()} · GEM` : src.toUpperCase(), sourceUrl };
}

/** Status line from pipelines.meta.json: counts by source, km, and data age (Law V). */
export function pipelineStatusNote(meta: { summary?: { count?: number; total_km?: number; by_source?: Record<string, number> }; gem?: { km?: Record<string, Record<string, number>> }; as_of?: Record<string, string | null> } | null, units: UnitSystem = getUnits()): string {
  const s = meta?.summary;
  const bs = s?.by_source || {};
  const parts = [bs.eia ? `EIA ${bs.eia.toLocaleString("en-US")}` : null, bs.sodir ? `Sodir ${bs.sodir.toLocaleString("en-US")}` : null,
    bs.osm ? `OSM ${bs.osm.toLocaleString("en-US")}` : null].filter(Boolean).join(", ");
  const osmAsOf = (meta?.as_of?.osm || "").slice(0, 10);
  const builtAsOf = (meta?.as_of?.eia || "").slice(0, 10);
  const km = s?.total_km ? `, ${fmtKm(s.total_km, 0, units)} mapped` : "";
  const gemKm = Object.values(meta?.gem?.km || {}).reduce((t, d) => t + (d.matched || 0), 0);
  const gem = gemKm > 0 ? ` Owner and status known for ${fmtKm(gemKm, 0, units)} of them (Global Energy Monitor); the rest read "not in our sources".` : "";
  return `Oil and gas pipelines (${parts}${km}); EIA/Sodir read ${builtAsOf || "n/a"}, OSM as of ${osmAsOf || "n/a"}. Colour = what it carries, line style = status; major lines at every zoom, other trunk from z${PIPELINE_ZOOMS.trunk}, local from z${PIPELINE_ZOOMS.local}. No live flow shown.${gem}`;
}
