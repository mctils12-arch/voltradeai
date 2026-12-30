// Offshore oil and gas platforms layer: symbol per structure type, colour per
// status, the legend table, the click card and the MapLibre add/remove for the
// `offshore_platforms` layer (RAW reference geography; no predictive claim).
//
// One source of truth: the map's icon-image and icon-color expressions, the
// legend rows and the card labels are all built from the tables below and the
// shared icon registry (lib/mapIcons.ts, SYMBOLS NOT DOTS).
//
// Data: client/public/platforms/offshore_platforms.json, built by
// scripts/offshore_platforms_build.py from BOEM's US Gulf platform register
// (public information), the Norwegian Offshore Directorate's fixed facilities
// (NLOD 2.0) and OpenStreetMap (ODbL). Compact keys are documented in the
// file's `_doc`. Every card value comes from a row in that file; the fields
// the owner asked for (operator, owners, what it produces, status) read "not
// in our sources" when no source states them. No production volume is shown:
// none of these sources carries one.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/offshorePlatforms.test.ts`.

import { notPublishedRow } from "./cardText.ts";
import { zoomedInOnly } from "./farPoints.ts";
import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";
import { ASSET_STATUS_COLOR, ASSET_STATUS_LABEL, ASSET_STATUS_ORDER, statusIconExpression, statusIconName, type AssetStatus } from "./assetStatus.ts";
import { fixedSource } from "./leanPoints.ts";
import { dropShapes, SHAPES_LAYER } from "./leanShapes.ts";

export type PlatformKind = "fixed" | "floating" | "subsea" | "loading" | "unstated";
/** Status = the shared six-class decode (lib/assetStatus.ts), written by the builder as `st`. */
export type PlatformStatus = AssetStatus;
export type PlatformSource = "boem" | "sodir" | "osm";

export const PLATFORM_KIND_ORDER: readonly PlatformKind[] = ["fixed", "floating", "subsea", "loading", "unstated"];
export const PLATFORM_STATUS_ORDER: readonly PlatformStatus[] = ASSET_STATUS_ORDER;

export const PLATFORM_KIND_LABEL: Readonly<Record<PlatformKind, string>> = {
  fixed: "Fixed platform (jacket, caisson, concrete)",
  floating: "Floating production unit (FPSO, semi, spar, TLP)",
  subsea: "Subsea template / manifold (on the seabed)",
  loading: "Loading buoy or system",
  unstated: "Platform, structure type not stated",
};
export const PLATFORM_KIND_ICON: Readonly<Record<PlatformKind, string>> = {
  fixed: "vt-plat-fixed", floating: "vt-plat-floating", subsea: "vt-plat-subsea",
  loading: "vt-plat-loading", unstated: "vt-plat-unstated",
};
export const PLATFORM_STATUS_LABEL: Readonly<Record<PlatformStatus, string>> = ASSET_STATUS_LABEL;
/** DESIGN.md theme tokens, one per status (lib/assetStatus.ts ASSET_STATUS_TOKEN). */
export const PLATFORM_STATUS_COLOR: Readonly<Record<PlatformStatus, string>> = ASSET_STATUS_COLOR;
/** Legend icon per status: the neutral platform silhouette carrying that status's mark (the map draws kind + mark). */
export const PLATFORM_STATUS_ICON: Readonly<Record<PlatformStatus, string>> = Object.fromEntries(
  ASSET_STATUS_ORDER.map((s) => [s, statusIconName("vt-plat-unstated", s)]),
) as Record<PlatformStatus, string>;
export const PLATFORM_SOURCE_LABEL: Readonly<Record<PlatformSource, string>> = {
  boem: "BOEM platform register (US Gulf; public information)",
  sodir: "Norwegian Offshore Directorate FactPages (NLOD 2.0)",
  osm: "OpenStreetMap (ODbL)",
};

/** Declared feature cap (RENDERING & MOTION LAW IV); equals the build's MAX_FEATURES. */
export const PLATFORM_MAX_FEATURES = 15000;
/** Below this zoom symbols collide and the higher-priority one wins (floating
 *  and fixed before subsea and untyped): the declutter rule for a dense layer. */
export const PLATFORM_DECLUTTER_BELOW_ZOOM = 7;
export const PLATFORM_SOURCE_ID = "offshore-platforms";
export const PLATFORM_LAYER_ID = "offshore-platforms";
export const PLATFORM_ATTRIBUTION = "BOEM · Norwegian Offshore Directorate (NLOD) · © OpenStreetMap contributors (ODbL)";
export const NOT_IN_SOURCES = "not in our sources";
export const PLATFORM_NOT_SHOWN_NOTE =
  "Mobile drilling rigs are not shown: no source we can use publishes their positions. Removed platforms are left out.";

export function isKind(v: unknown): v is PlatformKind {
  return typeof v === "string" && (PLATFORM_KIND_ORDER as readonly string[]).includes(v);
}
export function isStatus(v: unknown): v is PlatformStatus {
  return typeof v === "string" && (PLATFORM_STATUS_ORDER as readonly string[]).includes(v);
}

export function platformIconExpression(): unknown[] {
  return ["match", ["get", "k"], ...PLATFORM_KIND_ORDER.flatMap((k) => [k, PLATFORM_KIND_ICON[k]]), PLATFORM_KIND_ICON.unstated];
}
export function platformColorExpression(): unknown[] {
  return ["match", ["get", "st"], ...PLATFORM_STATUS_ORDER.flatMap((s) => [s, PLATFORM_STATUS_COLOR[s]]), PLATFORM_STATUS_COLOR.unknown];
}

export function platformLayerDef(): Record<string, unknown> {
  return {
    id: PLATFORM_LAYER_ID, type: "symbol", source: PLATFORM_SOURCE_ID, "source-layer": SHAPES_LAYER,
    layout: {
      "icon-image": statusIconExpression(platformIconExpression(), PLATFORM_STATUS_ORDER, "st"),   // kind silhouette + status mark
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 6, 0.42, 10, 0.6, 14, 0.75],
      // both off below the declutter zoom, so platforms collide with each other and the sort key decides
      "icon-allow-overlap": ["step", ["zoom"], false, PLATFORM_DECLUTTER_BELOW_ZOOM, true],
      "icon-ignore-placement": ["step", ["zoom"], false, PLATFORM_DECLUTTER_BELOW_ZOOM, true],
      "symbol-sort-key": ["match", ["get", "k"], "floating", 0, "fixed", 1, "loading", 2, "subsea", 3, 4],
    },
    paint: { "icon-color": platformColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface PlatformMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** A symbol layer: lib/drapeOrder.ts keeps it above every line and fill, so no beforeId. */
export function addPlatformLayer(map: PlatformMap, data: unknown): void {
  if (!map.getSource(PLATFORM_SOURCE_ID)) map.addSource(PLATFORM_SOURCE_ID, { ...fixedSource(PLATFORM_SOURCE_ID, data), attribution: PLATFORM_ATTRIBUTION });
  if (!map.getLayer(PLATFORM_LAYER_ID)) map.addLayer(zoomedInOnly(platformLayerDef()));
}

/** Teardown on toggle-off; false when the style is already gone (page leaving). */
export function removePlatformLayer(map: PlatformMap): boolean {
  try {
    if (map.getLayer(PLATFORM_LAYER_ID)) map.removeLayer(PLATFORM_LAYER_ID);
    if (map.getSource(PLATFORM_SOURCE_ID)) map.removeSource(PLATFORM_SOURCE_ID);
    dropShapes(PLATFORM_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type PlatformProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const year = (v: unknown): string | null => str(v)?.match(/^(\d{4})/)?.[1] ?? null;
const yn = (v: unknown): string | null => (v === "yes" ? "yes" : v === "no" ? "no" : null);

export interface PlatformCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}

export function platformDetail(p: PlatformProps, units: UnitSystem = getUnits()): PlatformCard {
  const kind: PlatformKind = isKind(p.k) ? p.k : "unstated";
  const status: PlatformStatus = isStatus(p.st) ? p.st : "unknown";
  const src: PlatformSource = p.s === "boem" || p.s === "sodir" ? p.s : "osm";
  const facts: { label: string; value: string }[] = [];
  const missing: string[] = [];
  const add = (label: string, value: string | null | undefined) => {
    if (value === NOT_IN_SOURCES) missing.push(label.toLowerCase()); else if (value) facts.push({ label, value });
  };

  add("What it is", PLATFORM_KIND_LABEL[kind]);
  add(src === "boem" ? "Structures (BOEM type codes)" : "Structure type", str(p.ty));
  if (src === "boem" && Number(p.ns) > 1) add("Structures in this complex", String(p.ns));
  add("Listed as", str(p.ca));
  const statusWords = src === "sodir" && str(p.ph) ? `${str(p.ph)} (Sodir)`
    : src === "boem" ? "Standing: no removal recorded (BOEM); BOEM's register does not state whether it is producing"
    : status === "unknown" ? "Not stated in OpenStreetMap" : `${PLATFORM_STATUS_LABEL[status]} (OSM tag)`;
  add("Status", statusWords);
  add("Operator", str(p.op) ? `${str(p.op)}${src === "osm" ? " (OSM)" : src === "boem" ? " (BOEM)" : " (Sodir)"}` : NOT_IN_SOURCES);
  add("Owners", str(p.ow) ? `${str(p.ow)} (OSM)` : NOT_IN_SOURCES);
  const produces = str(p.pr) ? `${str(p.pr)} (OSM)` : str(p.fn) ? `${str(p.fn)} (Sodir functions)` : null;
  add("What it produces", produces || NOT_IN_SOURCES);
  add("Production volume", NOT_IN_SOURCES);
  add("Field", str(p.fd));
  add("Installed / start-up", year(p.in) ? `${year(p.in)}` : null);
  add("Shut down", year(p.sd));
  const depth = Number(p.dm);
  if (Number.isFinite(depth) && depth > 0) add("Water depth", `${fmtMeters(depth, 0, units)}${src === "boem" ? " (BOEM, published in feet)" : ""}`);
  add("Lease", str(p.ls));
  add("Manned 24 h", yn(p.mn));
  add("Heliport", yn(p.hp));
  add("Surface facility", yn(p.sf));
  add("Shelf / nation", str(p.na));
  if (str(p.on)) add("Name in OSM", str(p.on));
  const none = notPublishedRow(missing);
  if (none) facts.push(none);
  add("Source", PLATFORM_SOURCE_LABEL[src] + (str(p.o) && src !== "osm" ? " + OpenStreetMap" : ""));

  const osmUrl = str(p.o) ? `https://www.openstreetmap.org/${str(p.o)}` : null;
  const srcUrl = src === "sodir" ? (str(p.u) || "https://factpages.sodir.no/")
    : src === "boem" ? "https://www.data.boem.gov/Platform/PlatformStructures/Default.aspx"
    : (osmUrl || "https://www.openstreetmap.org/copyright");
  const title = str(p.n) || PLATFORM_KIND_LABEL[kind];
  const subtitle = [PLATFORM_KIND_LABEL[kind].split(" (")[0], PLATFORM_STATUS_LABEL[status].split(" (")[0]].join(" · ");
  const body = [
    str(p.rf) ? `Source record: ${str(p.rf)}` : null,
    osmUrl && src !== "osm" ? `Also in OpenStreetMap: ${osmUrl}` : null,
    str(p.wd) ? `Wikidata item: https://www.wikidata.org/wiki/${str(p.wd)}` : null,
    src === "boem" ? "BOEM publishes positions on NAD27; shown as published (tens of metres from WGS84 in the Gulf)." : null,
    src === "sodir" ? "Sodir publishes ED50 positions; converted to WGS84 (EPSG:1133)." : null,
    PLATFORM_NOT_SHOWN_NOTE,
    src === "osm" ? "© OpenStreetMap contributors (ODbL)." : src === "sodir"
      ? "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by the Norwegian Offshore Directorate."
      : "Source: BOEM Data Center (public information).",
  ].filter(Boolean).join("\n\n");
  return { title, subtitle, body, facts, sourceTag: src.toUpperCase(), sourceUrl: srcUrl };
}

/** Status line: counts by source and the data's age (RENDERING & MOTION LAW V). */
export function platformStatusNote(doc: { counts?: { by_source?: Record<string, number> }; as_of?: Record<string, string | null> } | null): string {
  const s = doc?.counts?.by_source || {};
  const osmAsOf = (doc?.as_of?.osm || "").slice(0, 10);
  const builtAsOf = (doc?.as_of?.boem || "").slice(0, 10);
  const parts = [s.boem ? `BOEM ${s.boem.toLocaleString("en-US")}` : null, s.sodir ? `Sodir ${s.sodir.toLocaleString("en-US")}` : null,
    s.osm ? `OSM ${s.osm.toLocaleString("en-US")}` : null].filter(Boolean).join(", ");
  return `Offshore oil and gas installations (${parts}); registers read ${builtAsOf || "n/a"}, OSM as of ${osmAsOf || "n/a"}. Symbol = structure type, colour = status. Mobile drilling rigs not shown.`;
}
