// Submarine cables layer: cable TYPE colours, status dashes, the legend rows,
// the click card, and the MapLibre add/remove for the `submarine_cables` layer.
//
// One source of truth: the map's line-color expression, the legend chips and
// the card's type label are all built from CABLE_TYPE_ORDER / _COLOR / _LABEL
// below, so a colour can never mean one thing on the map and another in the
// legend (SYMBOLS NOT DOTS legend rule, applied to a line layer).
//
// The data file (client/public/cables/submarine_cables.json) is built by
// scripts/submarine_cables_build.py. Its feature keys are compact: t = cable
// type (decoded at build time from catalogued OSM tags only, see that script's
// decode table), tb = the tag that decided the type, st = "disused" | "planned"
// (absent = no lifecycle tag, which is NOT a claim the cable is in service),
// id = OSM way id, n = name, s = index into the file's `systems` (the way's OSM
// relation), op/ow = operator/owner, v = voltage (volts), ci/cb = circuits/
// cables, hz = frequency, cap = capacity, len = OSM length tag, sd/ed =
// start/end date, wd = Wikidata QID (key into the file's `wikidata`, joined
// only through an explicit wikidata/wikipedia tag), wp = wikipedia tag.
//
// Honesty: every card field comes from a row in that file; a field the source
// does not have is absent from the card, never "unknown" filler. Lengths go
// through lib/units.ts. RAW reference geography: no risk or threat language.
//
// Hermetic (no React, no maplibre import): unit-testable with
// `npx tsx --test client/src/lib/submarineCables.test.ts`.

import { fmtKm, type UnitSystem, getUnits, KM_PER_MI } from "./units.ts";

export type CableType = "fibre" | "telephone" | "telecom" | "power" | "other" | "untagged";
export type CableStatus = "disused" | "planned";

/** Legend + paint order: the most specific telecom classes first, the
 *  "type not tagged" majority last. Must equal the build script's CABLE_TYPES. */
export const CABLE_TYPE_ORDER: readonly CableType[] = ["fibre", "telephone", "telecom", "power", "other", "untagged"];

export const CABLE_TYPE_LABEL: Readonly<Record<CableType, string>> = {
  fibre: "Fibre-optic telecom",
  telephone: "Telephone / telegraph telecom (legacy)",
  telecom: "Telecom, medium not tagged",
  power: "Power cable / interconnector",
  other: "Mooring or ferry guide cable",
  untagged: "Type not tagged",
};

/** Short label for the card's subtitle. */
export const CABLE_TYPE_SHORT: Readonly<Record<CableType, string>> = {
  fibre: "Fibre-optic telecom cable",
  telephone: "Telephone / telegraph cable",
  telecom: "Telecom cable",
  power: "Power cable",
  other: "Mooring / ferry guide cable",
  untagged: "Submarine cable, type not tagged",
};

export const CABLE_TYPE_COLOR: Readonly<Record<CableType, string>> = {
  fibre: "#22d3ee",     // cyan
  telephone: "#a78bfa", // violet
  telecom: "#e879f9",   // magenta (the layer's colour before types existed)
  power: "#fbbf24",     // amber, the same family as the power grid's HV class
  other: "#64748b",     // muted slate: not a telecom or power cable
  untagged: "#cbd5e1",  // pale grey: drawn, never hidden, never guessed
};

/** Dash per status, in line widths (MapLibre line-dasharray). */
export const CABLE_STATUS_DASH: Readonly<Record<CableStatus, number[]>> = {
  disused: [2, 2],
  planned: [0.6, 1.6],
};
export const CABLE_STATUS_LABEL: Readonly<Record<CableStatus, string>> = {
  disused: "Disused (OSM lifecycle tag)",
  planned: "Planned: proposed or under construction (OSM lifecycle tag)",
};

/** Declared feature cap (RENDERING & MOTION LAW IV); equals the build
 *  script's MAX_FEATURES, which refuses to write a file over it. */
export const CABLE_MAX_FEATURES = 12000;

export const CABLE_SOURCE_ID = "submarine-cables";
export const CABLE_LAYER_IDS = {
  active: "submarine-cables-active",
  disused: "submarine-cables-disused",
  planned: "submarine-cables-planned",
} as const;
export const CABLE_ATTRIBUTION = "© OpenStreetMap contributors, ODbL · Wikidata (CC0)";
export const CABLE_COVERAGE_NOTE =
  "OpenStreetMap coverage is skewed to Europe and the NE Atlantic: sparse elsewhere is OSM mapping completeness, not an absence of cables.";

/** MapLibre colour expression from the same table the legend renders. */
export function cableColorExpression(): unknown[] {
  return ["match", ["get", "t"], ...CABLE_TYPE_ORDER.flatMap((t) => [t, CABLE_TYPE_COLOR[t]]), CABLE_TYPE_COLOR.untagged];
}

export function isCableType(v: unknown): v is CableType {
  return typeof v === "string" && (CABLE_TYPE_ORDER as readonly string[]).includes(v);
}

// ── file shape ──────────────────────────────────────────────────────────────
export interface CableSystem {
  rel: number; name?: string; ref?: string; operator?: string; owner?: string; voltage?: string;
  rating?: string; circuits?: string; frequency?: string; from?: string; to?: string;
  wikidata?: string; wikipedia?: string; start_date?: string;
}
export interface CableWikidata {
  qid: string; label?: string; length_km?: number; service_year?: number; retired_year?: number;
  inception_year?: number; voltage_v?: number; power_mw?: number;
  operators?: string[]; owners?: string[]; connects?: string[]; ends?: string[];
}
export interface CableDoc {
  systems?: CableSystem[];
  wikidata?: Record<string, CableWikidata>;
}
/** Feature properties as MapLibre hands them back on click (primitives). */
export type CableProps = Record<string, string | number | boolean | null | undefined>;

// ── value formatting (no invented units) ───────────────────────────────────
/** OSM voltage tag in volts ("400000", "320000;320000") -> "400 kV". */
export function fmtVoltageTag(v: unknown): string | null {
  if (v == null || v === "") return null;
  const parts = String(v).split(";").map((s) => s.trim()).filter(Boolean);
  const kv: string[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isFinite(n) || n <= 0) return null; // unparseable -> no claim
    const s = `${(n / 1000).toLocaleString("en-US", { maximumFractionDigits: 1 })} kV`;
    if (!kv.includes(s)) kv.push(s);
  }
  return kv.length ? kv.join(" / ") : null;
}

/** OSM `length` tag (metres by OSM convention, or an explicit km/mi/nmi
 *  suffix) -> km, or null when it cannot be read without guessing. */
export function parseOsmLengthKm(v: unknown): number | null {
  if (v == null) return null;
  const m = String(v).trim().match(/^([0-9]+(?:\.[0-9]+)?)\s*(km|m|mi|nmi)?$/i);
  if (!m) return null;
  const n = Number(m[1]);
  if (!(n > 0)) return null;
  const unit = (m[2] || "m").toLowerCase();
  return unit === "km" ? n : unit === "mi" ? n * KM_PER_MI : unit === "nmi" ? n * 1.852 : n / 1000;
}

const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const yearOf = (v: unknown): string | null => {
  const m = str(v)?.match(/^(\d{4})/);
  return m ? m[1] : null;
};
const list = (xs: (string | null | undefined)[] | undefined): string | null => {
  const ys = (xs || []).filter((x): x is string => !!x);
  return ys.length ? Array.from(new Set(ys)).join(", ") : null;
};

/** The tag that decided a type, in words (the build script's `tb`). */
export const TYPE_BASIS_WORDS: Readonly<Record<string, string>> = {
  "seamark:cable_submarine:category": "the nautical-chart category tag (OSM)",
  power: "the power tag (OSM)",
  "disused:power": "the disused power tag (OSM)",
  "construction:power": "the construction power tag (OSM)",
  "proposed:power": "the proposed power tag (OSM)",
  "telecom:medium": "the telecom medium tag (OSM)",
  communication: "the communication tag (OSM)",
  "disused:communication": "the disused communication tag (OSM)",
};

export interface CableCard {
  title: string;
  subtitle: string;
  body: string;
  facts: { label: string; value: string }[];
  sourceTag: string;
  sourceUrl: string;
}

/** The click card for one cable segment. Each fact appears only when the
 *  file has it, and says which source it came from when that is not OSM. */
export function cableDetail(p: CableProps, doc: CableDoc | null | undefined, units: UnitSystem = getUnits()): CableCard {
  const t: CableType = isCableType(p.t) ? p.t : "untagged";
  const sysIdx = typeof p.s === "number" ? p.s : (p.s != null && p.s !== "" ? Number(p.s) : NaN);
  const sys: CableSystem | undefined = Number.isInteger(sysIdx) ? doc?.systems?.[sysIdx] : undefined;
  const qid = str(p.wd) || sys?.wikidata || null;
  const wd: CableWikidata | undefined = qid ? doc?.wikidata?.[qid] : undefined;
  const status = p.st === "disused" || p.st === "planned" ? (p.st as CableStatus) : null;

  const segName = str(p.n);
  const sysName = sys?.name || null;
  const title = segName || sysName || wd?.label || CABLE_TYPE_LABEL[t];

  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  const basis = str(p.tb);
  add("Type", CABLE_TYPE_LABEL[t]);
  if (basis) add("Type from", TYPE_BASIS_WORDS[basis] || `OSM tag ${basis}`);
  if (sysName && sysName !== title) add("System", sysName);
  else if (!sysName && wd?.label && wd.label !== title) add("System", `${wd.label} (Wikidata)`);
  add("Reference", str(p.ref) || sys?.ref || null);
  if (status) add("Status", CABLE_STATUS_LABEL[status]);

  const op = str(p.op) || sys?.operator || null;
  add("Operator", op || (wd?.operators ? `${list(wd.operators)} (Wikidata)` : null));
  const owner = str(p.ow) || sys?.owner || null;
  add("Owners", owner || (wd?.owners ? `${list(wd.owners)} (Wikidata)` : null));

  const osmStart = yearOf(p.sd) || yearOf(sys?.start_date);
  add("In service since", osmStart || (wd?.service_year ? `${wd.service_year} (Wikidata)` : null));
  const retired = yearOf(p.ed) || (wd?.retired_year ? `${wd.retired_year} (Wikidata)` : null);
  add("Retired", retired);
  if (!osmStart && !wd?.service_year && wd?.inception_year) add("Inception", `${wd.inception_year} (Wikidata)`);

  if (wd?.length_km) add("System length", `${fmtKm(wd.length_km, 0, units)} (Wikidata)`);
  const segLen = parseOsmLengthKm(p.len);
  if (segLen != null) add("Length (OSM tag)", fmtKm(segLen, segLen < 10 ? 1 : 0, units));

  if (sys?.from && sys?.to) add("Ends", `${sys.from} to ${sys.to}`);
  else if (wd?.connects || wd?.ends) add("Ends / landing points", `${list([...(wd.connects || []), ...(wd.ends || [])])} (Wikidata)`);

  const volt = fmtVoltageTag(p.v) || fmtVoltageTag(sys?.voltage)
    || (wd?.voltage_v ? `${fmtVoltageTag(wd.voltage_v)} (Wikidata)` : null);
  add("Voltage", volt);
  // a multi-circuit relation lists one value per circuit ("250 MW;250 MW;440 MW"): shown as a list, not summed
  const rating = sys?.rating ? sys.rating.split(";").map((s) => s.trim()).filter(Boolean).join(" / ") : null;
  add("Rating", rating || (wd?.power_mw ? `${wd.power_mw.toLocaleString("en-US")} MW (Wikidata)` : null));
  add("Capacity", str(p.cap));
  add("Circuits", str(p.ci) || sys?.circuits || null);
  add("Cables", str(p.cb));
  if (qid && wd) add("Wikidata", qid);

  const id = str(p.id);
  const sourceUrl = id ? `https://www.openstreetmap.org/way/${id}` : "https://www.openstreetmap.org/copyright";
  const subtitle = [CABLE_TYPE_SHORT[t], status === "disused" ? "disused" : status === "planned" ? "planned" : null]
    .filter(Boolean).join(" · ");
  const body = [
    sys ? `Part of OSM relation ${sys.rel}: https://www.openstreetmap.org/relation/${sys.rel}` : null,
    qid && wd ? `Wikidata item: https://www.wikidata.org/wiki/${qid}` : null,
    CABLE_COVERAGE_NOTE,
    `© OpenStreetMap contributors (ODbL)${wd ? "; facts marked Wikidata from Wikidata (CC0)" : ""}.`,
  ].filter(Boolean).join("\n\n");
  return { title, subtitle, body, facts, sourceTag: wd ? "OSM · WIKIDATA" : "OSM", sourceUrl };
}

// ── map wiring (structural map type: no maplibre import) ────────────────────
export interface CableMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** The three line layers: solid (no lifecycle tag), dashed (disused), dotted
 *  (planned). Colour = type on all three, from cableColorExpression(). */
export function cableLayerDefs(): Record<keyof typeof CABLE_LAYER_IDS, Record<string, unknown>> {
  const color = cableColorExpression();
  // "zoom" may only drive a TOP-LEVEL interpolate (style-spec rule; a zoom
  // curve nested inside "*" fails validation and MapLibre drops the layer), so
  // the thinner untagged/other lines are a match inside each zoom stop.
  const stop = (w: number) => ["match", ["get", "t"], ["untagged", "other"], Math.round(w * 0.75 * 100) / 100, w];
  const width = ["interpolate", ["linear"], ["zoom"], 2, stop(0.7), 8, stop(1.5), 14, stop(2.4)];
  return {
    active: {
      id: CABLE_LAYER_IDS.active, type: "line", source: CABLE_SOURCE_ID,
      filter: ["!", ["has", "st"]],
      paint: { "line-color": color, "line-opacity": 0.85, "line-width": width },
    },
    disused: {
      id: CABLE_LAYER_IDS.disused, type: "line", source: CABLE_SOURCE_ID,
      filter: ["==", ["get", "st"], "disused"],
      paint: { "line-color": color, "line-opacity": 0.6, "line-width": 1, "line-dasharray": CABLE_STATUS_DASH.disused },
    },
    planned: {
      id: CABLE_LAYER_IDS.planned, type: "line", source: CABLE_SOURCE_ID,
      filter: ["==", ["get", "st"], "planned"],
      paint: { "line-color": color, "line-opacity": 0.8, "line-width": 1.4, "line-dasharray": CABLE_STATUS_DASH.planned },
    },
  };
}

export function addCableLayers(map: CableMap, data: unknown, beforeId?: string): void {
  if (!map.getSource(CABLE_SOURCE_ID)) {
    map.addSource(CABLE_SOURCE_ID, { type: "geojson", data, attribution: CABLE_ATTRIBUTION });
  }
  const defs = cableLayerDefs();
  for (const k of ["active", "disused", "planned"] as const) {
    if (!map.getLayer(defs[k].id as string)) map.addLayer(defs[k], beforeId);
  }
}

/** Teardown on toggle-off: every layer, then the source. */
export function removeCableLayers(map: CableMap): boolean {
  // A map whose style is already torn down (page leaving) throws on getLayer:
  // nothing is left to remove then, which the false return says.
  try {
    for (const id of [CABLE_LAYER_IDS.planned, CABLE_LAYER_IDS.disused, CABLE_LAYER_IDS.active]) {
      if (map.getLayer(id)) map.removeLayer(id);
    }
    if (map.getSource(CABLE_SOURCE_ID)) map.removeSource(CABLE_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** Status line for the layers panel, from the file's own counts. */
export function cableStatusNote(doc: { count?: number; by_type?: Record<string, { segments: number }>; osm_base?: string | null; retrieved_date?: string } | null): string {
  const bt = doc?.by_type;
  const power = bt?.power?.segments;
  const untagged = bt?.untagged?.segments;
  const counts = [power ? `${power.toLocaleString("en-US")} power` : null, untagged ? `${untagged.toLocaleString("en-US")} type not tagged` : null]
    .filter(Boolean).join(", ");
  // data age (RENDERING & MOTION LAW V): the OSM snapshot the file was built from
  const asOf = (doc?.osm_base || doc?.retrieved_date || "").slice(0, 10);
  return `OpenStreetMap (ODbL)${asOf ? `, as of ${asOf}` : ""}: colour = the cable's tagged type${counts ? ` (${counts})` : ""}. Coverage skewed to Europe / NE Atlantic.`;
}
