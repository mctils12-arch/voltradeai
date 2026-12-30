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

import { notPublishedRow } from "./cardText.ts";
import { fmtKm, type UnitSystem, getUnits, KM_PER_MI, KM_PER_NM, splitUnit } from "./units.ts";
import { faultsForCable, faultFactRows, removeFaultLayer, type ReportedFault } from "./cableFaults.ts";
import { densifyFeatureCollection, type DensifyStats } from "../../../shared/geodesic.ts";
import { dropShapes, LeanShapes, lineShapes, SHAPES_LAYER, shapesSource } from "./leanShapes.ts";
import { CABLE_LINE_STYLE, lineWidthExpression } from "./lineHierarchy.ts";
import { SERVICE_COLOR, SERVICE_ORDER, type LineColorMode, type ServiceState } from "./serviceState.ts";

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
export const CABLE_ATTRIBUTION = "© OpenStreetMap contributors, ODbL · Wikidata (CC0) · Wikipedia infobox facts (CC BY-SA 4.0) · FCC (public domain)";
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
  inception_year?: number; opened_year?: number; demolished_year?: number; voltage_v?: number; power_mw?: number;
  design_gbps?: number; tg_id?: string;
  operators?: string[]; owners?: string[]; connects?: string[]; ends?: string[];
  /** Facts from the item's English Wikipedia article infobox (CC BY-SA; facts only,
   *  reached through the item's own sitelink; `revid` = the revision read). */
  wp?: { title: string; revid: number; owners?: string[]; landing?: { name: string; coord?: number[] }[];
    design_gbps?: number; length_km?: number; rfs_year?: number };
  /** FCC records (US public domain), joined by the build's exact-name rule. */
  fcc?: { name: string; report: string; join: string; region?: string; foreign_landing?: string[];
    available_gbps?: number | null; planned_gbps?: number | null; withheld?: boolean };
  /** Cables our OSM source lacks (submarine_cables_approx.json): how each drawn
   *  landing point was placed ("coord" = an infobox {{Coord}}, "place" = the
   *  linked place's Wikidata coordinates) and which reference listed the cable. */
  approx?: { placed: { name: string; how: string; place?: string }[]; reference?: string };
}
/** One cable of TeleGeography's 2022 open release (submarine_cables_extra.json
 *  `telegeography`; CC BY-NC-SA 3.0, NON-COMMERCIAL). n name, km length, ow
 *  owners, su suppliers, rfs ready-for-service, y RFS year, pl planned, lp
 *  landing-station ids, url the system's own website. */
export interface TgCable { n?: string; km?: number; ow?: string; su?: string; rfs?: string; y?: number; pl?: 1; lp?: string[]; url?: string }
/** [tg id, how it was joined: "wikidata P13628" | "geometry+name"] */
export type TgJoin = [string, string];
/** A cable planned in the 2022 release that a later public source reports on (client/public/cables/cable_status_updates.json,
 *  hand-compiled, keyed by the release's cable id). partial = only the part `note` names carries traffic. */
export interface CableStatusUpdate { id: string; state: "in" | "partial" | "planned" | "cancelled"; since?: string; expected?: number | string; note?: string; source: string; url: string; source_date?: string }
export interface CableExtraDoc {
  retrieved_date?: string;
  count?: number;
  report?: { km?: Record<string, number | string>; duplicates_removed?: Record<string, number | string>; landing_stations?: { count: number } };
  superseded?: { osm?: number[]; approx?: number[] };
  joins?: { osm?: Record<string, TgJoin>; group?: Record<string, TgJoin>; emodnet?: Record<string, TgJoin>; approx?: Record<string, TgJoin> };
  telegeography?: Record<string, TgCable>;
  /** [lon, lat, id, name, [tg cable ids], planned_only] */
  landing?: [number, number, string, string, string[], number][];
  features?: { type: "Feature"; properties: Record<string, unknown>; geometry: unknown }[];
}
export interface CableDoc {
  /** submarine_cables_extra.json (EMODnet routes, TeleGeography 2022 attributes and landing stations). */
  extra?: CableExtraDoc;
  /** Later news on cables planned in 2022, by TeleGeography id. */
  updates?: Record<string, CableStatusUpdate>;
  /** Publicly reported faults (lib/cableFaults.ts), joined to a cable by Wikidata id only. */
  faults?: ReportedFault[];
  /** Natural Earth country name -> ISO 3166-1 alpha-2, for the countries the file's ends reach. */
  country_iso?: Record<string, string>;
  systems?: CableSystem[];
  groups?: CableGroup[];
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
  return unit === "km" ? n : unit === "mi" ? n * KM_PER_MI : unit === "nmi" ? n * KM_PER_NM : n / 1000;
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
  /** Link-outs only, never copied data: each landing country's live connectivity
   *  pages (IODA, Cloudflare Radar), whose data is not licensed for our use. */
  links: { label: string; href: string }[];
  /** The compact card (≤4 chips, always visible): the owner's first questions,
   *  answered in short form; the full answers are in `facts` behind DETAILS. */
  stats: { label: string; value: string }[];
  facts: { label: string; value: string }[];
  sourceTag: string;
  sourceUrl: string;
}

/** A cable system of 2+ mapped sections (the build's `groups`). */
export interface CableGroup {
  sec: number; km: number; land: number; open: number; n?: string; cc?: string[]; rel?: number[]; wd?: string;
}

export const NOT_IN_SOURCES = "not in our sources";
/** What the end symbol means, said the same way on the map legend and the card. */
export const CABLE_END_LABEL = "Mapped section ends at sea; the cable continues (route not in our source)";
export const CABLE_END_ICON = "vt-cable-break";
export const CABLE_END_COLOR = "#e2e8f0";
// ── second and third sources (Mike, 2026-12-15): EMODnet actual routes and
// TeleGeography's 2022 open release, merged by scripts/submarine_cables_merge.py ──
export const CABLE_EXTRA_SOURCE_ID = "submarine-cables-extra";
export const CABLE_EXTRA_LAYER_IDS = {
  route: "submarine-cables-emodnet",
  routeDisused: "submarine-cables-emodnet-disused",
  routePlanned: "submarine-cables-emodnet-planned",
  schematic: "submarine-cables-schematic",
} as const;
/** Declared caps (RENDERING & MOTION LAW IV); equal the merge script's MAX_FEATURES / MAX_LANDING. */
export const CABLE_EXTRA_MAX_FEATURES = 6000;
export const CABLE_LANDING_MAX = 3000;
export const CABLE_EXTRA_ATTRIBUTION = "EMODnet Human Activities (CC BY 4.0) · TeleGeography Submarine Cable Map 2022 (CC BY-NC-SA 3.0)";
export const TG_SOURCE_WORDS = "TeleGeography 2022, non-commercial licence";
export const CABLE_SCHEMATIC_LABEL = "Approximate route (schematic): TeleGeography's 2022 drawing, shown only where no charted route exists";
export const CABLE_SCHEMATIC_NOTE =
  "Approximate route (schematic): TeleGeography drew this line by hand for its 2022 map; it is shown only where none of our charted sources (EMODnet, OpenStreetMap) has this stretch, and it is not a surveyed position.";
export const CABLE_SCHEMATIC_DASH = [4, 1.4, 0.6, 1.4];
export const CABLE_SCHEMATIC_OPACITY = 0.55;
export const CABLE_EMODNET_NOTE = "Charted route as delivered to EMODnet Human Activities by a national authority (European waters).";
export const CABLE_LANDING_SOURCE_ID = "submarine-cable-landings";
export const CABLE_LANDING_LAYER_ID = "submarine-cable-landings";
export const CABLE_LANDING_ICON = "vt-cable-landing";
export const CABLE_LANDING_COLOR = "#f8fafc";
export const CABLE_LANDING_PLANNED_COLOR = "#94a3b8";
export const CABLE_LANDING_LABEL = "Cable landing station (TeleGeography 2022)";
export const CABLE_LANDING_PLANNED_LABEL = "Landing station of planned cables only (TeleGeography 2022)";

/** The OSM file without the ways a better (EMODnet) line replaces, and the
 *  approximate file without the paths a TeleGeography line of the same cable
 *  (joined by Wikidata's TeleGeography ID) replaces: one line per cable. */
export function withoutSuperseded<T extends { features?: { properties: Record<string, unknown> }[]; open_ends?: unknown }>(
  doc: T | null | undefined, ids: number[] | undefined,
): T | null | undefined {
  if (!doc || !ids?.length || !Array.isArray(doc.features)) return doc;
  const drop = new Set(ids.map(Number));
  const out = { ...doc, features: doc.features.filter((f) => !drop.has(Number(f.properties?.id))) } as T;
  if (Array.isArray(doc.open_ends)) {
    (out as { open_ends?: unknown }).open_ends = (doc.open_ends as unknown[]).filter((r) => !(Array.isArray(r) && drop.has(Number(r[2]))));
  }
  return out;
}

/** The landing stations as a point collection for the symbol layer (capped). */
export function cableLandingPoints(extra: CableExtraDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = Array.isArray(extra?.landing) ? extra!.landing!.slice(0, CABLE_LANDING_MAX) : [];
  const features = rows.filter((r) => Array.isArray(r) && Number.isFinite(Number(r[0])) && Number.isFinite(Number(r[1])))
    .map((r) => ({ type: "Feature", properties: { lid: String(r[2]), pl: r[5] ? 1 : 0 }, geometry: { type: "Point", coordinates: [Number(r[0]), Number(r[1])] } }));
  return { type: "FeatureCollection", features };
}

/** The TeleGeography record joined to a line, and how: the schematic line's own
 *  `tg`, else the join tables (by OSM way, OSM system group, EMODnet route,
 *  approximate path). Never by name alone (scripts/submarine_cables_merge.py). */
export function tgFor(p: CableProps, extra: CableExtraDoc | null | undefined): { id: string; rec: TgCable; basis: string } | null {
  const cat = extra?.telegeography;
  if (!cat) return null;
  const own = str(p.tg);
  if (own && cat[own]) return { id: own, rec: cat[own], basis: "schematic" };
  const j = extra?.joins;
  const id = str(p.id);
  const g = str(p.g);
  const hit: TgJoin | undefined = (p.source === "emodnet" ? j?.emodnet?.[id || ""] : p.confidence === "approximate" ? j?.approx?.[id || ""] : j?.osm?.[id || ""])
    || (g != null && p.source !== "emodnet" ? j?.group?.[g] : undefined);
  return hit && cat[hit[0]] ? { id: hit[0], rec: cat[hit[0]], basis: hit[1] } : null;
}

export const TG_JOIN_WORDS: Readonly<Record<string, string>> = {
  "wikidata P13628": "the Wikidata item's TeleGeography ID",
  "geometry+name": "route overlap plus the same cable name",
};

/** The landing-station card. */
export function landingDetail(lid: string, extra: CableExtraDoc | null | undefined): CableCard | null {
  const row = extra?.landing?.find((r) => r[2] === lid);
  if (!row) return null;
  const cat = extra?.telegeography || {};
  const cables = (row[4] || []).map((c) => ({ c, rec: cat[c] })).filter((x) => x.rec);
  const facts: { label: string; value: string }[] = [];
  const live = cables.filter((x) => !x.rec.pl), planned = cables.filter((x) => x.rec.pl);
  const nm = (x: { rec: TgCable }) => `${x.rec.n || "unnamed"}${x.rec.y ? ` (${x.rec.y})` : ""}`;
  if (live.length) facts.push({ label: "Cables landing here", value: live.map(nm).join("; ") });
  if (planned.length) facts.push({ label: "Planned cables", value: planned.map(nm).join("; ") });
  facts.push({ label: "Position", value: `${row[1].toFixed(3)}, ${row[0].toFixed(3)} (TeleGeography's placement of the station, not a survey)` });
  facts.push({ label: "As of", value: "TeleGeography's last open release, late 2022: newer cables are not listed" });
  return {
    title: row[3],
    subtitle: row[5] ? "Cable landing station · planned cables only" : "Cable landing station",
    body: `Landing station and cable list from ${TG_SOURCE_WORDS} (CC BY-NC-SA 3.0, non-commercial use; the last data TeleGeography released openly).`,
    stats: [{ label: "Cables", value: String(cables.length) }],
    facts, links: [], sourceTag: "TELEGEOGRAPHY 2022 · NC",
    sourceUrl: "https://github.com/stevesong/open_undersea_cable_map",
  };
}

/** Said on every approximate cable (map legend and card). */
export const CABLE_APPROX_LABEL = "Approximate path: great-circle legs between published landing points, not a surveyed route";
export const CABLE_APPROX_NOTE =
  "Our map source does not chart this cable. The dashed line joins its published landing points in the order the source lists them, along straight great-circle legs. It is not the cable's real route.";
export const CABLE_APPROX_DASH = [3, 2.2];
export const CABLE_APPROX_SOURCE_ID = "submarine-cables-approx";
export const CABLE_APPROX_LAYER_ID = "submarine-cables-approx";
/** The FCC report every capacity value comes from (a US government work, public domain). */
export const FCC_CAPACITY_SOURCE = "FCC DA 25-1072, released 17 Dec 2025";
export const CAPACITY_WITHHELD = `reported to the FCC, withheld at the filer's request (${FCC_CAPACITY_SOURCE})`;
/** How many landing countries get link-outs (the card stays compact). */
export const LINK_COUNTRIES_MAX = 4;
export const CABLE_TRAFFIC_NOTE = "Not public: no source publishes live traffic on any submarine cable.";
/** The audit of 2026-12-08 (research/experiments.md): every open-water end whose
 *  way names a source cites a coastal chart or notice, and the line stops where
 *  that chart's coverage stops. Said in plain words on every such section. */
export const CABLE_WHY_IT_STOPS =
  "This line was drawn from a public nautical chart or notice and stops where that chart stops. The cable itself continues; we do not know its route beyond this point, so nothing is drawn past it.";
/** The world total, quoted with its source and used only as a quoted number
 *  (TeleGeography's data is not licensed to us; the build script cites the same figure). */
export const WORLD_CABLE_KM = 1_500_000;
export const WORLD_CABLE_KM_SOURCE = "TeleGeography's public headline figure, early 2026";
const TELECOM_TYPES: readonly CableType[] = ["fibre", "telephone", "telecom"];

/** Design capacity in Gbit/s -> "12.8 Tbit/s" | "280 Mbit/s". */
export function fmtDesignCapacity(gbps: number | null | undefined): string | null {
  if (gbps == null || !(gbps > 0)) return null;
  if (gbps >= 1000) return `${(gbps / 1000).toLocaleString("en-US", { maximumFractionDigits: 1 })} Tbit/s`;
  if (gbps >= 1) return `${gbps.toLocaleString("en-US", { maximumFractionDigits: 1 })} Gbit/s`;
  return `${(gbps * 1000).toLocaleString("en-US", { maximumFractionDigits: 0 })} Mbit/s`;
}

const STRUCTURE_WORDS: Readonly<Record<string, string>> = {
  generator: "a wind turbine or generator", substation: "an offshore substation", transformer: "an offshore substation",
  converter: "a converter station", plant: "a power plant", tower: "a power tower", pole: "a power pole",
  terminal: "a line terminal", portal: "a line portal", switch: "a switch", offshore_platform: "an offshore platform",
  pumping_rig: "a pumping rig", platform: "a platform", petroleum_well: "a well", lighthouse: "a lighthouse",
  light_vessel: "a light vessel", mooring: "a mooring", pile: "a pile",
};

/** MapLibre hands array properties back as JSON strings. */
function arr(v: unknown): string[] {
  if (Array.isArray(v)) return v.map(String);
  if (typeof v === "string" && v.startsWith("[")) { try { const a = JSON.parse(v); return Array.isArray(a) ? a.map(String) : []; } catch { return []; } }
  return typeof v === "string" && v ? [v] : [];
}
const num = (v: unknown): number | null => { const n = Number(v); return v != null && v !== "" && Number.isFinite(n) ? n : null; };

/** Wikipedia tag "en:Title" -> article URL (linked, never copied: CC BY-SA). */
export function wikipediaUrl(tag: unknown): string | null {
  const m = str(tag)?.match(/^([a-z][a-z-]{1,11}):(.+)$/);
  return m ? `https://${m[1]}.wikipedia.org/wiki/${encodeURIComponent(m[2].trim().replace(/ /g, "_"))}` : null;
}

/** A chip value is at most CHIP_MAX_CHARS characters: the chip row is four
 *  ~70 px cells at every width (measured by the cables battery, 2026-12-08), so a
 *  name never fits; names live in DETAILS, chips carry counts, years and lengths. */
export const CHIP_MAX_CHARS = 7;

/** A length short enough for a chip (at most CHIP_MAX_CHARS): "454 mi", "1.2k km", "12k mi", "3.3 km". */
export function chipLength(km: number, units: UnitSystem = getUnits()): string {
  const f = fmtKm(km, km < 10 ? 1 : 0, units);
  const { num, unit } = splitUnit(f);
  const n = Number(num.replace(/,/g, ""));
  if (!unit || !Number.isFinite(n) || n < 999.5) return f;
  const k = n / 1000;
  return `${k < 9.95 ? k.toFixed(1) : Math.round(k)}k ${unit}`;
}

// ── in service, out of service, planned, or not stated ─────────────────────
/** The year of TeleGeography's open release: what it lists as laid was in service then. */
export const TG_RELEASE_YEAR = 2022;
const FCC_CAPACITY_DATE = "31 Dec 2024";

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
/** "2024-06" -> "June 2024"; a bare year stays a year. */
const monthYear = (d: string): string => {
  const m = d.match(/^(\d{4})-(\d{2})/), name = m && MONTHS[Number(m[2]) - 1];
  return m && name ? `${name} ${m[1]}` : d;
};

/** One cable's service state and the words the card shows, naming the source and its date. First rule that applies:
 *   1. the drawn line's own lifecycle field (disused / planned);
 *   2. a stated retirement year that has passed (OSM end date, Wikidata);
 *   3. a later public source on a cable planned in 2022 (cable_status_updates.json);
 *      then lit capacity reported to the FCC for 31 Dec 2024;
 *   4. a stated in-service year after TeleGeography's release (Wikidata, Wikipedia, OSM);
 *   5. TeleGeography's late-2022 list: laid -> in service then; planned -> planned only while its date is still ahead.
 *  A start year alone never reads as "in service": the card then says when it started and that nothing says it still runs. */
export function cableService(p: CableProps, doc: CableDoc | null | undefined, thisYear: number = new Date().getUTCFullYear()): { state: ServiceState; words: string; about?: string; url?: string } {
  const sysIdx = num(p.s), gIdx = num(p.g);
  const sys = sysIdx != null ? doc?.systems?.[sysIdx] : undefined;
  const grp = gIdx != null && p.source !== "emodnet" ? doc?.groups?.[gIdx] : undefined;
  const qid = str(p.wd) || sys?.wikidata || grp?.wd || null;
  const wd = qid ? doc?.wikidata?.[qid] : undefined;
  const tgj = tgFor(p, doc?.extra), tg = tgj?.rec;
  const upd = tgj ? doc?.updates?.[tgj.id] : undefined;
  const emod = p.source === "emodnet", schematic = p.source === "telegeography";
  const from = emod ? `the EMODnet record's status` : "OSM lifecycle tag";
  const started: [number, string][] = ([[yearOf(p.sd) || yearOf(sys?.start_date), "OpenStreetMap"], [emod ? p.year : null, "EMODnet"],
    [wd?.service_year || wd?.opened_year, "Wikidata"], [wd?.wp?.rfs_year, "Wikipedia"]] as [unknown, string][])
    .filter(([y]) => num(y) != null).map(([y, src]) => [Number(y), src]);

  if (!schematic && p.st === "disused") return { state: "out", words: `Disused, out of service (${from})` };
  const wdEnd = wd?.retired_year || wd?.demolished_year;
  const end = num(yearOf(p.ed)) ?? wdEnd ?? null;
  if (end != null && end <= thisYear) return { state: "out", words: `Retired in ${end} (${yearOf(p.ed) ? "OpenStreetMap" : "Wikidata"})` };
  if (upd) {
    // the row stays short (who says so, and when); the note and the page's full name go in their own row
    const w = (a: string) => `${a} (${upd.source.split(": ")[0]}${upd.source_date ? `, ${upd.source_date}` : ""})`;
    const about = [upd.note ? `${upd.note.replace(/\.$/, "")}.` : "", `Source: ${upd.source}.`].filter(Boolean).join(" ");
    if (upd.state === "in") return { state: "in", words: w(`In service${upd.since ? ` since ${monthYear(upd.since)}` : ""}`), about, url: upd.url };
    if (upd.state === "partial") return { state: "in", words: w(`Partly in service${upd.since ? ` since ${monthYear(upd.since)}` : ""}`), about, url: upd.url };
    if (upd.state === "cancelled") return { state: "out", words: w("Withdrawn before it was built"), about, url: upd.url };
    return { state: "planned", words: w(`Planned or being built${upd.expected ? `, expected ${upd.expected}` : ""}`), about, url: upd.url };
  }
  if (wd?.fcc?.available_gbps != null && wd.fcc.available_gbps > 0) return { state: "in", words: `In service on ${FCC_CAPACITY_DATE} (lit capacity reported to the FCC)` };
  const recent = started.find(([y]) => y > TG_RELEASE_YEAR && y <= thisYear);
  if (recent) return { state: "in", words: `In service since ${recent[0]} (${recent[1]})` };
  if (!schematic && p.st === "planned") return { state: "planned", words: `Planned or being built (${from})` };
  if (tg) {
    if (!tg.pl) return { state: "in", words: `In service in late ${TG_RELEASE_YEAR} (TeleGeography; no newer source held)` };
    if (tg.y != null && tg.y > thisYear) return { state: "planned", words: `Planned for ${tg.y} (TeleGeography, late ${TG_RELEASE_YEAR})` };
    return { state: "unstated", words: `Not stated: in late ${TG_RELEASE_YEAR} it was planned${tg.y != null ? ` for ${tg.y}` : ""} (TeleGeography), and no source we hold says whether it was built` };
  }
  if (started.length) return { state: "unstated", words: `Not stated: it started in ${started[0][0]} (${started[0][1]}), and no source we hold says whether it still runs` };
  return { state: "unstated", words: NOT_IN_SOURCES };
}

/** Write each line's service state (`sv`) once per load, so the map's colour and the card read the same function. */
export function stampCableService(fc: { features?: { properties: Record<string, unknown> }[] } | null | undefined, doc: CableDoc, thisYear?: number): Record<ServiceState, number> {
  const n: Record<ServiceState, number> = { in: 0, out: 0, planned: 0, unstated: 0 };
  for (const f of fc?.features || []) {
    const sv = cableService(f.properties as CableProps, doc, thisYear).state;
    f.properties.sv = sv;
    n[sv]++;
  }
  return n;
}

export function cableServiceColorExpression(): unknown[] {
  return ["match", ["get", "sv"], ...SERVICE_ORDER.filter((s) => s !== "unstated").flatMap((s) => [s, SERVICE_COLOR[s]]), SERVICE_COLOR.unstated];
}

/** Recolour the drawn cables in place (no refetch, no layer rebuild). */
export function applyCableColorMode(map: { getLayer(id: string): unknown; setPaintProperty(id: string, k: string, v: unknown): void }, mode: LineColorMode): void {
  const color = mode === "service" ? cableServiceColorExpression() : cableColorExpression();
  for (const id of [...Object.values(CABLE_LAYER_IDS), CABLE_APPROX_LAYER_ID, ...Object.values(CABLE_EXTRA_LAYER_IDS)]) {
    if (map.getLayer(id)) map.setPaintProperty(id, "line-color", color);
  }
}

/** The click card for one cable section, describing its whole cable system
 *  where the build joined sections into one.
 *
 *  Compact card (owner 2026-12-08: "who owner them where they go … if they just
 *  randomly end"): up to four chips, always visible: Owners (how many are
 *  named), Since (ready-for-service year), Nations (how many countries its ends reach; "Countries" was cut by 2 px in the ~70 px chip cell),
 *  Length (whole system) or Mapped (our mapped length). A chip appears only when
 *  a source states its value; a card with no chip opens with DETAILS expanded.
 *  DETAILS lists the full answers in the owner's order of questions: what it is,
 *  who owns it, where it lands (every named landing point), when it entered
 *  service, its design capacity, what an open-water section end is; then the
 *  remaining facts. What no source we hold states is named in one last row,
 *  "Not published: owners, operator, …"; every other row appears only
 *  when the file has it. Each value names its source when that is not OSM. */
export function cableDetail(p: CableProps, doc: CableDoc | null | undefined, units: UnitSystem = getUnits()): CableCard {
  const t: CableType = isCableType(p.t) ? p.t : "untagged";
  const sysIdx = num(p.s);
  const sys: CableSystem | undefined = sysIdx != null && Number.isInteger(sysIdx) ? doc?.systems?.[sysIdx] : undefined;
  const gIdx = num(p.g);
  const grp: CableGroup | undefined = gIdx != null && Number.isInteger(gIdx) ? doc?.groups?.[gIdx] : undefined;
  const qid = str(p.wd) || sys?.wikidata || grp?.wd || null;
  const wd: CableWikidata | undefined = qid ? doc?.wikidata?.[qid] : undefined;
  const status = p.st === "disused" || p.st === "planned" ? (p.st as CableStatus) : null;
  const telecom = TELECOM_TYPES.includes(t);
  const approx = p.confidence === "approximate";
  const emod = p.source === "emodnet";
  const schematic = p.source === "telegeography";
  const tgj = tgFor(p, doc?.extra);
  const tg = tgj?.rec;
  const TGW = `(${TG_SOURCE_WORDS})`;

  const segName = str(p.n) || (emod ? str(p.on) : null);
  const sysName = grp?.n || sys?.name || wd?.label || (schematic ? tg?.n : null) || null;
  const title = sysName || segName || CABLE_TYPE_LABEL[t];

  const facts: { label: string; value: string }[] = [];
  const missing: string[] = [];
  const add = (label: string, value: string | null | undefined) => {
    if (value === NOT_IN_SOURCES) missing.push(label.toLowerCase()); else if (value) facts.push({ label, value });
  };

  // 1. what it is
  const basis = str(p.tb);
  add("Type", CABLE_TYPE_LABEL[t]);
  if (basis) add("Type from", TYPE_BASIS_WORDS[basis] || `the OpenStreetMap label ${basis}`);
  if (emod) add("Type from", `the ${str(p.org) || "originator"} record's own fields (EMODnet layer ${str(p.lyr)})`);
  if (schematic) add("Type from", "TeleGeography maps telecom cables only; the medium is not stated");
  if (segName && segName !== title) add("This section", segName);
  const service = cableService(p, doc);
  add("Status", service.words);
  add("About its status", service.about);
  add("Reference", str(p.ref) || sys?.ref || null);
  if (approx) add("Route", CABLE_APPROX_NOTE);
  if (schematic) add("Route", CABLE_SCHEMATIC_NOTE);
  if (emod) add("Route", CABLE_EMODNET_NOTE);
  if (emod) add("Data originator", `${str(p.org)} via EMODnet Human Activities`);
  if (tg && tgj && !schematic) add("TeleGeography record", `${tg.n || tgj.id}, matched by ${TG_JOIN_WORDS[tgj.basis] || tgj.basis}`);

  // 2. who owns it
  const owner = str(p.ow) || sys?.owner || (emod ? str(p.owner) : null) || null;
  const owners = owner ? owner.split(";").map((s) => s.trim()) : [...(wd?.owners || wd?.wp?.owners || [])];
  const tgOwners = tg?.ow ? tg.ow.split(",").map((x) => x.trim()).filter(Boolean) : [];
  add("Owners", (owner ? `${owner}${emod ? " (EMODnet)" : ""}` : null) || (wd?.owners ? `${list(wd.owners)} (Wikidata)`
    : wd?.wp?.owners ? `${list(wd.wp.owners)} (Wikipedia)` : tg?.ow ? `${tg.ow} ${TGW}` : NOT_IN_SOURCES));
  if (!owner && !wd?.owners && !wd?.wp?.owners) owners.push(...tgOwners);
  if (tg?.su) add("Supplier", `${tg.su} ${TGW}`);
  const op = str(p.op) || sys?.operator || (emod ? str(p.operator) : null) || null;
  add("Operator", op ? `${op}${!str(p.op) && !sys?.operator ? " (EMODnet)" : ""}` : wd?.operators ? `${list(wd.operators)} (Wikidata)` : NOT_IN_SOURCES);

  // 3. where it lands: every named landing point, then the countries its mapped ends reach
  const osmEnds = [sys?.from, sys?.to].filter((x): x is string => !!x);
  const wdEnds = [...(wd?.connects || []), ...(wd?.ends || [])];
  const wpEnds = (wd?.wp?.landing || []).map((x) => x.name).filter(Boolean);
  const landing = osmEnds.length === 2 ? `${osmEnds[0]} to ${osmEnds[1]} (OSM)` : wdEnds.length ? `${list(wdEnds)} (Wikidata)`
    : wpEnds.length ? `${wpEnds.join("; ")} (Wikipedia)` : null;
  const lpNames = (tg?.lp || []).map((id) => doc?.extra?.landing?.find((r) => r[2] === id)?.[3] || id);
  add("Landing points", landing || (lpNames.length ? `${lpNames.join("; ")} ${TGW}` : NOT_IN_SOURCES));
  if (approx && wd?.approx?.placed?.length) {
    const how = new Set(wd.approx.placed.map((x) => x.how));
    add("Drawn through", `${wd.approx.placed.map((x) => x.name).join("; ")} (${[
      how.has("coord") ? "coordinates stated in the Wikipedia infobox" : null,
      how.has("place") ? "each town's Wikidata coordinates, not the landing station's" : null].filter(Boolean).join("; ")})`);
  }
  if (wd?.fcc?.foreign_landing?.length) add("US cable, lands abroad in", `${wd.fcc.foreign_landing.join(", ")} (${wd.fcc.report}; matched by name)`);
  const reach = grp?.cc?.length ? grp.cc : arr(p.lc);
  if (reach.length) add("Mapped ends reach land in", `${reach.join(", ")} (Natural Earth coastlines)`);

  // 4. when it entered service
  const osmStart = yearOf(p.sd) || yearOf(sys?.start_date);
  const wdStart = wd?.service_year || wd?.opened_year;
  const wpStart = wd?.wp?.rfs_year;
  const emodYear = emod && p.year != null ? String(p.year) : null;
  add("Ready for service", osmStart || (emodYear ? `${emodYear} (EMODnet)` : null) || (wdStart ? `${wdStart} (Wikidata)` : wpStart ? `${wpStart} (Wikipedia)`
    : tg?.rfs || tg?.y ? `${tg.rfs || tg.y} ${TGW}` : NOT_IN_SOURCES));
  if (!osmStart && !wdStart && !wpStart && wd?.inception_year) add("Inception", `${wd.inception_year} (Wikidata)`);
  const retired = yearOf(p.ed) || ((wd?.retired_year || wd?.demolished_year) ? `${wd.retired_year || wd.demolished_year} (Wikidata)` : null);
  add("Retired", retired);

  // 5. design capacity (telecom) / rating (power); traffic is never published
  if (telecom) {
    add("Design capacity", fmtDesignCapacity(wd?.design_gbps) ? `${fmtDesignCapacity(wd?.design_gbps)} (Wikidata; design capacity, not traffic)`
      : fmtDesignCapacity(wd?.wp?.design_gbps) ? `${fmtDesignCapacity(wd?.wp?.design_gbps)} (Wikipedia; design capacity, not traffic)` : NOT_IN_SOURCES);
    add("Traffic", CABLE_TRAFFIC_NOTE);
    const f = wd?.fcc;
    if (f && (f.available_gbps != null || f.withheld)) {
      add("Lit capacity (FCC)", f.available_gbps != null
        ? `${fmtDesignCapacity(f.available_gbps) || "0 Gbit/s"} available capacity reported to the FCC at 31 Dec 2024 (lit capacity, not traffic; ${FCC_CAPACITY_SOURCE})`
        : CAPACITY_WITHHELD);
      if (f.planned_gbps != null) add("Planned capacity (FCC)", `${fmtDesignCapacity(f.planned_gbps) || "0 Gbit/s"} planned for 31 Dec 2026 (${FCC_CAPACITY_SOURCE})`);
    }
  }
  const volt = fmtVoltageTag(p.v) || fmtVoltageTag(sys?.voltage) || (emod && num(p.kv) ? `${num(p.kv)} kV (EMODnet)` : null)
    || (wd?.voltage_v ? `${fmtVoltageTag(wd.voltage_v)} (Wikidata)` : null);
  // a multi-circuit relation lists one value per circuit ("250 MW;250 MW;440 MW"): shown as a list, not summed
  const rating = sys?.rating ? sys.rating.split(";").map((s) => s.trim()).filter(Boolean).join(" / ") : null;
  const ratingVal = rating || (wd?.power_mw ? `${wd.power_mw.toLocaleString("en-US")} MW (Wikidata)` : null);
  if (t === "power") add("Rating (design)", ratingVal || NOT_IN_SOURCES);
  else add("Rating", ratingVal);
  add("Voltage", volt);

  // 6. what an open-water end is
  const oe = num(p.oe) || 0;
  const groupOpen = grp?.open || 0;
  if (oe > 0) add("Where the map stops", `${oe === 1 ? "One end stops" : "Both ends stop"} where the source stops charting; the cable continues, its route is not in our source.`);
  else if (groupOpen > 0) add("Where the map stops", `${groupOpen} end${groupOpen === 1 ? "" : "s"} of this system's mapped sections stop at sea: the cable continues there, route not in our source.`);
  if (oe > 0) {
    add("Why it stops here", CABLE_WHY_IT_STOPS);
    const src = str(p.src);
    add("Drawn from", src ? `${src} (as named in OpenStreetMap)` : "not named in OpenStreetMap");
  }
  for (const r of faultFactRows(faultsForCable(qid, { faults: doc?.faults || [], markers: { type: "FeatureCollection", features: [] } }))) add(r.label, r.value);
  const se = arr(p.se).map((w) => STRUCTURE_WORDS[w] || w);
  if (se.length) add("Ends at", `${list(se)} at sea (OSM)`);

  // the rest
  const segKm = num(p.km);
  if (approx) { if (segKm != null) add("Approximate path length", `${fmtKm(segKm, 0, units)} (straight legs; the real cable is longer)`); }
  else if (schematic) { if (segKm != null) add("This schematic piece", `${fmtKm(segKm, 0, units)} as drawn (not a surveyed length)`); }
  else if (emod) { if (segKm != null) add("Charted route length", `${fmtKm(segKm, segKm < 10 ? 1 : 0, units)} (EMODnet)`); }
  else if (grp) add("Mapped in our source", `${grp.sec} sections, ${fmtKm(grp.km, 0, units)} (OSM)`);
  else if (segKm != null) add("Mapped in our source", `1 section, ${fmtKm(segKm, segKm < 10 ? 1 : 0, units)} (OSM)`);
  add("Length", wd?.length_km ? `${fmtKm(wd.length_km, 0, units)} (Wikidata, whole system)`
    : wd?.wp?.length_km ? `${fmtKm(wd.wp.length_km, 0, units)} (Wikipedia, whole system)`
    : tg?.km ? `${fmtKm(tg.km, 0, units)} (${TG_SOURCE_WORDS}, whole system)` : NOT_IN_SOURCES);
  const segLen = parseOsmLengthKm(p.len);
  if (segLen != null) add("Length (OpenStreetMap)", fmtKm(segLen, segLen < 10 ? 1 : 0, units));
  add("Capacity (OpenStreetMap)", str(p.cap));
  add("Circuits", str(p.ci) || sys?.circuits || null);
  add("Cables", str(p.cb));
  if (qid && wd) add("Wikidata", qid);
  const none = notPublishedRow(missing);
  if (none) facts.push(none);
  const replaced = emod ? arr(p.osm) : [];
  if (replaced.length) add("Replaces", `${replaced.length} OpenStreetMap line${replaced.length === 1 ? "" : "s"} of the same route (${replaced.slice(0, 4).join(", ")}${replaced.length > 4 ? ", …" : ""}): EMODnet's charted route is drawn instead, so the cable is drawn once`);

  // compact chips: short answers to the first questions (full answers in DETAILS)
  const mappedKm = grp ? grp.km : segKm;
  const year = osmStart || emodYear || (wdStart ? String(wdStart) : null) || (wpStart ? String(wpStart) : null) || (tg?.y ? String(tg.y) : null);
  const stats: { label: string; value: string }[] = [];
  const ownerN = new Set(owners.filter(Boolean)).size;
  if (ownerN) stats.push({ label: "Owners", value: String(ownerN) });
  if (year) stats.push({ label: "Since", value: year });
  if (reach.length) stats.push({ label: "Nations", value: String(reach.length) });
  const sysKm = wd?.length_km || wd?.wp?.length_km || tg?.km;
  if (sysKm) stats.push({ label: "Length", value: chipLength(sysKm, units) });
  else if (mappedKm != null && !approx && !schematic) stats.push({ label: "Mapped", value: chipLength(mappedKm, units) });

  const id = str(p.id);
  const sourceUrl = schematic ? "https://github.com/stevesong/open_undersea_cable_map"
    : emod ? "https://emodnet.ec.europa.eu/en/human-activities"
    : approx && qid ? `https://www.wikidata.org/wiki/${qid}`
    : id ? `https://www.openstreetmap.org/way/${id}` : "https://www.openstreetmap.org/copyright";
  const subtitle = [CABLE_TYPE_SHORT[t], approx ? "approximate path" : null, schematic ? "approximate route (schematic)" : null, emod ? "charted route (EMODnet)" : null,
    service.state === "in" ? (/^Partly/.test(service.words) ? "partly in service" : "in service") : service.state === "out" ? (status === "disused" ? "disused" : "out of service") : service.state === "planned" ? "planned" : null,
    oe > 0 ? "mapped section ends at sea" : null].filter(Boolean).join(" · ");
  const wp = wikipediaUrl(p.wp) || wikipediaUrl(sys?.wikipedia);
  // live connectivity of the landing countries: link-outs only (IODA and Cloudflare Radar data are not
  // licensed for our use; research/wishlist.md 2026-12-08), never shown as this cable's traffic
  const links: { label: string; href: string }[] = [];
  if (service.url) links.push({ label: "Source for its status", href: service.url });
  if (telecom) {
    for (const c of reach.slice(0, LINK_COUNTRIES_MAX)) {
      const iso = doc?.country_iso?.[c];
      if (!iso || !/^[A-Z]{2}$/.test(iso)) continue;
      links.push({ label: `${c}: connectivity (IODA)`, href: `https://ioda.inetintel.cc.gatech.edu/country/${iso}` });
      links.push({ label: `${c}: traffic (Cloudflare Radar)`, href: `https://radar.cloudflare.com/${iso.toLowerCase()}` });
    }
  }
  const body = [
    sys ? `This cable in OpenStreetMap: https://www.openstreetmap.org/relation/${sys.rel}` : null,
    qid && wd ? `Wikidata item: https://www.wikidata.org/wiki/${qid}` : null,
    wp ? `Wikipedia article (linked, not copied; CC BY-SA): ${wp}` : null,
    wd?.tg_id ? `TeleGeography's page for this system (a link only; their data is licensed and not used here): https://www.submarinecablemap.com/submarine-cable/${wd.tg_id}` : null,
    links.length ? "The country links open each landing country's live internet connectivity on IODA and Cloudflare Radar: a country can be served by many cables, so those pages are context, never this cable's traffic." : null,
    tg?.url ? `The system's own website (from TeleGeography's record): ${tg.url}` : null,
    approx || emod || schematic ? null : CABLE_COVERAGE_NOTE,
    tg ? `Facts marked TeleGeography come from TeleGeography's last open data release (late 2022, CC BY-NC-SA 3.0, non-commercial use).` : null,
    emod ? `Route © EMODnet Human Activities (CC BY 4.0), data originator ${str(p.org)}.` : schematic ? null :
    approx ? `Facts from Wikidata (CC0)${wd?.wp ? ` and the Wikipedia article "${wd.wp.title}" (revision ${wd.wp.revid}, CC BY-SA 4.0)` : ""}; not charted in OpenStreetMap.` :
    `© OpenStreetMap contributors (ODbL)${wd ? "; facts marked Wikidata from Wikidata (CC0)" : ""}${wd?.wp ? `; facts marked Wikipedia from the article "${wd.wp.title}" (revision ${wd.wp.revid}, CC BY-SA 4.0)` : ""}${wd?.fcc ? "; facts marked FCC from US government records (public domain)" : ""}${reach.length ? "; coastlines Natural Earth (public domain)" : ""}.`,
  ].filter(Boolean).join("\n\n");
  const base = schematic ? "TELEGEOGRAPHY 2022 · SCHEMATIC" : emod ? "EMODNET"
    : approx ? (wd?.wp ? "WIKIDATA · WIKIPEDIA · APPROX." : "WIKIDATA · APPROX.") : wd ? "OSM · WIKIDATA" : "OSM";
  const sourceTag = tg && !schematic ? `${base} · TELEGEOGRAPHY 2022 (NC)` : schematic ? `${base} · NC` : base;
  // what a reader asks first comes first; the rest keeps its order
  const FIRST = ["Type", "Status", "Owners", "Operator", "About its status"];
  const rank = (f: { label: string }) => { const i = FIRST.indexOf(f.label); return i < 0 ? FIRST.length : i; };
  facts.sort((a, b) => rank(a) - rank(b));
  return { title, subtitle, body, stats, facts, links, sourceTag, sourceUrl };
}

/** The open-water section ends as a point collection for the symbol layer
 *  (`b` = the bearing the cable leaves the mapped section on). */
export function cableEndPoints(doc: { open_ends?: unknown } | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = Array.isArray(doc?.open_ends) ? (doc!.open_ends as unknown[]) : [];
  const features = rows.filter((r): r is number[] => Array.isArray(r) && r.length >= 4 && r.every((x) => Number.isFinite(Number(x))))
    .map((r) => ({ type: "Feature", properties: { id: Number(r[2]), b: Number(r[3]) }, geometry: { type: "Point", coordinates: [Number(r[0]), Number(r[1])] } }));
  return { type: "FeatureCollection", features };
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
  // LINE HIERARCHY (lib/lineHierarchy.ts, 2026-12-16): power cables weighted by
  // their voltage tag, telecom one tier, other/untagged the lowest — never guessed.
  const width = lineWidthExpression(CABLE_LINE_STYLE);
  return {
    active: {
      id: CABLE_LAYER_IDS.active, type: "line", source: CABLE_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["!", ["has", "st"]],
      paint: { "line-color": color, "line-opacity": 0.85, "line-width": width },
    },
    disused: {
      id: CABLE_LAYER_IDS.disused, type: "line", source: CABLE_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["==", ["get", "st"], "disused"],
      paint: { "line-color": color, "line-opacity": 0.6, "line-width": 1, "line-dasharray": CABLE_STATUS_DASH.disused },
    },
    planned: {
      id: CABLE_LAYER_IDS.planned, type: "line", source: CABLE_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["==", ["get", "st"], "planned"],
      paint: { "line-color": color, "line-opacity": 0.8, "line-width": 1.4, "line-dasharray": CABLE_STATUS_DASH.planned },
    },
  };
}

export const CABLE_END_SOURCE_ID = "submarine-cable-ends";
export const CABLE_END_LAYER_ID = "submarine-cable-ends";

/** The open-water section-end symbol (SYMBOLS NOT DOTS: a registry SDF shape,
 *  rotated so its dots point the way the cable goes on). A symbol layer, so
 *  it draws above every line (lib/drapeOrder.ts keeps lines beneath symbols). */
export function cableEndLayerDef(): Record<string, unknown> {
  return {
    id: CABLE_END_LAYER_ID, type: "symbol", source: CABLE_END_SOURCE_ID,
    layout: {
      "icon-image": CABLE_END_ICON,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.32, 6, 0.45, 10, 0.6],
      "icon-rotate": ["-", ["get", "b"], 90],
      "icon-rotation-alignment": "map",
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
    },
    paint: { "icon-color": CABLE_END_COLOR, "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

/** The lines of one file as a map source: held once, in a helper, and cut into map tiles there (leanShapes.ts). */
const cableLines = (id: string, data: unknown, attribution: string) =>
  ({ ...shapesSource(id, new LeanShapes(lineShapes((data as { features?: [] } | null)?.features ?? []), false)), attribution });

export function addCableLayers(map: CableMap, data: unknown, beforeId?: string): void {
  if (!map.getSource(CABLE_SOURCE_ID)) {
    map.addSource(CABLE_SOURCE_ID, cableLines(CABLE_SOURCE_ID, data, CABLE_ATTRIBUTION));
  }
  const defs = cableLayerDefs();
  for (const k of ["active", "disused", "planned"] as const) {
    if (!map.getLayer(defs[k].id as string)) map.addLayer(defs[k], beforeId);
  }
  if (!map.getSource(CABLE_END_SOURCE_ID)) {
    map.addSource(CABLE_END_SOURCE_ID, { type: "geojson", data: cableEndPoints(data as { open_ends?: unknown }) });
  }
  if (!map.getLayer(CABLE_END_LAYER_ID)) map.addLayer(cableEndLayerDef());
}

/** The dashed approximate-path layer (its own source: submarine_cables_approx.json). */
export function cableApproxLayerDef(): Record<string, unknown> {
  return {
    id: CABLE_APPROX_LAYER_ID, type: "line", source: CABLE_APPROX_SOURCE_ID, "source-layer": SHAPES_LAYER,
    paint: { "line-color": cableColorExpression(), "line-opacity": 0.7, "line-width": 1.2, "line-dasharray": CABLE_APPROX_DASH },
  };
}

export function addCableApproxLayer(map: CableMap, data: unknown, beforeId?: string): void {
  if (!map.getSource(CABLE_APPROX_SOURCE_ID)) {
    map.addSource(CABLE_APPROX_SOURCE_ID, cableLines(CABLE_APPROX_SOURCE_ID, data, CABLE_APPROX_ATTRIBUTION));
  }
  if (!map.getLayer(CABLE_APPROX_LAYER_ID)) map.addLayer(cableApproxLayerDef(), beforeId);
}

export const CABLE_APPROX_ATTRIBUTION = "Wikidata (CC0) · Wikipedia infobox facts (CC BY-SA 4.0)";

/** EMODnet charted routes (solid / dashed / dotted by status, colour = type, as the
 *  OSM lines) and TeleGeography schematic routes (thin dash-dot, faded): one source. */
export function cableExtraLayerDefs(): Record<keyof typeof CABLE_EXTRA_LAYER_IDS, Record<string, unknown>> {
  const color = cableColorExpression();
  const width = lineWidthExpression(CABLE_LINE_STYLE);
  const emod = ["==", ["get", "source"], "emodnet"];
  return {
    route: { id: CABLE_EXTRA_LAYER_IDS.route, type: "line", source: CABLE_EXTRA_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["all", emod, ["!", ["has", "st"]]], paint: { "line-color": color, "line-opacity": 0.85, "line-width": width } },
    routeDisused: { id: CABLE_EXTRA_LAYER_IDS.routeDisused, type: "line", source: CABLE_EXTRA_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["all", emod, ["==", ["get", "st"], "disused"]],
      paint: { "line-color": color, "line-opacity": 0.6, "line-width": 1, "line-dasharray": CABLE_STATUS_DASH.disused } },
    routePlanned: { id: CABLE_EXTRA_LAYER_IDS.routePlanned, type: "line", source: CABLE_EXTRA_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["all", emod, ["==", ["get", "st"], "planned"]],
      paint: { "line-color": color, "line-opacity": 0.8, "line-width": 1.4, "line-dasharray": CABLE_STATUS_DASH.planned } },
    schematic: { id: CABLE_EXTRA_LAYER_IDS.schematic, type: "line", source: CABLE_EXTRA_SOURCE_ID, "source-layer": SHAPES_LAYER,
      filter: ["==", ["get", "source"], "telegeography"],
      paint: { "line-color": color, "line-opacity": CABLE_SCHEMATIC_OPACITY, "line-width": 1, "line-dasharray": CABLE_SCHEMATIC_DASH } },
  };
}

/** Landing stations (SYMBOLS NOT DOTS: a station glyph from the icon registry;
 *  pale = has a cable in service, slate = planned cables only). */
export function cableLandingLayerDef(): Record<string, unknown> {
  return {
    // from zoom 3 and small until zoomed in: 1,400 stations would otherwise blanket every coast at world scale
    id: CABLE_LANDING_LAYER_ID, type: "symbol", source: CABLE_LANDING_SOURCE_ID, minzoom: 3,
    layout: {
      "icon-image": CABLE_LANDING_ICON,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.18, 6, 0.34, 10, 0.55],
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
    },
    paint: { "icon-color": ["case", ["==", ["get", "pl"], 1], CABLE_LANDING_PLANNED_COLOR, CABLE_LANDING_COLOR],
      "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

/** Adds the extra lines (capped) and the landing stations. */
export function addCableExtraLayers(map: CableMap, extra: CableExtraDoc, beforeId?: string): void {
  const data = { type: "FeatureCollection", features: (extra.features || []).slice(0, CABLE_EXTRA_MAX_FEATURES) };
  if (!map.getSource(CABLE_EXTRA_SOURCE_ID)) map.addSource(CABLE_EXTRA_SOURCE_ID, cableLines(CABLE_EXTRA_SOURCE_ID, data, CABLE_EXTRA_ATTRIBUTION));
  const defs = cableExtraLayerDefs();
  for (const k of ["schematic", "route", "routeDisused", "routePlanned"] as const) {
    if (!map.getLayer(defs[k].id as string)) map.addLayer(defs[k], beforeId);
  }
  if (!map.getSource(CABLE_LANDING_SOURCE_ID)) map.addSource(CABLE_LANDING_SOURCE_ID, { type: "geojson", data: cableLandingPoints(extra) });
  if (!map.getLayer(CABLE_LANDING_LAYER_ID)) map.addLayer(cableLandingLayerDef());
}

/** Teardown on toggle-off: every layer, then the source. */
export function removeCableLayers(map: CableMap): boolean {
  // A map whose style is already torn down (page leaving) throws on getLayer:
  // nothing is left to remove then, which the false return says.
  try {
    for (const id of [CABLE_LANDING_LAYER_ID, ...Object.values(CABLE_EXTRA_LAYER_IDS), CABLE_END_LAYER_ID, CABLE_APPROX_LAYER_ID, CABLE_LAYER_IDS.planned, CABLE_LAYER_IDS.disused, CABLE_LAYER_IDS.active]) {
      if (map.getLayer(id)) map.removeLayer(id);
    }
    if (map.getSource(CABLE_LANDING_SOURCE_ID)) map.removeSource(CABLE_LANDING_SOURCE_ID);
    if (map.getSource(CABLE_EXTRA_SOURCE_ID)) map.removeSource(CABLE_EXTRA_SOURCE_ID);
    if (map.getSource(CABLE_APPROX_SOURCE_ID)) map.removeSource(CABLE_APPROX_SOURCE_ID);
    removeFaultLayer(map); // the reported-fault markers belong to this layer (lib/cableFaults.ts)
    if (map.getSource(CABLE_END_SOURCE_ID)) map.removeSource(CABLE_END_SOURCE_ID);
    if (map.getSource(CABLE_SOURCE_ID)) map.removeSource(CABLE_SOURCE_ID);
    for (const id of [CABLE_SOURCE_ID, CABLE_EXTRA_SOURCE_ID, CABLE_APPROX_SOURCE_ID]) dropShapes(id);
    return true;
  } catch {
    return false;
  }
}

/** A long round length ("235,000 km" | "146,000 mi"): fmtKm converts, then the
 *  number is rounded to the nearest thousand in the user's unit and grouped. */
export function fmtLongLength(km: number, units: UnitSystem = getUnits()): string {
  const { num, unit } = splitUnit(fmtKm(km, 0, units));
  const n = Number(num.replace(/,/g, ""));
  return Number.isFinite(n) && unit ? `${(Math.round(n / 1000) * 1000).toLocaleString("en-US")} ${unit}` : fmtKm(km, 0, units);
}

/** Status line for the layers panel, from the file's own counts. */
export function cableStatusNote(doc: { count?: number; by_type?: Record<string, { segments: number; km?: number }>; osm_base?: string | null; retrieved_date?: string; ends?: { open?: number }; approximate_cables?: number } | null, units: UnitSystem = getUnits()): string {
  const bt = doc?.by_type;
  const power = bt?.power?.segments;
  const untagged = bt?.untagged?.segments;
  const counts = [power ? `${power.toLocaleString("en-US")} power` : null, untagged ? `${untagged.toLocaleString("en-US")} type not tagged` : null]
    .filter(Boolean).join(", ");
  // data age (RENDERING & MOTION LAW V): the OSM snapshot the file was built from
  const asOf = (doc?.osm_base || doc?.retrieved_date || "").slice(0, 10);
  const open = doc?.ends?.open;
  const ends = open ? ` ${open.toLocaleString("en-US")} mapped sections stop at sea where the source stops charting (marked; the cables continue).` : "";
  // coverage honesty (audit 2026-12-08): how much telecom cable is mapped, against the quoted world figure
  const telKm = TELECOM_TYPES.reduce((s, t) => s + (bt?.[t]?.km || 0), 0);
  const share = telKm > 0 ? Math.round((telKm / WORLD_CABLE_KM) * 100) : 0;
  const cover = telKm > 0
    ? ` About ${fmtLongLength(telKm, units)} of telecom cable is mapped from public charts: a part of the world's network (about ${share}% of the over ${fmtLongLength(WORLD_CABLE_KM, units)} in service, ${WORLD_CABLE_KM_SOURCE}).`
    : "";
  const ap = doc?.approximate_cables;
  const approx = ap ? ` ${ap.toLocaleString("en-US")} more cable${ap === 1 ? "" : "s"} that our map source does not chart are drawn as approximate dashed paths between published landing points (Wikidata / Wikipedia).` : "";
  return `OpenStreetMap (ODbL)${asOf ? `, as of ${asOf}` : ""}: type from the cable's own tags${counts ? ` (${counts})` : ""}.${ends}${cover}${approx} Coverage skewed to Europe / NE Atlantic.`;
}

/** Status-line addition for the second and third sources, from the extra file's
 *  own report (data age per source: RENDERING & MOTION LAW V). */
export function cableExtraStatusNote(x: CableExtraDoc | null | undefined, units: UnitSystem = getUnits()): string {
  if (!x?.report) return "";
  const km = x.report.km || {};
  const dup = x.report.duplicates_removed || {};
  const n = (v: unknown) => (typeof v === "number" ? v : Number(v) || 0);
  const emodKm = n(km.after_emodnet), tgKm = n(km.after_telegeography_schematic);
  const lp = x.report.landing_stations?.count;
  const asOf = (x.retrieved_date || "").slice(0, 10);
  return ` EMODnet charted routes (European waters, read ${asOf || "at build"}): ${fmtLongLength(emodKm, units)}, replacing ${n(dup.osm_ways_replaced_by_emodnet).toLocaleString("en-US")} OSM ways of the same routes.`
    + ` TeleGeography's 2022 open release (non-commercial licence): schematic routes ${fmtLongLength(tgKm, units)} drawn only where no charted line exists`
    + `${lp ? `, ${lp.toLocaleString("en-US")} landing stations` : ""}, and owners / ready-for-service / landing points on matched cables.`;
}

// ── curved long lines (2026-12-16, owner: "like an airplane, you don't fly
// straight — curve the cable") ─────────────────────────────────────────────
// A cable's charted vertices can sit hundreds to thousands of km apart in open
// water (OSM ways, TeleGeography's hand-drawn 2022 lines, the approximate
// file). MapLibre draws the gap as a straight mercator (rhumb) line, which
// on the globe and on the flat map sags away from the shortest path on the
// sphere. Each loaded file is densified ONCE (shared/geodesic.ts): every
// source vertex is kept exactly and only gaps longer than CABLE_GC_MAX_SEG_KM
// get great-circle vertices. Nothing about the route is invented — the
// inserted points lie on the shortest path between two existing vertices,
// and schematic / approximate lines keep their own labelling.

/** gaps longer than this get great-circle vertices (rhumb vs great-circle
 *  offset of a 100 km piece is < 0.5 km even at 60° latitude). */
export const CABLE_GC_MAX_SEG_KM = 100;
/** Law IV: at most this many vertices are added per loaded cable file
 *  (measured 2026-12-16: OSM +1,104, TeleGeography/EMODnet +14,092,
 *  approximate +1,118 — well under). */
export const CABLE_GC_MAX_ADDED = 60_000;
export const CABLE_GC_NOTE =
  " Long gaps between charted points are drawn along the great circle (the shortest path on the globe) instead of a straight map line; no route detail is added.";

/** One loaded cable file with its long straight gaps curved along great
 *  circles. Returns the original object when there is nothing to densify. */
export function curveCableLines<T extends { features?: Array<{ geometry?: unknown }> }>(
  doc: T | null | undefined,
): { doc: T | null | undefined; stats: DensifyStats | null } {
  if (!doc || !Array.isArray(doc.features)) return { doc, stats: null };
  const out = densifyFeatureCollection(doc, { maxSegKm: CABLE_GC_MAX_SEG_KM, maxAddedVertices: CABLE_GC_MAX_ADDED });
  return { doc: out.doc, stats: out.stats };
}
