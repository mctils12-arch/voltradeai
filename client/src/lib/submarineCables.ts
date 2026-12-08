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

import { fmtKm, type UnitSystem, getUnits, KM_PER_MI, splitUnit } from "./units.ts";
import { faultsForCable, faultFactRows, removeFaultLayer, type ReportedFault } from "./cableFaults.ts";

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
export interface CableDoc {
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
/** Said on every approximate cable (map legend and card). */
export const CABLE_APPROX_LABEL = "Approximate path: straight lines between published landing points, not a surveyed route";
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
 *  remaining facts. The asked-for rows always show, reading "not in our
 *  sources" when no source we hold states them; every other row appears only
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

  const segName = str(p.n);
  const sysName = grp?.n || sys?.name || wd?.label || null;
  const title = sysName || segName || CABLE_TYPE_LABEL[t];

  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };

  // 1. what it is
  const basis = str(p.tb);
  add("Type", CABLE_TYPE_LABEL[t]);
  if (basis) add("Type from", TYPE_BASIS_WORDS[basis] || `OSM tag ${basis}`);
  if (segName && segName !== title) add("This section", segName);
  if (status) add("Status", CABLE_STATUS_LABEL[status]);
  add("Reference", str(p.ref) || sys?.ref || null);
  if (approx) add("Route", CABLE_APPROX_NOTE);

  // 2. who owns it
  const owner = str(p.ow) || sys?.owner || null;
  const owners = owner ? owner.split(";").map((s) => s.trim()) : (wd?.owners || wd?.wp?.owners || []);
  add("Owners", owner || (wd?.owners ? `${list(wd.owners)} (Wikidata)`
    : wd?.wp?.owners ? `${list(wd.wp.owners)} (Wikipedia)` : NOT_IN_SOURCES));
  const op = str(p.op) || sys?.operator || null;
  add("Operator", op || (wd?.operators ? `${list(wd.operators)} (Wikidata)` : null));

  // 3. where it lands: every named landing point, then the countries its mapped ends reach
  const osmEnds = [sys?.from, sys?.to].filter((x): x is string => !!x);
  const wdEnds = [...(wd?.connects || []), ...(wd?.ends || [])];
  const wpEnds = (wd?.wp?.landing || []).map((x) => x.name).filter(Boolean);
  const landing = osmEnds.length === 2 ? `${osmEnds[0]} to ${osmEnds[1]} (OSM)` : wdEnds.length ? `${list(wdEnds)} (Wikidata)`
    : wpEnds.length ? `${wpEnds.join("; ")} (Wikipedia)` : null;
  add("Landing points", landing || NOT_IN_SOURCES);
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
  add("Ready for service", osmStart || (wdStart ? `${wdStart} (Wikidata)` : wpStart ? `${wpStart} (Wikipedia)` : NOT_IN_SOURCES));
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
  const volt = fmtVoltageTag(p.v) || fmtVoltageTag(sys?.voltage)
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
    add("Drawn from", src ? `${src} (this OSM way's source tag)` : "not named: this OSM way has no source tag");
  }
  for (const r of faultFactRows(faultsForCable(qid, { faults: doc?.faults || [], markers: { type: "FeatureCollection", features: [] } }))) add(r.label, r.value);
  const se = arr(p.se).map((w) => STRUCTURE_WORDS[w] || w);
  if (se.length) add("Ends at", `${list(se)} at sea (OSM)`);

  // the rest
  const segKm = num(p.km);
  if (approx) { if (segKm != null) add("Approximate path length", `${fmtKm(segKm, 0, units)} (straight legs; the real cable is longer)`); }
  else if (grp) add("Mapped in our source", `${grp.sec} sections, ${fmtKm(grp.km, 0, units)} (OSM)`);
  else if (segKm != null) add("Mapped in our source", `1 section, ${fmtKm(segKm, segKm < 10 ? 1 : 0, units)} (OSM)`);
  add("Length", wd?.length_km ? `${fmtKm(wd.length_km, 0, units)} (Wikidata, whole system)`
    : wd?.wp?.length_km ? `${fmtKm(wd.wp.length_km, 0, units)} (Wikipedia, whole system)` : NOT_IN_SOURCES);
  const segLen = parseOsmLengthKm(p.len);
  if (segLen != null) add("Length (OSM tag)", fmtKm(segLen, segLen < 10 ? 1 : 0, units));
  add("Capacity (OSM tag)", str(p.cap));
  add("Circuits", str(p.ci) || sys?.circuits || null);
  add("Cables", str(p.cb));
  if (qid && wd) add("Wikidata", qid);

  // compact chips: short answers to the first questions (full answers in DETAILS)
  const mappedKm = grp ? grp.km : segKm;
  const year = osmStart || (wdStart ? String(wdStart) : null) || (wpStart ? String(wpStart) : null);
  const stats: { label: string; value: string }[] = [];
  const ownerN = new Set(owners.filter(Boolean)).size;
  if (ownerN) stats.push({ label: "Owners", value: String(ownerN) });
  if (year) stats.push({ label: "Since", value: year });
  if (reach.length) stats.push({ label: "Nations", value: String(reach.length) });
  const sysKm = wd?.length_km || wd?.wp?.length_km;
  if (sysKm) stats.push({ label: "Length", value: chipLength(sysKm, units) });
  else if (mappedKm != null && !approx) stats.push({ label: "Mapped", value: chipLength(mappedKm, units) });

  const id = str(p.id);
  const sourceUrl = approx && qid ? `https://www.wikidata.org/wiki/${qid}`
    : id ? `https://www.openstreetmap.org/way/${id}` : "https://www.openstreetmap.org/copyright";
  const subtitle = [CABLE_TYPE_SHORT[t], approx ? "approximate path" : null, status === "disused" ? "disused" : status === "planned" ? "planned" : null,
    oe > 0 ? "mapped section ends at sea" : null].filter(Boolean).join(" · ");
  const wp = wikipediaUrl(p.wp) || wikipediaUrl(sys?.wikipedia);
  // live connectivity of the landing countries: link-outs only (IODA and Cloudflare Radar data are not
  // licensed for our use; research/wishlist.md 2026-12-08), never shown as this cable's traffic
  const links: { label: string; href: string }[] = [];
  if (telecom) {
    for (const c of reach.slice(0, LINK_COUNTRIES_MAX)) {
      const iso = doc?.country_iso?.[c];
      if (!iso || !/^[A-Z]{2}$/.test(iso)) continue;
      links.push({ label: `${c}: connectivity (IODA)`, href: `https://ioda.inetintel.cc.gatech.edu/country/${iso}` });
      links.push({ label: `${c}: traffic (Cloudflare Radar)`, href: `https://radar.cloudflare.com/${iso.toLowerCase()}` });
    }
  }
  const body = [
    sys ? `Part of OSM relation ${sys.rel}: https://www.openstreetmap.org/relation/${sys.rel}` : null,
    qid && wd ? `Wikidata item: https://www.wikidata.org/wiki/${qid}` : null,
    wp ? `Wikipedia article (linked, not copied; CC BY-SA): ${wp}` : null,
    wd?.tg_id ? `TeleGeography's page for this system (a link only; their data is licensed and not used here): https://www.submarinecablemap.com/submarine-cable/${wd.tg_id}` : null,
    links.length ? "The country links open each landing country's live internet connectivity on IODA and Cloudflare Radar: a country can be served by many cables, so those pages are context, never this cable's traffic." : null,
    approx ? null : CABLE_COVERAGE_NOTE,
    approx ? `Facts from Wikidata (CC0)${wd?.wp ? ` and the Wikipedia article "${wd.wp.title}" (revision ${wd.wp.revid}, CC BY-SA 4.0)` : ""}; not charted in OpenStreetMap.` :
    `© OpenStreetMap contributors (ODbL)${wd ? "; facts marked Wikidata from Wikidata (CC0)" : ""}${wd?.wp ? `; facts marked Wikipedia from the article "${wd.wp.title}" (revision ${wd.wp.revid}, CC BY-SA 4.0)` : ""}${wd?.fcc ? "; facts marked FCC from US government records (public domain)" : ""}${reach.length ? "; coastlines Natural Earth (public domain)" : ""}.`,
  ].filter(Boolean).join("\n\n");
  const sourceTag = approx ? (wd?.wp ? "WIKIDATA · WIKIPEDIA · APPROX." : "WIKIDATA · APPROX.") : wd ? "OSM · WIKIDATA" : "OSM";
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

export function addCableLayers(map: CableMap, data: unknown, beforeId?: string): void {
  if (!map.getSource(CABLE_SOURCE_ID)) {
    map.addSource(CABLE_SOURCE_ID, { type: "geojson", data, attribution: CABLE_ATTRIBUTION });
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
    id: CABLE_APPROX_LAYER_ID, type: "line", source: CABLE_APPROX_SOURCE_ID,
    paint: { "line-color": cableColorExpression(), "line-opacity": 0.7, "line-width": 1.2, "line-dasharray": CABLE_APPROX_DASH },
  };
}

export function addCableApproxLayer(map: CableMap, data: unknown, beforeId?: string): void {
  if (!map.getSource(CABLE_APPROX_SOURCE_ID)) {
    map.addSource(CABLE_APPROX_SOURCE_ID, { type: "geojson", data, attribution: CABLE_APPROX_ATTRIBUTION });
  }
  if (!map.getLayer(CABLE_APPROX_LAYER_ID)) map.addLayer(cableApproxLayerDef(), beforeId);
}

export const CABLE_APPROX_ATTRIBUTION = "Wikidata (CC0) · Wikipedia infobox facts (CC BY-SA 4.0)";

/** Teardown on toggle-off: every layer, then the source. */
export function removeCableLayers(map: CableMap): boolean {
  // A map whose style is already torn down (page leaving) throws on getLayer:
  // nothing is left to remove then, which the false return says.
  try {
    for (const id of [CABLE_END_LAYER_ID, CABLE_APPROX_LAYER_ID, CABLE_LAYER_IDS.planned, CABLE_LAYER_IDS.disused, CABLE_LAYER_IDS.active]) {
      if (map.getLayer(id)) map.removeLayer(id);
    }
    if (map.getSource(CABLE_APPROX_SOURCE_ID)) map.removeSource(CABLE_APPROX_SOURCE_ID);
    removeFaultLayer(map); // the reported-fault markers belong to this layer (lib/cableFaults.ts)
    if (map.getSource(CABLE_END_SOURCE_ID)) map.removeSource(CABLE_END_SOURCE_ID);
    if (map.getSource(CABLE_SOURCE_ID)) map.removeSource(CABLE_SOURCE_ID);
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
  return `OpenStreetMap (ODbL)${asOf ? `, as of ${asOf}` : ""}: colour = the cable's tagged type${counts ? ` (${counts})` : ""}.${ends}${cover}${approx} Coverage skewed to Europe / NE Atlantic.`;
}
