// Communication towers layer (`comm_towers`): antenna structures registered
// with the FCC (Antenna Structure Registration, ASR). RAW overlay: positions
// and attributes as the FCC publishes them; no predictive claim.
//
// Data: client/public/tiles/comm_towers.pmtiles (source-layer "towers") and
// client/public/tiles/comm_towers.meta.json, built by scripts/comm_towers_build.py
// from the FCC's weekly complete ASR file (r_tower.zip, US public domain).
// Zoom-gated vector tiles: the tallest structures (>= 305 m) from z0, >= 152 m
// from z3, >= 61 m from z6, every structure from z9. Below z9 the tiles carry
// only the overview properties (status, class, height); z9 carries every card
// property, so a card opened at a low zoom says so and points at the record.
//
// SYMBOLS NOT DOTS: one mast glyph per structure class (registry SDF shapes in
// mapIcons.ts, the Legend draws the same icons); colour = overall height above
// ground. Granted (not yet reported built) structures draw faded.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/commTowers.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { DOUBT_OPACITY, doubtExpression, positionDoubt } from "./positionDoubts";
import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";

export type TowerClass = "tower" | "guyed" | "mono" | "building" | "array" | "tank" | "other";

/** Index order = the build's `c` property (comm_towers.meta.json class_order). */
export const TOWER_CLASS_ORDER: readonly TowerClass[] = ["tower", "guyed", "mono", "building", "array", "tank", "other"];

export const TOWER_CLASS_LABEL: Readonly<Record<TowerClass, string>> = {
  tower: "Tower (lattice or free-standing)",
  guyed: "Guyed tower",
  mono: "Monopole, pole or mast",
  building: "Antenna on a building",
  array: "AM antenna array element",
  tank: "Tank, silo or stack with antennas",
  other: "Other or unstated structure",
};

export const TOWER_CLASS_ICON: Readonly<Record<TowerClass, string>> = {
  tower: "vt-tower-lattice",
  guyed: "vt-tower-guyed",
  mono: "vt-tower-mono",
  building: "vt-tower-building",
  array: "vt-tower-array",
  tank: "vt-tower-tank",
  other: "vt-tower-other",
};

/** Height classes by overall height above ground; lower bounds in metres (the build's HEIGHT_CLASSES). */
export const HEIGHT_CLASS_MIN_M: readonly number[] = [0, 60.96, 152.4, 304.8]; // 200 / 500 / 1,000 ft
export const HEIGHT_CLASS_COLOR: readonly string[] = [
  "#94a3b8", // slate: under 61 m (200 ft)
  "#38bdf8", // sky: 61-152 m (200-500 ft)
  "#f59e0b", // amber: 152-305 m (500-1,000 ft)
  "#ef4444", // red: 305 m (1,000 ft) and taller
];

/** RENDERING & MOTION LAW IV: declared caps. Equals the build's MAX_FEATURES (above it the build keeps the tallest). */
export const COMM_TOWERS_MAX_FEATURES = 250000;
/** No GeoJSON in the heap: vector tiles only, MapLibre's tile cache is the budget (about 50 tiles of at most ~1 MB). */
export const COMM_TOWERS_VRAM_BUDGET_MB = 24;
export const COMM_TOWERS_FULL_ZOOM = 9;
export const COMM_TOWERS_SOURCE_ID = "comm-towers";
export const COMM_TOWERS_LAYER_ID = "comm-towers";
export const COMM_TOWERS_SOURCE_LAYER = "towers";
export const COMM_TOWERS_TILES = "comm_towers.pmtiles";
export const COMM_TOWERS_META = "comm_towers.meta.json";
export const COMM_TOWERS_ATTRIBUTION = "FCC Antenna Structure Registration (public domain)";
export const COMM_TOWERS_SOURCE_PAGE = "https://www.fcc.gov/wireless/data/public-access-files-database-downloads";
export const NOT_IN_SOURCES = "not in our sources";
export const GRANTED_OPACITY = 0.5;

/** What the 2026-12-16 imagery check found (research/comm_towers_alignment_2026-12-16.md). */
export const POSITION_NOTE =
  "As registered with the FCC (NAD83, to 0.1 arc-second). Checked against satellite imagery on 2026-12-16: 12 of 24 sampled built structures sat at the point and 4 more within about 35 m; some registrations are older surveys, so a structure can be tens of metres away.";
export const ARRAY_POSITION_NOTE =
  "Position approximate: AM array registrations often carry the array's reference point, not this tower (the two sampled elements were 30-70 m from a visible mast).";
export const GRANTED_NOTE = "Granted, not yet reported built: the FCC has approved it, the owner has not notified construction, and it may not exist.";
export const LIMIT_NOTE =
  "Only structures that need FCC registration are here (generally over 200 ft / 61 m, or near an airport); most small cell sites and rooftop antennas are not registered and not shown. Cancelled, dismantled, terminated and dismissed registrations are left out.";

export type TowerProps = Record<string, string | number | boolean | null | undefined>;

export interface TowerMeta {
  built?: string;
  source_date?: string | null;
  summary?: { count?: number; by_class?: Partial<Record<TowerClass, number>>; by_status?: { constructed?: number; granted?: number }; tallest_m?: number };
  parse?: { owner?: { individual?: number; withheld?: number } };
}

export function towerClass(c: unknown): TowerClass {
  const i = Number(c);
  return Number.isInteger(i) && i >= 0 && i < TOWER_CLASS_ORDER.length ? TOWER_CLASS_ORDER[i] : "other";
}

export function heightClassOf(h: number | null | undefined): number {
  if (h == null || !Number.isFinite(h)) return 0;
  let k = 0;
  HEIGHT_CLASS_MIN_M.forEach((lo, i) => { if (h >= lo) k = i; });
  return k;
}

/** Legend rows for the height colours, labelled through the units formatters. */
export function heightLegendRows(units: UnitSystem = getUnits()): { k: number; label: string; color: string }[] {
  const b = HEIGHT_CLASS_MIN_M.map((m) => fmtMeters(m, 0, units));
  return [
    { k: 0, label: `Under ${b[1]} tall`, color: HEIGHT_CLASS_COLOR[0] },
    { k: 1, label: `${b[1]} to ${b[2]}`, color: HEIGHT_CLASS_COLOR[1] },
    { k: 2, label: `${b[2]} to ${b[3]}`, color: HEIGHT_CLASS_COLOR[2] },
    { k: 3, label: `${b[3]} and taller`, color: HEIGHT_CLASS_COLOR[3] },
  ];
}

export function towerIconExpression(): unknown[] {
  return ["match", ["to-number", ["get", "c"], 6], ...TOWER_CLASS_ORDER.flatMap((k, i) => [i, TOWER_CLASS_ICON[k]]), TOWER_CLASS_ICON.other];
}
export function towerColorExpression(): unknown[] {
  return ["match", ["to-number", ["get", "hc"], 0], 1, HEIGHT_CLASS_COLOR[1], 2, HEIGHT_CLASS_COLOR[2], 3, HEIGHT_CLASS_COLOR[3], HEIGHT_CLASS_COLOR[0]];
}

/** One symbol layer. Density is the tiles' zoom gates plus symbol collision: the tallest
 *  structure wins a collision (sort key), overlap allowed only from z12. Constant style: no
 *  map-event handler recomputes anything (Law I). */
export function towerLayerDef(): Record<string, unknown> {
  const tall = [">=", ["to-number", ["get", "hc"], 0], 2];
  return {
    id: COMM_TOWERS_LAYER_ID, type: "symbol", source: COMM_TOWERS_SOURCE_ID, "source-layer": COMM_TOWERS_SOURCE_LAYER,
    layout: {
      "icon-image": towerIconExpression(),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, ["case", tall, 0.42, 0.3], 8, ["case", tall, 0.62, 0.46], 13, ["case", tall, 0.85, 0.7]],
      "icon-allow-overlap": ["step", ["zoom"], false, 12, true],
      "symbol-sort-key": ["-", 0, ["to-number", ["get", "h"], 0]],
    },
    paint: {
      "icon-color": towerColorExpression(),
      "icon-opacity": ["case", doubtExpression("comm_towers", "r"), DOUBT_OPACITY, ["==", ["get", "s"], "G"], GRANTED_OPACITY, 1],
      "icon-halo-color": "rgba(5,10,19,0.92)", "icon-halo-width": 1.1,
    },
  };
}

export interface TowerMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** `tileUrl` is the page's absolute URL for the archive (origin + tilePath()). */
export function addTowerLayer(map: TowerMap, tileUrl: string, beforeId?: string): void {
  if (!map.getSource(COMM_TOWERS_SOURCE_ID)) {
    map.addSource(COMM_TOWERS_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: COMM_TOWERS_ATTRIBUTION });
  }
  if (!map.getLayer(COMM_TOWERS_LAYER_ID)) map.addLayer(zoomedInOnly(towerLayerDef()), beforeId);
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeTowerLayer(map: TowerMap): boolean {
  try {
    if (map.getLayer(COMM_TOWERS_LAYER_ID)) map.removeLayer(COMM_TOWERS_LAYER_ID);
    if (map.getSource(COMM_TOWERS_SOURCE_ID)) map.removeSource(COMM_TOWERS_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

const STRUCTURE_CODE: Readonly<Record<string, string>> = {
  TOWER: "Free-standing or guyed tower", LTOWER: "Lattice tower", UTOWER: "Unguyed free-standing tower",
  GTOWER: "Guyed structure used for communications", MTOWER: "Monopole", POLE: "Pole",
  UPOLE: "Utility pole or tower used to carry antennas", MAST: "Mast", PIPE: "Pipe",
  B: "Building", BANT: "Building with antenna on top", BMAST: "Building with mast", BPIPE: "Building with pipe",
  BPOLE: "Building with pole", BTWR: "Building with tower", TANK: "Tank (water, gas, etc.)", SILO: "Silo",
  STACK: "Smoke stack", TREE: "Tree used as an antenna support", RIG: "Oil or other rig", SIGN: "Sign or billboard",
  BRIDG: "Bridge",
};

/** The FCC's structure-type code in words (array codes like 3TA2 = tower 2 of a 3-tower array). */
export function structureWords(code: unknown): string | null {
  const c = String(code ?? "").trim().toUpperCase();
  if (!c) return null;
  if (STRUCTURE_CODE[c]) return `${STRUCTURE_CODE[c]} (${c})`;
  const a = /^(\d+)([GLM]?)TA(\d+)$/.exec(c);
  if (a) {
    const kind = a[2] === "G" ? "guyed " : a[2] === "L" ? "lattice " : a[2] === "M" ? "monopole " : "";
    return `Tower ${a[3]} of a ${a[1]}-${kind}tower antenna array (${c})`;
  }
  const n = /^(\d+)TOWER$/.exec(c);
  if (n) return `Multiple structures, ${n[1]} (${c})`;
  return c;
}

const num = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));

export function ownerWords(p: TowerProps): string {
  const o = str(p.o);
  if (o) return o;
  const oc = num(p.oc);
  if (oc === 1) return "Individual owner (name not shown)";
  if (oc === 2) return "Owner not shown (the record does not show it is an organisation)";
  return NOT_IN_SOURCES;
}

/** FCC's own registration page: regKey is the record's unique system identifier (`u`). */
export function registrationUrl(p: TowerProps): string | null {
  const u = str(p.u);
  return u && /^\d+$/.test(u) ? `https://wireless2.fcc.gov/UlsApp/AsrSearch/asrRegistration.jsp?regKey=${u}` : null;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "2026-12-13" -> "Dec 13" for the card's data-age chip (the full date is in the Source row). */
export function shortDate(iso: string | null | undefined): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso || "");
  return m ? `${MONTHS[Number(m[2]) - 1]} ${Number(m[3])}` : null;
}

export interface TowerCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card, from the tile feature's own properties. */
export function towerDetail(p: TowerProps, meta: TowerMeta | null = null, units: UnitSystem = getUnits()): TowerCard {
  const k = towerClass(p.c);
  const granted = p.s === "G";
  const full = str(p.u) != null || str(p.fs) != null || str(p.o) != null || num(p.oc) != null;
  const h = num(p.h), a = num(p.a), g = num(p.g);
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Status", granted ? GRANTED_NOTE : "Constructed (the owner has notified the FCC that it is built)");
  add("Structure", structureWords(p.ty) || (full ? "Structure type not stated in the registration" : TOWER_CLASS_LABEL[k]));
  add("Overall height above ground", h != null ? fmtMeters(h, 0, units) : NOT_IN_SOURCES);
  if (full) {
    add("Height above mean sea level", a != null ? fmtMeters(a, 0, units) : NOT_IN_SOURCES);
    add("Ground elevation", g != null ? fmtMeters(g, 0, units) : NOT_IN_SOURCES);
    add("Owner", ownerWords(p));
    add("Date constructed", str(p.dc) || (granted ? "not built yet" : NOT_IN_SOURCES));
    add("FAA study number", str(p.fs) || NOT_IN_SOURCES);
    add("Painting and lighting", str(p.ml) || NOT_IN_SOURCES);
    add("State", str(p.st));
    add("ASR registration", str(p.r));
  } else {
    add("More", `Zoom in to level ${COMM_TOWERS_FULL_ZOOM} or closer and tap the structure again for its owner, registration number, FAA study and marking.`);
  }
  const doubt = positionDoubt("comm_towers", p.r);
  add("Position", doubt ?? (k === "array" ? ARRAY_POSITION_NOTE : POSITION_NOTE));
  const asOf = meta?.source_date ? `weekly complete file of ${meta.source_date}` : "weekly complete file";
  add("Source", `FCC Antenna Structure Registration, ${asOf} (US government work, public domain)`);
  const stats: { label: string; value: string }[] = [];
  if (h != null) stats.push({ label: "Height", value: fmtMeters(h, 0, units) });
  if (full && a != null) stats.push({ label: "Top AMSL", value: fmtMeters(a, 0, units) });
  stats.push({ label: "Status", value: granted ? "Granted" : "Built" });
  const short = shortDate(meta?.source_date);
  if (short) stats.push({ label: "FCC file", value: short });
  const links: { label: string; href: string }[] = [];
  const reg = registrationUrl(p);
  if (reg) links.push({ label: "FCC registration record", href: reg });
  const r = str(p.r);
  return {
    title: r ? `Antenna structure ${r}` : "Antenna structure",
    subtitle: `${TOWER_CLASS_LABEL[k]}${h != null ? ` · ${fmtMeters(h, 0, units)}` : ""}${granted ? " · granted, not reported built" : ""}${doubt ? " · location uncertain" : ""}`,
    body: `${doubt ? `${doubt}. Drawn faded on the map.\n\n` : ""}${LIMIT_NOTE} Towers are obstacles to aircraft: the FAA studies each one (the study number above), and its marking and lighting follow FAA Advisory Circular 70/7460-1.`,
    stats, facts, links,
    sourceTag: "FCC ASR",
    sourceUrl: reg || COMM_TOWERS_SOURCE_PAGE,
  };
}

/** Layers-panel status line: counts, the FCC file date and the privacy rule. */
export function towerStatusNote(meta: TowerMeta | null | undefined, units: UnitSystem = getUnits()): string {
  const s = meta?.summary || {};
  const c = (n: number | undefined) => (n || 0).toLocaleString("en-US");
  const tallest = s.tallest_m ? `; tallest ${fmtMeters(s.tallest_m, 0, units)}` : "";
  return `${c(s.count)} FCC-registered antenna structures (${c(s.by_status?.constructed)} built, ${c(s.by_status?.granted)} granted and faded)${tallest}. ` +
    `FCC weekly file of ${meta?.source_date || "unknown date"}. Symbol = structure type, colour = height. Tallest first when zoomed out, all from zoom ${COMM_TOWERS_FULL_ZOOM}. ` +
    "Owners are named only when the record shows an organisation.";
}
