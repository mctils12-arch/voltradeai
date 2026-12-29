// US dams layer (USACE National Inventory of Dams): symbol per dam TYPE, colour per
// HAZARD POTENTIAL, the legend tables, the click card and the MapLibre add/remove for
// the `dams` layer (RAW reference geography; no predictive claim, no ladder gating).
//
// Data: client/public/tiles/dams.pmtiles (source-layer "dams") + dams.meta.json, built by
// scripts/dams_build.py from the NID's public national file (GeoPackage). Zoom-gated in the
// tiles (research/scale_program.md: never one 92k-point GeoJSON at every zoom): the biggest
// dams from z0, large dams from z4, High/Significant hazard from z6, every dam from z9.
//
// HONESTY RULES the card and legend follow:
//   - hazard potential is the consequence IF the dam failed (NID data dictionary), never a
//     condition rating or a likelihood of failure; every place it is shown says so;
//   - condition assessment is shown only when the NID's public file prints one of its own
//     categories; "Not Available" or an empty field reads "not published", never a rating;
//   - owner NAMES are never carried (private owners are often people): owner TYPE only;
//   - position confidence comes from the decimals the NID published (`pq`) and from the
//     imagery check (research/dams_alignment_2026-12-16.md): a point may mark the reservoir
//     or the abutment rather than the crest; points published to 2 decimals or fewer are drawn
//     faded and their card says "position approximate".
//
// One source of truth: the map's icon-image / icon-color expressions, the Legend rows and
// the card labels are all built from the tables below and the shared icon registry
// (lib/mapIcons.ts, SYMBOLS NOT DOTS). Heights go through lib/units.ts (source feet,
// converted to metres once, then fmtMeters).
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/dams.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { DOUBT_OPACITY, doubtExpression, positionDoubt } from "./positionDoubts";
import { CFS_TO_M3S, M_PER_FT, fmtMeters, getUnits, type UnitSystem } from "./units.ts";
import { tokenColor } from "./designTokens.ts";
import { twoToneIcon } from "./mapIcons.ts";

export type DamKind = "embankment" | "concrete" | "arch" | "other";
export type DamHazard = "H" | "S" | "L" | "U";

export const DAM_KIND_ORDER: readonly DamKind[] = ["embankment", "concrete", "arch", "other"];
export const DAM_HAZARD_ORDER: readonly DamHazard[] = ["H", "S", "L", "U"];

/** NID primary dam type -> symbol class. Mirrors KIND_OF_TYPE in scripts/dams_build.py. */
export const DAM_KIND_OF_TYPE: Readonly<Record<string, DamKind>> = {
  Earth: "embankment", Rockfill: "embankment",
  Gravity: "concrete", Concrete: "concrete", Buttress: "concrete", Masonry: "concrete", Stone: "concrete",
  "Roller-Compacted Concrete": "concrete",
  Arch: "arch", "Multi-Arch": "arch",
};
export const DAM_KIND_LABEL: Readonly<Record<DamKind, string>> = {
  embankment: "Embankment dam (earth or rockfill)",
  concrete: "Concrete or masonry dam (gravity, buttress, RCC)",
  arch: "Arch dam (arch, multi-arch)",
  other: "Other or type not stated (timber crib, other)",
};
export const DAM_KIND_ICON: Readonly<Record<DamKind, string>> = {
  embankment: "vt-dam-embankment", concrete: "vt-dam-concrete", arch: "vt-dam-arch", other: "vt-dam-other",
};
export const DAM_HAZARD_LABEL: Readonly<Record<DamHazard, string>> = {
  H: "High hazard potential: loss of life probable if it failed",
  S: "Significant: no loss of life expected; economic or lifeline losses",
  L: "Low: losses low and mostly the owner's",
  U: "Undetermined: hazard potential not designated",
};
export const DAM_HAZARD_SHORT: Readonly<Record<DamHazard, string>> = { H: "High", S: "Significant", L: "Low", U: "Undetermined" };
/** High is a plain red (not a theme token: the palette has no map-safe red token and the palette-hex
 *  ratchet forbids copying --accent-red); the rest are DESIGN.md theme tokens. */
export const DAM_HAZARD_COLOR: Readonly<Record<DamHazard, string>> = {
  H: "#ef4444",
  S: tokenColor("--accent-orange"),
  L: tokenColor("--accent"),
  U: tokenColor("--text-tertiary"),
};
export const DAM_HAZARD_NOTE =
  "Hazard potential is what the responsible agency expects if the dam failed. It is not a condition rating and says nothing about how likely a failure is.";
export const DAM_CONDITION_LABEL: Readonly<Record<string, string>> = {
  S: "Satisfactory", F: "Fair", P: "Poor", U: "Unsatisfactory", N: "Not Rated (the NID's own category: not inspected, not under jurisdiction, or not rated)",
};

/** Declared feature cap (RENDERING & MOTION LAW IV); equals MAX_FEATURES in scripts/dams_build.py, which
 *  downsamples above it by priority (lowest zoom gate, then largest storage) and counts what it dropped. */
export const DAM_MAX_FEATURES = 120000;
/** Zoom gates baked into the tiles (tippecanoe -j on "zg"); deepest tile zoom 9, overzoomed beyond. */
export const DAM_ZOOMS = { major: 0, large: 4, hazard: 6, all: 9, max: 9 } as const;
/** Below this zoom dams collide and the higher-priority one wins (sort key: gate, then hazard). */
export const DAM_DECLUTTER_BELOW_ZOOM = 11;
/** Points the NID published to this many decimals or fewer are drawn faded (position approximate). */
export const DAM_APPROX_DECIMALS = 2;
export const DAM_APPROX_OPACITY = 0.5;
export const DAM_SOURCE_ID = "dams";
export const DAM_LAYER_ID = "dams-symbol";
export const DAM_SOURCE_LAYER = "dams";
export const DAM_TILES = "dams.pmtiles";
export const DAM_META = "dams.meta.json";
export const DAM_ATTRIBUTION = "U.S. Army Corps of Engineers, National Inventory of Dams";
export const DAM_SOURCE_URL = "https://nid.sec.usace.army.mil/";
export const NOT_STATED = "not stated in the NID";
const ACFT_TO_M3 = 1233.48183754752;

export function damKindOfType(ty: unknown): DamKind {
  return (typeof ty === "string" && DAM_KIND_OF_TYPE[ty]) || "other";
}
export function isHazard(v: unknown): v is DamHazard {
  return typeof v === "string" && (DAM_HAZARD_ORDER as readonly string[]).includes(v);
}

/** icon-image: the kind silhouette, decoded from the NID's primary dam type on the GPU. */
export function damIconExpression(): unknown[] {
  const pairs = Object.entries(DAM_KIND_OF_TYPE).flatMap(([ty, k]) => [ty, DAM_KIND_ICON[k]]);
  return ["match", ["coalesce", ["get", "ty"], ""], ...pairs, DAM_KIND_ICON.other];
}
export function damColorExpression(): unknown[] {
  return ["match", ["get", "hz"], ...DAM_HAZARD_ORDER.flatMap((h) => [h, DAM_HAZARD_COLOR[h]]), DAM_HAZARD_COLOR.U];
}

export function damLayerDef(): Record<string, unknown> {
  const hzRank = ["match", ["get", "hz"], "H", 0, "S", 1, "L", 2, 3];
  return {
    id: DAM_LAYER_ID, type: "symbol", source: DAM_SOURCE_ID, "source-layer": DAM_SOURCE_LAYER,
    layout: {
      "icon-image": twoToneIcon(damIconExpression(), damColorExpression()),
      // the biggest dams (gate 0) a little larger; zoom drives the only top-level interpolate (style-spec rule)
      "icon-size": ["interpolate", ["linear"], ["zoom"],
        2, ["case", ["==", ["get", "zg"], 0], 0.42, 0.34],
        7, ["case", ["==", ["get", "zg"], 0], 0.56, 0.46],
        12, ["case", ["==", ["get", "zg"], 0], 0.8, 0.68]],
      "icon-allow-overlap": ["step", ["zoom"], false, DAM_DECLUTTER_BELOW_ZOOM, true],
      "icon-ignore-placement": ["step", ["zoom"], false, DAM_DECLUTTER_BELOW_ZOOM, true],
      "symbol-sort-key": ["+", ["*", ["get", "zg"], 10], hzRank],
    },
    paint: {
      "icon-color": damColorExpression(),
      "icon-halo-color": "#0b1220", "icon-halo-width": 1,
      "icon-opacity": ["case", doubtExpression("dams", "id"), DOUBT_OPACITY, ["<=", ["coalesce", ["get", "pq"], 4], DAM_APPROX_DECIMALS], DAM_APPROX_OPACITY, 1],
    },
  };
}

export interface DamMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** `tileUrl` is the page's own absolute path for the file (datamap.tsx tilePath()). A symbol layer:
 *  lib/drapeOrder.ts keeps it above every line and fill, so no beforeId. */
export function addDamLayer(map: DamMap, tileUrl: string): void {
  if (!map.getSource(DAM_SOURCE_ID)) {
    map.addSource(DAM_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: DAM_ATTRIBUTION });
  }
  if (!map.getLayer(DAM_LAYER_ID)) map.addLayer(zoomedInOnly(damLayerDef()));
}

/** Teardown on toggle-off (Law IV); false when the style is already gone (page leaving). */
export function removeDamLayer(map: DamMap): boolean {
  try {
    if (map.getLayer(DAM_LAYER_ID)) map.removeLayer(DAM_LAYER_ID);
    if (map.getSource(DAM_SOURCE_ID)) map.removeSource(DAM_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type DamProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const num = (v: unknown): number | null => {
  const n = Number(v);
  return v == null || v === "" || !Number.isFinite(n) || n <= 0 ? null : n;
};
const grp = (n: number, digits = 0) => n.toLocaleString("en-US", { maximumFractionDigits: digits });

/** 1,544,000 -> "1.5M", 585,800 -> "586k", 2,778 -> "2.8k", 120 -> "120": fits a stat chip on a phone. */
export function compact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e4) return `${Math.round(n / 1e3)}k`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

/** Height in feet as published -> the user's unit system (lib/units.ts), saying it was published in feet. */
export function fmtFeet(ft: number | null, units: UnitSystem): string | null {
  return ft == null ? null : fmtMeters(ft * M_PER_FT, 0, units);
}
/** Storage: the NID publishes acre-feet; metric viewers also get cubic metres. */
export function fmtStorage(acft: number | null, units: UnitSystem): string | null {
  if (acft == null) return null;
  if (units === "metric") {
    const m3 = acft * ACFT_TO_M3;
    return m3 >= 1e6 ? `${grp(m3 / 1e6, 1)} million m³ (${grp(acft)} acre-ft)` : `${grp(m3)} m³ (${grp(acft)} acre-ft)`;
  }
  return `${grp(acft)} acre-ft`;
}
export function fmtDischarge(cfs: number | null, units: UnitSystem): string | null {
  if (cfs == null) return null;
  return units === "metric" ? `${grp(cfs * CFS_TO_M3S)} m³/s (${grp(cfs)} ft³/s)` : `${grp(cfs)} ft³/s`;
}

/** Position confidence words from the decimals the NID published. */
export function damPositionConfidence(pq: unknown): { approximate: boolean; text: string } {
  const q = Number.isFinite(Number(pq)) ? Number(pq) : 4;
  if (q <= 1) return { approximate: true, text: "Position approximate: the NID publishes this point to 1 decimal or fewer (could be ~10 km off)" };
  if (q === 2) return { approximate: true, text: "Position approximate: the NID publishes this point to 2 decimals (could be ~1 km off)" };
  if (q === 3) return { approximate: false, text: "As published to 3 decimals (within ~100 m); the point may mark the reservoir or an abutment rather than the crest" };
  return { approximate: false, text: "As published (4+ decimals). In an imagery check of 26 dams, 20 points sat on the dam itself; a few mark the reservoir instead" };
}

export interface DamCard {
  title: string; subtitle: string; body: string;
  /** the folded card's one line: what this dam is, before its numbers */
  peek: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  sourceTag: string; sourceUrl: string;
}

export function damDetail(p: DamProps, dataAsOf?: string | null, units: UnitSystem = getUnits()): DamCard {
  const hz: DamHazard = isHazard(p.hz) ? p.hz : "U";
  const kind = damKindOfType(p.ty);
  const nh = num(p.nh), dh = num(p.dh), sto = num(p.sto), md = num(p.md), yc = num(p.yc);
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const doubt = positionDoubt("dams", p.id);
  const pos = doubt ? { approximate: true, text: doubt } : damPositionConfidence(p.pq);

  add("Hazard potential if the dam failed (not a condition rating)", DAM_HAZARD_LABEL[hz]);
  const cond = str(p.ca);
  add("Condition assessment", cond && DAM_CONDITION_LABEL[cond]
    ? `${DAM_CONDITION_LABEL[cond]}${str(p.cad) ? ` (assessed ${str(p.cad)})` : ""}` : "not published in the NID's public file");
  add("Dam type", str(p.ty) ? `${str(p.ty)} (${DAM_KIND_LABEL[kind].split(" (")[0].toLowerCase()})` : NOT_STATED);
  add("NID height", nh != null ? `${fmtFeet(nh, units)} (published in feet)` : NOT_STATED);
  if (dh != null && dh !== nh) add("Dam height", `${fmtFeet(dh, units)} (published in feet)`);
  add("NID storage", fmtStorage(sto, units) ?? NOT_STATED);
  add("Max discharge", fmtDischarge(md, units));
  add("Year completed", yc != null ? String(yc) : NOT_STATED);
  add("Primary purpose", str(p.pp) ?? NOT_STATED);
  add("All purposes", str(p.pu)?.replace(/;/g, ", "));
  add("Owner type", str(p.ow) ?? NOT_STATED);
  add("Federally regulated", p.fr === 1 || p.fr === "1" ? "yes" : "no");
  add("Last inspection", str(p.ins) ?? "not published");
  add("River or stream", str(p.rv));
  add("Nearest city", str(p.ci));
  add("County, state", [str(p.co), str(p.st)].filter(Boolean).join(", ") || null);
  add("Other names", str(p.on));
  add("NID ID", str(p.id));
  add("Position", pos.text);
  add("Record last updated (NID)", str(p.du));
  add("Data as of", dataAsOf ? `${dataAsOf} (NID national file)` : null);
  add("Source", `${DAM_ATTRIBUTION}; US government work (CC0 on data.gov)`);

  // chips are narrow on a phone (about 8 characters): the unit rides in the label, the value is compact
  const stats: { label: string; value: string }[] = [
    { label: "HAZARD", value: DAM_HAZARD_SHORT[hz] },   // potential if it failed: the first fact row and the subtitle say so in full
    { label: "HEIGHT", value: nh != null ? (fmtFeet(nh, units) as string) : "n/a" },
    units === "metric"
      ? { label: "STORAGE M³", value: sto != null ? compact(sto * ACFT_TO_M3) : "n/a" }
      : { label: "ACRE-FT", value: sto != null ? compact(sto) : "n/a" },
    { label: "BUILT", value: yc != null ? String(yc) : "n/a" },
  ];
  const body = [
    DAM_HAZARD_NOTE,
    p.hy === 1 || p.hy === "1"
      ? "The NID lists hydroelectric among this dam's purposes. Generating plants are on the Power plants layer (US EIA); this layer does not match a dam to a plant."
      : null,
    pos.approximate ? `${pos.text}. Drawn faded on the map.` : null,
    "Condition is a separate NID field, submitted by each state or federal agency; states rate by their own practice, so ratings are not comparable across states. The NID says it is not an emergency response site and is not real-time.",
    "Owner names are not shown (owner type only).",
  ].filter(Boolean).join("\n\n");
  const title = str(p.n) || (str(p.id) ? `Dam ${str(p.id)}` : "Dam");
  const subtitle = [DAM_KIND_LABEL[kind].split(" (")[0], str(p.pp), `${DAM_HAZARD_SHORT[hz]} hazard potential`, str(p.st)].filter(Boolean).join(" · ");
  const owner = str(p.ow);
  const peek = [str(p.ty) ? `${str(p.ty)} dam` : "Dam", str(p.pp), owner ? `${owner} owner` : null, doubt ? "Location uncertain" : null].filter(Boolean).join(" · ");
  return { title, subtitle, peek, body, stats, facts, sourceTag: "USACE NID", sourceUrl: DAM_SOURCE_URL };
}

/** Status line: counts and the data's date (RENDERING & MOTION LAW V). */
export function damStatusNote(meta: { source_date?: string; summary?: { count?: number; by_hazard?: Record<string, number> } } | null): string {
  const s = meta?.summary || {};
  const h = s.by_hazard || {};
  const n = (k: string) => (h[k] ?? 0).toLocaleString("en-US");
  return `${(s.count ?? 0).toLocaleString("en-US")} US dams (USACE NID, national file of ${meta?.source_date || "n/a"}): ${n("H")} high, ${n("S")} significant, ${n("L")} low, ${n("U")} undetermined hazard potential. Symbol = dam type, colour = hazard potential if it failed (not condition). Biggest dams at every zoom, every dam from zoom 9.`;
}
