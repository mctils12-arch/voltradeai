// Data centers layer (2026-12-16): every facility OpenStreetMap maps as a data
// center (telecom= / building= data_center or data_centre), worldwide. One
// SYMBOL (a server rack, SYMBOLS NOT DOTS) for the kind; colour = the second
// dimension, whether OSM names an operator; the legend is rendered from the
// same icon registry the map draws.
//
// Data: client/public/datacenters/data_centers.json, built by
// scripts/data_centers_build.py (© OpenStreetMap contributors, ODbL). RAW
// overlay: what OSM maps, nothing inferred; facilities OSM has not mapped are
// absent and the card says so. The nearest mapped power substation on the card
// is a geometric fact from the same OSM extract, NOT a confirmed supply.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/dataCenters.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { fmtKm, fmtMeters, fmtSquareMeters, getUnits, type UnitSystem } from "./units.ts";
import { fixedSource } from "./leanPoints.ts";
import { dropShapes, SHAPES_LAYER } from "./leanShapes.ts";

export type DcOperatorClass = "named" | "unnamed";
export const DC_OPERATOR_ORDER: readonly DcOperatorClass[] = ["named", "unnamed"];
export const DC_ICON = "vt-data-center";
export const DC_COLOR: Readonly<Record<DcOperatorClass, string>> = {
  named: "#a78bfa",   // violet: operator tagged in OSM
  unnamed: "#94a3b8", // slate: no operator tagged
};
export const DC_LABEL: Readonly<Record<DcOperatorClass, string>> = {
  named: "Data center, operator mapped",
  unnamed: "Data center, no operator in OSM",
};

/** Declared cap (RENDERING & MOTION LAW IV); equals the build script's MAX_FEATURES. */
export const DATA_CENTER_MAX_FEATURES = 40000;
export const DATA_CENTER_SOURCE_ID = "data-centers";
export const DATA_CENTER_LAYER_ID = "data-centers";
export const DATA_CENTER_URL = "/datacenters/data_centers.json";
export const DATA_CENTER_ATTRIBUTION = "© OpenStreetMap contributors, ODbL";
export const DC_COVERAGE_NOTE = "OSM-mapped; unlisted facilities not included.";
export const DC_SUBSTATION_NOTE = "nearest mapped, not a confirmed feed";
export const NOT_IN_OSM = "not in OSM";

export interface DcSubstation { o: string; n?: string; v?: string; op?: string; t?: string; d: number }
export interface DcRow {
  k: "outline" | "point"; o: string; lat: number; lon: number; n?: string; op?: string; opwd?: string;
  city?: string; cc?: string; sd?: string; web?: string; pw?: string[]; a?: number; ed?: string;
  tg?: string[]; m?: string[]; sub?: DcSubstation; subhv?: DcSubstation;
}
export interface DcDoc {
  built_at?: string; as_of?: { osm?: string | null; osm_substations?: string | null };
  attribution?: string; licence?: string; substation_radius_m?: number;
  counts?: { outline?: number; point?: number }; with_operator?: number; with_substation?: number; with_hv_substation?: number; merged_points?: number;
  count?: number; rows?: DcRow[];
}

export function dcOperatorClass(r: Pick<DcRow, "op">): DcOperatorClass {
  return r.op && r.op.trim() ? "named" : "unnamed";
}

/** GeoJSON for the symbol layer (capped; bad positions dropped). Properties are the row index and the colour class only. */
export function dcFeatures(doc: DcDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = doc?.rows || [];
  const features: unknown[] = [];
  for (let i = 0; i < rows.length && features.length < DATA_CENTER_MAX_FEATURES; i++) {
    const r = rows[i];
    if (!Number.isFinite(r.lat) || !Number.isFinite(r.lon) || Math.abs(r.lat) > 90 || Math.abs(r.lon) > 180) continue;
    features.push({ type: "Feature", properties: { i, c: dcOperatorClass(r) }, geometry: { type: "Point", coordinates: [r.lon, r.lat] } });
  }
  return { type: "FeatureCollection", features };
}

export function dcColorExpression(): unknown[] {
  return ["match", ["get", "c"], "named", DC_COLOR.named, DC_COLOR.unnamed];
}

/** One symbol layer. Below z5 symbols may not overlap (named operators placed first, so a dense metro reads as
 *  a cluster of points rather than a smear); from z5 every facility draws. */
export function dcLayerDef(): Record<string, unknown> {
  return {
    id: DATA_CENTER_LAYER_ID, type: "symbol", source: DATA_CENTER_SOURCE_ID, "source-layer": SHAPES_LAYER,
    layout: {
      "icon-image": DC_ICON,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 1, 0.26, 6, 0.42, 12, 0.62],
      "icon-allow-overlap": ["step", ["zoom"], false, 5, true],
      "symbol-sort-key": ["match", ["get", "c"], "named", 1, 2],
    },
    paint: { "icon-color": dcColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface DcMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

export function addDataCenterLayer(map: DcMap, doc: DcDoc): void {
  if (!map.getSource(DATA_CENTER_SOURCE_ID)) map.addSource(DATA_CENTER_SOURCE_ID, { ...fixedSource(DATA_CENTER_SOURCE_ID, dcFeatures(doc)), attribution: DATA_CENTER_ATTRIBUTION });
  if (!map.getLayer(DATA_CENTER_LAYER_ID)) map.addLayer(zoomedInOnly(dcLayerDef()));
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeDataCenterLayer(map: DcMap): boolean {
  try {
    if (map.getLayer(DATA_CENTER_LAYER_ID)) map.removeLayer(DATA_CENTER_LAYER_ID);
    if (map.getSource(DATA_CENTER_SOURCE_ID)) map.removeSource(DATA_CENTER_SOURCE_ID);
    dropShapes(DATA_CENTER_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** "n123" / "w45" / "r6" → the OSM browse URL. */
export function osmUrl(o: string): string | null {
  const m = /^([nwr])(\d+)$/.exec(o || "");
  if (!m) return null;
  return `https://www.openstreetmap.org/${m[1] === "n" ? "node" : m[1] === "w" ? "way" : "relation"}/${m[2]}`;
}

/** OSM voltage "230000;34500" (volts) → "230 kV / 34.5 kV"; unparseable text is shown as mapped. */
export function voltageWords(v: string | null | undefined): string | null {
  if (!v) return null;
  const parts = v.split(/[;,]/).map((x) => x.trim()).filter(Boolean);
  const out = parts.map((p) => {
    const n = Number(p);
    if (!Number.isFinite(n) || n <= 0) return p;
    return n >= 1000 ? `${Number((n / 1000).toPrecision(4))} kV` : `${n} V`;
  });
  return out.join(" / ") || null;
}

/** A distance in metres: metres/feet under 1 km, km/mi above (units preference). */
export function distWords(m: number, units: UnitSystem = getUnits()): string {
  return m < 1000 ? fmtMeters(m, 0, units) : fmtKm(m / 1000, 1, units);
}

export interface DcCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[];
  facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card, from the row the clicked feature points at (`i`). */
export function dataCenterDetail(i: number, doc: DcDoc | null | undefined, units: UnitSystem = getUnits()): DcCard | null {
  const r = doc?.rows?.[i];
  if (!r || !Number.isFinite(r.lat)) return null;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Operator", r.op || NOT_IN_OSM);
  add("Place", [r.city, r.cc].filter(Boolean).join(", ") || null);
  add("Opened (start_date)", r.sd || null);
  if (r.a) add("Mapped footprint", `${fmtSquareMeters(r.a, units)} (the outline as drawn in OSM)`);
  if (r.pw?.length) add("Power / capacity tags", r.pw.join("; "));
  add("Website", r.web || null);
  const radius = distWords(doc?.substation_radius_m || 5000, units);
  const subWords = (s: DcSubstation) => {
    const kind = s.t ? `${s.t.replace(/_/g, " ")} substation` : null;
    return `${[s.n || "unnamed", voltageWords(s.v), kind, s.op].filter(Boolean).join(", ")}: ${distWords(s.d, units)} away`;
  };
  add("Nearest mapped high-voltage substation", r.subhv
    ? `${subWords(r.subhv)} (${DC_SUBSTATION_NOTE}; ≥100 kV mapped or tagged transmission)`
    : `none mapped within ${radius} (≥100 kV or tagged transmission)`);
  add("Nearest mapped substation (any)", !r.sub ? `none mapped within ${radius}`
    : r.subhv && r.sub.o === r.subhv.o ? "the high-voltage substation above"
    : `${subWords(r.sub)} (${DC_SUBSTATION_NOTE}; often a local distribution substation)`);
  add("Position", `${r.lat.toFixed(5)}, ${r.lon.toFixed(5)} — ${r.k === "outline"
    ? "a point inside the building or site outline mapped in OSM"
    : "position approximate: a single point placed by a mapper, with no building outline. When we checked 15 such points against imagery, 3 stood on no building"}`);
  add("Mapped as", (r.tg || []).join(", ") || null);
  if (r.m?.length) add("Merged OSM points", `${r.m.length} point${r.m.length > 1 ? "s" : ""} inside this outline (${r.m.join(", ")}), kept as one facility`);
  add("Last edit in OSM", r.ed || null);
  add("Source", `OpenStreetMap (${DATA_CENTER_ATTRIBUTION}); snapshot of ${(doc?.as_of?.osm || doc?.built_at || "").slice(0, 10) || "unknown date"}`);
  const stats: { label: string; value: string }[] = [];
  if (r.subhv) stats.push({ label: "HV substation", value: distWords(r.subhv.d, units) });
  if (r.a) stats.push({ label: "Footprint", value: fmtSquareMeters(r.a, units) });
  return {
    title: (r.n || "").trim() || (r.op ? `${r.op} data center` : "Data center (unnamed in OSM)"),
    subtitle: DC_LABEL[dcOperatorClass(r)],
    body: `A data center as mapped in OpenStreetMap. ${DC_COVERAGE_NOTE}\n\n© OpenStreetMap contributors, ODbL.`,
    stats, facts,
    sourceTag: "OSM",
    sourceUrl: osmUrl(r.o) || "https://www.openstreetmap.org/copyright",
  };
}

/** Layers-panel status line: counts and the data age (Law V). */
export function dataCenterStatusNote(doc: DcDoc | null | undefined, units: UnitSystem = getUnits()): string {
  const n = doc?.count ?? doc?.rows?.length ?? 0;
  const ops = doc?.with_operator ?? 0;
  const subs = doc?.with_hv_substation ?? 0;
  const asOf = (doc?.as_of?.osm || "").slice(0, 10);
  return `${n.toLocaleString("en-US")} data centers mapped in OSM (${ops.toLocaleString("en-US")} with an operator; ${subs.toLocaleString("en-US")} with a mapped high-voltage substation within ${distWords(doc?.substation_radius_m || 5000, units)}). OSM data of ${asOf || "unknown date"}, snapshot built ${(doc?.built_at || "").slice(0, 10) || "unknown date"}. ${DC_COVERAGE_NOTE}`;
}
