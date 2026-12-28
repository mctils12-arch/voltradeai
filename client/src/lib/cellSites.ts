// Cell sites layer (`cell_sites`): the antenna places written into phone
// companies' US cellular licences. RAW overlay: positions, heights and licence
// holders as filed with the FCC; nothing inferred.
//
// Data: client/public/cellsites/cell_sites.json, built by
// scripts/cell_sites_build.py from the FCC licence locations HIFLD compiled (US
// public domain, last edition 2025-08-25). A licence lists the sites that set
// the edge of its area, so most city rooftops are absent; the legend and every
// card say so.
//
// SYMBOLS NOT DOTS: the communication-towers glyph of the structure's class;
// colour = whose licence. Hermetic (no React, no maplibre import).

import { TOWER_CLASS_ICON, TOWER_CLASS_LABEL, TOWER_CLASS_ORDER, type TowerClass } from "./commTowers.ts";
import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";

export type CellCarrier = "att" | "verizon" | "usc" | "other";
export const CELL_CARRIER_ORDER: readonly CellCarrier[] = ["att", "verizon", "usc", "other"];
export const CELL_CARRIER_LABEL: Readonly<Record<CellCarrier, string>> = {
  att: "AT&T licence", verizon: "Verizon licence", usc: "UScellular licence", other: "Another or local company's licence",
};
export const CELL_CARRIER_COLOR: Readonly<Record<CellCarrier, string>> = {
  att: "#38bdf8", verizon: "#f87171", usc: "#a78bfa", other: "#cbd5e1",
};
/** Only a name that says so. A partnership whose owner is not in its name stays "other": the card gives the filed name. */
export function cellCarrier(holder: string): CellCarrier {
  const n = holder.toUpperCase();
  if (/AT&T|CINGULAR/.test(n)) return "att";
  // companies Verizon bought, still named on their old licences
  if (/VERIZON|CELLCO|^ALLTEL|D\/B\/A ALLTEL|^COMMNET|^RURAL CELLULAR CORPORATION|^BELL ATLANTIC MOBILE|^GTE MOBILNET|^AIRTOUCH/.test(n)) return "verizon";
  if (/^USCOC|^UNITED STATES CELLULAR/.test(n)) return "usc";
  return "other";
}

/** Declared cap (RENDERING & MOTION LAW IV); equals the build script's MAX_FEATURES. */
export const CELL_SITES_MAX_FEATURES = 40000;
export const CELL_SITES_ID = "cell-sites";
export const CELL_SITES_URL = "/cellsites/cell_sites.json";
export const CELL_SITES_ATTRIBUTION = "FCC cellular licences, compiled by HIFLD (public domain)";
export const CELL_SITES_LIMIT_NOTE = "Not every cell site: a licence lists the sites that set the edge of its area, so most city rooftops are missing.";

/** [lat, lon, class, height m (0 = not stated), FCC tower registration (0 = none), place, [holder index, call sign, FCC licence id][]] */
export type CellRow = [number, number, TowerClass, number, number, string, [number, string, number][]];
export interface CellDoc { built_at?: string; as_of?: string | null; filings?: number; count?: number; on_buildings?: number; unregistered?: number; holders?: string[]; rows?: CellRow[] }

const carriersOf = (r: CellRow, doc: CellDoc): CellCarrier[] => {
  const has = new Set(r[6].map(([h]) => cellCarrier(doc.holders?.[h] ?? "")));
  return CELL_CARRIER_ORDER.filter((c) => has.has(c));
};

/** From this zoom on every site is in the picture. */
export const CELL_SITES_ALL_ZOOM = 9;
const CELL_PX = 8;
/**
 * The lowest zoom each point is worth handing to the map: the first in its 8-pixel square there (a site on a building
 * goes first). Symbols are about 10 pixels wide and may not overlap below zoom 9, so the map would work out the others'
 * places on every frame only to hide them.
 */
export function firstZooms(points: readonly (readonly [lon: number, lat: number, first: boolean])[]): number[] {
  const out = new Array<number>(points.length).fill(CELL_SITES_ALL_ZOOM);
  const order = points.map((_, i) => i).sort((a, b) => Number(points[b][2]) - Number(points[a][2]) || a - b);
  const xy = points.map(([lon, lat]) => { const s = Math.sin((Math.max(-85, Math.min(85, lat)) * Math.PI) / 180); return [(lon + 180) / 360, 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)]; });
  for (let z = CELL_SITES_ALL_ZOOM - 1; z >= 0; z--) {
    const n = (512 * 2 ** z) / CELL_PX, seen = new Set<number>();
    for (const i of order) { const k = Math.floor(xy[i][0] * n) * 1e6 + Math.floor(xy[i][1] * n); if (!seen.has(k)) { seen.add(k); out[i] = z; } }
  }
  return out;
}

/** GeoJSON for the symbol layer (capped; bad positions dropped): row index, class, first carrier and first zoom only. */
export function cellFeatures(doc: CellDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = doc?.rows || [], features: { type: "Feature"; properties: { i: number; k: TowerClass; c: CellCarrier; z: number }; geometry: { type: "Point"; coordinates: [number, number] } }[] = [];
  for (let i = 0; i < rows.length && features.length < CELL_SITES_MAX_FEATURES; i++) {
    const r = rows[i];
    if (!Number.isFinite(r[0]) || !Number.isFinite(r[1]) || Math.abs(r[0]) > 90 || Math.abs(r[1]) > 180) continue;
    features.push({ type: "Feature", properties: { i, k: r[2], c: carriersOf(r, doc!)[0] ?? "other", z: 0 }, geometry: { type: "Point", coordinates: [r[1], r[0]] } });
  }
  firstZooms(features.map((f) => [...f.geometry.coordinates, f.properties.k === "building"] as const)).forEach((z, i) => { features[i].properties.z = z; });
  return { type: "FeatureCollection", features };
}

/** One symbol layer. Symbols may not overlap below zoom 9, and one on a building is placed first: it is the rarer find. */
export function cellLayerDef(): Record<string, unknown> {
  const icons = TOWER_CLASS_ORDER.flatMap((k) => [k, TOWER_CLASS_ICON[k]]);
  const colors = CELL_CARRIER_ORDER.filter((c) => c !== "other").flatMap((c) => [c, CELL_CARRIER_COLOR[c]]);
  return {
    id: CELL_SITES_ID, type: "symbol", source: CELL_SITES_ID,
    filter: ["<=", ["get", "z"], ["floor", ["zoom"]]],
    layout: {
      "icon-image": ["match", ["get", "k"], ...icons, TOWER_CLASS_ICON.other],
      "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.3, 8, 0.45, 13, 0.7],
      "icon-allow-overlap": ["step", ["zoom"], false, 9, true],
      "symbol-sort-key": ["match", ["get", "k"], "building", 1, 2],
    },
    paint: { "icon-color": ["match", ["get", "c"], ...colors, CELL_CARRIER_COLOR.other], "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface CellMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}
export function addCellSitesLayer(map: CellMap, doc: CellDoc): void {
  if (!map.getSource(CELL_SITES_ID)) map.addSource(CELL_SITES_ID, { type: "geojson", data: cellFeatures(doc), attribution: CELL_SITES_ATTRIBUTION });
  if (!map.getLayer(CELL_SITES_ID)) map.addLayer(cellLayerDef());
}
/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeCellSitesLayer(map: CellMap): boolean {
  try {
    if (map.getLayer(CELL_SITES_ID)) map.removeLayer(CELL_SITES_ID);
    if (map.getSource(CELL_SITES_ID)) map.removeSource(CELL_SITES_ID);
    return true;
  } catch (e) { console.warn("[cell sites] teardown", e); return false; }
}

export interface CellCard { title: string; subtitle: string; body: string; stats: { label: string; value: string }[]; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string }

/** The click card, from the row the clicked feature points at (`i`). */
export function cellSiteDetail(i: number, doc: CellDoc | null | undefined, units: UnitSystem = getUnits()): CellCard | null {
  const r = doc?.rows?.[i];
  if (!r || !doc) return null;
  const [lat, lon, cls, h, asr, place, licences] = r;
  const height = h > 0 ? fmtMeters(h, 0, units) : null;
  const facts = licences.map(([holder, call]) => ({ label: "Licence holder", value: `${doc.holders?.[holder] ?? "not stated"}${call ? ` (call sign ${call})` : ""}` }));
  facts.push(
    { label: "Structure", value: cls === "other" ? "not stated" : TOWER_CLASS_LABEL[cls] },
    { label: "Height of the structure", value: height ?? "not stated" },
    { label: "FCC tower registration", value: asr ? String(asr) : "none in the licence, so it is not in the communication towers layer" },
    { label: "Position", value: `${lat.toFixed(5)}, ${lon.toFixed(5)}, as filed (to about 3 m)` },
    { label: "Data date", value: `${doc.as_of ?? "unknown"}, the last edition HIFLD published` },
  );
  const id = licences[0]?.[2];
  return {
    title: place ? `Cell site, ${place}` : "Cell site",
    subtitle: carriersOf(r, doc).map((c) => CELL_CARRIER_LABEL[c]).join(" · "),
    body: `RAW: an antenna place written into an FCC cellular licence. ${CELL_SITES_LIMIT_NOTE} The holder is the name on the licence, which can be a company since bought by another.`,
    stats: height ? [{ label: "Height", value: height }] : [], facts, sourceTag: "FCC",
    sourceUrl: id ? `https://wireless2.fcc.gov/UlsApp/UlsSearch/license.jsp?licKey=${id}` : "https://www.fcc.gov/wireless/systems-utilities/universal-licensing-system",
  };
}

/** Layers-panel status line: counts and the data age (Law V). */
export function cellSitesStatusNote(doc: CellDoc | null | undefined): string {
  const n = (v: number | undefined): string => (v ?? 0).toLocaleString("en-US");
  return `${n(doc?.count)} cell sites from ${n(doc?.filings)} licence entries: ${n(doc?.on_buildings)} on a building, ${n(doc?.unregistered)} with no FCC tower registration. Data of ${doc?.as_of ?? "unknown date"}. ${CELL_SITES_LIMIT_NOTE}`;
}
