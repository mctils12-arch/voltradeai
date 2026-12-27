// Power outages layer (`power_outages`): customers without power now, by US county. RAW: counts as the utilities publish
// them, read by server/powerOutages.ts from MassOutage; the only thing worked out here is the share and the color.
// A county with no color has no reported outage OR no utility that publishes one: the legend and the note say so.
// County shapes: /api/data/us-counties (the Census file the cancer-rates layer ships), fetched only when the layer is on.
// The fill follows the shared choropleth rule (choroplethStyle.ts): capped, outline only once zoomed in.
import { feature } from "topojson-client";
import { CHOROPLETHS, choroplethOutlinePaint } from "./choroplethStyle.ts";
import { fmtDateTime, type ClockOpts } from "./timeDisplay.ts";

export const OUTAGE_ID = "power-outages";
export const OUTAGE_FILL_ID = CHOROPLETHS.power_outages.fillId, OUTAGE_LINE_ID = CHOROPLETHS.power_outages.outlineId, OUTAGE_SYM_ID = `${OUTAGE_ID}-sym`, OUTAGE_PT_ID = `${OUTAGE_ID}-pt`;
export const OUTAGE_URL = "/api/data/power-outages", COUNTIES_URL = "/api/data/us-counties";
export const OUTAGE_POLL_MS = 5 * 60_000;
export const OUTAGE_ICON = "vt-outage";
export const OUTAGE_SOURCE_URL = "https://massoutage.com/";
export const OUTAGE_ATTRIBUTION = `<a href="${OUTAGE_SOURCE_URL}" target="_blank" rel="noopener">Power outages: MassOutage</a>`;
/** Declared caps (RENDERING & MOTION LAW IV): there are 3,231 counties in the file. */
export const maxFeatures = 3300, vramBudget = 24;

/** From this share of customers on; the last row is "share not known". */
export const OUTAGE_BANDS = [
  { min: 0, color: "#facc15", label: "Under 1% of customers without power" },
  { min: 1, color: "#fb923c", label: "1 to 3%" },
  { min: 3, color: "#f97316", label: "3 to 10%" },
  { min: 10, color: "#ef4444", label: "10 to 25%" },
  { min: 25, color: "#be123c", label: "25 to 50%" },
  { min: 50, color: "#a21caf", label: "Half or more" },
] as const;
export const OUTAGE_UNKNOWN = { color: "#94a3b8", label: "Out, but the share is not known" } as const;
/** A county gets a symbol from here on, or from 1% of its customers. */
export const SYMBOL_OUT = 500;

export interface OutageUtility { name: string | null; out: number; etr: string | null; old: boolean }
export interface OutageCounty { fips: string; out: number; pct: number | null; customers: number | null; utilities: OutageUtility[] }
export interface OutageDoc { read_at?: string | null; error?: string | null; count?: number; out?: number; old_out?: number; old_counties?: number; counties?: OutageCounty[] }
type Pos = [number, number];
interface Geometry { type: "Polygon" | "MultiPolygon"; coordinates: Pos[][] | Pos[][][] }
export interface CountyShape { name: string; state: string; geometry: Geometry; center: Pos }

/** Middle of the biggest piece, by area. */
export function centerOf(g: Geometry): Pos {
  let best = -1, at: Pos = [0, 0];
  for (const poly of (g.type === "Polygon" ? [g.coordinates] : g.coordinates) as Pos[][][]) {
    let a = 0, x = 0, y = 0; const r = poly[0], [ox, oy] = r[0];
    for (let i = 0; i + 1 < r.length; i++) { const px = r[i][0] - ox, py = r[i][1] - oy, qx = r[i + 1][0] - ox, qy = r[i + 1][1] - oy, k = px * qy - qx * py; a += k; x += (px + qx) * k; y += (py + qy) * k; }
    if (Math.abs(a) > best) { best = Math.abs(a); at = a ? [ox + x / (3 * a), oy + y / (3 * a)] : [ox, oy]; }
  }
  return at;
}

/** "Polk County", "Orleans Parish"; independent cities (codes from 500) and Alaska's and Puerto Rico's areas keep their bare name. */
export const countyName = (fips: string, name: string): string => {
  const st = fips.slice(0, 2);
  return st === "02" || st === "72" || st === "11" || Number(fips.slice(2)) >= 500 ? name : `${name} ${st === "22" ? "Parish" : "County"}`;
};

/** FIPS code -> name, state and shape, from the Census TopoJSON. */
export function countyShapes(topology: unknown): Map<string, CountyShape> {
  const t = topology as Parameters<typeof feature>[0] & { objects: Record<string, Parameters<typeof feature>[1]> & { states: { geometries: { id: string; properties: { name: string } }[] } } };
  const states = new Map(t.objects.states.geometries.map((g) => [g.id, g.properties.name]));
  const out = new Map<string, CountyShape>();
  for (const f of (feature(t, t.objects.counties) as unknown as { features: { id: string; properties: { name: string }; geometry: Geometry | null }[] }).features) {
    if (f.geometry) out.set(f.id, { name: countyName(f.id, f.properties.name), state: states.get(f.id.slice(0, 2)) ?? "", geometry: f.geometry, center: centerOf(f.geometry) });
  }
  return out;
}

export const bandOf = (pct: number | null): number => (pct == null ? -1 : OUTAGE_BANDS.reduce((b, x, i) => (pct >= x.min ? i : b), 0));
/** 940, 1.2k, 38k */
export const shortCount = (n: number): string => (n < 1000 ? String(n) : n < 9950 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n / 1000)}k`);

/** Shapes of the affected counties, and a symbol for the ones worth finding from far out. */
export function outageSources(d: OutageDoc | null | undefined, shapes: ReadonlyMap<string, CountyShape>): { areas: { type: "FeatureCollection"; features: unknown[] }; points: { type: "FeatureCollection"; features: unknown[] }; undrawn: number } {
  const areas: unknown[] = [], points: unknown[] = []; let undrawn = 0;
  for (const c of (d?.counties ?? []).slice(0, maxFeatures)) {
    const s = shapes.get(c.fips);
    if (!s) { undrawn++; continue; }
    const properties = { f: c.fips, b: bandOf(c.pct), o: c.out, t: shortCount(c.out) };
    areas.push({ type: "Feature", geometry: s.geometry, properties });
    if (c.out >= SYMBOL_OUT || (c.pct ?? 0) >= 1) points.push({ type: "Feature", geometry: { type: "Point", coordinates: s.center }, properties });
  }
  return { areas: { type: "FeatureCollection", features: areas }, points: { type: "FeatureCollection", features: points }, undrawn };
}

/** Bigger outage, bigger symbol: twice the size from 500 to 50,000 customers. */
const bySize = (k: number): unknown[] => ["interpolate", ["linear"], ["log10", ["max", 500, ["get", "o"]]], 2.7, k, 4.7, k * 2];
const color = (): unknown[] => ["match", ["get", "b"], ...OUTAGE_BANDS.flatMap((b, i) => [i, b.color]), OUTAGE_UNKNOWN.color];
export function outageLayerDefs(fillOpacity: unknown): Record<string, unknown>[] {
  return [
    { id: OUTAGE_FILL_ID, type: "fill", source: OUTAGE_ID, paint: { "fill-color": color(), "fill-opacity": fillOpacity } },
    { id: OUTAGE_LINE_ID, type: "line", source: OUTAGE_ID, paint: choroplethOutlinePaint(CHOROPLETHS.power_outages, color()) },
    {
      id: OUTAGE_SYM_ID, type: "symbol", source: OUTAGE_PT_ID,
      layout: {
        "icon-image": OUTAGE_ICON, "icon-size": ["interpolate", ["linear"], ["zoom"], 3, bySize(0.5), 9, bySize(0.8)],
        "text-field": ["get", "t"], "text-size": 11, "text-offset": [0, 1.1], "text-anchor": "top", "text-optional": true, "text-font": ["Open Sans Semibold"],
        "symbol-sort-key": ["-", 0, ["get", "o"]],
      },
      paint: { "icon-color": color(), "icon-halo-color": "#0b1220", "icon-halo-width": 1.2, "text-color": "#f8fafc", "text-halo-color": "#0b1220", "text-halo-width": 1.4 },
    },
  ];
}

export interface OutageMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}
let attached: OutageMap | null = null;
export function addOutageLayers(map: OutageMap, d: OutageDoc, shapes: ReadonlyMap<string, CountyShape>, fillOpacity: unknown, beforeId?: string): number {
  attached = map;
  const { areas, points, undrawn } = outageSources(d, shapes);
  for (const [id, data] of [[OUTAGE_ID, areas], [OUTAGE_PT_ID, points]] as const) {
    const s = map.getSource(id) as { setData?: (x: unknown) => void } | undefined;
    if (s?.setData) s.setData(data); else map.addSource(id, { type: "geojson", data, ...(id === OUTAGE_ID ? { attribution: OUTAGE_ATTRIBUTION } : {}) });
  }
  for (const def of outageLayerDefs(fillOpacity)) if (!map.getLayer(String(def.id))) map.addLayer(def, def.type === "symbol" ? undefined : beforeId);
  return undrawn;
}
/** Teardown (Law IV): layers, then sources; false when the style is already gone. */
export function removeOutageLayers(map: OutageMap): boolean {
  try {
    for (const id of [OUTAGE_SYM_ID, OUTAGE_LINE_ID, OUTAGE_FILL_ID]) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of [OUTAGE_PT_ID, OUTAGE_ID]) if (map.getSource(id)) map.removeSource(id);
    return true;
  } catch { return false; /* the map is already gone */ }
}
export function dispose(): void { if (attached) removeOutageLayers(attached); attached = null; }

export const fmtShare = (pct: number | null): string => (pct == null ? "not known" : pct < 0.1 ? "under 0.1%" : `${pct.toFixed(pct < 10 ? 1 : 0)}%`);
const n = (x: number): string => x.toLocaleString("en-US");

export interface OutageCard { title: string; subtitle: string; body: string; stats: { label: string; value: string }[]; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string }
export function outageDetail(fips: string, d: OutageDoc | null | undefined, shapes: ReadonlyMap<string, CountyShape>, clock: ClockOpts = {}): OutageCard | null {
  const c = d?.counties?.find((x) => x.fips === fips), s = shapes.get(fips);
  if (!c || !s) return null;
  const facts = c.utilities.slice(0, 8).map((u) => ({
    label: u.name ?? "Utility not named",
    value: u.old ? `${n(u.out)} out in an old reading, not counted` : `${n(u.out)} out${u.etr ? `, the utility expects power back by ${fmtDateTime(Date.parse(u.etr), clock)}` : ""}`,
  }));
  if (c.utilities.length > 8) facts.push({ label: "Other utilities", value: String(c.utilities.length - 8) });
  facts.push({ label: "Customers in the county", value: c.customers ? n(c.customers) : "not known" }, { label: "Read", value: d?.read_at ? fmtDateTime(Date.parse(d.read_at), clock) : "not known" });
  return {
    title: `${s.name}, ${s.state}`, subtitle: `${n(c.out)} customers without power`,
    body: "RAW: customers without power as the utilities publish it, added up by county by MassOutage. A customer is a meter: a home or a business, not a person. Not an official count.",
    stats: [{ label: "Without power", value: n(c.out) }, { label: "Of the county", value: fmtShare(c.pct) }], facts, sourceTag: "MassOutage", sourceUrl: OUTAGE_SOURCE_URL,
  };
}

/** The layers-panel line: how many, how old, what is missing. */
export function outageStatusNote(d: OutageDoc | null | undefined, undrawn = 0, now: number = Date.now()): string {
  const age = d?.read_at ? Math.max(0, Math.round((now - Date.parse(d.read_at)) / 60_000)) : null;
  return [
    `${n(d?.out ?? 0)} customers without power in ${n(d?.count ?? 0)} counties${age == null ? "" : `, read ${age} min ago`}.`,
    "US only. A county with no color has no reported outage, or no utility there publishes one.",
    d?.old_out ? `${n(d.old_out)} more in ${n(d.old_counties ?? 0)} counties come from old readings and are left out.` : "",
    undrawn ? `Counties with no shape here, not drawn: ${undrawn}.` : "",
    d?.error ? "The last refresh failed, trying again." : "",
  ].filter(Boolean).join(" ");
}
