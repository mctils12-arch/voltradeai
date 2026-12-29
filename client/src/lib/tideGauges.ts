// TIDE / WATER-LEVEL GAUGES layer (2026-12-16, map work order item 17): NOAA
// CO-OPS water-level stations — the latest observed water level, the
// astronomical tide predicted for that minute, and "observed minus
// predicted" (the residual: storm surge, wind set-up, river flow or a gauge
// fault; we name it the difference and nothing more). server/coopsTides.ts
// polls CO-OPS politely, once per server.
//
// SYMBOL (SYMBOLS NOT DOTS): a tide staff (a graduated board standing in the
// water), coloured by the residual: blues below the prediction, white near
// it, amber to red above it (surge). Grey = no residual (Great Lakes: CO-OPS
// publishes no tide prediction there; or no reading in the last sweep).
//
// Hermetic (no React, no maplibre): `npx tsx --test client/src/lib/tideGauges.test.ts`.

import { AT_SEA, zoomedInOnly } from "./farPoints.ts";
import { fmtMeters, getUnits, splitUnit, type UnitSystem } from "./units.ts";
import { twoToneIcon } from "./mapIcons.ts";
import { fmtClockDay, fmtRelative } from "./timeDisplay.ts";

export const TIDE_SOURCE_ID = "tide-gauges";
export const TIDE_LAYER_ID = "tide-gauges-sym";
export const TIDE_ICON = "vt-tide-gauge";
/** Law IV: declared caps (CO-OPS lists ~300 water-level stations). */
export const TIDE_MAX_FEATURES = 1000;
export const TIDE_VRAM_BUDGET_BYTES = 256 * 1024;
export const TIDE_POLL_MS = 5 * 60_000;
export const TIDE_ATTRIBUTION = "NOAA CO-OPS";
export const NOT_PUBLISHED = "not published";

/** Residual classes in metres (observed minus predicted), lower bound inclusive. */
export const RESID_BINS: ReadonlyArray<{ key: string; min: number; max: number; color: string }> = [
  { key: "low2", min: -Infinity, max: -0.3, color: "#2563eb" },
  { key: "low1", min: -0.3, max: -0.1, color: "#7dd3fc" },
  { key: "near", min: -0.1, max: 0.1, color: "#e2e8f0" },
  { key: "high1", min: 0.1, max: 0.3, color: "#fbbf24" },
  { key: "high2", min: 0.3, max: 0.6, color: "#f97316" },
  { key: "high3", min: 0.6, max: Infinity, color: "#ef4444" },
];
export const RESID_NONE_COLOR = "#64748b";

export function residClass(m: number | null | undefined): string {
  if (m == null || !Number.isFinite(m)) return "none";
  return (RESID_BINS.find((b) => m >= b.min && m < b.max) ?? RESID_BINS[RESID_BINS.length - 1]).key;
}
export function residColor(m: number | null | undefined): string {
  const k = residClass(m);
  return RESID_BINS.find((b) => b.key === k)?.color ?? RESID_NONE_COLOR;
}

/** Legend rows, worded in the viewer's units. */
export function residLegendRows(units: UnitSystem = getUnits()): Array<{ key: string; color: string; label: string }> {
  const f = (m: number) => fmtMeters(Math.abs(m), 1, units);
  return [
    { key: "low2", color: RESID_BINS[0].color, label: `More than ${f(0.3)} below predicted` },
    { key: "low1", color: RESID_BINS[1].color, label: `${f(0.1)} to ${f(0.3)} below predicted` },
    { key: "near", color: RESID_BINS[2].color, label: `Within ${f(0.1)} of predicted` },
    { key: "high1", color: RESID_BINS[3].color, label: `${f(0.1)} to ${f(0.3)} above predicted` },
    { key: "high2", color: RESID_BINS[4].color, label: `${f(0.3)} to ${f(0.6)} above predicted` },
    { key: "high3", color: RESID_BINS[5].color, label: `More than ${f(0.6)} above predicted (surge)` },
    { key: "none", color: RESID_NONE_COLOR, label: "No residual (Great Lakes, or no recent reading)" },
  ];
}

export interface TidePayload {
  warming_up?: boolean; count?: number; read?: number; sweep_started?: number; sweep_period_s?: number; error?: string | null;
  fields?: string[]; rows?: Array<Array<string | number | null>>;
}

export function tideFeatures(d: TidePayload | null | undefined): { type: "FeatureCollection"; features: Array<{ type: "Feature"; geometry: { type: "Point"; coordinates: [number, number] }; properties: Record<string, string | number> }> } {
  const f = d?.fields || [];
  const I = { id: f.indexOf("id"), lat: f.indexOf("lat"), lon: f.indexOf("lon"), resid: f.indexOf("resid") };
  const out: ReturnType<typeof tideFeatures>["features"] = [];
  for (const r of d?.rows || []) {
    if (out.length >= TIDE_MAX_FEATURES) break;
    const lat = Number(r[I.lat]), lon = Number(r[I.lon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const resid = r[I.resid] == null ? null : Number(r[I.resid]);
    const cls = residClass(resid);
    // larger residuals draw on top where symbols touch
    const k = resid == null || !Number.isFinite(resid) ? 0 : Math.min(9, Math.round(Math.abs(resid) * 10) + 1);
    out.push({ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: { id: String(r[I.id]), c: cls, k } });
  }
  return { type: "FeatureCollection", features: out };
}

export function residColorExpression(): unknown[] {
  return ["match", ["get", "c"], ...RESID_BINS.flatMap((b) => [b.key, b.color]), RESID_NONE_COLOR];
}

export function tideLayerDef(): Record<string, unknown> {
  return {
    id: TIDE_LAYER_ID, type: "symbol", source: TIDE_SOURCE_ID,
    layout: {
      "icon-image": twoToneIcon(TIDE_ICON, residColorExpression()),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.45, 6, 0.62, 10, 0.8],
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      "symbol-sort-key": ["get", "k"],
    },
    paint: { "icon-color": residColorExpression(), "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.3 },
  };
}

export interface TideMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}
export function upsertTideLayer(map: TideMap, d: TidePayload): number {
  const fc = tideFeatures(d);
  const src = map.getSource(TIDE_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  if (src?.setData) src.setData(fc);
  else map.addSource(TIDE_SOURCE_ID, { type: "geojson", data: fc, attribution: TIDE_ATTRIBUTION });
  if (!map.getLayer(TIDE_LAYER_ID)) map.addLayer(zoomedInOnly(tideLayerDef(), AT_SEA));
  return fc.features.length;
}
export function removeTideLayer(map: TideMap | null | undefined): boolean {
  if (!map) return false;
  try {
    if (map.getLayer(TIDE_LAYER_ID)) map.removeLayer(TIDE_LAYER_ID);
    if (map.getSource(TIDE_SOURCE_ID)) map.removeSource(TIDE_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

export function tideStatusNote(d: TidePayload | null | undefined, now: number = Date.now()): string {
  const rows = d?.rows || [];
  const ri = (d?.fields || []).indexOf("resid");
  const surge = rows.filter((r) => Number(r[ri]) >= 0.3).length;
  const mins = d?.sweep_period_s ? Math.round(d.sweep_period_s / 60) : null;
  return `${(d?.count ?? 0).toLocaleString("en-US")} CO-OPS water-level stations, ${(d?.read ?? 0).toLocaleString("en-US")} with a reading${surge ? ` · ${surge} running ${fmtMeters(0.3, 1)} or more above predicted` : ""} · each station re-read about every ${mins ?? "?"} min${d?.sweep_started ? ` (sweep began ${fmtRelative(d.sweep_started, now)})` : ""}${d?.error ? ` · ${d.error}` : ""}`;
}

// ── card ────────────────────────────────────────────────────────────────────
export interface TideStation { id: string; name: string; lat: number; lon: number; state: string | null; tidal: boolean; greatlakes: boolean }
export interface Latest { t: number; v: number; q: string | null; pred: number | null; resid: number | null; readAt: number; err: string | null }
export interface TideDetail {
  station: TideStation; datum: string; latest: Latest | null;
  obs: Array<[number, number]>; pred: Array<[number, number]>; resid: Array<[number, number]>;
  preliminary: boolean; traceAt: number | null; traceError: string | null; predictions: "available" | "none-great-lakes" | "none-published";
}

export const DATUM_WORDS: Readonly<Record<string, string>> = {
  MLLW: "MLLW (mean lower low water, the chart datum)",
  IGLD: "IGLD 1985 (International Great Lakes Datum, height above sea level)",
};

const signed = (m: number, units: UnitSystem) => `${m >= 0 ? "+" : "−"}${fmtMeters(Math.abs(m), 2, units)}`;

export interface TideCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card, buoy-card structure: title, reading time, the reading, the source. */
export function tideCard(d: TideDetail, now: number = Date.now(), units: UnitSystem = getUnits()): TideCard {
  const s = d.station;
  const lastObs = d.obs.length ? d.obs[d.obs.length - 1] : null;
  const l = lastObs ? { t: lastObs[0], v: lastObs[1] } : d.latest && d.latest.t > 0 && Number.isFinite(d.latest.v) ? { t: d.latest.t, v: d.latest.v } : null;
  const lastRes = d.resid.length ? d.resid[d.resid.length - 1] : null;
  const resid = lastRes && l && lastRes[0] === l.t ? lastRes[1] : (d.latest?.t === l?.t ? d.latest?.resid ?? null : null);
  const pred = l && resid != null ? Math.round((l.v - resid) * 1000) / 1000 : null;
  const noPred = d.predictions === "none-great-lakes" ? "CO-OPS publishes no tide prediction for the Great Lakes" : d.predictions === "none-published" ? "No tide prediction published for this station" : null;
  // the unit rides in the label so a chip's value never cuts at phone width (splitUnit, as the satellite chips do)
  const u = splitUnit(fmtMeters(1, 2, units)).unit ?? "";
  const num = (m: number | null) => (m == null ? "—" : splitUnit(fmtMeters(m, 2, units)).num);
  const stats: TideCard["stats"] = [
    { label: `Obs ${u}`, value: l ? num(l.v) : "—" },
    { label: `Pred ${u}`, value: num(pred) },
    { label: `Diff ${u}`, value: resid == null ? "—" : `${resid >= 0 ? "+" : "−"}${num(Math.abs(resid))}` },
    { label: "Age", value: l ? fmtRelative(l.t, now).replace(" ago", "") : "—" },
  ];
  const facts: TideCard["facts"] = [
    { label: "Water level", value: l ? `${fmtMeters(l.v, 2, units)} above ${d.datum}, ${fmtClockDay(l.t, now)}` : "No reading in the last hour" },
    { label: "Predicted tide", value: pred != null ? `${fmtMeters(pred, 2, units)} (astronomical tide for that minute)` : noPred ?? NOT_PUBLISHED },
    { label: "Observed minus predicted", value: resid != null ? `${signed(resid, units)}: the water is ${Math.abs(resid) < 0.005 ? "at" : resid > 0 ? "above" : "below"} the predicted tide (surge, wind set-up, river flow, or a gauge problem)` : noPred ?? NOT_PUBLISHED },
    { label: "Datum", value: DATUM_WORDS[d.datum] ?? d.datum },
    { label: "Data status", value: d.preliminary ? "Preliminary (CO-OPS verifies water levels monthly; values can change)" : "As published" },
    { label: "Station", value: `CO-OPS ${s.id}${s.state ? `, ${s.state}` : ""} · ${s.lat.toFixed(4)}, ${s.lon.toFixed(4)}` },
  ];
  return {
    title: s.name,
    subtitle: `Tide gauge · ${l ? `read ${fmtRelative(l.t, now)}` : "no recent reading"}`,
    body: `NOAA CO-OPS water level, preliminary 6-minute data as published; the predicted tide is CO-OPS's own harmonic prediction. "Observed minus predicted" is the difference of the two, nothing more. Not for navigation.`,
    stats, facts,
    links: [{ label: "CO-OPS station page", href: `https://tidesandcurrents.noaa.gov/waterlevels.html?id=${encodeURIComponent(s.id)}` }],
    sourceTag: "NOAA CO-OPS",
    sourceUrl: "https://tidesandcurrents.noaa.gov/",
  };
}

/** The card a tap opens at once, from the row the layer already holds: the station's name and its latest reading.
 *  The station's own page of data then replaces it, or tideCardUnavailable() says that it could not be read. */
export function tideOpeningCard(id: string, d: TidePayload | null | undefined, now: number = Date.now(), units: UnitSystem = getUnits()): (TideCard & { lat: number; lon: number }) | null {
  const f = d?.fields || [], row = (d?.rows || []).find((r) => String(r[f.indexOf("id")]) === id);
  if (!row) return null;
  const at = (k: string) => (f.indexOf(k) < 0 ? null : row[f.indexOf(k)]);
  const num = (k: string): number | null => { const v = at(k); return v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v); };
  const lat = num("lat"), lon = num("lon"), t = num("t"), v = num("v"), gl = !!num("gl");
  if (lat == null || lon == null) return null;
  const card = tideCard({
    station: { id, name: String(at("name") || `Tide gauge ${id}`), lat, lon, state: at("state") == null ? null : String(at("state")), tidal: !gl, greatlakes: gl },
    datum: String(at("datum") || (gl ? "IGLD" : "MLLW")),
    latest: t != null && v != null ? { t, v, q: null, pred: num("pred"), resid: num("resid"), readAt: now, err: null } : null,
    obs: [], pred: [], resid: [], preliminary: true, traceAt: null, traceError: null, predictions: gl ? "none-great-lakes" : "available",
  }, now, units);
  // what this row does not hold is still being read, so nothing is called unpublished yet
  return { ...card, facts: card.facts.filter((x) => x.value !== NOT_PUBLISHED), lat, lon };
}
export const TIDE_LOADING_NOTE = "Reading the station's last 48 hours…";
export const TIDE_UNAVAILABLE_NOTE = "The station's last 48 hours are unavailable right now.";

/** SVG polyline points for a series in a w×h box with a shared y range. */
export function tracePath(pts: Array<[number, number]>, w: number, h: number, t0: number, t1: number, lo: number, hi: number): string {
  if (!pts.length) return "";
  const span = t1 - t0 || 1, yr = hi - lo || 1;
  return pts.map(([t, v]) => `${(((t - t0) / span) * w).toFixed(1)},${(h - ((v - lo) / yr) * (h - 2) - 1).toFixed(1)}`).join(" ");
}

/** Shared y range over the given series, padded a little; null when there is nothing to draw. */
export function yRange(...series: Array<Array<[number, number]>>): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const [, v] of s) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!Number.isFinite(lo)) return null;
  const pad = Math.max(0.05, (hi - lo) * 0.08);
  return [lo - pad, hi + pad];
}
