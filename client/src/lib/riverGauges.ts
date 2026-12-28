// riverGauges — the national USGS streamgage layer's logic (EXTENDS the
// `rivergauges` layer: 14 barge-corridor gauges → every USGS real-time gage,
// the corridor kept as a filter). Pure + hermetic so it tests without a map:
// wire-row decode, the Law IV cap, the symbol colour ramp + legend classes,
// the 24–72 h trend, and the card's stat chips / body text (units through
// lib/units.ts, times through lib/timeDisplay.ts).
//
// Server: server/usgsWaterNational.ts (/api/data/rivergauges/national and
// /api/data/rivergauges/site/:site). RAW overlay — readings as published,
// no predictive claim; the low-water barge signal stays gate-2-locked.

import { downsampleByImportance } from "../render/layerContract.ts";
import { fmtCubicMetersPerSec, fmtMeters, CFS_TO_M3S, M_PER_FT, type UnitSystem, getUnits, splitUnit } from "./units.ts";
import { fmtRelative } from "./timeDisplay.ts";

// ── Law IV declaration ──────────────────────────────────────────────────────
/** ~10.6k live sites on 2026-12-16 (17k with metadata); the cap leaves
 *  headroom and, if it ever bites, keeps the corridor + largest rivers. */
export const maxFeatures = 25000;
/** One GeoJSON source of points + one SDF glyph: a few MB of buffers. */
export const vramBudget = 8;

export const RG_SOURCE = "rivergauges";
export const RG_LAYER = "rivergauges-sym";

let mapForDispose: { getLayer(id: string): unknown; removeLayer(id: string): void; getSource(id: string): unknown; removeSource(id: string): void } | null = null;
export function bindDisposeMap(m: typeof mapForDispose): void { mapForDispose = m; }
/** Explicit teardown on toggle-off (Law IV). Idempotent. */
export function dispose(): void {
  const m = mapForDispose;
  if (!m) return;
  try {
    if (m.getLayer(RG_LAYER)) m.removeLayer(RG_LAYER);
    if (m.getSource(RG_SOURCE)) m.removeSource(RG_SOURCE);
  } catch (e) { void e; /* style already gone (map torn down) — nothing left to free */ }
}

// ── colour = river size (discharge class); symbol = gauge ───────────────────
export const STAGE_ONLY_COLOR = "#94a8bd";
/** Discharge classes in the source unit (ft³/s), log-spaced. */
export const FLOW_CLASSES: Array<{ minCfs: number; color: string }> = [
  { minCfs: 0, color: "#b4e9ff" },
  { minCfs: 100, color: "#6fcbff" },
  { minCfs: 1000, color: "#36a2ff" },
  { minCfs: 10000, color: "#2f6df2" },
  { minCfs: 100000, color: "#7b5cff" },
];

/** MapLibre colour expression over the feature's `flow` (cfs; absent = stage only). */
export function flowColorExpr(): unknown[] {
  const e: unknown[] = ["step", ["coalesce", ["get", "flow"], -1], STAGE_ONLY_COLOR];
  for (const c of FLOW_CLASSES) e.push(c.minCfs, c.color);
  return e;
}

/** Legend rows, labels in the current unit system. */
export function flowLegend(system: UnitSystem = getUnits()): Array<{ color: string; label: string }> {
  const f = (cfs: number) => fmtCubicMetersPerSec(cfs * CFS_TO_M3S, system).replace(/\.0+ /, " ");
  const rows = FLOW_CLASSES.map((c, i) => {
    const next = FLOW_CLASSES[i + 1];
    const label = i === 0 ? `Flow < ${f(next.minCfs)}`
      : next ? `Flow ${f(c.minCfs)} – ${f(next.minCfs)}` : `Flow ≥ ${f(c.minCfs)}`;
    return { color: c.color, label };
  });
  rows.push({ color: STAGE_ONLY_COLOR, label: "Gage height only (no discharge published)" });
  return rows;
}

// ── wire rows → features ────────────────────────────────────────────────────
/** [site, name, lon, lat, flowCfs, flowT, stageFt, stageT, provisional, corridor, siteType] */
export type NationalRow = [string, string | null, number, number, number | null, number | null, number | null, number | null, 0 | 1, 0 | 1, string | null];

export interface GaugeProps {
  site: string; name: string | null; flow?: number; flowT?: number; stage?: number; stageT?: number;
  prov: number; corridor: number; st: string | null; sk: number;
  /** importance rank, 0 = most important (corridor, then largest discharge) */
  rk?: number;
}

function importance(r: NationalRow): number {
  return (r[9] ? 100 : 0) + (r[4] != null ? Math.log10(r[4] + 1) : 0);
}

/** Decode + cap. Props omit absent readings (MapLibre `coalesce` handles it);
 *  `sk` is the symbol-sort-key — lower places first, so at low zoom the
 *  collision pass keeps the corridor and the largest rivers. In decades of flow:
 *  MapLibre draws each distinct sort key of a tile separately, and one
 *  key per gauge cost 660-980 draws a frame (2026-12-27). */
export function decodeNational(rows: NationalRow[]): {
  fc: { type: "FeatureCollection"; features: Array<{ type: "Feature"; geometry: { type: "Point"; coordinates: [number, number] }; properties: GaugeProps }> };
  total: number; dropped: number;
} {
  const valid = rows.filter((r) => Array.isArray(r) && Number.isFinite(r[2]) && Number.isFinite(r[3]));
  const cap = downsampleByImportance(valid, maxFeatures, importance);
  // rank by importance (stable: ties keep input order) for the zoom LOD filter
  const order = cap.kept.map((r, i) => ({ i, w: importance(r) })).sort((a, b) => b.w - a.w || a.i - b.i);
  const rank = new Array<number>(cap.kept.length);
  order.forEach((o, k) => { rank[o.i] = k; });
  const features = cap.kept.map((r, i) => {
    const p: GaugeProps = { site: r[0], name: r[1], prov: r[8], corridor: r[9], st: r[10], sk: -Math.round(importance(r)), rk: rank[i] };
    if (r[4] != null) { p.flow = r[4]; p.flowT = r[5] ?? undefined; }
    if (r[6] != null) { p.stage = r[6]; p.stageT = r[7] ?? undefined; }
    return { type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [r[2], r[3]] as [number, number] }, properties: p };
  });
  return { fc: { type: "FeatureCollection", features }, total: cap.total, dropped: cap.dropped };
}

/** Density LOD: how many of the most important gauges draw below each zoom
 *  (MapLibre evaluates zoom in filters at integer levels, in the tile worker
 *  — no per-frame collision pass over 10k symbols). Everything from z7. */
export const LOD_STEPS: ReadonlyArray<readonly [number, number]> = [[0, 400], [4, 900], [5, 2000], [6, 4500], [7, Infinity]];

export function lodFilter(): unknown[] {
  const e: unknown[] = ["step", ["zoom"], LOD_STEPS[0][1]];
  for (const [z, n] of LOD_STEPS.slice(1)) e.push(z, Number.isFinite(n) ? n : 1e9);
  return ["<", ["coalesce", ["get", "rk"], 0], e];
}

/** The layer's full filter: zoom LOD, plus the barge-corridor view. The 14
 *  corridor gauges rank first, so the LOD never hides one. */
export function layerFilter(corridorOnly: boolean): unknown[] {
  return corridorOnly ? ["all", lodFilter(), ["==", ["get", "corridor"], 1]] : lodFilter();
}

/** How many gauges the LOD draws at zoom z (for the status line). */
export function lodLimitAt(z: number): number {
  let n = LOD_STEPS[0][1];
  for (const [zz, nn] of LOD_STEPS) if (z >= zz) n = nn;
  return n;
}

// ── trend (24–72 h) ─────────────────────────────────────────────────────────
const BARS = "▁▂▃▄▅▆▇█";

export interface Trend {
  d24: number | null; d72: number | null; min: number; max: number;
  dir: "rising" | "falling" | "steady"; spark: string; hours: number;
}

/** Value at/just before `t` (series oldest-first). */
function valueAt(series: Array<[number, number]>, t: number): number | null {
  let v: number | null = null;
  for (const [ts, x] of series) { if (ts <= t) v = x; else break; }
  return v;
}

/** Change over 24 h / the window, min/max, and a 24-bar sparkline. "steady"
 *  = 24 h change within 2 % of the window's range (or no range at all). */
export function trendOf(series: Array<[number, number]> | null | undefined): Trend | null {
  if (!series || series.length < 2) return null;
  const last = series[series.length - 1];
  const first = series[0];
  const vals = series.map((p) => p[1]);
  const min = Math.min(...vals), max = Math.max(...vals);
  const at24 = valueAt(series, last[0] - 24 * 3600);
  const d24 = at24 == null ? null : last[1] - at24;
  const d72 = last[1] - first[1];
  const range = max - min;
  const ref = d24 ?? d72;
  const dir = range === 0 || Math.abs(ref) <= 0.02 * range ? "steady" : ref > 0 ? "rising" : "falling";
  const bins = 24;
  const span = Math.max(1, last[0] - first[0]);
  let spark = "";
  for (let i = 0; i < bins; i++) {
    const v = valueAt(series, first[0] + (span * (i + 1)) / bins);
    spark += v == null || range === 0 ? BARS[3] : BARS[Math.min(7, Math.floor(((v - min) / range) * 8))];
  }
  return { d24, d72, min, max, dir, spark, hours: Math.round(span / 3600) };
}

// ── card ────────────────────────────────────────────────────────────────────
export const fmtFlowCfs = (cfs: number | null | undefined, s: UnitSystem = getUnits()) =>
  cfs == null ? "not published" : fmtCubicMetersPerSec(cfs * CFS_TO_M3S, s);
export const fmtStageFt = (ft: number | null | undefined, s: UnitSystem = getUnits(), digits = 2) =>
  ft == null ? "not published" : fmtMeters(ft * M_PER_FT, digits, s);

const SITE_TYPES: Record<string, string> = {
  ST: "Stream", "ST-CA": "Canal", "ST-DCH": "Ditch", "ST-TS": "Tidal stream", LK: "Lake / reservoir",
  ES: "Estuary", SP: "Spring", WE: "Wetland", "OC-CO": "Coastal ocean",
};
export function siteTypeLabel(st: string | null | undefined): string {
  return st ? (SITE_TYPES[st] || `USGS site type ${st}`) : "site type not published";
}

export interface DetailKV { label: string; value: string }

export function gaugeStats(p: GaugeProps, nowMs: number, s: UnitSystem = getUnits()): DetailKV[] {
  const t = Math.max(p.flowT ?? 0, p.stageT ?? 0);
  // unit in the LABEL, number in the value (the chip row's convention —
  // a "171,000 ft³/s" value truncates in a 390 px chip)
  const chip = (label: string, formatted: string): DetailKV => {
    const { num, unit } = splitUnit(formatted);
    return unit ? { label: `${label} ${unit}`, value: num } : { label, value: formatted };
  };
  return [
    chip("Flow", fmtFlowCfs(p.flow, s)),
    chip("Gage ht", fmtStageFt(p.stage, s)),
    { label: "Age", value: t ? fmtRelative(t * 1000, nowMs) : "unknown" },
  ];
}

export interface FloodInfo {
  lid: string; name: string | null; stage_units: string | null;
  categories: { action: number | null; minor: number | null; moderate: number | null; major: number | null };
  observed: { stage: number | null; unit: string | null; category: string | null; t: string | null } | null;
}

const CAT_LABEL: Record<string, string> = {
  no_flooding: "below flood stage", action: "ACTION stage", minor: "MINOR flooding",
  moderate: "MODERATE flooding", major: "MAJOR flooding",
};

/** NWS flood lines — stages are in NWS's gauge datum (ft), which is the
 *  reading NWS compares them with; we never compare them with USGS's value. */
export function floodLines(f: FloodInfo | null | undefined, s: UnitSystem = getUnits()): string {
  if (!f) return "Flood stage: NWS publishes none linked to this USGS site.";
  if ((f.stage_units || "ft") !== "ft") return `Flood stage: NWS ${f.lid} publishes stages in ${f.stage_units} (not shown).`;
  const c = f.categories;
  const parts = ([["action", c.action], ["minor", c.minor], ["moderate", c.moderate], ["major", c.major]] as const)
    .filter(([, v]) => v != null).map(([k, v]) => `${k} ${fmtStageFt(v, s, 1)}`);
  const o = f.observed;
  const now = o && o.stage != null
    ? `\nNWS observed ${fmtStageFt(o.stage, s)} — ${CAT_LABEL[o.category || ""] || o.category || "category not published"}`
    : "";
  return parts.length
    ? `NWS flood stage (${f.lid}): ${parts.join(" · ")}${now}`
    : `NWS ${f.lid}: no flood categories published${now}`;
}

export function trendLines(label: string, tr: Trend | null, fmt: (v: number) => string): string {
  if (!tr) return `${label}: no recent series`;
  const signed = (d: number | null) => d == null ? "n/a" : `${d >= 0 ? "+" : "−"}${fmt(Math.abs(d))}`;
  return `${label} ${tr.spark}  ${tr.dir} · 24 h ${signed(tr.d24)} · ${tr.hours} h ${signed(tr.d72)}\n` +
    `  ${tr.hours} h range ${fmt(tr.min)} – ${fmt(tr.max)}`;
}
