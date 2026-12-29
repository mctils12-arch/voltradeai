// SEVERE STORMS / TORNADOES (2026-12-16, /data map item 11).
//
// Two pieces, one per existing-or-new layer:
//   1. `storm_reports` (NEW layer): NOAA Storm Prediction Center preliminary
//      local storm reports for SPC's today + yesterday report days — a SYMBOL
//      per kind (tornado funnel, wind gust, hail stones; SYMBOLS NOT DOTS),
//      colour = magnitude tier (not measured / severe / SPC "significant
//      severe"), yesterday drawn fainter — plus SPC's Day 1 categorical
//      convective OUTLOOK polygons underneath in SPC's own colours, always
//      labelled a FORECAST. Data: GET /api/data/storm-reports
//      (server/spcReports.ts, one SPC poll per server).
//   2. `alerts` (EXISTING layer, extended, not duplicated): NWS tornado and
//      severe-thunderstorm warnings (and watches, when NWS sends a polygon)
//      get their own outline colour and weight in NWS's standard hazard
//      colours, so a tornado warning no longer reads like any other "Extreme".
//
// RAW overlays. Hermetic: `npx tsx --test client/src/lib/severeStorms.test.ts`.

import { fmtInches, fmtKmh, getUnits, KM_PER_MI, type UnitSystem } from "./units.ts";
import { fmtClock, fmtClockDay, fmtRelative, type ClockOpts } from "./timeDisplay.ts";

export type ReportKind = "tornado" | "wind" | "hail";
export type ReportTier = "unrated" | "severe" | "significant";

export interface StormReport {
  k: ReportKind; t: string | null; hhmm: string; mag: number | null; magRaw: string; loc: string; county: string; st: string;
  lat: number; lon: number; cmt: string; office: string | null; day: "today" | "yesterday";
}
export interface OutlookArea { label: string; label2: string; fill: string; stroke: string; dn: number; geometry: unknown }
export interface ReportsPayload {
  kind?: string; source?: string; checked_at?: string | null; ok?: boolean; error?: string; fixture?: string; warming_up?: boolean;
  days?: Array<{ label: "today" | "yesterday"; day: string; from: string; to: string; count: number; skipped: number; fetched_at: string | null }>;
  counts?: Record<ReportKind, number>;
  reports?: StormReport[];
  outlook?: { issued: string | null; valid: string | null; expires: string | null; forecaster: string | null; areas: OutlookArea[] } | null;
  outlook_fetched_at?: string | null;
}

// ── Law IV ────────────────────────────────────────────────────────────────────
/** Max report symbols (a record outbreak day is ~1,000 reports; two days fit with room). */
export const STORM_REPORTS_MAX_FEATURES = 6000;
/** Declared VRAM budget in MB (one symbol layer + a handful of outlook polygons; no textures beyond the shared icon atlas). */
export const STORM_REPORTS_VRAM_MB = 6;

export const STORM_REPORTS_SOURCE_ID = "storm-reports";
export const STORM_OUTLOOK_SOURCE_ID = "storm-outlook";
export const STORM_LAYER = { outlook: "storm-outlook-fill", outlookLine: "storm-outlook-line", reports: "storm-reports-sym" } as const;
export const STORM_LAYER_ORDER: readonly string[] = [STORM_LAYER.outlook, STORM_LAYER.outlookLine, STORM_LAYER.reports];
export const STORM_REPORTS_ATTRIBUTION = "NOAA/NWS Storm Prediction Center";

export const REPORT_KIND_ORDER: readonly ReportKind[] = ["tornado", "wind", "hail"];
export const REPORT_KIND_ICON: Readonly<Record<ReportKind, string>> = { tornado: "vt-svr-tornado", wind: "vt-svr-wind", hail: "vt-svr-hail" };
export const REPORT_KIND_LABEL: Readonly<Record<ReportKind, string>> = { tornado: "Tornado report", wind: "Damaging wind report", hail: "Hail report" };
export const REPORT_TIER_ORDER: readonly ReportTier[] = ["unrated", "severe", "significant"];
export const REPORT_TIER_COLOR: Readonly<Record<ReportTier, string>> = { unrated: "#cbd5e1", severe: "#fbbf24", significant: "#f43f5e" };
export const REPORT_TIER_LABEL: Readonly<Record<ReportTier, string>> = {
  unrated: "Not measured / not yet rated",
  severe: "Severe (measured)",
  significant: "Significant severe (SPC: EF2+ tornado, 75 mph+ wind, 2 in+ hail)",
};

/** SPC "significant severe" thresholds: EF2+ tornado, 65 kt (75 mph)+ wind, 2 in+ hail. */
export function tierOf(k: ReportKind, mag: number | null | undefined): ReportTier {
  if (mag == null || !Number.isFinite(mag)) return "unrated";
  const sig = k === "tornado" ? mag >= 2 : k === "wind" ? mag >= 75 : mag >= 2;
  return sig ? "significant" : "severe";
}

/** Point GeoJSON (capped, newest first so a cap drops the oldest). */
export function reportFeatures(p: ReportsPayload | null | undefined): { type: "FeatureCollection"; features: unknown[]; dropped: number } {
  const rows = (p?.reports || []).map((r, i) => ({ r, i })).filter(({ r }) => Number.isFinite(r.lat) && Number.isFinite(r.lon));
  rows.sort((a, b) => String(b.r.t || "").localeCompare(String(a.r.t || "")));
  const kept = rows.slice(0, STORM_REPORTS_MAX_FEATURES);
  return {
    type: "FeatureCollection",
    dropped: rows.length - kept.length,
    features: kept.map(({ r, i }) => ({
      type: "Feature", geometry: { type: "Point", coordinates: [r.lon, r.lat] },
      properties: { i, k: r.k, tier: tierOf(r.k, r.mag), day: r.day },
    })),
  };
}

export function outlookFeatures(p: ReportsPayload | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  return {
    type: "FeatureCollection",
    features: (p?.outlook?.areas || []).map((a, i) => ({ type: "Feature", geometry: a.geometry, properties: { i, name: `Severe weather outlook: ${a.label2 || a.label}`, label: a.label, fill: a.fill, stroke: a.stroke, dn: a.dn } })),
  };
}

export function stormLayerDefs(): Array<Record<string, unknown>> {
  return [
    { id: STORM_LAYER.outlook, type: "fill", source: STORM_OUTLOOK_SOURCE_ID,
      paint: { "fill-color": ["get", "fill"], "fill-opacity": 0.22 } },
    { id: STORM_LAYER.outlookLine, type: "line", source: STORM_OUTLOOK_SOURCE_ID,
      paint: { "line-color": ["get", "stroke"], "line-width": 1.4, "line-opacity": 0.9 } },
    { id: STORM_LAYER.reports, type: "symbol", source: STORM_REPORTS_SOURCE_ID,
      layout: {
        "icon-image": ["match", ["get", "k"], ...REPORT_KIND_ORDER.flatMap((k) => [k, REPORT_KIND_ICON[k]]), REPORT_KIND_ICON.wind],
        "icon-size": ["interpolate", ["linear"], ["zoom"], 3, ["match", ["get", "k"], "tornado", 0.5, 0.38], 8, ["match", ["get", "k"], "tornado", 0.75, 0.6]],
        "icon-allow-overlap": true, "icon-ignore-placement": true,
        // tornadoes over wind/hail; today over yesterday
        "symbol-sort-key": ["+", ["match", ["get", "k"], "tornado", 0, "hail", 1, 2], ["match", ["get", "day"], "today", 0, 3]],
      },
      paint: {
        "icon-color": ["match", ["get", "tier"], ...REPORT_TIER_ORDER.flatMap((t) => [t, REPORT_TIER_COLOR[t]]), REPORT_TIER_COLOR.unrated],
        "icon-opacity": ["match", ["get", "day"], "today", 1, 0.55],
        "icon-halo-color": "#0b1220", "icon-halo-width": 1.2,
      } },
  ];
}

export interface StormMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** Add (or refresh); returns how many reports the cap dropped (0 normally). */
export function addStormLayers(map: StormMap, p: ReportsPayload): number {
  const pts = reportFeatures(p);
  const otl = outlookFeatures(p);
  for (const [id, data] of [[STORM_OUTLOOK_SOURCE_ID, otl], [STORM_REPORTS_SOURCE_ID, pts]] as const) {
    const src = map.getSource(id) as { setData?: (d: unknown) => void } | undefined;
    if (src && typeof src.setData === "function") src.setData(data);
    else map.addSource(id, { type: "geojson", data, attribution: STORM_REPORTS_ATTRIBUTION });
  }
  for (const def of stormLayerDefs()) if (!map.getLayer(String(def.id))) map.addLayer(def);
  return pts.dropped;
}

/** Teardown on toggle-off (Law IV). */
export function removeStormLayers(map: StormMap): boolean {
  try {
    for (const id of [...STORM_LAYER_ORDER].reverse()) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of [STORM_REPORTS_SOURCE_ID, STORM_OUTLOOK_SOURCE_ID]) if (map.getSource(id)) map.removeSource(id);
    return true;
  } catch {
    return false;
  }
}

// ── cards + status ────────────────────────────────────────────────────────────

/** "25 min ago" / "2 h 5 min ago" under two days, then whole days ("953 d ago"). */
export function reportAge(ms: number, now: number): string {
  return now - ms >= 48 * 3_600_000 ? `${Math.round((now - ms) / 86_400_000)} d ago` : fmtRelative(ms, now);
}

const KT_PER_MPH = 0.868976;
const SPC_REPORTS_PAGE = "https://www.spc.noaa.gov/climo/reports/";

export interface StormCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[];
  facts: { label: string; value: string }[]; links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

export function magnitudeText(r: Pick<StormReport, "k" | "mag" | "magRaw">, units: UnitSystem = getUnits()): string {
  if (r.mag == null) {
    return r.k === "tornado" ? "Not yet rated (NWS damage surveys assign the EF rating later)"
      : r.k === "wind" ? "Not measured (damage report)" : "Size not reported";
  }
  if (r.k === "tornado") return `EF${r.mag}`;
  if (r.k === "wind") return `${Math.round(r.mag * KT_PER_MPH)} kt (${r.mag} mph as reported; ${fmtKmh(r.mag * KM_PER_MI, units)})`;
  return `${fmtInches(r.mag, 2, units)} hail${units === "imperial" ? "" : ` (${r.mag.toFixed(2)} in as reported)`}`;
}

export function reportCard(i: number, p: ReportsPayload | null | undefined, now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): StormCard | null {
  const r = p?.reports?.[i];
  if (!r) return null;
  const tMs = r.t ? Date.parse(r.t) : NaN;
  const when = Number.isFinite(tMs) ? `${fmtClockDay(tMs, now, clock)} (${reportAge(tMs, now)})` : `${r.hhmm} (UTC, as published)`;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Report type", REPORT_KIND_LABEL[r.k]);
  add(r.k === "tornado" ? "Rating" : r.k === "wind" ? "Wind" : "Hail size", magnitudeText(r, units));
  add("Time", when);
  add("Where", [r.loc, r.county ? `${r.county} County` : null, r.st].filter(Boolean).join(", "));
  add("SPC comments", r.cmt);
  add("Reporting NWS office", r.office);
  add("Report day", r.day === "today" ? "SPC's current report day (since 1200 UTC)" : "SPC's previous report day");
  add("Position", `${r.lat.toFixed(2)}, ${r.lon.toFixed(2)}`);
  if (p?.fixture) add("Fixture", "Archived SPC report day replayed for tests, not live");
  const tier = tierOf(r.k, r.mag);
  return {
    title: `${REPORT_KIND_LABEL[r.k]}: ${r.loc}${r.st ? `, ${r.st}` : ""}`,
    subtitle: `SPC preliminary report · ${Number.isFinite(tMs) ? reportAge(tMs, now) : `${r.hhmm} (UTC, as published)`}`,
    body: "Preliminary local storm report as SPC publishes it: unverified, may duplicate other reports, and is revised later in NOAA's Storm Data. Not for safety-of-life use.",
    stats: [
      { label: "Type", value: r.k === "tornado" ? "Tornado" : r.k === "wind" ? "Wind" : "Hail" },
      { label: r.k === "hail" ? "Size" : r.k === "wind" ? "Wind kt" : "Rating", value: r.mag == null ? "—" : r.k === "hail" ? fmtInches(r.mag, 2, units) : r.k === "wind" ? String(Math.round(r.mag * KT_PER_MPH)) : `EF${r.mag}` },
      { label: "Tier", value: tier === "significant" ? "Significant" : tier === "severe" ? "Severe" : "Unrated" },
    ],
    facts,
    links: [{ label: "SPC storm reports", href: SPC_REPORTS_PAGE }],
    sourceTag: "NOAA SPC",
    sourceUrl: SPC_REPORTS_PAGE,
  };
}

export function outlookCard(i: number, p: ReportsPayload | null | undefined, now: number = Date.now(), clock: ClockOpts = {}): StormCard | null {
  const o = p?.outlook;
  const a = o?.areas?.[i];
  if (!o || !a) return null;
  const t = (iso: string | null) => (iso && Number.isFinite(Date.parse(iso)) ? fmtClock(Date.parse(iso), clock) : null);
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Category", `${a.label2} (${a.label})`);
  add("Valid", [t(o.valid), t(o.expires)].every(Boolean) ? `${t(o.valid)} to ${t(o.expires)}` : null);
  add("Issued", o.issued ? `${t(o.issued)} (${reportAge(Date.parse(o.issued), now)})` : null);
  add("Forecasters", o.forecaster);
  add("What it is", "SPC's Day 1 categorical convective outlook: a FORECAST of where severe thunderstorms are possible today, not an observation.");
  return {
    title: `Severe weather outlook: ${a.label2}`,
    subtitle: `SPC Day 1 outlook · FORECAST${o.issued ? ` · issued ${reportAge(Date.parse(o.issued), now)}` : ""}`,
    body: "Displayed as SPC publishes it, in SPC's own category colours. Not for safety-of-life use.",
    stats: [{ label: "Risk", value: a.label }],
    facts,
    links: [{ label: "SPC Day 1 outlook", href: "https://www.spc.noaa.gov/products/outlook/day1otlk.html" }],
    sourceTag: "NOAA SPC",
    sourceUrl: "https://www.spc.noaa.gov/products/outlook/",
  };
}

/** One tap can hit a report AND the outlook polygons under it: the card names the report when there is
 *  one, else the highest-risk outlook area — whichever layer's handler runs last. */
export function pickStormReportHit<T extends { layer?: { id?: string }; properties?: Record<string, unknown> | null }>(hits: readonly T[] | null | undefined): T | null {
  let best: T | null = null;
  for (const h of hits || []) {
    if (h?.layer?.id === STORM_LAYER.reports) return h;
    if ((h?.layer?.id === STORM_LAYER.outlook || h?.layer?.id === STORM_LAYER.outlookLine) && (best == null || Number(h.properties?.dn) > Number(best.properties?.dn))) best = h;
  }
  return best;
}

export function stormStatusNote(p: ReportsPayload | null | undefined, now: number = Date.now(), clock: ClockOpts = {}): string {
  const c = p?.counts || { tornado: 0, wind: 0, hail: 0 };
  const n = c.tornado + c.wind + c.hail;
  const checkedMs = p?.checked_at ? Date.parse(p.checked_at) : NaN;
  const checked = Number.isFinite(checkedMs) ? `checked ${fmtClock(checkedMs, clock)}` : "not checked yet";
  const days = (p?.days || []).map((d) => d.label).join(" + ") || "no report day";
  const head = n
    ? `${c.tornado} tornado, ${c.wind} wind, ${c.hail} hail reports (SPC ${days}, ${checked})`
    : `No storm reports (SPC ${days}, ${checked})`;
  const areas = p?.outlook?.areas || [];
  const top = areas.length ? areas[areas.length - 1] : null;
  const otl = p?.outlook ? (top ? ` · Day 1 outlook (forecast): up to ${top.label2}` : " · Day 1 outlook: no thunderstorm areas") : "";
  const stale = p?.ok === false ? " · last SPC poll partly failed, showing the last data we have" : "";
  return `${p?.fixture ? "FIXTURE (archived day): " : ""}${head}${otl}${stale}`;
}

export const STORM_REPORTS_LEGEND_NOTE =
  "SPC preliminary storm reports, today + yesterday (fainter): unverified and revised later. Shaded areas are SPC's Day 1 outlook, a FORECAST, in SPC's colours.";

// ── NWS alerts extension (existing `alerts` layer) ─────────────────────────────
/** NWS standard hazard colours for the convective warning/watch classes. */
export const CONVECTIVE_ALERT_STYLE: ReadonlyArray<{ event: string; color: string; width: number; label: string }> = [
  { event: "Tornado Warning", color: "#ff0000", width: 3, label: "Tornado Warning (outline)" },
  { event: "Severe Thunderstorm Warning", color: "#ffa500", width: 2.4, label: "Severe Thunderstorm Warning (outline)" },
  { event: "Tornado Watch", color: "#ffff00", width: 1.8, label: "Tornado Watch (outline, when NWS sends a polygon)" },
  { event: "Severe Thunderstorm Watch", color: "#db7093", width: 1.8, label: "Severe Thunderstorm Watch (outline, when NWS sends a polygon)" },
];

/** alerts-line colour: the convective classes by event name, everything else by severity as before. */
export function alertLineColorExpression(severityColor: unknown): unknown[] {
  return ["match", ["get", "event"], ...CONVECTIVE_ALERT_STYLE.flatMap((s) => [s.event, s.color]), severityColor];
}
export function alertLineWidthExpression(base = 1.2): unknown[] {
  return ["match", ["get", "event"], ...CONVECTIVE_ALERT_STYLE.flatMap((s) => [s.event, s.width]), base];
}
