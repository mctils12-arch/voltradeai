// Air-quality monitors layer (work order item 16, 2026-12-16): EPA AirNow
// monitoring stations with their hourly AQI and pollutant readings, one SYMBOL
// (an air-monitoring shelter) tinted by the EPA AQI category colour; stations
// that measure but have no current reading are drawn hollow and grey and say
// so on the card — never a zero, never "Good".
//
// Data: /api/data/air-monitors (server/airNowMonitors.ts; AirNow HourlyAQObs,
// one fetch per server per hour). RAW overlay: values exactly as AirNow
// publishes them, labelled PRELIMINARY as its Data Exchange Guidelines require.
// The Google Air Quality table at our 16 strategic sites
// (#/data/air-quality, server/airQuality.ts) is a different, modelled source
// and stays where it is.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/airMonitors.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { EPA_AQI_CATEGORIES, epaAqiCategory, airNowUnitSymbol } from "./aqIndex.ts";
import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";
import { fmtClock, fmtDateTime, type ClockOpts } from "./timeDisplay.ts";

export const AIR_MONITORS_SOURCE_ID = "air-monitors";
export const AIR_MONITORS_LAYER_ID = "air-monitors";
/** Declared caps (RENDERING & MOTION LAW IV): ~2,300 stations today; rows past the cap are dropped and counted. */
export const AIR_MONITORS_MAX_FEATURES = 6000;
/** GeoJSON of ≤6,000 points with 4 small properties: well under 2 MB of heap, no textures beyond the two shared icons. */
export const AIR_MONITORS_VRAM_BUDGET_MB = 2;
export const AIR_MONITORS_POLL_MS = 15 * 60_000;
export const AIR_MONITOR_ICON = "vt-aq-monitor";
export const AIR_MONITOR_ICON_NONE = "vt-aq-monitor-none";
export const NO_READING_COLOR = "#94a3b8";
export const AIRNOW_CREDIT = "U.S. EPA AirNow and the reporting federal, state, local, tribal and international agencies";
export const PRELIMINARY_NOTE = "Preliminary data: not fully verified or validated and subject to change (AirNow). Official regulatory data are in EPA's Air Quality System.";

export interface MonitorRow {
  id: string; name: string; lat: number; lon: number; elev_m: number | null; country: string | null; agency: string | null;
  measures?: { o3: boolean; pm25: boolean; pm10: boolean; no2: boolean };
  t: string | null; aqi: number | null; dominant: string | null;
  o3_aqi: number | null; pm25_aqi: number | null; pm10_aqi: number | null; no2_aqi: number | null;
  pm25: number | null; pm25_unit: string | null; o3: number | null; o3_unit: string | null;
  no2: number | null; no2_unit: string | null; co: number | null; co_unit: string | null;
  so2: number | null; so2_unit: string | null; pm10: number | null; pm10_unit: string | null;
}
export interface MonitorDoc {
  time?: string; count?: number; monitors?: MonitorRow[]; warming_up?: boolean;
  status?: { newest: string | null; fetched_at: string | null; consecutive_failures: number; last_error: string | null };
  openaq?: { status: string; env: string; note: string };
}
export interface TrendPoint { t: string; aqi: number | null; pm25_aqi: number | null; o3_aqi: number | null; pm10_aqi: number | null; pm25: number | null; o3: number | null }

const okPos = (r: MonitorRow) => Number.isFinite(r.lat) && Number.isFinite(r.lon) && Math.abs(r.lat) <= 90 && Math.abs(r.lon) <= 180;

/** GeoJSON for the symbol layer: `i` indexes doc.monitors, `a` = AQI or -1 (no current reading). */
export function monitorFeatures(doc: MonitorDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = doc?.monitors || [];
  const features: unknown[] = [];
  for (let i = 0; i < rows.length && features.length < AIR_MONITORS_MAX_FEATURES; i++) {
    const r = rows[i];
    if (!okPos(r)) continue;
    const a = r.t != null && r.aqi != null && r.aqi >= 0 ? r.aqi : -1;
    features.push({ type: "Feature", properties: { i, a }, geometry: { type: "Point", coordinates: [r.lon, r.lat] } });
  }
  return { type: "FeatureCollection", features };
}

/** EPA category colour by AQI; -1 (no reading) grey. */
export function monitorColorExpression(): unknown[] {
  const steps: unknown[] = ["step", ["get", "a"], NO_READING_COLOR, 0, EPA_AQI_CATEGORIES[0].color];
  for (const c of EPA_AQI_CATEGORIES.slice(1)) steps.push(c.min - 0.5, c.color);
  return steps;
}

export function monitorLayerDef(): Record<string, unknown> {
  return {
    id: AIR_MONITORS_LAYER_ID, type: "symbol", source: AIR_MONITORS_SOURCE_ID,
    layout: {
      "icon-image": ["case", ["<", ["get", "a"], 0], AIR_MONITOR_ICON_NONE, AIR_MONITOR_ICON],
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.32, 6, 0.48, 10, 0.62],
      // worst air is placed first (wins collisions); below z5 symbols may not overlap so dense metros stay readable
      // in steps of 25: MapLibre draws every distinct key separately
      "symbol-sort-key": ["-", 0, ["round", ["/", ["get", "a"], 25]]],
      "icon-allow-overlap": ["step", ["zoom"], false, 5, true],
    },
    paint: { "icon-color": monitorColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1.1 },
  };
}

export interface MonitorMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** Add, or update the data of, the layer. */
export function addMonitorLayer(map: MonitorMap, doc: MonitorDoc): void {
  const src = map.getSource(AIR_MONITORS_SOURCE_ID) as { setData?: (d: unknown) => void } | undefined;
  if (src?.setData) src.setData(monitorFeatures(doc));
  else if (!src) map.addSource(AIR_MONITORS_SOURCE_ID, { type: "geojson", data: monitorFeatures(doc), attribution: "U.S. EPA AirNow (preliminary)" });
  if (!map.getLayer(AIR_MONITORS_LAYER_ID)) map.addLayer(zoomedInOnly(monitorLayerDef()));
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeMonitorLayer(map: MonitorMap): boolean {
  try {
    if (map.getLayer(AIR_MONITORS_LAYER_ID)) map.removeLayer(AIR_MONITORS_LAYER_ID);
    if (map.getSource(AIR_MONITORS_SOURCE_ID)) map.removeSource(AIR_MONITORS_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** "40 min old" / "3 h old" from the END of the measurement hour (data age, Law V). */
export function readingAgeWords(beginIso: string | null | undefined, now: number = Date.now()): string | null {
  const t = beginIso ? Date.parse(beginIso) : NaN;
  if (!Number.isFinite(t)) return null;
  const mins = Math.round((now - (t + 3_600_000)) / 60_000);
  if (mins < 1) return "just now";
  if (mins < 120) return `${mins} min old`;
  if (mins < 48 * 60) return `${Math.round(mins / 60)} h old`;
  return `${Math.round(mins / 1440)} d old`;
}

/** Chip-sized age: "40m", "3h", "2d" (from the end of the measurement hour). */
export function shortAge(beginIso: string | null | undefined, now: number = Date.now()): string | null {
  const t = beginIso ? Date.parse(beginIso) : NaN;
  if (!Number.isFinite(t)) return null;
  const mins = Math.max(0, Math.round((now - (t + 3_600_000)) / 60_000));
  return mins < 60 ? `${mins}m old` : mins < 48 * 60 ? `${Math.round(mins / 60)}h old` : `${Math.round(mins / 1440)}d old`;
}

/** "2026-12-16 06:00Z to 07:00Z" (or local time, per the time setting) for the hour that begins at `iso` (AirNow's begin-hour convention). */
export function hourWindow(iso: string, clock: ClockOpts = {}): string {
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return iso;
  return `${fmtDateTime(t, clock)} to ${fmtClock(t + 3_600_000, clock)}`;
}

const BARS = "▁▂▃▄▅▆▇█";
/** Unicode sparkline of the values, oldest first; a missing hour is a gap (·), never a low bar. */
export function sparkline(values: Array<number | null>): string {
  const v = values.filter((x): x is number => x != null && Number.isFinite(x));
  if (!v.length) return "";
  const lo = Math.min(...v), hi = Math.max(...v);
  return values.map((x) => x == null || !Number.isFinite(x) ? "·" : BARS[hi === lo ? 3 : Math.round(((x - lo) / (hi - lo)) * (BARS.length - 1))]).join("");
}

/** One trend line: "AQI ▂▃▅▇ 21 → 57 (min 18, max 57) over 12 h". */
export function trendLine(points: TrendPoint[] | null | undefined, key: keyof Omit<TrendPoint, "t"> = "aqi", unit = ""): string | null {
  const pts = (points || []).filter((p) => p[key] != null);
  if (pts.length < 2) return null;
  const vals = (points || []).map((p) => p[key] as number | null);
  const nums = pts.map((p) => p[key] as number);
  const spanH = Math.round((Date.parse(pts[pts.length - 1].t) - Date.parse(pts[0].t)) / 3_600_000) + 1;
  const u = unit ? ` ${unit}` : "";
  return `${sparkline(vals)}  ${nums[0]} → ${nums[nums.length - 1]}${u} (min ${Math.min(...nums)}, max ${Math.max(...nums)}) over ${spanH} h`;
}

const POLLUTANT_LABEL: Record<string, string> = { "PM2.5": "PM2.5 (fine particles)", OZONE: "Ozone", PM10: "PM10 (coarse particles)", NO2: "Nitrogen dioxide" };

export interface MonitorCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

const conc = (v: number | null, u: string | null) => v == null ? null : `${v} ${airNowUnitSymbol(u)}`.trim();
const aqiText = (v: number | null) => { const c = epaAqiCategory(v); return v == null || !c ? null : `AQI ${v} (${c.name})`; };

/** The click card. `trend` undefined = still loading; null/[] = none held. */
export function monitorDetail(r: MonitorRow | null | undefined, trend?: TrendPoint[] | null, now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): MonitorCard | null {
  if (!r) return null;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const cat = epaAqiCategory(r.aqi);
  const age = readingAgeWords(r.t, now);
  const current = r.t != null;
  if (current) {
    add("Air Quality Index", r.aqi != null && cat ? `${r.aqi}, ${cat.name}${r.dominant ? `; highest pollutant ${POLLUTANT_LABEL[r.dominant] || r.dominant}` : ""}` : "no AQI reported this hour (concentrations only)");
    const both = (a: string | null, c: string | null) => [a, c].filter(Boolean).join(" · ") || null;
    add("PM2.5", both(aqiText(r.pm25_aqi), conc(r.pm25, r.pm25_unit)));
    add("Ozone", both(aqiText(r.o3_aqi), conc(r.o3, r.o3_unit)));
    add("PM10", both(aqiText(r.pm10_aqi), conc(r.pm10, r.pm10_unit)));
    add("Nitrogen dioxide", both(aqiText(r.no2_aqi), conc(r.no2, r.no2_unit)));
    add("Carbon monoxide", conc(r.co, r.co_unit));
    add("Sulfur dioxide", conc(r.so2, r.so2_unit));
    add("Measured", `${hourWindow(r.t!, clock)}${age ? ` (${age})` : ""}`);
  } else {
    add("Current reading", "none: this station reported no value in the last 3 hours");
  }
  if (trend === undefined) add("Trend", "loading…");
  else {
    // units ride in the value: the card's labels are upper-cased, which turns µ into a capital mu that reads as "M"
    const aqiT = trendLine(trend, "aqi"), pmT = trendLine(trend, "pm25", airNowUnitSymbol(r.pm25_unit)), o3T = trendLine(trend, "o3", airNowUnitSymbol(r.o3_unit));
    if (!aqiT && !pmT && !o3T) add("Trend", "not enough hours held yet (the server keeps the last 24)");
    add("AQI trend (hourly, oldest first)", aqiT);
    add("PM2.5 trend", pmT);
    add("Ozone trend", o3T);
  }
  const m = r.measures;
  if (m) add("Measures", [m.pm25 && "PM2.5", m.o3 && "ozone", m.pm10 && "PM10", m.no2 && "NO2"].filter(Boolean).join(", ") || "not stated");
  add("Monitor operator (reporting agency)", r.agency || "not published");
  add("Elevation", r.elev_m != null ? fmtMeters(r.elev_m, 0, units) : "not published");
  add("Position", `${r.lat.toFixed(4)}, ${r.lon.toFixed(4)}`);
  add("AirNow site ID (AQSID)", r.id);
  if (r.country) add("Country code (FIPS 10-4, as published)", r.country);
  // chips stay short (a phone fits ~8 characters per chip): category, main pollutant, age
  const stats: { label: string; value: string }[] = [];
  const SHORT: Record<string, string> = { "Unhealthy for Sensitive Groups": "USG", "Very Unhealthy": "V. unhealthy" };
  if (current && r.aqi != null && cat) stats.push({ label: "AQI", value: `${r.aqi} ${SHORT[cat.name] || cat.name}` });
  if (current && r.dominant) stats.push({ label: "Main", value: r.dominant === "OZONE" ? "Ozone" : r.dominant });
  stats.push({ label: "Data", value: current ? shortAge(r.t, now) || "no time" : "none" });
  return {
    title: r.name,
    subtitle: `Air-quality monitor · ${current ? (cat ? `AQI ${r.aqi} ${cat.name}` : "concentrations only") : "no current reading"}`,
    body: `${PRELIMINARY_NOTE}\n\nData: ${AIRNOW_CREDIT}. Values shown exactly as AirNow publishes them; the station's own agency is the authority for its data.`,
    stats: stats.slice(0, 4), facts,
    links: [
      { label: "AirNow (official AQI and forecasts)", href: `https://www.airnow.gov/?lat=${r.lat}&long=${r.lon}` },
      { label: "AirNow Data Exchange Guidelines", href: "https://docs.airnowapi.org/docs/DataUseGuidelines.pdf" },
    ],
    sourceTag: "EPA AIRNOW · PRELIMINARY",
    sourceUrl: "https://www.airnow.gov/about-the-data",
  };
}

/** Layers-panel status line: counts, newest hour, data age, provider trouble, OpenAQ state. */
export function monitorStatusNote(doc: MonitorDoc | null | undefined, now: number = Date.now(), clock: ClockOpts = {}): string {
  const rows = doc?.monitors || [];
  const withAqi = rows.filter((r) => r.t != null && r.aqi != null).length;
  const none = rows.filter((r) => r.t == null).length;
  const age = readingAgeWords(doc?.time, now);
  const fail = doc?.status?.consecutive_failures ? ` Last ${doc.status.consecutive_failures} poll(s) failed; showing the last good hour.` : "";
  const openaq = doc?.openaq?.status === "awaiting_key" ? " Outside the US/Canada/Mexico only US embassy monitors are shown: OpenAQ awaits OPENAQ_API_KEY." : "";
  return `${withAqi.toLocaleString("en-US")} with a current AQI, ${none.toLocaleString("en-US")} with no current reading. AirNow hour ${doc?.time ? hourWindow(doc.time, clock) : "unknown"}${age ? ` (${age})` : ""}. Preliminary data.${fail}${openaq}`;
}
