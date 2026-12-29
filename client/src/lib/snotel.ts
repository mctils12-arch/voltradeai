// Snow-depth layer (work order item 18, 2026-12-16): USDA NRCS SNOTEL stations
// with their current snow depth, snow water equivalent and air temperature,
// one SYMBOL (a snow-depth stake on a snow pillow) tinted by depth class;
// stations with no current depth reading are drawn hollow and grey and say so
// on the card — never a zero. A reported 0 is real (bare ground at the sensor)
// and has its own colour.
//
// Data: /api/data/snow-depth (server/snotelStations.ts; NRCS AWDB REST API,
// polled once per server per hour). RAW overlay: NRCS provisional values as
// published, in their native units (in, degF, ft), converted for display only
// through lib/units.ts (UNITS PREFERENCE).
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/snotel.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { fmtCentimeters, fmtCelsius, fmtMeters, getUnits, M_PER_FT, type UnitSystem } from "./units.ts";
import { fmtDateTime, type ClockOpts } from "./timeDisplay.ts";

export const SNOW_SOURCE_ID = "snow-depth";
export const SNOW_LAYER_ID = "snow-depth";
/** Declared caps (RENDERING & MOTION LAW IV): 919 active SNOTEL stations today. */
export const SNOW_MAX_FEATURES = 2000;
/** ≤2,000 points × 2 small properties: far under 1 MB; two shared icons, no textures of its own. */
export const SNOW_VRAM_BUDGET_MB = 1;
export const SNOW_POLL_MS = 20 * 60_000;
export const SNOW_ICON = "vt-snow-gauge";
export const SNOW_ICON_NONE = "vt-snow-gauge-none";
export const NO_READING_COLOR = "#94a3b8";
export const SNOW_CREDIT = "USDA Natural Resources Conservation Service, National Water and Climate Center (SNOTEL)";
export const PROVISIONAL_NOTE = "NRCS provisional data: as published by the station, subject to revision after quality control.";

const IN_TO_CM = 2.54;
const ftToM = (ft: number) => ft * M_PER_FT;
const fToC = (f: number) => (f - 32) * 5 / 9;

/** Depth classes in the source's inches; `max` exclusive. 0 = bare ground (a real reading). */
export interface DepthClass { key: string; min: number; max: number; color: string }
export const DEPTH_CLASSES: readonly DepthClass[] = [
  { key: "bare", min: 0, max: 0.5, color: "#a8a29e" },     // 0 in reported: bare ground at the sensor
  { key: "d1", min: 0.5, max: 6, color: "#e0f2fe" },
  { key: "d2", min: 6, max: 12, color: "#7dd3fc" },
  { key: "d3", min: 12, max: 24, color: "#38bdf8" },
  { key: "d4", min: 24, max: 48, color: "#2563eb" },
  { key: "d5", min: 48, max: 72, color: "#7c3aed" },
  { key: "d6", min: 72, max: Infinity, color: "#c026d3" },
];

export function depthClass(inches: number | null | undefined): DepthClass | null {
  if (inches == null || !Number.isFinite(inches) || inches < 0) return null;
  return DEPTH_CLASSES.find((c) => inches < c.max) || DEPTH_CLASSES[DEPTH_CLASSES.length - 1];
}

/** Legend label in the viewer's units: "Bare ground (0)", "15–30 cm" / "6–12 in", "180 cm or more". */
export function depthClassLabel(c: DepthClass, units: UnitSystem = getUnits()): string {
  if (c.key === "bare") return "Bare ground (0 reported)";
  const f = (inch: number) => fmtCentimeters(inch * IN_TO_CM, 0, units);
  if (c.max === Infinity) return `Snow ${f(c.min)} or more`;
  const lo = c.key === "d1" ? "under" : null;
  return lo ? `Snow ${lo} ${f(c.max)}` : `Snow ${f(c.min).split(" ")[0]}–${f(c.max)}`;
}

export interface Reading { t: string; v: number }
export interface SnowRow {
  triplet: string; id: string; name: string; state: string; county: string | null; lat: number; lon: number;
  elev_ft: number | null; tz: number; operator: string | null; since: string | null;
  snwd: Reading | null; wteq: Reading | null; tobs: Reading | null;
}
export interface SnowDoc {
  time?: string; count?: number; stations?: SnowRow[]; warming_up?: boolean;
  status?: { hourly_at: string | null; daily_at: string | null; consecutive_failures: number; last_error: string | null; partial_failures?: string[] };
}
export interface DailyPoint { d: string; snwd: number | null; wteq: number | null; tobs: number | null }

/** GeoJSON: `i` indexes doc.stations, `s` = depth in inches or -1 (no current reading). */
export function snowFeatures(doc: SnowDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = doc?.stations || [];
  const features: unknown[] = [];
  for (let i = 0; i < rows.length && features.length < SNOW_MAX_FEATURES; i++) {
    const r = rows[i];
    if (!Number.isFinite(r.lat) || !Number.isFinite(r.lon) || Math.abs(r.lat) > 90 || Math.abs(r.lon) > 180) continue;
    const s = r.snwd && Number.isFinite(r.snwd.v) && r.snwd.v >= 0 ? r.snwd.v : -1;
    features.push({ type: "Feature", properties: { i, s }, geometry: { type: "Point", coordinates: [r.lon, r.lat] } });
  }
  return { type: "FeatureCollection", features };
}

export function snowColorExpression(): unknown[] {
  const e: unknown[] = ["step", ["get", "s"], NO_READING_COLOR, 0, DEPTH_CLASSES[0].color];
  for (const c of DEPTH_CLASSES.slice(1)) e.push(c.min, c.color);
  return e;
}

export function snowLayerDef(): Record<string, unknown> {
  return {
    id: SNOW_LAYER_ID, type: "symbol", source: SNOW_SOURCE_ID,
    layout: {
      "icon-image": ["case", ["<", ["get", "s"], 0], SNOW_ICON_NONE, SNOW_ICON],
      "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.34, 7, 0.5, 11, 0.64],
      // the deepest snow is placed first; below z5 symbols may not overlap
      // in steps of 25: MapLibre draws every distinct key separately
      "symbol-sort-key": ["-", 0, ["round", ["/", ["get", "s"], 25]]],
      "icon-allow-overlap": ["step", ["zoom"], false, 5, true],
    },
    paint: { "icon-color": snowColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1.1 },
  };
}

export interface SnowMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

export function addSnowLayer(map: SnowMap, doc: SnowDoc): void {
  const src = map.getSource(SNOW_SOURCE_ID) as { setData?: (d: unknown) => void } | undefined;
  if (src?.setData) src.setData(snowFeatures(doc));
  else if (!src) map.addSource(SNOW_SOURCE_ID, { type: "geojson", data: snowFeatures(doc), attribution: "USDA NRCS SNOTEL" });
  if (!map.getLayer(SNOW_LAYER_ID)) map.addLayer(zoomedInOnly(snowLayerDef()));
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeSnowLayer(map: SnowMap): boolean {
  try {
    if (map.getLayer(SNOW_LAYER_ID)) map.removeLayer(SNOW_LAYER_ID);
    if (map.getSource(SNOW_SOURCE_ID)) map.removeSource(SNOW_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

export function ageWords(iso: string | null | undefined, now: number = Date.now()): string | null {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const mins = Math.round((now - t) / 60_000);
  if (mins < 1) return "just now";
  if (mins < 120) return `${mins} min old`;
  if (mins < 48 * 60) return `${Math.round(mins / 60)} h old`;
  return `${Math.round(mins / 1440)} d old`;
}
/** Chip-sized age ("40m old", "2h old", "3d old"): a phone chip fits about 8 characters. */
export function shortAge(iso: string | null | undefined, now: number = Date.now()): string | null {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const mins = Math.max(0, Math.round((now - t) / 60_000));
  return mins < 60 ? `${mins}m old` : mins < 48 * 60 ? `${Math.round(mins / 60)}h old` : `${Math.round(mins / 1440)}d old`;
}

const stamp = (iso: string, clock: ClockOpts) => fmtDateTime(Date.parse(iso), clock);

const BARS = "▁▂▃▄▅▆▇█";
/** Unicode sparkline, oldest first; a missing day is a gap (·), never a low bar. */
export function sparkline(values: Array<number | null>): string {
  const v = values.filter((x): x is number => x != null && Number.isFinite(x));
  if (!v.length) return "";
  const lo = Math.min(...v), hi = Math.max(...v);
  return values.map((x) => x == null || !Number.isFinite(x) ? "·" : BARS[hi === lo ? 3 : Math.round(((x - lo) / (hi - lo)) * (BARS.length - 1))]).join("");
}

/** "▁▃▅█  15 → 32 in (min 15, max 32) over 30 d", values formatted by `fmt`. */
export function trendLine(days: DailyPoint[] | null | undefined, key: "snwd" | "wteq" | "tobs", fmt: (v: number) => string): string | null {
  const pts = (days || []).filter((p) => p[key] != null);
  if (pts.length < 2) return null;
  const nums = pts.map((p) => p[key] as number);
  const spanD = Math.round((Date.parse(pts[pts.length - 1].d) - Date.parse(pts[0].d)) / 86_400_000) + 1;
  return `${sparkline((days || []).map((p) => p[key]))}  ${fmt(nums[0])} → ${fmt(nums[nums.length - 1])} (min ${fmt(Math.min(...nums))}, max ${fmt(Math.max(...nums))}) over ${spanD} d`;
}

export interface SnowCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card. `trend` undefined = loading; null/[] = none held yet. */
export function snowDetail(r: SnowRow | null | undefined, trend?: DailyPoint[] | null, now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): SnowCard | null {
  if (!r) return null;
  const depth = (inch: number, d = 0) => fmtCentimeters(inch * IN_TO_CM, d, units);
  const temp = (f: number) => fmtCelsius(fToC(f), 1, units);
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const when = (x: Reading) => `${stamp(x.t, clock)}${ageWords(x.t, now) ? ` (${ageWords(x.t, now)})` : ""}`;
  add("Snow depth", r.snwd ? `${depth(r.snwd.v)}${r.snwd.v === 0 ? " (bare ground at the sensor)" : ""}, ${when(r.snwd)}` : "no current reading (the sensor reported nothing in the last 24 h)");
  add("Snow water equivalent", r.wteq ? `${depth(r.wteq.v, 1)}, ${when(r.wteq)}` : "no current reading");
  add("Air temperature (observed)", r.tobs ? `${temp(r.tobs.v)}, ${when(r.tobs)}` : "no current reading");
  if (trend === undefined) add("Trend", "loading…");
  else {
    const dT = trendLine(trend, "snwd", (v) => depth(v));
    const wT = trendLine(trend, "wteq", (v) => depth(v, 1));
    const tT = trendLine(trend, "tobs", temp);
    if (!dT && !wT && !tT) add("Trend", "not enough days held yet (the server keeps the last 30)");
    add("Snow depth, daily (oldest first)", dT);
    add("Snow water equivalent, daily", wT);
    add("Air temperature at midnight, daily", tT);
  }
  add("Elevation", r.elev_ft != null ? fmtMeters(ftToM(r.elev_ft), 0, units) : "not published");
  add("Location", [r.county ? `${r.county} County` : null, r.state].filter(Boolean).join(", "));
  add("Operator", r.operator || "not published");
  add("Station", `SNOTEL ${r.triplet}`);
  if (r.since) add("Recording since", r.since);
  add("Position", `${r.lat.toFixed(4)}, ${r.lon.toFixed(4)}`);
  const stats: { label: string; value: string }[] = [
    { label: "Depth", value: r.snwd ? depth(r.snwd.v) : "none" },
    { label: "SWE", value: r.wteq ? depth(r.wteq.v, 1) : "none" },
  ];
  if (r.tobs) stats.push({ label: "Temp", value: temp(r.tobs.v).replace(".0 ", " ") });
  stats.push({ label: "Data", value: shortAge(r.snwd?.t || r.wteq?.t || r.tobs?.t, now) || "none" });
  return {
    title: r.name,
    subtitle: `SNOTEL snow station · ${r.snwd ? (r.snwd.v === 0 ? "bare ground" : `${depth(r.snwd.v)} of snow`) : "no current depth reading"}`,
    body: `${PROVISIONAL_NOTE}\n\nData: ${SNOW_CREDIT}.`,
    stats: stats.slice(0, 4), facts,
    links: [
      { label: "NRCS station page", href: `https://wcc.sc.egov.usda.gov/nwcc/site?sitenum=${encodeURIComponent(r.id)}` },
    ],
    sourceTag: "USDA NRCS SNOTEL",
    sourceUrl: "https://wcc.sc.egov.usda.gov/awdbRestApi/swagger-ui/index.html",
  };
}

export function snowStatusNote(doc: SnowDoc | null | undefined, now: number = Date.now(), clock: ClockOpts = {}): string {
  const rows = doc?.stations || [];
  const withDepth = rows.filter((r) => r.snwd).length;
  const bare = rows.filter((r) => r.snwd?.v === 0).length;
  const none = rows.length - withDepth;
  const newest = rows.reduce<string | null>((a, r) => (r.snwd && (!a || r.snwd.t > a) ? r.snwd.t : a), null);
  const fail = doc?.status?.consecutive_failures ? ` Last ${doc.status.consecutive_failures} poll(s) failed; showing the last good values.` : "";
  const partial = doc?.status?.partial_failures?.length ? ` ${doc.status.partial_failures.length} state request(s) failed this hour; their previous values stand.` : "";
  return `${withDepth.toLocaleString("en-US")} stations with a current snow depth (${bare} bare ground), ${none} with no current reading. Newest reading ${newest ? `${stamp(newest, clock)} (${ageWords(newest, now)})` : "none"}. NRCS provisional data.${fail}${partial}`;
}
