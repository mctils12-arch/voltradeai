/**
 * airNowMonitors.ts — EPA AirNow monitoring stations, hourly per-site AQI and
 * pollutant concentrations, for the /data "air_monitors" map layer (RAW
 * overlay, display-only; nothing here is read by the trading bot).
 *
 * EXTENDS, does not duplicate: server/airQuality.ts is the Google Air Quality
 * API at our 16 strategic sites (modelled values, key-gated, a table view at
 * #/data/air-quality). This module is the other half the map lacked: the
 * MEASURED monitor network itself, ~2,000 stations with a current reading.
 *
 * Source: AirNow's public file server (no key needed), the "HourlyAQObs"
 * product, one CSV per hour:
 *   https://files.airnowtech.org/airnow/YYYY/YYYYMMDD/HourlyAQObs_YYYYMMDDHH.dat
 * Columns used (header row of the file, verified live 2026-12-16): AQSID,
 * SiteName, Status, Latitude, Longitude, Elevation (m), CountryCode,
 * ValidDate (MM/DD/YYYY) + ValidTime (HH:MM) = the BEGIN of the one-hour
 * measurement period in GMT (fact sheet: "The date and hour specification in
 * the filename and within the file is in GMT and marks the beginning of the
 * measurement period"), DataSource (the reporting agency), OZONE_AQI,
 * PM10_AQI, PM25_AQI, NO2_AQI, *_Measured flags, and concentrations PM25,
 * OZONE, NO2, CO, SO2, PM10 with their *_Unit columns. AirNow computes the AQI
 * values (NowCast); we show them as received.
 *
 * Terms (AirNow Data Exchange Guidelines, Aug 2025 —
 * docs.airnowapi.org/docs/DataUseGuidelines.pdf): data are PRELIMINARY and must
 * be labelled so on any display; credit the reporting agencies and AirNow;
 * disseminate values as received (no altering); show AQI in the EPA category
 * colours. US Government programme data; no commercial-use restriction in the
 * guidelines (they ask users to make their use known to AirNow — a human
 * action, filed in research/wishlist.md).
 *
 * Polling: one fetch per server per hour (files update at :25 and :55 and the
 * previous 48 h are re-issued hourly). On boot a 24-hour backfill builds the
 * card trend, one file every few seconds. The day directories keep every
 * hourly file permanently, so this is not an irreplaceable archive and nothing
 * is written to disk.
 *
 * Outside the US: AirNow already carries Canada, Mexico and the US
 * Department of State embassy monitors. OpenAQ v3 (the open-licence global
 * aggregator) needs OPENAQ_API_KEY, which is not set; the route reports that
 * state instead of a fetch path that cannot be verified (wishlist entry).
 */

export const AIRNOW_FILE_BASE = "https://files.airnowtech.org/airnow";
export const POLL_INTERVAL_MS = 60 * 60_000;
export const TREND_HOURS = 24;
/** newest hour tried first is now-1h; files lag the hour by 25-55 min */
export const LOOKBACK_HOURS = 4;
/** a station's latest reading may come from an earlier hour, up to this many */
export const STALE_READING_HOURS = 3;
const BACKFILL_SPACING_MS = 3_000;

export const AIRNOW_ATTRIBUTION = "U.S. EPA AirNow and the reporting federal, state, local, tribal and international agencies";
export const AIRNOW_PRELIMINARY = "Preliminary data: not fully verified or validated, subject to change (AirNow). Official regulatory data are in EPA's Air Quality System.";

export interface MonitorMeta {
  id: string; name: string; lat: number; lon: number; elev_m: number | null;
  country: string | null; agency: string | null;
  measures: { o3: boolean; pm25: boolean; pm10: boolean; no2: boolean };
}

/** one station-hour, values exactly as received (null = not in the file) */
export interface HourReading {
  o3_aqi: number | null; pm25_aqi: number | null; pm10_aqi: number | null; no2_aqi: number | null;
  pm25: number | null; pm25_unit: string | null;
  o3: number | null; o3_unit: string | null;
  no2: number | null; no2_unit: string | null;
  co: number | null; co_unit: string | null;
  so2: number | null; so2_unit: string | null;
  pm10: number | null; pm10_unit: string | null;
}

export interface MonitorRow extends MonitorMeta, HourReading {
  /** ISO UTC begin of the measurement hour of this reading; null = no current reading */
  t: string | null;
  /** highest of the pollutant AQIs AirNow reported for the hour (EPA's reporting rule); null = none */
  aqi: number | null;
  dominant: "OZONE" | "PM2.5" | "PM10" | "NO2" | null;
}

/** Split one line of the file's quoted CSV (fields may hold commas). */
export function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let q = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (q) {
      if (c === '"') {
        if (line[i + 1] === '"') { cur += '"'; i++; } else q = false;
      } else cur += c;
    } else if (c === '"') q = true;
    else if (c === ",") { out.push(cur); cur = ""; }
    else cur += c;
  }
  out.push(cur);
  return out;
}

const num = (v: string | undefined): number | null => {
  if (v == null) return null;
  const s = v.trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
};
const str = (v: string | undefined): string | null => {
  const s = (v ?? "").trim();
  return s ? s : null;
};

/** "12/16/2026" + "06:00" (GMT) → "2026-12-16T06:00:00Z"; null when malformed */
export function validIso(date: string | undefined, time: string | undefined): string | null {
  const d = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec((date || "").trim());
  const t = /^(\d{1,2}):(\d{2})$/.exec((time || "").trim());
  if (!d || !t) return null;
  const iso = `${d[3]}-${d[1].padStart(2, "0")}-${d[2].padStart(2, "0")}T${t[1].padStart(2, "0")}:${t[2]}:00Z`;
  return Number.isFinite(Date.parse(iso)) ? iso : null;
}

export interface ParsedHour { t: string | null; meta: Map<string, MonitorMeta>; readings: Map<string, HourReading> }

/** Parse one HourlyAQObs file. Inactive stations and stations that measure none
 *  of O3/PM2.5/PM10/NO2 are dropped (they have no air-quality reading to show);
 *  rows with no usable position are dropped. */
export function parseHourlyAqObs(text: string): ParsedHour {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const meta = new Map<string, MonitorMeta>();
  const readings = new Map<string, HourReading>();
  if (!lines.length) return { t: null, meta, readings };
  const head = splitCsvLine(lines[0].replace(/^﻿/, ""));
  const ix = (k: string) => head.indexOf(k);
  const col = {
    id: ix("AQSID"), name: ix("SiteName"), status: ix("Status"), lat: ix("Latitude"), lon: ix("Longitude"),
    elev: ix("Elevation"), country: ix("CountryCode"), date: ix("ValidDate"), time: ix("ValidTime"), agency: ix("DataSource"),
    o3a: ix("OZONE_AQI"), pm10a: ix("PM10_AQI"), pm25a: ix("PM25_AQI"), no2a: ix("NO2_AQI"),
    o3m: ix("OZONE_Measured"), pm10m: ix("PM10_Measured"), pm25m: ix("PM25_Measured"), no2m: ix("NO2_Measured"),
    pm25: ix("PM25"), pm25u: ix("PM25_Unit"), o3: ix("OZONE"), o3u: ix("OZONE_Unit"), no2: ix("NO2"), no2u: ix("NO2_Unit"),
    co: ix("CO"), cou: ix("CO_Unit"), so2: ix("SO2"), so2u: ix("SO2_Unit"), pm10: ix("PM10"), pm10u: ix("PM10_Unit"),
  };
  if (col.id < 0 || col.lat < 0 || col.lon < 0) return { t: null, meta, readings };
  let t: string | null = null;
  for (let i = 1; i < lines.length; i++) {
    const f = splitCsvLine(lines[i]);
    const id = str(f[col.id]);
    if (!id) continue;
    if ((f[col.status] || "").trim() !== "Active") continue;
    const lat = num(f[col.lat]);
    const lon = num(f[col.lon]);
    if (lat == null || lon == null || Math.abs(lat) > 90 || Math.abs(lon) > 180 || (lat === 0 && lon === 0)) continue;
    const measures = {
      o3: f[col.o3m] === "1", pm25: f[col.pm25m] === "1", pm10: f[col.pm10m] === "1", no2: f[col.no2m] === "1",
    };
    const r: HourReading = {
      o3_aqi: num(f[col.o3a]), pm25_aqi: num(f[col.pm25a]), pm10_aqi: num(f[col.pm10a]), no2_aqi: num(f[col.no2a]),
      pm25: num(f[col.pm25]), pm25_unit: str(f[col.pm25u]),
      o3: num(f[col.o3]), o3_unit: str(f[col.o3u]),
      no2: num(f[col.no2]), no2_unit: str(f[col.no2u]),
      co: num(f[col.co]), co_unit: str(f[col.cou]),
      so2: num(f[col.so2]), so2_unit: str(f[col.so2u]),
      pm10: num(f[col.pm10]), pm10_unit: str(f[col.pm10u]),
    };
    const hasAny = r.o3_aqi != null || r.pm25_aqi != null || r.pm10_aqi != null || r.no2_aqi != null;
    if (!measures.o3 && !measures.pm25 && !measures.pm10 && !measures.no2 && !hasAny) continue;
    meta.set(id, {
      id, name: str(f[col.name]) || id, lat, lon, elev_m: num(f[col.elev]),
      country: str(f[col.country]), agency: str(f[col.agency]), measures,
    });
    const hasReading = hasAny || r.pm25 != null || r.o3 != null || r.no2 != null || r.co != null || r.so2 != null || r.pm10 != null;
    if (hasReading) readings.set(id, r);
    if (!t) t = validIso(f[col.date], f[col.time]);
  }
  return { t, meta, readings };
}

/** The reported AQI: the highest pollutant AQI (EPA reports the highest), and which. */
export function overallAqi(r: Pick<HourReading, "o3_aqi" | "pm25_aqi" | "pm10_aqi" | "no2_aqi"> | null | undefined): { aqi: number | null; dominant: MonitorRow["dominant"] } {
  if (!r) return { aqi: null, dominant: null };
  const c: Array<[number | null, MonitorRow["dominant"]]> = [[r.pm25_aqi, "PM2.5"], [r.o3_aqi, "OZONE"], [r.pm10_aqi, "PM10"], [r.no2_aqi, "NO2"]];
  let best: { aqi: number | null; dominant: MonitorRow["dominant"] } = { aqi: null, dominant: null };
  for (const [v, k] of c) if (v != null && v >= 0 && (best.aqi == null || v > best.aqi)) best = { aqi: v, dominant: k };
  return best;
}

/** "2026121606" for the UTC hour containing `ms`. */
export function hourKey(ms: number): string {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}${p(d.getUTCHours())}`;
}
export function hourUrl(key: string): string {
  return `${AIRNOW_FILE_BASE}/${key.slice(0, 4)}/${key.slice(0, 8)}/HourlyAQObs_${key}.dat`;
}
const keyMs = (key: string) => Date.UTC(+key.slice(0, 4), +key.slice(4, 6) - 1, +key.slice(6, 8), +key.slice(8, 10));

// ── cache (one per server) ────────────────────────────────────────────────────
type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

const state = {
  meta: new Map<string, MonitorMeta>(),
  hours: new Map<string, Map<string, HourReading>>(),
  newestKey: null as string | null,
  fetchedAt: 0,
  lastError: null as string | null,
  consecutiveFailures: 0,
};

export function _resetAirNowForTests(): void {
  state.meta = new Map(); state.hours = new Map(); state.newestKey = null;
  state.fetchedAt = 0; state.lastError = null; state.consecutiveFailures = 0;
}

async function fetchHour(key: string, fetchImpl: FetchFn): Promise<ParsedHour | null> {
  const r = await fetchImpl(hourUrl(key), { signal: AbortSignal.timeout(60_000) });
  if (r.status === 404 || r.status === 403) return null; // not published yet (S3 answers missing keys with 403/404)
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return parseHourlyAqObs(await r.text());
}

function ingest(key: string, p: ParsedHour): void {
  state.hours.set(key, p.readings);
  if (!state.newestKey || key >= state.newestKey) {
    // newest file defines the station list (adds/moves/renames); older entries stay for trend rows
    for (const [id, m] of p.meta) state.meta.set(id, m);
    state.newestKey = key;
  } else {
    for (const [id, m] of p.meta) if (!state.meta.has(id)) state.meta.set(id, m);
  }
  const floor = hourKey(keyMs(state.newestKey) - (TREND_HOURS - 1) * 3_600_000);
  for (const k of [...state.hours.keys()]) if (k < floor) state.hours.delete(k);
}

/** One poll: the newest published hour (re-fetched each time, AirNow revises it),
 *  plus up to `fillMissing` hours of the trend window not yet held. */
export async function refreshAirNow(fetchImpl: FetchFn = fetch as any, nowMs = Date.now(), fillMissing = 1): Promise<void> {
  try {
    let got: string | null = null;
    for (let back = 1; back <= LOOKBACK_HOURS && !got; back++) {
      const key = hourKey(nowMs - back * 3_600_000);
      const p = await fetchHour(key, fetchImpl);
      if (p && p.meta.size) { ingest(key, p); got = key; }
    }
    if (!got) throw new Error(`no HourlyAQObs file in the last ${LOOKBACK_HOURS} h`);
    let filled = 0;
    for (let back = 1; back < TREND_HOURS && filled < fillMissing; back++) {
      const key = hourKey(keyMs(got) - back * 3_600_000);
      if (state.hours.has(key)) continue;
      const p = await fetchHour(key, fetchImpl);
      if (p) ingest(key, p);
      filled++;
      if (fillMissing > 1) await new Promise((r) => setTimeout(r, BACKFILL_SPACING_MS));
    }
    state.fetchedAt = nowMs;
    state.lastError = null;
    state.consecutiveFailures = 0;
  } catch (e: any) {
    state.consecutiveFailures++;
    state.lastError = String(e?.message || e);
    // Law V: a failing provider is logged loudly, never silently served stale
    console.error(`[datacore] airnow monitors: poll failed (${state.consecutiveFailures} in a row): ${state.lastError}`);
  }
}

let booted = false;
export function bootAirNowPoll(intervalMs = POLL_INTERVAL_MS): void {
  if (booted) return;
  booted = true;
  // first poll + 24 h backfill for the card trend, spaced; never blocks boot
  setTimeout(() => { refreshAirNow(fetch as any, Date.now(), TREND_HOURS - 1); }, 20_000).unref?.();
  setInterval(() => { refreshAirNow(); }, intervalMs).unref?.();
}

/** Latest reading per station: the newest hour that has one, no older than
 *  STALE_READING_HOURS before the newest file; otherwise t=null ("no current
 *  reading" — never zero). */
export function monitorRows(): MonitorRow[] {
  if (!state.newestKey) return [];
  const keys = [...state.hours.keys()].sort().reverse().filter((k) => keyMs(state.newestKey!) - keyMs(k) <= STALE_READING_HOURS * 3_600_000);
  const rows: MonitorRow[] = [];
  for (const m of state.meta.values()) {
    let r: HourReading | null = null;
    let tk: string | null = null;
    for (const k of keys) {
      const h = state.hours.get(k)?.get(m.id);
      if (h) { r = h; tk = k; break; }
    }
    const empty: HourReading = { o3_aqi: null, pm25_aqi: null, pm10_aqi: null, no2_aqi: null, pm25: null, pm25_unit: null, o3: null, o3_unit: null, no2: null, no2_unit: null, co: null, co_unit: null, so2: null, so2_unit: null, pm10: null, pm10_unit: null };
    const o = overallAqi(r);
    rows.push({ ...m, ...(r || empty), t: tk ? new Date(keyMs(tk)).toISOString() : null, aqi: o.aqi, dominant: o.dominant });
  }
  return rows;
}

export interface TrendPoint { t: string; aqi: number | null; pm25_aqi: number | null; o3_aqi: number | null; pm10_aqi: number | null; pm25: number | null; o3: number | null }

/** The station's held hours, oldest first (up to TREND_HOURS). */
export function monitorTrend(id: string): TrendPoint[] {
  const out: TrendPoint[] = [];
  for (const k of [...state.hours.keys()].sort()) {
    const r = state.hours.get(k)?.get(id);
    if (!r) continue;
    out.push({ t: new Date(keyMs(k)).toISOString(), aqi: overallAqi(r).aqi, pm25_aqi: r.pm25_aqi, o3_aqi: r.o3_aqi, pm10_aqi: r.pm10_aqi, pm25: r.pm25, o3: r.o3 });
  }
  return out;
}

export function airNowStatus(): { newest: string | null; fetched_at: string | null; hours_held: number; consecutive_failures: number; last_error: string | null } {
  return {
    newest: state.newestKey ? new Date(keyMs(state.newestKey)).toISOString() : null,
    fetched_at: state.fetchedAt ? new Date(state.fetchedAt).toISOString() : null,
    hours_held: state.hours.size,
    consecutive_failures: state.consecutiveFailures,
    last_error: state.lastError,
  };
}

export function openAqState(env: NodeJS.ProcessEnv = process.env): { status: "awaiting_key" | "not_wired"; env: string; note: string } {
  return env.OPENAQ_API_KEY
    ? { status: "not_wired", env: "OPENAQ_API_KEY", note: "OPENAQ_API_KEY is set but the OpenAQ v3 fetch is not built yet (research/wishlist.md)" }
    : { status: "awaiting_key", env: "OPENAQ_API_KEY", note: "OpenAQ v3 (monitors outside the US) needs OPENAQ_API_KEY, which is not set" };
}

// ── routes (one import + one call in routes.ts) ───────────────────────────────
export function registerAirNowRoutes(app: { get: (path: string, h: (req: any, res: any) => void) => void }): void {
  bootAirNowPoll();
  app.get("/api/data/air-monitors", (_req, res) => {
    const st = airNowStatus();
    const base = {
      kind: "raw", source: "U.S. EPA AirNow hourly observations (files.airnowtech.org, HourlyAQObs)",
      attribution: AIRNOW_ATTRIBUTION, preliminary: AIRNOW_PRELIMINARY, status: st, openaq: openAqState(),
    };
    if (!st.newest) return res.json({ ...base, warming_up: true, count: 0, monitors: [] });
    const monitors = monitorRows();
    res.set("Cache-Control", "public, max-age=600");
    res.json({ ...base, time: st.newest, count: monitors.length, monitors });
  });
  app.get("/api/data/air-monitors/:id/trend", (req, res) => {
    const id = String(req.params.id || "");
    if (!/^[A-Za-z0-9_-]{1,20}$/.test(id)) return res.status(400).json({ error: "bad id" });
    res.set("Cache-Control", "public, max-age=600");
    res.json({ id, hours: monitorTrend(id) });
  });
}
