/**
 * snotelStations.ts — NRCS SNOTEL snow stations for the /data "snow_depth" map
 * layer (RAW overlay, display-only; nothing here is read by the trading bot).
 *
 * Source: USDA NRCS Air and Water Database REST API
 * (https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1, public, no key).
 *   /stations?stationTriplets=*:*:SNTL&activeOnly=true  → station metadata:
 *       stationTriplet, name, stateCode, countyName, elevation (FEET),
 *       latitude, longitude, dataTimeZone (hours from UTC, standard time),
 *       operator, beginDate
 *   /data?stationTriplets=*:<ST>:SNTL&elements=SNWD,WTEQ,TOBS&duration=HOURLY|DAILY
 *       → per station, per element {stationElement{elementCode,
 *       storedUnitCode}, values[{date, value}]}; SNWD snow depth (in), WTEQ snow
 *       water equivalent (in), TOBS observed air temperature (degF). Hourly
 *       dates are station-local standard time (dataTimeZone). Verified live
 *       2026-12-16 (919 active stations in 13 states).
 * The API refuses a request over 1,000 station-elements, so data is read one
 * state at a time (largest state, UT, is 141 stations x 3 elements).
 *
 * Polling: hourly values (last 24 h) once per server per hour; daily values
 * (last 30 days, the card's trend) every 6 hours; metadata once a day. About
 * 13 requests per hour, spaced. NRCS publishes no rate limit; SNOTEL sites
 * report hourly to every few hours, so polling faster adds nothing.
 *
 * Honesty: a station with no value in the last 24 h has NO current reading and
 * is shown as such, never as zero. A reported 0 in of snow depth is a real
 * reading (bare ground at the sensor) and is shown as 0. Values are NRCS
 * provisional data as received (NRCS: "provisional data, subject to revision").
 * Storage stays in the source's units (in, degF, ft); the client converts for
 * display through client/src/lib/units.ts.
 */

import type { Express } from "express";

export const AWDB_BASE = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1";
export const ELEMENTS = ["SNWD", "WTEQ", "TOBS"] as const;
export type ElementCode = (typeof ELEMENTS)[number];
export const HOURLY_POLL_MS = 60 * 60_000;
export const DAILY_EVERY_MS = 6 * 60 * 60_000;
export const META_EVERY_MS = 24 * 60 * 60_000;
export const TREND_DAYS = 30;
export const CURRENT_WINDOW_H = 24;
const REQUEST_SPACING_MS = 1_000;

export interface StationMeta {
  triplet: string; id: string; name: string; state: string; county: string | null;
  lat: number; lon: number; elev_ft: number | null; tz: number; operator: string | null; since: string | null;
}
export interface Reading { t: string; v: number }
export interface StationRow extends StationMeta {
  /** newest value per element within the last CURRENT_WINDOW_H hours; null = no current reading */
  snwd: Reading | null; wteq: Reading | null; tobs: Reading | null;
}
export interface DailyPoint { d: string; snwd: number | null; wteq: number | null; tobs: number | null }

/** "2026-12-16 00:00" in a station's standard time (tz = hours from UTC) → ISO UTC. */
export function localToIso(date: string, tz: number): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})(?: (\d{2}):(\d{2}))?$/.exec(date || "");
  if (!m || !Number.isFinite(tz)) return null;
  const ms = Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] || 0), +(m[5] || 0)) - tz * 3_600_000;
  return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
}

export function parseStations(json: unknown): StationMeta[] {
  if (!Array.isArray(json)) return [];
  const out: StationMeta[] = [];
  for (const s of json as Array<Record<string, unknown>>) {
    const triplet = typeof s.stationTriplet === "string" ? s.stationTriplet : "";
    const lat = Number(s.latitude), lon = Number(s.longitude);
    if (!/^[^:]+:[A-Z]{2}:SNTL$/.test(triplet) || !Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const elev = s.elevation == null ? null : Number(s.elevation);
    out.push({
      triplet, id: String(s.stationId ?? triplet.split(":")[0]), name: String(s.name || triplet), state: String(s.stateCode || triplet.split(":")[1]),
      county: typeof s.countyName === "string" && s.countyName ? s.countyName : null,
      lat, lon, elev_ft: elev != null && Number.isFinite(elev) ? elev : null,
      tz: Number.isFinite(Number(s.dataTimeZone)) ? Number(s.dataTimeZone) : 0,
      operator: typeof s.operator === "string" && s.operator ? s.operator : null,
      since: typeof s.beginDate === "string" ? s.beginDate.slice(0, 10) : null,
    });
  }
  return out;
}

type ElementSeries = Partial<Record<ElementCode, Array<{ date: string; value: number }>>>;

/** /data response → triplet → element → values (null/absent values dropped, never zero-filled). */
export function parseData(json: unknown): Map<string, ElementSeries> {
  const out = new Map<string, ElementSeries>();
  if (!Array.isArray(json)) return out;
  for (const st of json as Array<{ stationTriplet?: string; data?: Array<{ stationElement?: { elementCode?: string }; values?: Array<{ date?: string; value?: unknown }> }> }>) {
    if (!st?.stationTriplet) continue;
    const series: ElementSeries = {};
    for (const e of st.data || []) {
      const code = e.stationElement?.elementCode as ElementCode | undefined;
      if (!code || !(ELEMENTS as readonly string[]).includes(code)) continue;
      const vals = (e.values || []).filter((v) => typeof v?.date === "string" && typeof v.value === "number" && Number.isFinite(v.value)) as Array<{ date: string; value: number }>;
      series[code] = vals;
    }
    out.set(st.stationTriplet, series);
  }
  return out;
}

/** Newest value of a series no older than windowH before now. */
export function newestWithin(vals: Array<{ date: string; value: number }> | undefined, tz: number, nowMs: number, windowH = CURRENT_WINDOW_H): Reading | null {
  let best: Reading | null = null;
  for (const v of vals || []) {
    const t = localToIso(v.date, tz);
    if (!t) continue;
    const ms = Date.parse(t);
    if (ms > nowMs + 3_600_000 || nowMs - ms > windowH * 3_600_000) continue;
    if (!best || t > best.t) best = { t, v: v.value };
  }
  return best;
}

// ── cache (one per server) ────────────────────────────────────────────────────
type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

const state = {
  meta: [] as StationMeta[],
  metaAt: 0,
  hourly: new Map<string, ElementSeries>(),
  daily: new Map<string, ElementSeries>(),
  hourlyAt: 0,
  dailyAt: 0,
  lastError: null as string | null,
  consecutiveFailures: 0,
  statesFailed: [] as string[],
};

export function _resetSnotelForTests(): void {
  state.meta = []; state.metaAt = 0; state.hourly = new Map(); state.daily = new Map();
  state.hourlyAt = 0; state.dailyAt = 0; state.lastError = null; state.consecutiveFailures = 0; state.statesFailed = [];
}

const ymd = (ms: number) => new Date(ms).toISOString().slice(0, 10);
const sleep = (ms: number) => (ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve());

async function getJson(url: string, fetchImpl: FetchFn): Promise<unknown> {
  const r = await fetchImpl(url, { signal: AbortSignal.timeout(60_000), headers: { accept: "application/json" } });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export function dataUrl(stateCode: string, duration: "HOURLY" | "DAILY", nowMs: number): string {
  const q = duration === "HOURLY"
    // station-local dates; a 2-day span covers the last 24 h in every US zone
    ? `beginDate=${ymd(nowMs - 2 * 86_400_000)}%2000:00&endDate=${ymd(nowMs + 86_400_000)}%2000:00`
    : `beginDate=${ymd(nowMs - TREND_DAYS * 86_400_000)}&endDate=${ymd(nowMs)}`;
  return `${AWDB_BASE}/data?stationTriplets=*:${stateCode}:SNTL&elements=${ELEMENTS.join(",")}&duration=${duration}&${q}`;
}

/** One poll. Metadata when older than a day, hourly every call, daily every 6 h.
 *  A failing state keeps its previous values and is named in the status. */
export async function refreshSnotel(fetchImpl: FetchFn = fetch as any, nowMs = Date.now(), spacingMs = REQUEST_SPACING_MS): Promise<void> {
  try {
    if (!state.meta.length || nowMs - state.metaAt > META_EVERY_MS) {
      const meta = parseStations(await getJson(`${AWDB_BASE}/stations?stationTriplets=*:*:SNTL&activeOnly=true&returnForecastPointMetadata=false&returnReservoirMetadata=false&returnStationElements=false`, fetchImpl));
      if (!meta.length) throw new Error("station list empty");
      state.meta = meta; state.metaAt = nowMs;
    }
    const states = [...new Set(state.meta.map((m) => m.state))].sort();
    const doDaily = !state.dailyAt || nowMs - state.dailyAt >= DAILY_EVERY_MS;
    const failed: string[] = [];
    for (const st of states) {
      for (const duration of doDaily ? (["HOURLY", "DAILY"] as const) : (["HOURLY"] as const)) {
        try {
          const parsed = parseData(await getJson(dataUrl(st, duration, nowMs), fetchImpl));
          const into = duration === "HOURLY" ? state.hourly : state.daily;
          for (const [k, v] of parsed) into.set(k, v);
        } catch (e) {
          failed.push(`${st} ${duration.toLowerCase()}: ${String((e as Error)?.message || e)}`);
        }
        await sleep(spacingMs);
      }
    }
    if (failed.length === states.length * (doDaily ? 2 : 1)) throw new Error(`every request failed (${failed[0]})`);
    state.statesFailed = failed;
    if (failed.length) console.error(`[datacore] snotel: ${failed.length} request(s) failed, previous values kept: ${failed.join("; ")}`);
    state.hourlyAt = nowMs;
    if (doDaily) state.dailyAt = nowMs;
    state.lastError = null;
    state.consecutiveFailures = 0;
  } catch (e) {
    state.consecutiveFailures++;
    state.lastError = String((e as Error)?.message || e);
    // Law V: a failing provider is logged loudly, never silently served stale
    console.error(`[datacore] snotel: poll failed (${state.consecutiveFailures} in a row): ${state.lastError}`);
  }
}

let booted = false;
export function bootSnotelPoll(intervalMs = HOURLY_POLL_MS): void {
  if (booted) return;
  booted = true;
  setTimeout(() => { refreshSnotel(); }, 25_000).unref?.();
  setInterval(() => { refreshSnotel(); }, intervalMs).unref?.();
}

/** Current reading per station: newest hourly within 24 h, else newest daily within 24 h; else null. */
export function stationRows(nowMs = Date.now()): StationRow[] {
  return state.meta.map((m) => {
    const h = state.hourly.get(m.triplet) || {};
    const d = state.daily.get(m.triplet) || {};
    const pick = (code: ElementCode) => newestWithin(h[code], m.tz, nowMs) || newestWithin(d[code], m.tz, nowMs);
    return { ...m, snwd: pick("SNWD"), wteq: pick("WTEQ"), tobs: pick("TOBS") };
  });
}

/** The station's daily values, oldest first (dates are station-local days). */
export function stationTrend(triplet: string): DailyPoint[] {
  const d = state.daily.get(triplet);
  if (!d) return [];
  const days = new Map<string, DailyPoint>();
  for (const code of ELEMENTS) {
    for (const v of d[code] || []) {
      const day = v.date.slice(0, 10);
      const p = days.get(day) || { d: day, snwd: null, wteq: null, tobs: null };
      p[code === "SNWD" ? "snwd" : code === "WTEQ" ? "wteq" : "tobs"] = v.value;
      days.set(day, p);
    }
  }
  return [...days.values()].sort((a, b) => a.d.localeCompare(b.d));
}

export function snotelStatus(): { hourly_at: string | null; daily_at: string | null; stations: number; consecutive_failures: number; last_error: string | null; partial_failures: string[] } {
  return {
    hourly_at: state.hourlyAt ? new Date(state.hourlyAt).toISOString() : null,
    daily_at: state.dailyAt ? new Date(state.dailyAt).toISOString() : null,
    stations: state.meta.length,
    consecutive_failures: state.consecutiveFailures,
    last_error: state.lastError,
    partial_failures: state.statesFailed,
  };
}

// ── routes (one import + one call in routes.ts) ───────────────────────────────
export function registerSnotelRoutes(app: Express): void {
  bootSnotelPoll();
  app.get("/api/data/snow-depth", (_req, res) => {
    const st = snotelStatus();
    const base = {
      kind: "raw", source: "USDA NRCS SNOTEL via the Air and Water Database REST API (provisional data)",
      attribution: "USDA Natural Resources Conservation Service, National Water and Climate Center", units: { snwd: "in", wteq: "in", tobs: "degF", elev: "ft" }, status: st,
    };
    if (!st.hourly_at) return res.json({ ...base, warming_up: true, count: 0, stations: [] });
    const stations = stationRows();
    res.set("Cache-Control", "public, max-age=900");
    res.json({ ...base, time: st.hourly_at, count: stations.length, stations });
  });
  app.get("/api/data/snow-depth/trend", (req, res) => {
    const triplet = String(req.query.triplet || "");
    if (!/^[A-Za-z0-9]{1,12}:[A-Z]{2}:SNTL$/.test(triplet)) return res.status(400).json({ error: "bad triplet" });
    res.set("Cache-Control", "public, max-age=900");
    res.json({ triplet, days: stationTrend(triplet) });
  });
}
