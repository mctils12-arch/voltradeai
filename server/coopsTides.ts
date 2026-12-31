/**
 * coopsTides.ts — NOAA CO-OPS water-level gauges (tidesandcurrents.noaa.gov,
 * US government public domain): the latest observed water level at every
 * CO-OPS water-level station, the astronomical tide PREDICTED for that minute,
 * and the difference "observed minus predicted" (the residual: storm surge,
 * wind set-up, river flow, or a gauge problem — we label it as the difference
 * and nothing more). RAW overlay (CLAUDE.md RAW vs SIGNALS), no predictive claim.
 *
 * POLITE POLLING (CO-OPS states no numeric limit; it throttles "the quantity /
 * volume of data queries received from a singular customer", asks for an
 * `application` name and sleeps between calls — tidesandcurrents.noaa.gov/api,
 * read 2026-12-16). CO-OPS has no all-stations "latest" file, so:
 *   - station list (MDAPI stations.json?type=waterlevels): once a day;
 *   - predictions: ONE call per tidal station per day (96 h of 6-minute
 *     values from yesterday 00Z), held in memory as a Float32Array and
 *     interpolated locally — the tide is astronomical, so a day-old fetch is
 *     exactly as right as a fresh one;
 *   - observations: a slow round-robin, ONE station every 6 s (~10 calls a
 *     minute; each of the ~300 stations refreshed about every 30 min), last
 *     hour of 6-minute data, the newest point kept;
 *   - a card open fetches that station's last 48 h once (cached 10 min,
 *     capped 10 calls a minute server-wide) for the trend.
 * All of it once per SERVER, never per user or tab. Every request names
 * application=voltradeai_datacore.
 *
 * DATUM: tidal stations are read on MLLW (mean lower low water), the chart
 * datum; Great Lakes stations on IGLD 1985 (CO-OPS publishes no tide
 * prediction there, so no residual is shown — said on the card, never 0).
 * Every value carries its datum. Preliminary data ("q":"p") is labelled so.
 *
 * Law V: the latest snapshot is written to the archive volume each sweep
 * round and reloaded at boot, so a deploy never starts from an empty map.
 */

import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";
import { trackMap } from "./heapDiag";

export const COOPS_APP = "voltradeai_datacore";
export const STATIONS_URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels";
const DATA = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter";
export const SWEEP_STEP_MS = 6_000;
export const STATIONS_REFRESH_MS = 24 * 3600_000;
export const PRED_REFRESH_MS = 20 * 3600_000;
export const TIDE_DETAIL_TTL_MS = 10 * 60_000;
export const DETAIL_PER_MIN = 10;
export const TRACE_HOURS = 48;
/** Law IV: declared cap (CO-OPS lists ~300 water-level stations). */
export const TIDE_MAX_FEATURES = 1000;
const STEP6 = 6 * 60_000;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

export interface TideStation { id: string; name: string; lat: number; lon: number; state: string | null; tidal: boolean; greatlakes: boolean }
export const datumOf = (s: Pick<TideStation, "greatlakes">) => (s.greatlakes ? "IGLD" : "MLLW");

export function waterLevelUrl(id: string, datum: string, hours: number): string {
  return `${DATA}?product=water_level&application=${COOPS_APP}&station=${encodeURIComponent(id)}&range=${hours}&datum=${datum}&time_zone=gmt&units=metric&format=json`;
}
export function predictionsUrl(id: string, beginYmd: string, hours: number): string {
  return `${DATA}?product=predictions&application=${COOPS_APP}&station=${encodeURIComponent(id)}&begin_date=${beginYmd}&range=${hours}&datum=MLLW&time_zone=gmt&units=metric&format=json`;
}

export function parseStations(json: unknown): TideStation[] {
  const list = (json as { stations?: unknown })?.stations;
  if (!Array.isArray(list)) return [];
  const out: TideStation[] = [];
  for (const r of list as Array<Record<string, unknown>>) {
    const num = (x: unknown) => (x === "" || x == null ? NaN : Number(x)); // "" is no position, not 0
    const lat = num(r.lat), lon = num(r.lng);
    if (typeof r.id !== "string" || !Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    out.push({ id: r.id, name: String(r.name || r.id), lat, lon, state: typeof r.state === "string" && r.state ? r.state : null, tidal: r.tidal === true, greatlakes: r.greatlakes === true });
  }
  return out.slice(0, TIDE_MAX_FEATURES);
}

/** CO-OPS times are "YYYY-MM-DD HH:MM" in the requested zone (gmt). */
export const coopsTime = (t: string): number => Date.parse(`${t.replace(" ", "T")}:00Z`);

export interface WlPoint { t: number; v: number; q: string | null }
/** water_level JSON → points (an error object, empty or malformed values → []). */
export function parseWaterLevel(json: unknown): WlPoint[] {
  const data = (json as { data?: unknown })?.data;
  if (!Array.isArray(data)) return [];
  const out: WlPoint[] = [];
  for (const r of data as Array<Record<string, unknown>>) {
    const t = coopsTime(String(r.t || ""));
    const v = r.v === "" || r.v == null ? NaN : Number(r.v);
    if (Number.isFinite(t) && Number.isFinite(v)) out.push({ t, v, q: typeof r.q === "string" ? r.q : null });
  }
  return out;
}

export interface PredSeries { t0: number; v: Float32Array; fetchedAt: number }
/** predictions JSON (6-minute) → a regular series from its first time. */
export function parsePredictions(json: unknown, fetchedAt: number): PredSeries | null {
  const p = (json as { predictions?: unknown })?.predictions;
  if (!Array.isArray(p) || p.length < 2) return null;
  const t0 = coopsTime(String((p[0] as Record<string, unknown>).t || ""));
  if (!Number.isFinite(t0)) return null;
  const v = new Float32Array(p.length);
  for (let i = 0; i < p.length; i++) {
    const r = p[i] as Record<string, unknown>;
    const ti = coopsTime(String(r.t || ""));
    if (ti !== t0 + i * STEP6) return null; // not a regular 6-minute series: refuse rather than misalign
    v[i] = Number(r.v);
  }
  return { t0, v, fetchedAt };
}

/** The predicted tide at `t` (linear between 6-minute values); null outside the series. */
export function predictedAt(p: PredSeries | null | undefined, t: number): number | null {
  if (!p) return null;
  const x = (t - p.t0) / STEP6;
  if (x < 0 || x > p.v.length - 1) return null;
  const i = Math.floor(x), f = x - i;
  const a = p.v[i], b = p.v[Math.min(i + 1, p.v.length - 1)];
  const y = a + (b - a) * f;
  return Number.isFinite(y) ? Math.round(y * 1000) / 1000 : null;
}

export const ymd = (ms: number) => new Date(ms).toISOString().slice(0, 10).replace(/-/g, "");

// ── state ───────────────────────────────────────────────────────────────────
export interface Latest { t: number; v: number; q: string | null; pred: number | null; resid: number | null; readAt: number; err: string | null }
let stations: TideStation[] = [];
let stationsAt = 0;
const latest = new Map<string, Latest>();
const preds = new Map<string, PredSeries>();
const predFail = new Map<string, number>();
const details = new Map<string, { at: number; pts: WlPoint[]; err: string | null }>();
trackMap("coopsTides.latest", latest);
trackMap("coopsTides.preds", preds);
trackMap("coopsTides.details", details);
let cursor = 0;
let polling = false;
let lastError: string | null = null;
let sweepStarted = 0;
const detailLog: number[] = [];

export function _resetTidesForTests(): void {
  stations = []; stationsAt = 0; latest.clear(); preds.clear(); predFail.clear(); details.clear();
  cursor = 0; polling = false; lastError = null; sweepStarted = 0; detailLog.length = 0;
}
export function _setStationsForTests(s: TideStation[], at = 1): void { stations = s; stationsAt = at; }

type FetchLike = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;
const defaultFetch = fetch as unknown as FetchLike;

async function getJson(f: FetchLike, url: string): Promise<unknown> {
  const r = await f(url, { headers: UA, signal: AbortSignal.timeout(15_000) });
  if (!r.ok) throw new Error(`CO-OPS HTTP ${r.status}`);
  const j = await r.json();
  const err = (j as { error?: { message?: string } })?.error?.message;
  if (err) throw new Error(`CO-OPS: ${err.trim()}`);
  return j;
}

export async function refreshStations(f: FetchLike = defaultFetch, now = Date.now()): Promise<void> {
  try {
    const s = parseStations(await getJson(f, STATIONS_URL));
    if (s.length) { stations = s; stationsAt = now; }
  } catch (e: unknown) {
    lastError = e instanceof Error ? e.message : String(e);
    console.error("[datacore] tide gauges station list FAILED (keeping the last list):", lastError);
    stationsAt = now - STATIONS_REFRESH_MS + 30 * 60_000; // retry in 30 min, not on every tick
  }
}

/** One call: this station's predictions (yesterday 00Z + 96 h) when missing or a day old. Tidal stations only. */
export async function ensurePredictions(s: TideStation, f: FetchLike = defaultFetch, now = Date.now()): Promise<PredSeries | null> {
  if (s.greatlakes || !s.tidal) return null;
  const have = preds.get(s.id);
  if (have && now - have.fetchedAt < PRED_REFRESH_MS) return have;
  const failed = predFail.get(s.id);
  if (failed && now - failed < PRED_REFRESH_MS) return have ?? null;
  try {
    const p = parsePredictions(await getJson(f, predictionsUrl(s.id, ymd(now - 86400_000), 96)), now);
    if (p) { preds.set(s.id, p); predFail.delete(s.id); return p; }
    predFail.set(s.id, now);
  } catch (e: unknown) {
    predFail.set(s.id, now);
    console.warn(`[datacore] tide predictions ${s.id}:`, e instanceof Error ? e.message : e);
  }
  return have ?? null;
}

/** One sweep step: the next station's last hour → its newest point, the prediction at that minute, the residual. */
export async function sweepOne(f: FetchLike = defaultFetch, now = Date.now()): Promise<string | null> {
  // a failed list fetch moves stationsAt so the retry waits 30 min — never a station-list call every 6-s tick
  if (now - stationsAt > STATIONS_REFRESH_MS) await refreshStations(f, now);
  if (!stations.length) return null;
  if (cursor >= stations.length) { cursor = 0; saveState(); }
  if (cursor === 0) sweepStarted = now;
  const s = stations[cursor++];
  const prev = latest.get(s.id);
  try {
    const pts = parseWaterLevel(await getJson(f, waterLevelUrl(s.id, datumOf(s), 1)));
    const last = pts[pts.length - 1];
    if (!last) throw new Error("no water level in the last hour");
    const p = await ensurePredictions(s, f, now);
    const pred = predictedAt(p, last.t);
    latest.set(s.id, { t: last.t, v: last.v, q: last.q, pred, resid: pred == null ? null : Math.round((last.v - pred) * 1000) / 1000, readAt: now, err: null });
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    // the last good reading stays (its own time says how old it is); the failure is recorded on the station
    latest.set(s.id, prev ? { ...prev, err: msg } : { t: 0, v: NaN, q: null, pred: null, resid: null, readAt: now, err: msg });
  }
  return s.id;
}

function stateFile(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "tide_gauges", "state.json");
}
export function saveState(baseDir?: string): void {
  if (!latest.size) return;
  try {
    const fp = stateFile(baseDir);
    fs.mkdirSync(path.dirname(fp), { recursive: true });
    fs.writeFileSync(`${fp}.tmp`, JSON.stringify({ v: 1, stations, stationsAt, latest: Array.from(latest.entries()) }));
    fs.renameSync(`${fp}.tmp`, fp);
  } catch (e: unknown) {
    console.error("[datacore] tide gauges state save:", e instanceof Error ? e.message : e);
  }
}
export function loadState(baseDir?: string): boolean {
  let parsed: { stations?: TideStation[]; stationsAt?: number; latest?: Array<[string, Latest]> } | null = null;
  try {
    parsed = JSON.parse(fs.readFileSync(stateFile(baseDir), "utf8"));
  } catch (e: unknown) {
    if ((e as { code?: string })?.code !== "ENOENT") console.error("[datacore] tide gauges state load:", e instanceof Error ? e.message : e);
    return false;
  }
  if (!parsed?.latest?.length) return false;
  if (!stations.length && parsed.stations?.length) { stations = parsed.stations; stationsAt = parsed.stationsAt || 0; }
  for (const [id, l] of parsed.latest) if (!latest.has(id)) latest.set(id, l);
  return true;
}

export function bootTidesPoll(stepMs = SWEEP_STEP_MS): void {
  if (polling) return;
  polling = true;
  loadState();
  let busy = false;
  const tick = () => {
    if (busy) return;
    busy = true;
    sweepOne().catch((e: unknown) => console.error("[datacore] tide sweep:", e instanceof Error ? e.message : e)).finally(() => { busy = false; });
  };
  tick();
  setInterval(tick, stepMs).unref?.();
}

// ── read side ───────────────────────────────────────────────────────────────
export const TIDE_FIELDS = ["id", "name", "lat", "lon", "state", "datum", "t", "v", "pred", "resid", "q", "gl"] as const;
export function tidesSnapshot(): { rows: Array<Array<string | number | null>>; stations: number; read: number; sweepStarted: number; error: string | null } {
  const rows: Array<Array<string | number | null>> = [];
  let read = 0;
  for (const s of stations) {
    const l = latest.get(s.id);
    const ok = l && l.t > 0 && Number.isFinite(l.v);
    if (ok) read++;
    rows.push([s.id, s.name, s.lat, s.lon, s.state, datumOf(s), ok ? l!.t : null, ok ? l!.v : null, ok ? l!.pred : null, ok ? l!.resid : null, ok ? l!.q : null, s.greatlakes ? 1 : 0]);
  }
  return { rows, stations: stations.length, read, sweepStarted, error: lastError };
}

/** the freshness table's view (liveFeedSources.ts): the last gauge read well, and the newest water level */
export function tidesFact(): { okMs: number | null; dataMs: number | null; error: string | null } {
  let ok = 0, newest = 0, err: string | null = lastError, tried = 0;
  latest.forEach((l) => {
    if (l.t > newest) newest = l.t;
    if (!l.err && l.readAt > ok) ok = l.readAt;
    if (l.err && l.readAt > tried) { tried = l.readAt; err = l.err; }
  });
  return { okMs: ok || null, dataMs: newest || null, error: ok >= tried ? lastError : err };
}

export interface TideDetail {
  station: TideStation; datum: string; latest: Latest | null;
  obs: Array<[number, number]>; pred: Array<[number, number]>; resid: Array<[number, number]>;
  preliminary: boolean; traceAt: number | null; traceError: string | null; predictions: "available" | "none-great-lakes" | "none-published";
}

/** On card open: the last 48 h (cached 10 min; capped server-wide), predictions over the same window and 12 h ahead. */
export async function tideDetail(id: string, f: FetchLike = defaultFetch, now = Date.now()): Promise<TideDetail | null> {
  const s = stations.find((x) => x.id === id);
  if (!s) return null;
  let d = details.get(id);
  if (!d || now - d.at > TIDE_DETAIL_TTL_MS) {
    while (detailLog.length && now - detailLog[0] > 60_000) detailLog.shift();
    if (detailLog.length < DETAIL_PER_MIN) {
      detailLog.push(now);
      try {
        d = { at: now, pts: parseWaterLevel(await getJson(f, waterLevelUrl(id, datumOf(s), TRACE_HOURS))), err: null };
      } catch (e: unknown) {
        d = { at: now, pts: d?.pts ?? [], err: e instanceof Error ? e.message : String(e) };
      }
      details.set(id, d);
      if (details.size > 200) details.delete(details.keys().next().value as string);
    }
  }
  const p = await ensurePredictions(s, f, now);
  const obs = (d?.pts ?? []).map((x) => [x.t, x.v] as [number, number]);
  const t0 = obs.length ? obs[0][0] : now - TRACE_HOURS * 3600_000;
  const pred: Array<[number, number]> = [];
  if (p) for (let t = Math.ceil(t0 / STEP6) * STEP6; t <= now + 12 * 3600_000; t += STEP6) { const y = predictedAt(p, t); if (y != null) pred.push([t, y]); }
  const resid: Array<[number, number]> = [];
  if (p) for (const [t, v] of obs) { const y = predictedAt(p, t); if (y != null) resid.push([t, Math.round((v - y) * 1000) / 1000]); }
  return {
    station: s, datum: datumOf(s), latest: latest.get(id) ?? null, obs, pred, resid,
    preliminary: (d?.pts ?? []).some((x) => x.q === "p"), traceAt: d?.at ?? null, traceError: d?.err ?? null,
    predictions: p ? "available" : s.greatlakes ? "none-great-lakes" : "none-published",
  };
}

interface ExpressRes { json(b: unknown): unknown; status(c: number): ExpressRes; set(k: string, v: string): unknown }
export function registerTideRoutes(app: { get(path: string, h: (req: { params: Record<string, string> }, res: ExpressRes) => unknown): unknown }): void {
  bootTidesPoll();
  app.get("/api/data/tide-gauges", (_req, res) => {
    const s = tidesSnapshot();
    if (!s.stations) return res.json({ kind: "raw", source: "NOAA CO-OPS", warming_up: true, count: 0, rows: [] });
    res.set("Cache-Control", "public, max-age=120");
    return res.json({
      kind: "raw", source: "NOAA CO-OPS water levels and tide predictions (tidesandcurrents.noaa.gov)", attribution: "NOAA CO-OPS",
      count: s.rows.length, read: s.read, sweep_started: s.sweepStarted, sweep_period_s: Math.round((s.stations * SWEEP_STEP_MS) / 1000), error: s.error,
      fields: TIDE_FIELDS, rows: s.rows,
    });
  });
  app.get("/api/data/tide-gauges/:id", async (req, res) => {
    const id = String(req.params.id || "");
    if (!/^[0-9A-Za-z]{5,9}$/.test(id)) return res.status(400).json({ error: "bad station id" });
    const d = await tideDetail(id);
    if (!d) return res.status(404).json({ error: "not a CO-OPS water-level station" });
    res.set("Cache-Control", "public, max-age=60");
    return res.json({ kind: "raw", attribution: "NOAA CO-OPS", ...d });
  });
}
