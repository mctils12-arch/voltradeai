/**
 * airportWx.ts — live METAR / TAF for every reporting airport, from the
 * Aviation Weather Center's bulk CACHE FILES (aviationweather.gov, NOAA/NWS,
 * US government public domain). RAW overlay (CLAUDE.md RAW vs SIGNALS): the
 * reports as issued, decoded field by field; no predictive claim.
 *
 * Usage policy (aviationweather.gov/data/api, read 2026-12-16): "For larger
 * queries, please consider using the cache files ... Use of these files is
 * recommended instead of making excessively large or frequent custom
 * queries"; "Set a custom user agent"; "maximum 100 requests per minute";
 * "most METARs update once per hour". So: ONE server-wide poll of
 * metars.cache.csv.gz + tafs.cache.xml.gz every 5 minutes (files refresh once
 * a minute; ~250 KB + ~360 KB gzipped), stations.cache.json.gz (names) once a
 * day, never a request per user or per tab. The only per-station call is a
 * card-open history backfill (`hours=6`) for a station whose rolling ring has
 * fewer than three reports yet (fresh boot), capped at 20 calls a minute
 * server-wide and cached per station.
 *
 * RECENT TREND: each poll appends a station's report to a small in-memory
 * ring (last 12 distinct observation times within 12 h) — the "last few
 * hours" the card draws. The ring and the latest snapshot are written to one
 * state file on the archive volume each poll, so a deploy restarts with the
 * last-known map and its trend (Law V: never block first paint).
 *
 * Honesty rules baked in below:
 *   - wind direction comes ONLY from the report: "VRB" (variable) and calm
 *     (00000KT) are carried as such, never given a direction. The CSV writes
 *     VRB as a direction of 0, so the raw text decides.
 *   - flight category is AWC's own field; a report without one is "not
 *     published", never computed by us.
 *   - ceiling = lowest BKN/OVC/OVX layer, or vertical visibility (VV), as
 *     decoded in the report; no such layer = "no ceiling".
 *   - stations AWC lists at -99.99/-99.99 (hidden positions) are dropped.
 *
 * Boundary: no imports from trading logic. The procedures context
 * (server/procedures.ts) reads `airportWxWind` first, so an aircraft card's
 * runway suggestion uses this same bulk poll instead of a per-airport call.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir } from "./datacoreArchive";
import { trackMap } from "./heapDiag";

export const METAR_CSV_URL = "https://aviationweather.gov/data/cache/metars.cache.csv.gz";
export const TAF_XML_URL = "https://aviationweather.gov/data/cache/tafs.cache.xml.gz";
export const STATIONS_JSON_URL = "https://aviationweather.gov/data/cache/stations.cache.json.gz";
export const METAR_HISTORY_URL = (id: string) => `https://aviationweather.gov/api/data/metar?ids=${encodeURIComponent(id)}&format=json&hours=6`;
export const AIRPORT_WX_POLL_MS = 5 * 60_000;
export const STATIONS_REFRESH_MS = 24 * 3600_000;
export const RING_MAX = 12;
export const RING_WINDOW_MS = 12 * 3600_000;
/** Law IV: declared feature cap (AWC lists ~5,100 METAR stations). */
export const AIRPORT_WX_MAX_FEATURES = 8000;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

export type FlightCat = "VFR" | "MVFR" | "IFR" | "LIFR";
export const FLIGHT_CATS: readonly FlightCat[] = ["VFR", "MVFR", "IFR", "LIFR"];

export interface SkyLayer { cover: string; baseFt: number | null }
export interface MetarObs {
  id: string;
  lat: number;
  lon: number;
  raw: string;
  t: number;               // observation time, ms epoch UTC
  type: "METAR" | "SPECI";
  cat: FlightCat | null;   // AWC's flight category; null = not published
  tempC: number | null;
  dewC: number | null;
  /** wind direction degrees true, from the report; null when calm, variable or missing */
  wdir: number | null;
  wspd: number | null;     // kt
  wgst: number | null;     // kt
  /** "calm" (00000KT), "vrb" (VRB), "dir" (a direction), "missing" (no wind group) */
  wind: "calm" | "vrb" | "dir" | "missing";
  /** visibility statute miles as reported; visPlus = "6+" (P6SM / 9999) */
  visSm: number | null;
  visPlus: boolean;
  altimInHg: number | null;
  slpHpa: number | null;
  wx: string | null;       // present weather (e.g. "-RA BR")
  sky: SkyLayer[];
  vertVisFt: number | null;
  ceilingFt: number | null; // lowest BKN/OVC/OVX base, else VV; null = no ceiling
  elevM: number | null;
}

// ── CSV ─────────────────────────────────────────────────────────────────────
/** RFC-4180-ish line splitter: quoted fields with "" escapes (raw_text is quoted). */
export function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) {
      if (ch === '"') {
        if (line[i + 1] === '"') { cur += '"'; i++; } else q = false;
      } else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

const fnum = (s: string | undefined): number | null => {
  if (s == null || s === "") return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
};

/** The wind group as the report itself states it (dddff[Gfg]KT / VRBff / 00000KT). */
export function windFromRaw(raw: string): { kind: "calm" | "vrb" | "dir" | "missing"; dir: number | null } {
  const m = /\s(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?(KT|MPS)\b/.exec(` ${raw}`);
  if (!m) return { kind: "missing", dir: null };
  if (m[1] === "VRB") return { kind: "vrb", dir: null };
  const d = Number(m[1]);
  if (d === 0 && Number(m[2]) === 0) return { kind: "calm", dir: null };
  return { kind: "dir", dir: d };
}

export function ceilingOf(sky: SkyLayer[], vertVisFt: number | null): number | null {
  let best: number | null = null;
  for (const l of sky) {
    if ((l.cover === "BKN" || l.cover === "OVC" || l.cover === "OVX") && l.baseFt != null) best = best == null ? l.baseFt : Math.min(best, l.baseFt);
  }
  if (best == null && vertVisFt != null) best = vertVisFt;
  return best;
}

/** Parses metars.cache.csv (header row names columns; the four sky pairs repeat their names, so by index). */
export function parseMetarCsv(text: string): MetarObs[] {
  const lines = text.split("\n");
  const hi = lines.findIndex((l) => l.startsWith("raw_text,"));
  if (hi < 0) return [];
  const h = splitCsvLine(lines[hi].trim());
  const col = (name: string) => h.indexOf(name);
  const C = {
    raw: col("raw_text"), id: col("station_id"), t: col("observation_time"), lat: col("latitude"), lon: col("longitude"),
    temp: col("temp_c"), dew: col("dewpoint_c"), wspd: col("wind_speed_kt"), wgst: col("wind_gust_kt"),
    vis: col("visibility_statute_mi"), alt: col("altim_in_hg"), slp: col("sea_level_pressure_mb"), wx: col("wx_string"),
    cat: col("flight_category"), vv: col("vert_vis_ft"), type: col("metar_type"), elev: col("elevation_m"),
  };
  const skyIdx: Array<[number, number]> = [];
  h.forEach((name, i) => { if (name === "sky_cover" && h[i + 1] === "cloud_base_ft_agl") skyIdx.push([i, i + 1]); });
  const out: MetarObs[] = [];
  for (let i = hi + 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const f = splitCsvLine(line);
    const id = (f[C.id] || "").trim();
    const lat = fnum(f[C.lat]);
    const lon = fnum(f[C.lon]);
    const t = Date.parse(f[C.t] || "");
    if (!id || lat == null || lon == null || !Number.isFinite(t)) continue;
    if (Math.abs(lat) > 90 || Math.abs(lon) > 180 || (lat === -99.99 && lon === -99.99)) continue; // AWC's hidden position
    const raw = (f[C.raw] || "").trim();
    const w = windFromRaw(raw);
    const visTok = (f[C.vis] || "").trim();
    const visPlus = visTok.endsWith("+");
    const sky: SkyLayer[] = skyIdx
      .map(([a, b]) => ({ cover: (f[a] || "").trim(), baseFt: fnum(f[b]) }))
      .filter((l) => l.cover);
    const vv = fnum(f[C.vv]);
    const catTok = (f[C.cat] || "").trim();
    const wspd = fnum(f[C.wspd]);
    out.push({
      id, lat, lon, raw, t,
      type: (f[C.type] || "").trim() === "SPECI" ? "SPECI" : "METAR",
      cat: (FLIGHT_CATS as readonly string[]).includes(catTok) ? (catTok as FlightCat) : null,
      tempC: fnum(f[C.temp]), dewC: fnum(f[C.dew]),
      wdir: w.kind === "dir" ? w.dir : null,
      wspd: w.kind === "calm" ? 0 : wspd,
      wgst: fnum(f[C.wgst]),
      wind: w.kind === "missing" && wspd != null ? (wspd === 0 ? "calm" : "missing") : w.kind,
      visSm: fnum(visPlus ? visTok.slice(0, -1) : visTok), visPlus,
      altimInHg: fnum(f[C.alt]), slpHpa: fnum(f[C.slp]),
      wx: (f[C.wx] || "").trim() || null,
      sky, vertVisFt: vv, ceilingFt: ceilingOf(sky, vv),
      elevM: (() => { const e = fnum(f[C.elev]); return e == null || e >= 9999 ? null : e; })(),
    });
  }
  return out;
}

// ── TAF (XML, regex-parsed: flat, well-formed AWC schema taf2_0) ───────────
export interface TafPeriod {
  from: number | null; to: number | null; change: string | null; prob: number | null;
  wdir: number | null; wvrb: boolean; wspd: number | null; wgst: number | null;
  visSm: number | null; visPlus: boolean; wx: string | null; sky: SkyLayer[]; vertVisFt: number | null;
}
export interface Taf { id: string; raw: string; issued: number | null; validFrom: number | null; validTo: number | null; periods: TafPeriod[] }

const tag = (s: string, name: string): string | null => {
  const m = new RegExp(`<${name}>(?:<!\\[CDATA\\[)?([\\s\\S]*?)(?:\\]\\]>)?</${name}>`).exec(s);
  return m ? m[1] : null;
};

export function parseTafXml(xml: string): Map<string, Taf> {
  const out = new Map<string, Taf>();
  const re = /<TAF>([\s\S]*?)<\/TAF>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(xml))) {
    const b = m[1];
    const id = (tag(b, "station_id") || "").trim();
    if (!id) continue;
    const periods: TafPeriod[] = [];
    const pr = /<forecast>([\s\S]*?)<\/forecast>/g;
    let p: RegExpExecArray | null;
    while ((p = pr.exec(b))) {
      const f = p[1];
      const visTok = (tag(f, "visibility_statute_mi") || "").trim();
      const wdirTok = (tag(f, "wind_dir_degrees") || "").trim();
      const sky: SkyLayer[] = [];
      for (const s of f.matchAll(/<sky_condition sky_cover="([A-Z]+)"(?: cloud_base_ft_agl="(\d+)")?/g)) sky.push({ cover: s[1], baseFt: s[2] ? Number(s[2]) : null });
      periods.push({
        from: Date.parse(tag(f, "fcst_time_from") || "") || null,
        to: Date.parse(tag(f, "fcst_time_to") || "") || null,
        change: tag(f, "change_indicator"),
        prob: fnum(tag(f, "probability") ?? undefined),
        wdir: wdirTok === "VRB" ? null : fnum(wdirTok),
        wvrb: wdirTok === "VRB",
        wspd: fnum(tag(f, "wind_speed_kt") ?? undefined),
        wgst: fnum(tag(f, "wind_gust_kt") ?? undefined),
        visSm: fnum(visTok.endsWith("+") ? visTok.slice(0, -1) : visTok),
        visPlus: visTok.endsWith("+"),
        wx: tag(f, "wx_string"),
        sky,
        vertVisFt: fnum(tag(f, "vert_vis_ft") ?? undefined),
      });
    }
    const prev = out.get(id);
    const issued = Date.parse(tag(b, "issue_time") || "") || null;
    if (prev && (prev.issued ?? 0) >= (issued ?? 0)) continue;
    out.set(id, {
      id, raw: (tag(b, "raw_text") || "").trim(), issued,
      validFrom: Date.parse(tag(b, "valid_time_from") || "") || null,
      validTo: Date.parse(tag(b, "valid_time_to") || "") || null,
      periods,
    });
  }
  return out;
}

// ── stations (names) ────────────────────────────────────────────────────────
export interface StationName { site: string; state: string | null; country: string | null; faa: string | null; iata: string | null }
export function parseStations(json: unknown): Map<string, StationName> {
  const out = new Map<string, StationName>();
  if (!Array.isArray(json)) return out;
  for (const r of json as Array<Record<string, unknown>>) {
    const id = typeof r.icaoId === "string" && r.icaoId ? r.icaoId : typeof r.id === "string" ? r.id : null;
    if (!id || typeof r.site !== "string") continue;
    out.set(id, {
      site: r.site,
      state: typeof r.state === "string" && r.state ? r.state : null,
      country: typeof r.country === "string" && r.country ? r.country : null,
      faa: typeof r.faaId === "string" && r.faaId ? r.faaId : null,
      iata: typeof r.iataId === "string" && r.iataId ? r.iataId : null,
    });
  }
  return out;
}

// ── rolling history ring ────────────────────────────────────────────────────
/** One trend point: [t ms, cat code 0-3 | -1, tempC, visSm, ceilingFt, wspd, wgst, altimInHg]. */
export type TrendPoint = [number, number, number | null, number | null, number | null, number | null, number | null, number | null];
export const catCode = (c: FlightCat | null): number => (c ? FLIGHT_CATS.indexOf(c) : -1);
export function trendPoint(o: MetarObs): TrendPoint {
  return [o.t, catCode(o.cat), o.tempC, o.visSm, o.ceilingFt, o.wspd, o.wgst, o.altimInHg];
}

/** Adds `p` to `ring` (sorted by time, deduped by time, window-trimmed, capped). Returns the new ring. */
export function pushRing(ring: TrendPoint[] | undefined, p: TrendPoint, now: number): TrendPoint[] {
  const r = (ring || []).filter((x) => x[0] !== p[0] && now - x[0] <= RING_WINDOW_MS);
  r.push(p);
  r.sort((a, b) => a[0] - b[0]);
  return r.slice(-RING_MAX);
}

// ── state ───────────────────────────────────────────────────────────────────
interface State {
  at: number;                       // our last successful METAR fetch (ms)
  fileTime: string | null;          // the cache file's Last-Modified
  obs: Map<string, MetarObs>;
  tafAt: number | null;
  tafs: Map<string, Taf>;
}
let state: State | null = null;
const rings = new Map<string, TrendPoint[]>();
trackMap("airportWx.rings", rings);
let names = new Map<string, StationName>();
let namesAt = 0;
let polling = false;
let lastError: string | null = null;
let rowsOf: { of: number; at: number; s: number[] } | null = null;

export function _resetAirportWxForTests(): void {
  state = null; rings.clear(); names = new Map(); namesAt = 0; polling = false; lastError = null; rowsOf = null;
  backfillLog.length = 0; backfilled.clear();
}

type FetchLike = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; headers?: { get(n: string): string | null }; arrayBuffer(): Promise<ArrayBuffer>; json?(): Promise<unknown> }>;

async function fetchGz(fetchImpl: FetchLike, url: string): Promise<{ text: string; lastModified: string | null }> {
  const r = await fetchImpl(url, { headers: UA, signal: AbortSignal.timeout(30_000) });
  if (!r.ok) throw new Error(`${url.split("/").pop()} HTTP ${r.status}`);
  const buf = Buffer.from(await r.arrayBuffer());
  // the cache files are gzip; tolerate a transparently-decoded body too
  const text = buf[0] === 0x1f && buf[1] === 0x8b ? zlib.gunzipSync(buf).toString("utf8") : buf.toString("utf8");
  return { text, lastModified: r.headers?.get("last-modified") ?? null };
}

function stateFile(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "airport_wx", "state.json");
}

/** Writes the latest snapshot + rings (one file, overwritten). */
export function saveState(baseDir?: string): void {
  if (!state) return;
  try {
    const fp = stateFile(baseDir);
    fs.mkdirSync(path.dirname(fp), { recursive: true });
    const tmp = `${fp}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify({ v: 1, at: state.at, fileTime: state.fileTime, obs: Array.from(state.obs.values()), rings: Array.from(rings.entries()) }));
    fs.renameSync(tmp, fp);
  } catch (e: unknown) {
    console.error("[datacore] airport wx state save:", e instanceof Error ? e.message : e);
  }
}

/** Restores the last saved snapshot + rings when the cache is cold (boot before the first poll lands). */
export function loadState(baseDir?: string): boolean {
  let parsed: { at?: number; fileTime?: string | null; obs?: MetarObs[]; rings?: Array<[string, TrendPoint[]]> } | null = null;
  try {
    parsed = JSON.parse(fs.readFileSync(stateFile(baseDir), "utf8"));
  } catch (e: unknown) {
    if ((e as { code?: string })?.code !== "ENOENT") console.error("[datacore] airport wx state load:", e instanceof Error ? e.message : e);
    return false;
  }
  if (!parsed?.obs?.length) return false;
  if (!state) state = { at: parsed.at || 0, fileTime: parsed.fileTime ?? null, obs: new Map(parsed.obs.map((o) => [o.id, o])), tafAt: null, tafs: new Map() };
  for (const [id, r] of parsed.rings || []) if (!rings.has(id)) rings.set(id, r);
  return true;
}

export async function refreshAirportWx(fetchImpl: FetchLike = fetch as unknown as FetchLike, nowMs?: number, baseDir?: string): Promise<void> {
  const now = nowMs ?? Date.now();
  try {
    const { text, lastModified } = await fetchGz(fetchImpl, METAR_CSV_URL);
    const obs = parseMetarCsv(text).slice(0, AIRPORT_WX_MAX_FEATURES);
    if (!obs.length) throw new Error("METAR cache parsed to zero stations");
    for (const o of obs) rings.set(o.id, pushRing(rings.get(o.id), trendPoint(o), now));
    const prevTaf = state ? { at: state.tafAt, tafs: state.tafs } : { at: null, tafs: new Map<string, Taf>() };
    state = { at: now, fileTime: lastModified, obs: new Map(obs.map((o) => [o.id, o])), tafAt: prevTaf.at, tafs: prevTaf.tafs };
    lastError = null;
  } catch (e: unknown) {
    lastError = e instanceof Error ? e.message : String(e);
    // Law V: loud, and the last-known snapshot keeps serving (its own age says how old it is)
    console.error(`[datacore] airport wx METAR refresh FAILED (serving last-known${state ? ` from ${new Date(state.at).toISOString()}` : ": none"}):`, lastError);
    if (!state) loadState(baseDir);
  }
  try {
    const { text } = await fetchGz(fetchImpl, TAF_XML_URL);
    const tafs = parseTafXml(text);
    if (state && tafs.size) { state.tafs = tafs; state.tafAt = now; }
  } catch (e: unknown) {
    console.error("[datacore] airport wx TAF refresh FAILED (keeping last TAFs):", e instanceof Error ? e.message : e);
  }
  if (now - namesAt > STATIONS_REFRESH_MS || !names.size) {
    try {
      const { text } = await fetchGz(fetchImpl, STATIONS_JSON_URL);
      const n = parseStations(JSON.parse(text));
      if (n.size) { names = n; namesAt = now; }
    } catch (e: unknown) {
      console.error("[datacore] airport wx station names FAILED (cards show ICAO ids only):", e instanceof Error ? e.message : e);
    }
  }
  saveState(baseDir);
}

/** Boots eagerly (the ring is the trend; a lazy first request would start it cold). */
export function bootAirportWxPoll(intervalMs = AIRPORT_WX_POLL_MS): void {
  if (polling) return;
  polling = true;
  loadState();
  refreshAirportWx();
  setInterval(() => { refreshAirportWx(); }, intervalMs).unref?.();
}

// ── read side ───────────────────────────────────────────────────────────────
/** Map payload: compact rows, one per station. */
export const AIRPORT_WX_FIELDS = ["id", "lat", "lon", "cat", "wdir", "wspd", "wgst", "wind", "t"] as const;
/** the freshness table's view (liveFeedSources.ts) */
export function airportWxFact(): { okMs: number | null; dataMs: number | null; error: string | null } {
  return { okMs: state?.at ?? null, dataMs: Date.parse(state?.fileTime ?? "") || null, error: lastError };
}
export function airportWxSnapshot(): null | { at: number; fileTime: string | null; error: string | null; fields: readonly string[]; rows: Array<Array<string | number | null>>; counts: Record<string, number> } {
  if (!state) return null;
  const counts: Record<string, number> = { VFR: 0, MVFR: 0, IFR: 0, LIFR: 0, none: 0 };
  const rows: Array<Array<string | number | null>> = [];
  for (const o of state.obs.values()) {
    counts[o.cat ?? "none"]++;
    rows.push([o.id, Math.round(o.lat * 1e4) / 1e4, Math.round(o.lon * 1e4) / 1e4, o.cat, o.wdir, o.wspd, o.wgst, o.wind, o.t]);
  }
  return { at: state.at, fileTime: state.fileTime, error: lastError, fields: AIRPORT_WX_FIELDS, rows, counts };
}

/** A report this old says nothing about the pressure now. */
export const ALTIMETER_MAX_AGE_MS = 3 * 3600_000;
/** The pressure at the sea each airport reports, as lat x 100, lon x 100, hPa x 10 one after the other: what turns a
 *  plane's height as sent into its height above the sea (client lib/air/pressure.ts). A report far from all those
 *  around it is a typing error and is left out. */
export function altimeterRows(obs: Iterable<MetarObs>, now: number = Date.now()): number[] {
  const ok: { la: number; lo: number; q: number }[] = [], cells = new Map<string, number[]>();
  for (const o of obs) {
    const q = o.altimInHg == null ? NaN : o.altimInHg * 33.8639;
    if (!(q > 900 && q < 1085) || !Number.isFinite(o.lat) || !Number.isFinite(o.lon) || now - o.t > ALTIMETER_MAX_AGE_MS) continue;
    ok.push({ la: o.lat, lo: o.lon, q });
    const k = `${Math.floor(o.lat / 2)},${Math.floor(o.lon / 2)}`; const c = cells.get(k); if (c) c.push(q); else cells.set(k, [q]);
  }
  const out: number[] = [];
  for (const s of ok) {
    const y = Math.floor(s.la / 2), x = Math.floor(s.lo / 2), around: number[] = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const c = cells.get(`${y + dy},${x + dx}`); if (c) around.push(...c); }
    around.sort((a, b) => a - b);
    if (around.length >= 4 && Math.abs(s.q - around[around.length >> 1]) > 12) continue;
    out.push(Math.round(s.la * 100), Math.round(s.lo * 100), Math.round(s.q * 10));
  }
  return out;
}

/** One airport's lowest cloud layer that covers a real part of the sky (scattered or more; else its lowest few clouds;
 *  else how far up it can see into fog), as [id, lat, lon, ft above the airport, cover, airport's height in m, time].
 *  null feet = none reported, and most US stations' lasers stop at 12,000 ft. Read by the 3D clouds (client lib/clouds3d/bases.ts). */
export type CloudBaseRow = [string, number, number, number | null, string | null, number, number];
export const CLOUD_BASE_MAX_AGE_MS = 100 * 60_000;
export function cloudBaseRows(obs: Iterable<MetarObs>, now: number = Date.now()): CloudBaseRow[] {
  const out: CloudBaseRow[] = [], lowest = (l: SkyLayer[]): SkyLayer | null => l.reduce<SkyLayer | null>((a, b) => (b.baseFt == null || (a && a.baseFt! <= b.baseFt) ? a : b), null);
  for (const o of obs) {
    if (now - o.t > CLOUD_BASE_MAX_AGE_MS || o.elevM == null || o.elevM > 9000 || !(Math.abs(o.lat) <= 90) || !(Math.abs(o.lon) <= 180)) continue; // 9999 and -99.99 stand for "unknown"
    const l = lowest(o.sky.filter((x) => x.cover !== "FEW")) ?? lowest(o.sky) ?? (o.vertVisFt != null ? { cover: "OVX", baseFt: o.vertVisFt } : null);
    if (!l && !o.sky.length) continue; // it said nothing about the sky
    out.push([o.id, Math.round(o.lat * 1e3) / 1e3, Math.round(o.lon * 1e3) / 1e3, l?.baseFt ?? null, l?.cover ?? o.sky[0].cover, Math.round(o.elevM), o.t]);
  }
  return out;
}

/** Wind for the procedures context: from the bulk poll when this station reported within 90 min. */
export function airportWxWind(icao: string, now: number = Date.now()): { dirDeg: number | null; speedKt: number; gustKt: number | null; obsTime: string; raw: string } | null {
  const o = state?.obs.get(icao.toUpperCase());
  if (!o || o.wspd == null || now - o.t > 90 * 60_000) return null;
  return { dirDeg: o.wdir, speedKt: o.wspd, gustKt: o.wgst, obsTime: new Date(o.t).toISOString(), raw: o.raw };
}

export const AIRPORT_ID_RE = /^[A-Z0-9]{3,5}$/;

/** A 3-letter US FAA code ("ORD") maps to its ICAO ("KORD") when AWC lists that ICAO. */
export function resolveStationId(code: string): string | null {
  const c = code.toUpperCase();
  if (!AIRPORT_ID_RE.test(c)) return null;
  if (state?.obs.has(c) || state?.tafs.has(c)) return c;
  if (c.length === 3) {
    for (const p of ["K", "P"]) if (state?.obs.has(p + c)) return p + c;
    for (const [id, n] of names) if (n.faa === c && state?.obs.has(id)) return id;
  }
  return state?.obs.has(c) ? c : null;
}

// card-open backfill for a cold ring (fresh boot): capped, cached per station
const backfillLog: number[] = [];
const backfilled = new Map<string, number>();
trackMap("airportWx.backfilled", backfilled);
export const BACKFILL_PER_MIN = 20;

export function parseHistoryJson(json: unknown): TrendPoint[] {
  if (!Array.isArray(json)) return [];
  const out: TrendPoint[] = [];
  for (const r of json as Array<Record<string, unknown>>) {
    const t = typeof r.obsTime === "number" ? r.obsTime * 1000 : NaN;
    if (!Number.isFinite(t)) continue;
    const clouds = Array.isArray(r.clouds) ? (r.clouds as Array<Record<string, unknown>>) : [];
    const sky: SkyLayer[] = clouds.map((c) => ({ cover: String(c.cover || ""), baseFt: typeof c.base === "number" ? c.base : null }));
    const visRaw = r.visib;
    const vis = typeof visRaw === "number" ? visRaw : typeof visRaw === "string" ? fnum(visRaw.replace("+", "")) : null;
    const cat = typeof r.fltCat === "string" && (FLIGHT_CATS as readonly string[]).includes(r.fltCat) ? (r.fltCat as FlightCat) : null;
    const altim = typeof r.altim === "number" ? Math.round((r.altim / 33.8639) * 100) / 100 : null; // JSON altim is hPa
    out.push([t, catCode(cat), typeof r.temp === "number" ? r.temp : null, vis, ceilingOf(sky, typeof r.vertVis === "number" ? r.vertVis : null),
      typeof r.wspd === "number" ? r.wspd : null, typeof r.wgst === "number" ? r.wgst : null, altim]);
  }
  return out;
}

export async function backfillRing(id: string, fetchImpl: FetchLike = fetch as unknown as FetchLike, now: number = Date.now()): Promise<void> {
  if ((rings.get(id)?.length ?? 0) >= 3) return;
  const last = backfilled.get(id);
  if (last && now - last < 30 * 60_000) return;
  while (backfillLog.length && now - backfillLog[0] > 60_000) backfillLog.shift();
  if (backfillLog.length >= BACKFILL_PER_MIN) return;
  backfillLog.push(now);
  backfilled.set(id, now);
  if (backfilled.size > 2000) backfilled.delete(backfilled.keys().next().value as string);
  try {
    const r = await fetchImpl(METAR_HISTORY_URL(id), { headers: UA, signal: AbortSignal.timeout(6000) });
    if (!r.ok || !r.json) return;
    for (const p of parseHistoryJson(await r.json())) rings.set(id, pushRing(rings.get(id), p, now));
  } catch (e: unknown) {
    console.warn(`[datacore] airport wx history ${id}:`, e instanceof Error ? e.message : e);
  }
}

export interface AirportWxDetail {
  id: string; name: StationName | null; obs: MetarObs | null; taf: Taf | null;
  trend: TrendPoint[]; at: number; fileTime: string | null; tafAt: number | null; error: string | null;
}
export function airportWxDetail(id: string): AirportWxDetail | null {
  if (!state) return null;
  const obs = state.obs.get(id) || null;
  const taf = state.tafs.get(id) || null;
  if (!obs && !taf) return null;
  return { id, name: names.get(id) || null, obs, taf, trend: rings.get(id) || [], at: state.at, fileTime: state.fileTime, tafAt: state.tafAt, error: lastError };
}

/** Route handlers (registered from routes.ts with one call). */
export function registerAirportWxRoutes(app: { get(path: string, h: (req: { params: Record<string, string> }, res: ExpressRes) => unknown): unknown }): void {
  bootAirportWxPoll();
  app.get("/api/data/airport-wx", (_req, res) => {
    const s = airportWxSnapshot();
    if (!s) return res.json({ kind: "raw", source: "NOAA/NWS Aviation Weather Center", warming_up: true, count: 0, rows: [] });
    res.set("Cache-Control", "public, max-age=120");
    return res.json({
      kind: "raw",
      source: "NOAA/NWS Aviation Weather Center (aviationweather.gov METAR cache, all current reports)",
      attribution: "NOAA/NWS Aviation Weather Center",
      time: s.at, file_time: s.fileTime, error: s.error, count: s.rows.length, counts: s.counts, fields: s.fields, rows: s.rows,
    });
  });
  app.get("/api/data/altimeter", (_req, res) => {
    if (!state) return res.json({ kind: "raw", warming_up: true, s: [] });
    const now = Date.now();
    if (!rowsOf || rowsOf.of !== state.at || now - rowsOf.at > 600_000) rowsOf = { of: state.at, at: now, s: altimeterRows(state.obs.values(), now) }; // again by the clock: a poll that fails must not keep old reports
    res.set("Cache-Control", "public, max-age=300");
    return res.json({ kind: "raw", attribution: "NOAA/NWS Aviation Weather Center", time: state.at, error: lastError, fields: "lat x 100, lon x 100, hPa x 10", s: rowsOf.s });
  });
  app.get("/api/data/cloud-bases", (_req, res) => {
    if (!state) return res.json({ kind: "raw", warming_up: true, time: 0, rows: [] });
    res.set("Cache-Control", "public, max-age=300");
    return res.json({ kind: "raw", attribution: "NOAA/NWS Aviation Weather Center", time: state.at, error: lastError, rows: cloudBaseRows(state.obs.values()) });
  });
  app.get("/api/data/airport-wx/:id", async (req, res) => {
    const id = resolveStationId(String(req.params.id || ""));
    if (!id) return res.status(404).json({ error: "no current METAR or TAF for this station" });
    await backfillRing(id);
    const d = airportWxDetail(id);
    if (!d) return res.status(404).json({ error: "no current METAR or TAF for this station" });
    res.set("Cache-Control", "public, max-age=60");
    return res.json({ kind: "raw", attribution: "NOAA/NWS Aviation Weather Center", ...d });
  });
}
interface ExpressRes { json(b: unknown): unknown; status(c: number): ExpressRes; set(k: string, v: string): unknown }
