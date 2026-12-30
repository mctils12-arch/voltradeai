/**
 * nasaFirms.ts — NASA FIRMS (Fire Information for Resource Management System)
 * active-fire detections, the Tier-1(c) geospatial root queued in
 * research/wishlist.md's GEOSPATIAL LICENSING REGISTER (verdict (c) FIRES:
 * free MAP_KEY, commercial-lawful, VIIRS 375m, NRT ~3h latency, LANCE
 * attribution + "not for safety-of-life" disclaimer required; NO free
 * history exists, so archiving starts from day one).
 *
 * RAW-DATA overlay only (CLAUDE.md RAW-vs-SIGNAL surface rule): displays
 * detections as-is with source attribution, no predictive claim — ships
 * ungated. A future gate-1/gate-2 signal (e.g. wildfire-adjacent insurer/
 * utility/timber exposure) is a separate, later hypothesis.
 *
 * Key-gated exactly like vesselStream.ts: without NASA_FIRMS_MAP_KEY the
 * layer reports awaiting_key and the poll loop never starts (no point
 * hitting an endpoint with no key). Boots eagerly at server start (KNOWN
 * BROKEN #9's lesson: lazy-first-request connect leaves a cold gap).
 *
 * Boundary: no imports from trading logic — pure fetch/parse/archive, same
 * shape as edgarForm4.ts (discrete dated events, not continuous tracks, so
 * it reuses that module's day-file-JSONL-with-dedup archive shape rather
 * than datacoreArchive.ts's adaptive-thinning position-track shape).
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { applyViewport } from "./viewport";
import { resolveCacheItems } from "./cacheBackfill";
import { trackSet } from "./heapDiag";

/** The key env var accepts BOTH names: the module shipped reading
 *  NASA_FIRMS_MAP_KEY, but the human set the key in Railway as
 *  FIRMS_MAP_KEY (2026-07-04) — the code adapts to the action already
 *  taken rather than requiring a Railway rename. */
export function firmsKey(env: NodeJS.ProcessEnv = process.env): string {
  return env.NASA_FIRMS_MAP_KEY || env.FIRMS_MAP_KEY || "";
}

export function firmsEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(firmsKey(env));
}

// VIIRS 375m NRT, one satellite at a time. The module shipped asking for
// Suomi NPP only. The archive's last day file is 2026-11-02; on 2026-11-20
// NASA's public 24 h, 48 h and 7 d files for Suomi NPP were a header and no
// rows, while NOAA-20 held 75,878 detections and NOAA-21 69,911 in 24 h. A
// header with no rows parsed as "no fires", so the archive wrote nothing for
// 18 days and nothing was logged. The poll now asks the sources in
// this order and takes the first that returns rows. NOAA-20 leads: same
// instrument, in service since 2018, and Suomi NPP (2011) is past its design
// life, so a series led by it would break again. One source per poll keeps
// the row count, the dedup set and the archive's daily size where they were;
// every row carries its `satellite`, so a reader can tell the series apart.
export const FIRMS_SOURCES = ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "VIIRS_SNPP_NRT"] as const;
/** firmsUrl's default when no source is named (the module's first source; the poll always names one). */
export const FIRMS_SOURCE = "VIIRS_SNPP_NRT";
export const FIRMS_AREA = "-180,-90,180,90"; // world bbox
export const FIRMS_DAY_RANGE = 1; // most recent day only — dedup handles overlap across polls

/** Without `date`: NASA's "most recent" answer, the current UTC date for a
 *  one-day range. With `date` (YYYY-MM-DD): that date, as NASA's area page
 *  documents (`.../[DAY_RANGE]/[DATE]` returns DATE to DATE + DAY_RANGE - 1). */
export function firmsUrl(mapKey: string, source = FIRMS_SOURCE, area = FIRMS_AREA, dayRange = FIRMS_DAY_RANGE, date?: string): string {
  const base = `https://firms.modaps.eosdis.nasa.gov/api/area/csv/${encodeURIComponent(mapKey)}/${source}/${area}/${dayRange}`;
  if (date === undefined) return base;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error(`firmsUrl: date must be YYYY-MM-DD, got "${date}"`);
  return `${base}/${date}`;
}

export type FireConfidence = "low" | "nominal" | "high";

export interface FireDetection {
  id: string;            // our own dedup key — see fireDetectionId()
  lat: number;
  lon: number;
  brightness: number | null;   // VIIRS bright_ti4 (K) / MODIS brightness (K)
  confidence: FireConfidence;
  frp: number | null;          // fire radiative power, MW — rough intensity proxy
  acq_date: string;            // YYYY-MM-DD, UTC
  acq_time: string;            // HHMM, UTC
  satellite: string;
  daynight: "D" | "N" | null;
}

/** VIIRS reports confidence as a letter (l/n/h); MODIS reports 0-100. Both
 *  collapse to the same three-bucket scale so the client renders one legend
 *  regardless of which source fed a given row. */
export function classifyFirmsConfidence(raw: string): FireConfidence {
  const s = raw.trim().toLowerCase();
  if (s === "l" || s === "low") return "low";
  if (s === "h" || s === "high") return "high";
  if (s === "n" || s === "nominal") return "nominal";
  const n = parseFloat(s);
  if (Number.isFinite(n)) {
    if (n < 30) return "low";
    if (n >= 80) return "high";
    return "nominal";
  }
  return "nominal";
}

function toNumOrNull(s: string | undefined): number | null {
  if (s == null || s === "") return null;
  const n = parseFloat(s);
  return Number.isFinite(n) ? n : null;
}

/** Our own dedup identity for a detection: FIRMS re-serves the same
 *  detection across overlapping day-range windows on every poll, and has no
 *  stable per-row id of its own. Satellite + rounded position + acquisition
 *  timestamp is stable across re-fetches of the same underlying pass while
 *  still separating genuinely distinct nearby fires. */
export function fireDetectionId(d: { satellite: string; lat: number; lon: number; acq_date: string; acq_time: string }): string {
  return `${d.satellite}:${d.lat.toFixed(3)}:${d.lon.toFixed(3)}:${d.acq_date}:${d.acq_time}`;
}

/** Parses a FIRMS area-CSV response (VIIRS or MODIS column layout — both
 *  share latitude/longitude/acq_date/acq_time/satellite/confidence/frp;
 *  VIIRS uses bright_ti4 where MODIS uses brightness). Column-name lookup
 *  (not fixed indices) so either source's header row works unchanged. */
export function parseFirmsCsv(csv: string): FireDetection[] {
  const lines = csv.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const header = lines[0].split(",").map((h) => h.trim().toLowerCase());
  const idx = (name: string) => header.indexOf(name);
  const iLat = idx("latitude"), iLon = idx("longitude");
  const iBright = idx("bright_ti4") >= 0 ? idx("bright_ti4") : idx("brightness");
  const iConf = idx("confidence");
  const iFrp = idx("frp");
  const iDate = idx("acq_date");
  const iTime = idx("acq_time");
  const iSat = idx("satellite");
  const iDN = idx("daynight");
  if (iLat < 0 || iLon < 0) return [];
  const out: FireDetection[] = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i]) continue;
    const cols = lines[i].split(",");
    const lat = toNumOrNull(cols[iLat]);
    const lon = toNumOrNull(cols[iLon]);
    if (lat == null || lon == null) continue;
    const satellite = (iSat >= 0 ? cols[iSat] : "").trim() || "unknown";
    const acq_date = (iDate >= 0 ? cols[iDate] : "").trim();
    const acq_time = (iTime >= 0 ? cols[iTime] : "").trim();
    const dn = (iDN >= 0 ? cols[iDN] : "").trim().toUpperCase();
    const det = {
      lat, lon,
      brightness: iBright >= 0 ? toNumOrNull(cols[iBright]) : null,
      confidence: classifyFirmsConfidence(iConf >= 0 ? cols[iConf] : ""),
      frp: iFrp >= 0 ? toNumOrNull(cols[iFrp]) : null,
      acq_date, acq_time, satellite,
      daynight: dn === "D" || dn === "N" ? (dn as "D" | "N") : null,
    };
    out.push({ id: fireDetectionId(det), ...det });
  }
  return out;
}

// ── fetch layer (injectable for tests, mirrors edgarForm4.ts's FetchFn) ────
type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
const FIRMS_UA = { "User-Agent": "voltradeai-datacore/1.0 (research@voltradeai.com)" };

export async function fetchFirmsDetections(
  mapKey: string,
  fetchImpl: FetchFn = fetch as any,
  source: string = FIRMS_SOURCES[0],
  /** a past UTC date (the completeness pass, firesCompleteness.ts); omitted = today */
  date?: string,
  timeoutMs = 15000,
): Promise<FireDetection[]> {
  const r = await fetchImpl(firmsUrl(mapKey, source, FIRMS_AREA, FIRMS_DAY_RANGE, date), { headers: FIRMS_UA, signal: AbortSignal.timeout(timeoutMs) as any });
  if (!r.ok) throw new Error(`FIRMS ${r.status}`);
  const text = await r.text();
  // FIRMS answers some refusals (bad key, transaction limit) as plain text. A
  // body with no CSV header is a failed request, not a day without fires.
  const first = text.trimStart().split(/\r?\n/, 1)[0] || "";
  if (!/(^|,)\s*latitude\s*(,|$)/i.test(first)) {
    throw new Error(`FIRMS answered without a CSV header: "${first.slice(0, 80)}"`);
  }
  return parseFirmsCsv(text);
}

/** What one poll found, per source asked. `rows` is null when the request failed. */
export interface FirmsSourceResult { source: string; rows: number | null; error: string | null }
/** NASA's "1 day" is the current UTC date only (api/area: "from TODAY to
 *  TODAY - (DAY_RANGE-1)"), so a healthy satellite answers with no rows for a
 *  while after 00:00 UTC; its near-real-time rows arrive within about 3 hours.
 *  Inside this window an empty lead source is the start of the day, not a
 *  dead satellite: no other source is asked and nothing is counted or logged. */
export const FIRMS_DAY_START_GRACE_MS = 3 * 3600_000;

export interface FirmsPollState {
  /** true when the last poll was an empty lead source inside the day-start window */
  day_start: boolean;
  last_attempt_at: string | null;
  /** last poll in which some source returned rows */
  last_rows_at: string | null;
  /** the source the last poll's rows came from; null when none had rows */
  source_used: string | null;
  sources: FirmsSourceResult[];
  /** polls in a row, in this process, in which no source returned rows */
  polls_without_rows: number;
}
const pollState: FirmsPollState = { day_start: false, last_attempt_at: null, last_rows_at: null, source_used: null, sources: [], polls_without_rows: 0 };

/** The last poll's outcome, for the fires route and the streams inventory. */
export function firmsPollState(): FirmsPollState {
  return { ...pollState, sources: pollState.sources.map((x) => ({ ...x })) };
}

/** The poll's errors are served with the fires route, and the key rides in
 *  the request URL: an error text that quotes the URL or the key must not. */
export function scrubFirmsKey(text: string, mapKey: string): string {
  return (mapKey ? text.split(mapKey).join("[key]") : text).slice(0, 200);
}

/** Asks each source in FIRMS_SOURCES order and returns the first that has
 *  rows. Throws only when EVERY source failed (so the caller's failure path
 *  runs as before); sources that answered with a header and no rows are
 *  recorded as 0, never as an error. Inside the day-start window an empty
 *  lead source ends the poll (`dayStart`). */
export async function fetchFirmsFirstWithRows(
  mapKey: string,
  fetchImpl: FetchFn = fetch as any,
  nowMs: number = Date.now(),
  sources: readonly string[] = FIRMS_SOURCES,
): Promise<{ detections: FireDetection[]; source: string | null; tried: FirmsSourceResult[]; dayStart: boolean }> {
  const tried: FirmsSourceResult[] = [];
  const inDayStart = nowMs % 86400_000 < FIRMS_DAY_START_GRACE_MS;
  for (const source of sources) {
    try {
      const detections = await fetchFirmsDetections(mapKey, fetchImpl, source);
      tried.push({ source, rows: detections.length, error: null });
      if (detections.length > 0) return { detections, source, tried, dayStart: false };
      if (inDayStart && tried.length === 1) return { detections: [], source: null, tried, dayStart: true };
    } catch (e: unknown) {
      tried.push({ source, rows: null, error: scrubFirmsKey(e instanceof Error ? e.message : String(e), mapKey) });
    }
  }
  if (tried.length > 0 && tried.every((t) => t.error !== null)) {
    throw Object.assign(new Error(tried.map((t) => `${t.source}: ${t.error}`).join("; ")), { tried });
  }
  return { detections: [], source: null, tried, dayStart: false };
}

/** Records a poll and says it out loud when the answer is not the usual one:
 *  no source has rows, the source changed, or rows came back after a gap.
 *  One line per change of state, and one per day while nothing has rows. */
function recordPoll(tried: FirmsSourceResult[], source: string | null, nowMs: number, dayStart = false): void {
  const prevSource = pollState.source_used;
  const prevEmpty = pollState.polls_without_rows;
  pollState.last_attempt_at = new Date(nowMs).toISOString();
  pollState.sources = tried;
  pollState.day_start = dayStart;
  if (dayStart) return; // the day has just begun: the source in use and the count stand
  const summary = tried.map((t) => `${t.source} ${t.error ? `failed (${t.error})` : `${t.rows} rows`}`).join("; ");
  if (source) {
    pollState.last_rows_at = pollState.last_attempt_at;
    pollState.source_used = source;
    pollState.polls_without_rows = 0;
    if (prevEmpty > 0) console.error(`[datacore] FIRMS: detections are back after ${prevEmpty} poll(s) without any (${summary})`);
    else if (source !== prevSource && (prevSource !== null || source !== FIRMS_SOURCES[0])) {
      console.error(`[datacore] FIRMS: detections now come from ${source}${prevSource ? ` (was ${prevSource})` : ""}: ${summary}`);
    }
    return;
  }
  pollState.source_used = null;
  pollState.polls_without_rows = prevEmpty + 1;
  // 48 polls a day at the 30-minute cadence
  if (prevEmpty === 0 || pollState.polls_without_rows % 48 === 0) {
    console.error(`[datacore] FIRMS: NO SOURCE RETURNED A DETECTION for ${pollState.polls_without_rows} poll(s) in a row; nothing is being archived (${summary})`);
  }
}

// ── archive (COLLECT-EVERYTHING: the licensing register records NASA FIRMS
// as having no free history, so a detection not archived today is treated as
// lost; whether the dated API can refill a missed day is an open question,
// research/open_questions.md 2026-11-20). Append-only JSONL per UTC day under <archive>/fires/, deduped
// by our own id, gzipped after 2 days — identical shape to edgarForm4.ts's
// filings archive (both are discrete dated events, not continuous tracks).
const archivedIds = new Set<string>();
trackSet("nasaFirms.archivedIds", archivedIds, 200_000); // memory audit 2026-11-03 A0
let seeded = false;

function firesDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "fires");
}

function seedSeen(dir: string, nowMs: number): void {
  for (const dayMs of [nowMs, nowMs - 86400_000]) {
    const fp = path.join(dir, `${new Date(dayMs).toISOString().slice(0, 10)}.jsonl`);
    try {
      for (const line of fs.readFileSync(fp, "utf8").split("\n")) {
        if (!line) continue;
        try { archivedIds.add(JSON.parse(line).id); } catch {}
      }
    } catch {}
  }
}

export function archiveFireDetections(dets: FireDetection[], baseDir?: string, nowMs?: number): number {
  const dir = firesDir(baseDir);
  const now = nowMs ?? Date.now();
  if (!seeded) { seedSeen(dir, now); seeded = true; }
  const fresh = dets.filter((d) => d.id && !archivedIds.has(d.id));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map((d) => JSON.stringify(d)).join("\n") + "\n");
    fresh.forEach((d) => archivedIds.add(d.id));
    // [REPAIR 2026-07-05, audit defect #10b] bound memory by trimming the
    // OLDEST half (Set preserves insertion order) — the old full clear()
    // forgot every recent detection at once, so the next poll re-appended
    // the entire ~3h NRT window as duplicates in peak fire season.
    if (archivedIds.size > 200_000) {
      let drop = archivedIds.size >> 1;
      const it = archivedIds.values();
      let cur = it.next();
      while (!cur.done && drop-- > 0) {
        archivedIds.delete(cur.value);
        cur = it.next();
      }
    }
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] fires archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldFireDays(baseDir?: string, nowMs?: number): number {
  const dir = firesDir(baseDir);
  const now = nowMs ?? Date.now();
  let n = 0;
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      const day = f.slice(0, 10);
      if (now - Date.parse(day) < 2 * 86400_000) continue;
      const fp = path.join(dir, f);
      gzipDayFile(fp);
      n++;
    }
  } catch {}
  return n;
}

/** Reads archived detections for the last N days (for a future history/
 *  density view — not yet surfaced on the map, which shows the live cache). */
export function readFireHistory(days = 7, baseDir?: string, nowMs?: number, maxDetections = 20_000): FireDetection[] {
  const dir = firesDir(baseDir);
  const now = nowMs ?? Date.now();
  const out: FireDetection[] = [];
  const seen = new Set<string>();
  for (let d = 0; d < days && out.length < maxDetections; d++) {
    const day = new Date(now - d * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${day}.jsonl`), path.join(dir, `${day}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try {
          const det = JSON.parse(line);
          if (det.id && !seen.has(det.id)) { seen.add(det.id); out.push(det); }
        } catch {}
      }
    }
  }
  return out.slice(0, maxDetections);
}

// ── in-memory cache + poll loop (mirrors edgarForm4.ts's boot pattern) ─────
let cache: { at: number; /** set when the source did not answer after a restart: `at` is then only when we loaded our own saved rows */ fromSaved?: boolean; detections: FireDetection[] } | null = null;
let polling = false;

export function latestFirms(): { at: number; fromSaved?: boolean; detections: FireDetection[] } | null {
  return cache;
}

/** Test-only: this module's dedup/cache/poll state is module-level
 *  singleton (same class of problem edgarForm4.ts's `_resetForm4CacheForTests`
 *  exists for), so a test exercising the cold-cache backfill path must be
 *  able to reset it rather than rely on file execution order. */
export function _resetFirmsCacheForTests(): void {
  archivedIds.clear();
  seeded = false;
  cache = null;
  polling = false;
  Object.assign(pollState, { day_start: false, last_attempt_at: null, last_rows_at: null, source_used: null, sources: [], polls_without_rows: 0 });
}

/** Reconstructs a cache-shaped detections list from the on-disk fires
 *  archive — used to backfill a cold cache when a boot's live poll throws
 *  (FIRMS transient outage) or comes back with zero detections before any
 *  cache exists. `readFireHistory` already returns deduped rows across the
 *  requested window, so this is a thin, named wrapper reusing that existing
 *  pure aggregation rather than duplicating it. Freshness Law: render
 *  last-known cached state immediately, swap when live data lands — same
 *  pattern as githubOrgActivity.ts's `refreshGithubActivityCache` cold-cache
 *  backfill (v1.0.881), its wikiAttention/satellites/euLoad generalization
 *  (v1.0.892), and edgarForm4.ts's own instance of it (v1.0.895). Defaults
 *  to 2 days (FIRMS_DAY_RANGE is 1 day per live poll; 2 absorbs a UTC day
 *  boundary) rather than readFireHistory's own 7-day default, since this is
 *  standing in for a single live "most recent day" fetch, not a history view. */
export function backfillFirmsFromArchive(baseDir?: string, nowMs?: number, days = 2): FireDetection[] {
  return readFireHistory(days, baseDir, nowMs);
}

// [REPAIR 2026-07-08] the route used to slice(0, FIRES_SERVE_CAP) for the
// served array but report `count: detections.length` (uncapped) — during a
// busy global fire season the status pill could claim thousands more
// detections than were actually drawn, a silent-cap honesty violation (the
// exact "reliability BUG 2/3" class flagged in PR #372/#374). Fixed by
// reusing the SCALE S1 applyViewport helper (server/viewport.ts) so a
// caller-supplied bbox narrows to the visitor's current view FIRST (the
// natural fix for a global feed, not just a truncation), and only capping
// as a last-resort safety net — with the cap stated honestly, never folded
// into `count`.
export const FIRES_SERVE_CAP = 8000;

/** The route's answer while there is nothing to draw. Before the first poll
 *  it is a warm-up (as is an empty lead source at the start of the UTC day);
 *  after a poll in which no source had rows it says so, with the poll, so the
 *  layer never reads "warming up" for days. */
export function buildFiresEmptyResponse(state: FirmsPollState = firmsPollState()): Record<string, unknown> {
  const polled = state.last_attempt_at !== null && !state.day_start;
  return {
    enabled: true, kind: "raw", count: 0, fires: [],
    ...(polled ? { no_detections: true } : { warming_up: true }),
    poll: state,
  };
}

export function buildFiresResponse(
  detections: FireDetection[],
  bboxStr: unknown,
  atMs: number,
  cap = FIRES_SERVE_CAP,
): Record<string, unknown> {
  const viewported = applyViewport(
    { fires: detections },
    bboxStr,
    "fires",
    (f: FireDetection) => [f.lon, f.lat],
  );
  let fires = viewported.fires as FireDetection[];
  const preCapCount = fires.length;
  const capped = preCapCount > cap;
  if (capped) fires = fires.slice(0, cap);
  return {
    enabled: true,
    kind: "raw",
    source: "NASA FIRMS / LANCE — VIIRS 375m NRT (not for safety-of-life use)",
    time: Math.floor(atMs / 1000),
    count: fires.length,
    total_detections: detections.length,
    poll: firmsPollState(),
    ...(viewported.viewport_filtered ? {
      viewport_filtered: true,
      count_before_viewport: viewported.count_before_viewport,
      count_dropped_offscreen: viewported.count_dropped_offscreen,
    } : {}),
    ...(capped ? { capped: true, count_before_cap: preCapCount } : {}),
    fires,
  };
}

export async function refreshFirmsCache(env: NodeJS.ProcessEnv = process.env, fetchImpl: FetchFn = fetch as any, nowMs: number = Date.now()): Promise<void> {
  const key = firmsKey(env);
  if (!key) return;
  try {
    const { detections, source, tried, dayStart } = await fetchFirmsFirstWithRows(key, fetchImpl, nowMs);
    recordPoll(tried, source, nowMs, dayStart);
    const next = resolveCacheItems(cache !== null, detections, () => backfillFirmsFromArchive());
    if (next) cache = { at: Date.now(), detections: next, fromSaved: detections.length === 0 };
    try { archiveFireDetections(detections); } catch {}
    try { gzipOldFireDays(); } catch {}
  } catch (e: any) {
    const tried = Array.isArray(e?.tried) ? (e.tried as FirmsSourceResult[]) : [];
    if (tried.length) recordPoll(tried, null, nowMs);
    else console.error("[datacore] FIRMS refresh:", e?.message || e);
    const next = resolveCacheItems(cache !== null, [], () => backfillFirmsFromArchive());
    if (next) cache = { at: Date.now(), detections: next, fromSaved: true };
  }
}

/** Starts the poll loop once at boot, key-gated (no point polling with no
 *  key — mirrors vesselStream.ts's enabled-check-before-connect shape).
 *  NRT latency is ~3h upstream, so a 30-min cadence is plenty responsive
 *  without wasting the shared MAP_KEY's request budget. */
export function bootFirmsPoll(env: NodeJS.ProcessEnv = process.env, intervalMs = 30 * 60_000): void {
  if (polling || !firmsEnabled(env)) return;
  polling = true;
  refreshFirmsCache(env);
  setInterval(() => { refreshFirmsCache(env); }, intervalMs).unref?.();
}
