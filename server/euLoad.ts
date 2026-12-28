/**
 * euLoad.ts — ENTSO-E actual total load, hourly/quarter-hourly by
 * bidding zone (wishlist 9c, activated the day ENTSOE_API_KEY landed
 * in Railway — 2026-07-07; the EIA-930 analog for Europe).
 *
 * Source: ENTSO-E Transparency Platform RESTful API
 * (web-api.tp.entsoe.eu/api) — free token, re-use with source
 * attribution per the TP terms. Contract verified live 2026-07-07:
 * keyless probe returns an Acknowledgement_MarketDocument with
 * <Reason><code>999</code><text>Authentication failed.</text>; load
 * = documentType A65 + processType A16 (realised) +
 * outBiddingZone_Domain=<EIC> + periodStart/End as YYYYMMDDHHMM UTC.
 * Response: GL_MarketDocument > TimeSeries > Period with
 * timeInterval(start/end) + resolution (PT15M/PT30M/PT60M) + Point
 * (position, quantity in MW). EIC codes verified against the
 * ecosystem-canonical entsoe-py mapping table same day.
 *
 * Key-gated (fredMacro/gridDemand pattern): ENTSOE_API_KEY (as Mike
 * set it) or ENTSOE_TOKEN (the name the wishlist proposed) — either
 * activates; honest enabled:false on the route without one. Token is
 * never logged (URLs are never printed; errors log zone+status only).
 *
 * Scope v1: 8 country-level bidding zones, realised load only —
 * DE_LU, FR, ES, IT, NL, PL, BE, SE. Rate limit is 400 req/min; the
 * 2h poll's 8 spaced calls are nowhere near it.
 *
 * HYPOTHESIS (gate-locked; joins eumacro census #7): EU zonal load
 * vs its seasonal norm = the demand side of European energy regime
 * features (gas/power/carbon-adjacent tickers); pairs with ECB/
 * Eurostat industrial production for nowcast residuals. RAW archive
 * only until ladder gates.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { entsoeGet, expandCurve } from "./entsoe";
import { archiveBaseDir } from "./datacoreArchive";
import { registerHeapGauge } from "./heapDiag";

export function euLoadEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(env.ENTSOE_API_KEY || env.ENTSOE_TOKEN);
}

/** zone -> EIC (verified from the entsoe-py canonical mapping, 2026-07-07). */
export const ZONES: Record<string, string> = {
  DE_LU: "10Y1001A1001A82H",
  FR: "10YFR-RTE------C",
  ES: "10YES-REE------0",
  IT: "10YIT-GRTN-----B",
  NL: "10YNL----------L",
  PL: "10YPL-AREA-----S",
  BE: "10YBE----------2",
  SE: "10YSE-1--------K",
};

export const HOURS_PER_FETCH = 48;
const CALL_SPACING_MS = 1000;

export interface LoadObs {
  zone: string;         // our short code
  ts: string;           // point timestamp, UTC "YYYY-MM-DDTHH:MM"
  mw: number | null;    // actual total load, MW
  res: string;          // publication resolution ("PT15M"|"PT60M"|...)
  rt: string;           // as-seen UTC date
}

const RES_MINUTES: Record<string, number> = { PT15M: 15, PT30M: 30, PT60M: 60, P1D: 1440 };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function pad(n: number): string { return String(n).padStart(2, "0"); }

/** UTC ms -> ENTSO-E period stamp YYYYMMDDHHMM. */
export function periodStamp(ms: number): string {
  const d = new Date(ms);
  return `${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}`;
}

export function loadUrl(eic: string, key: string, startMs: number, endMs: number): string {
  return "https://web-api.tp.entsoe.eu/api" +
    `?securityToken=${encodeURIComponent(key)}` +
    "&documentType=A65&processType=A16" +
    `&outBiddingZone_Domain=${encodeURIComponent(eic)}` +
    `&periodStart=${periodStamp(startMs)}&periodEnd=${periodStamp(endMs)}`;
}

const tagText = (block: string, tag: string): string | null => {
  const m = block.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`, "i"));
  return m ? m[1].trim() : null;
};
const tagBlocks = (xml: string, tag: string): string[] => {
  const out: string[] = [];
  const re = new RegExp(`<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`, "gi");
  let m;
  while ((m = re.exec(xml))) out.push(m[1]);
  return out;
};

/** Acknowledgement (error) document -> reason text, else null. */
export function parseAck(xml: string): string | null {
  if (!/Acknowledgement_MarketDocument/i.test(xml)) return null;
  const reason = tagBlocks(xml, "Reason")[0] || "";
  return (tagText(reason, "text") || tagText(reason, "code") || "unknown acknowledgement").slice(0, 200);
}

/** GL_MarketDocument -> LoadObs[]. Points are stored as PUBLISHED
 *  (position -> start + (position-1)*resolution); absent positions are
 *  simply absent — never interpolated or back-filled. */
export function parseLoad(xml: string, zone: string, rt: string): LoadObs[] {
  if (!/GL_MarketDocument/i.test(xml)) return [];
  const out: LoadObs[] = [];
  for (const series of tagBlocks(xml, "TimeSeries")) {
    for (const period of tagBlocks(series, "Period")) {
      const start = tagText(period, "start");
      const res = tagText(period, "resolution") || "";
      const stepMin = RES_MINUTES[res];
      if (!start || !stepMin) continue;
      const startMs = Date.parse(start);
      if (!Number.isFinite(startMs)) continue;
      const positions = Math.round((Date.parse(tagText(period, "end") || "") - startMs) / (stepMin * 60_000));
      const listed = tagBlocks(period, "Point")
        .map((point) => ({ pos: parseInt(tagText(point, "position") || "", 10), v: tagText(point, "quantity") }))
        .filter((p) => Number.isFinite(p.pos) && p.pos >= 1);
      for (const { pos, v } of expandCurve(listed, tagText(series, "curveType"), positions)) {
        const n = v == null || v === "" ? null : parseFloat(v);
        const ts = new Date(startMs + (pos - 1) * stepMin * 60_000)
          .toISOString().slice(0, 16);
        out.push({ zone, ts, mw: n != null && Number.isFinite(n) ? n : null, res, rt });
      }
    }
  }
  return out;
}

// ── Fetch (token never logged) ──────────────────────────────────────────────

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

/** Per-zone outcome of the LAST sweep — surfaced on the route so a
 *  silently-missing zone is self-diagnosing from outside (R7
 *  attention-stream precedent; found needed on day one: DE_LU absent
 *  from the first prod cycle with its ack visible only in logs). */
const lastIssues: Record<string, string> = {};

export function sweepIssues(): Record<string, string> {
  return { ...lastIssues };
}

export async function fetchLoad(fetchImpl: FetchFn = fetch as any,
                                env: NodeJS.ProcessEnv = process.env,
                                nowMs?: number, spacingMs = CALL_SPACING_MS): Promise<LoadObs[]> {
  const key = env.ENTSOE_API_KEY || env.ENTSOE_TOKEN || "";
  if (!key) return [];
  const now = nowMs ?? Date.now();
  const rt = new Date(now).toISOString().slice(0, 10);
  const out: LoadObs[] = [];
  for (const k of Object.keys(lastIssues)) delete lastIssues[k];
  for (const [zone, eic] of Object.entries(ZONES)) {
    try {
      const r = await entsoeGet(loadUrl(eic, key, now - HOURS_PER_FETCH * 3600_000, now), fetchImpl, spacingMs > 0 ? undefined : 0);
      const body = r.body;
      if (!r.ok) {
        lastIssues[zone] = `http ${r.status}: ${parseAck(body) || ""}`.trim().slice(0, 200);
        console.error(`[datacore] euload ${zone} -> ${lastIssues[zone]}`);
      } else {
        const ack = parseAck(body);
        if (ack) {
          lastIssues[zone] = `ack: ${ack}`;
          console.error(`[datacore] euload ${zone} ${lastIssues[zone]}`);
        } else {
          const rows = parseLoad(body, zone, rt);
          if (!rows.length) lastIssues[zone] = "empty document (no parseable points)";
          out.push(...rows);
        }
      }
    } catch (e: any) {
      lastIssues[zone] = String(e?.message || e).slice(0, 200);
      console.error(`[datacore] euload ${zone}:`, lastIssues[zone]);
    }
    if (spacingMs > 0) await sleep(spacingMs);
  }
  return out;
}

// ── Archive (dedup zone|ts|res|VALUE — vintage capture; day-file per UTC day) ──
// Found live on day one (window stats, first diagnostic cycle): NL and IT
// publish PARTIAL leading-edge points that revise upward within hours
// (NL newest 2.4GW vs window mean 8.2/max 11.9). A value-free dedup key
// would freeze the first, partial number forever — so the VALUE is part
// of the event identity: revisions APPEND as new rows (fredMacro vintage
// precedent; consumers take the last row per zone|ts|res), exact
// re-publications still dedup.

//
// MEMORY BOUND (2026-11-06, same mechanism as euGenerationMix.ts). The dedup
// set only has to hold keys a later sweep could fetch again: every sweep asks
// for the last HOURS_PER_FETCH (48 h), so a key whose observation is more
// than SEEN_RETAIN_DAYS older than the newest archived observation can never
// match a fetched row. Before the bound the set kept the whole 120-day seed
// window plus everything since boot (279,670 entries on /api/health
// 2026-11-05, ~40-50 MB). Clock = the data's newest timestamp, capped at wall
// clock + 1 day, so a replay of older days (the tests) behaves like live.
export const SEEN_RETAIN_DAYS = 7;
const SEEN_RETAIN_MS = SEEN_RETAIN_DAYS * 86_400_000;
const FUTURE_SLACK_MS = 86_400_000;

const seenObs = new Set<string>();
let seenNewestMs = Number.NEGATIVE_INFINITY;
let seenPruned = 0;
let lateRows = 0;
// memory audit 2026-11-03 A0 (was trackSet); bound + counters 2026-11-06
registerHeapGauge("euLoad.seenObs", () => ({
  entries: seenObs.size, retain_days: SEEN_RETAIN_DAYS, pruned: seenPruned, late_rows: lateRows,
}));
let seeded = false;

const obsKey = (o: LoadObs) => `${o.zone}|${o.ts}|${o.res}|${o.mw}`;

/** Observation time (UTC ms) of an `obsKey` string; NaN when unreadable. */
function keyTsMs(key: string): number {
  const a = key.indexOf("|");
  const b = key.indexOf("|", a + 1);
  if (a < 0 || b < 0) return NaN;
  return Date.parse(`${key.slice(a + 1, b)}Z`);
}

function noteSeenTs(ms: number): void {
  if (ms > seenNewestMs) seenNewestMs = ms;
}

/** Oldest observation time the dedup set still has to remember. */
function seenCutoffMs(): number {
  return Math.min(seenNewestMs, Date.now() + FUTURE_SLACK_MS) - SEEN_RETAIN_MS;
}

/** Drops every key older than the retention window, and any key whose
 *  timestamp cannot be read (a fetched row always carries a canonical ts, so
 *  such a key can never match one). O(set size), once per archive pass. */
function pruneSeen(): void {
  if (!Number.isFinite(seenNewestMs)) return;
  const cutoff = seenCutoffMs();
  seenObs.forEach((k) => {
    if (!(keyTsMs(k) >= cutoff)) {
      seenObs.delete(k);
      seenPruned++;
    }
  });
}

function loadDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "euload");
}

/** Day files are named by observation day, so reading SEEN_RETAIN_DAYS + 1
 *  days of them covers every key the retention window can hold. Was 120 (a
 *  heap bound copied from gridDemand) until 2026-11-06. */
export const SEED_WINDOW_DAYS = SEEN_RETAIN_DAYS + 1;

export function seedFileInWindow(fileName: string, nowMs: number): boolean {
  const day = Date.parse(fileName.slice(0, 10));
  return Number.isFinite(day) && nowMs - day <= SEED_WINDOW_DAYS * 86400_000;
}

function seedSeen(dir: string): void {
  try {
    const nowMs = Date.now();
    for (const f of fs.readdirSync(dir)) {
      if (!/^\d{4}-\d{2}-\d{2}\.jsonl(\.gz)?$/.test(f)) continue;
      if (!seedFileInWindow(f, nowMs)) continue;
      const fp = path.join(dir, f);
      let text: string;
      try {
        text = f.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try {
          const k = obsKey(JSON.parse(line));
          seenObs.add(k);
          const t = keyTsMs(k);
          if (Number.isFinite(t)) noteSeenTs(t);
        } catch {}
      }
    }
  } catch {}
}

/** Appends UNSEEN points to day-files keyed by the OBSERVATION day. */
export function archiveLoad(obs: LoadObs[], baseDir?: string): number {
  if (!obs.length) return 0;
  const dir = loadDir(baseDir);
  if (!seeded) { seedSeen(dir); seeded = true; pruneSeen(); }
  const fresh = obs.filter((o) => !seenObs.has(obsKey(o)));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const byDay = new Map<string, LoadObs[]>();
    for (const o of fresh) {
      const day = o.ts.slice(0, 10);
      if (!byDay.has(day)) byDay.set(day, []);
      byDay.get(day)!.push(o);
    }
    byDay.forEach((rows, day) => {
      fs.appendFileSync(path.join(dir, `${day}.jsonl`),
                        rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
    });
    fresh.forEach((o) => {
      seenObs.add(obsKey(o));
      const t = Date.parse(`${o.ts}Z`);
      if (Number.isFinite(t)) noteSeenTs(t);
    });
    // A row older than the window is still archived (nothing is dropped);
    // it is counted because a re-publication of it would archive it again
    // — surfaced on /api/health, never silent (Law V).
    const cutoff = seenCutoffMs();
    const late = fresh.filter((o) => !(Date.parse(`${o.ts}Z`) >= cutoff)).length;
    if (late > 0) {
      lateRows += late;
      console.warn(`[datacore] euload: ${late} archived row(s) older than the ` +
        `${SEEN_RETAIN_DAYS}-day dedup window (a re-publication would re-archive them)`);
    }
    pruneSeen();
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] euload archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldLoadDays(baseDir?: string, nowMs?: number): number {
  const dir = loadDir(baseDir);
  const now = nowMs ?? Date.now();
  let n = 0;
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      if (now - Date.parse(f.slice(0, 10)) < 3 * 86400_000) continue;
      const fp = path.join(dir, f);
      // a late revision can append a plain file AFTER the day was gz'd —
      // merge, never overwrite (overwriting would drop the gz'd rows)
      const gzPath = `${fp}.gz`;
      const prior = fs.existsSync(gzPath) ? zlib.gunzipSync(fs.readFileSync(gzPath)) : Buffer.alloc(0);
      fs.writeFileSync(gzPath, zlib.gzipSync(Buffer.concat([prior, fs.readFileSync(fp)])));
      fs.unlinkSync(fp);
      n++;
    }
  } catch {}
  return n;
}

// ── Cache + poll ────────────────────────────────────────────────────────────

export interface ZoneStat {
  zone: string;
  latest_ts: string;
  latest_mw: number | null;
  resolution: string;
  points_in_window: number;
  // window shape — makes data-quality anomalies visible from the route
  // (found needed on day one: NL's latest point read 2.4GW, physically
  // wrong for Dutch total load; min/max/mean shows whether the whole
  // series is low or just the leading edge)
  window_min_mw: number | null;
  window_max_mw: number | null;
  window_mean_mw: number | null;
}

let cache: { at: number; stats: ZoneStat[]; issues: Record<string, string> } | null = null;
let polling = false;

export function latestLoad() {
  return cache;
}

/** Test-only: this module's dedup/cache state is module-level singleton
 *  (same class of problem as githubOrgActivity.ts's own
 *  `_resetGithubActivityForTests`), so a test exercising the cold-cache
 *  backfill path must be able to reset it rather than rely on file
 *  execution order to find `cache` still null. */
export function _resetEuLoadForTests(): void {
  seenObs.clear();
  seenNewestMs = Number.NEGATIVE_INFINITY;
  seenPruned = 0;
  lateRows = 0;
  seeded = false;
  cache = null;
  polling = false;
}

/** Per-zone latest/window stats from a set of observations — pure, so the
 *  live fetch path and the disk-backfill path (below) compute the exact
 *  same shape from whichever source produced rows this cycle. */
export function computeZoneStats(obs: LoadObs[]): ZoneStat[] {
  const byZone = new Map<string, LoadObs[]>();
  for (const o of obs) {
    if (!byZone.has(o.zone)) byZone.set(o.zone, []);
    byZone.get(o.zone)!.push(o);
  }
  const stats: ZoneStat[] = [];
  byZone.forEach((rows, zone) => {
    const newest = rows.reduce((mx, r) => (r.ts > mx.ts ? r : mx), rows[0]);
    const vals = rows.map((r) => r.mw).filter((v): v is number => v != null);
    stats.push({ zone, latest_ts: newest.ts, latest_mw: newest.mw,
                 resolution: newest.res, points_in_window: rows.length,
                 window_min_mw: vals.length ? Math.min(...vals) : null,
                 window_max_mw: vals.length ? Math.max(...vals) : null,
                 window_mean_mw: vals.length
                   ? Math.round(vals.reduce((a, b) => a + b, 0) / vals.length)
                   : null });
  });
  stats.sort((a, b) => a.zone.localeCompare(b.zone));
  return stats;
}

/** Raw observations from this stream's archived day-files over the last
 *  `lookbackDays` calendar days (plain or gz) — used to backfill the live
 *  cache when a boot's live fetch produces nothing, so a transport failure
 *  doesn't report warming_up over real archived history (Freshness Law;
 *  same pattern as githubOrgActivity.ts's cold-cache backfill, v1.0.881 —
 *  the systemic-audit item that fix's own NEXT named). Kept separate from
 *  seedSeen: that only tracks dedup keys, this returns full rows. */
export function readRecentArchivedLoad(baseDir?: string, nowMs?: number, lookbackDays = 5): LoadObs[] {
  const now = nowMs ?? Date.now();
  const dir = loadDir(baseDir);
  const out: LoadObs[] = [];
  for (let i = 0; i < lookbackDays; i++) {
    const iso = new Date(now - i * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${iso}.jsonl`), path.join(dir, `${iso}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { out.push(JSON.parse(line)); } catch { continue; }
      }
    }
  }
  return out;
}

export async function refreshLoad(fetchImpl: FetchFn = fetch as any,
                                  env: NodeJS.ProcessEnv = process.env,
                                  nowMs?: number, baseDir?: string,
                                  spacingMs = CALL_SPACING_MS): Promise<void> {
  try {
    if (!euLoadEnabled(env)) return;
    const obs = await fetchLoad(fetchImpl, env, nowMs, spacingMs);
    if (obs.length) {
      archiveLoad(obs, baseDir);
      cache = { at: Date.now(), stats: computeZoneStats(obs), issues: sweepIssues() };
    } else if (!cache) {
      const archived = readRecentArchivedLoad(baseDir, nowMs);
      if (archived.length) {
        cache = { at: Date.now(), stats: computeZoneStats(archived), issues: sweepIssues() };
      }
    }
    gzipOldLoadDays(baseDir, nowMs);
  } catch (e: any) {
    console.error("[datacore] euload refresh:", e?.message || e);
  }
}

/** Realised load publishes with ~1-2h lag — 2h poll (8 spaced calls per
 *  cycle, far under the 400/min limit). Eager boot. */
export function bootEuLoadPoll(intervalMs = 2 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshLoad();
  setInterval(() => { refreshLoad(); }, intervalMs).unref?.();
}
