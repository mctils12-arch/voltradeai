/**
 * gridGeneration.ts — EIA-930 hourly net generation by balancing authority
 * and fuel type (electricity/rto/fuel-type-data — the sibling series to
 * gridDemand.ts's region-data; same EIA v2 API, same EIA_API_KEY gate,
 * same US government public-domain licensing).
 *
 * WHY THIS EXISTS (2026-09-09, scheduled-routine [PRODUCT] session):
 * CLAUDE.md's FUSION HYPOTHESES entry (b) ("generation shifts x utility
 * tickers") names its GATE 1 GROUND TRUTH as "EIA-930 totals reconciling
 * to registry capacity within ~5% per region" — that reconciliation needs
 * generation BY FUEL TYPE per region, which gridDemand.ts does not carry
 * (that module's `type` facet is D/DF — demand and demand-forecast only,
 * never generation-by-source). This module is the missing raw ingredient;
 * it does not itself attempt the fusion hypothesis's gate 1 (that needs
 * days of accumulated archive depth across a full diurnal generation
 * cycle before a same-region reconciliation is meaningful — see the
 * signal_ladder.json entry and open_questions.md for the follow-up path).
 *
 * Shape verified live 2026-09-09 (real EIA_API_KEY, not DEMO_KEY):
 * response.data rows {period "YYYY-MM-DDTHH", respondent, respondent-name,
 * fueltype, type-name, value (string, MWh)}. US48 carries ~16 fuel-type
 * rows per hour (BAT/COL/GEO/NG/NUC/OES/OIL/OTH/PS/SNB/SUN/UES/UNK/WAT/
 * WNB/WND); smaller BAs report fewer. Storage fuel types (BAT/OES/PS/UES)
 * legitimately go NEGATIVE (charging draws net power) — confirmed live
 * (UES read -18 and -87 MWh in the same 30-row sample) — so the
 * data-quality bound below is a single wide physical-plausibility range,
 * not a floor-at-zero like gridDemand's (demand itself can never be
 * negative; generation-by-source, with storage in the mix, can).
 *
 * Scope v1: same RESPONDENTS list as gridDemand.ts (US48 + 8 major BAs +
 * SE/NW/SW rollups) for direct comparability with the existing demand
 * series — expansion is a one-line change, same convention.
 *
 * v1 ships WITHOUT historical backfill (gridDemand.ts's backfill was
 * itself a deliberately separate v2 addition, per that module's own
 * header) — deepening the archive is queued as NEXT, not blocking this
 * shipment; the live poll alone is enough to start accumulating the
 * diurnal-cycle depth the fusion gate 1 needs.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { validateRecord } from "./dataQuality";
import { trackSet } from "./heapDiag";
import { readBackToArchive, type CatchUpNote, type PollState, type SourcePage } from "./eia930CatchUp";

// DATA QUALITY GATE (research/location_context_engine.md): a single
// respondent x fuel-type hourly reading is physically bounded well under
// US48's own peak (~720k MW) on the high side; storage types legitimately
// read negative (charging) but not by more than a small fraction of that
// same ceiling — quarantine anything outside this wide plausibility band
// rather than propagate a corrupt reading downstream.
const GENERATION_BOUNDS = { mwh: { min: -50_000, max: 800_000 } };

export function gridGenerationEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(env.EIA_API_KEY);
}

/** Same respondent list as gridDemand.ts (RESPONDENTS) — kept as an
 *  independent constant rather than a shared import so either module's
 *  scope can change without silently moving the other. */
export const RESPONDENTS = ["US48", "CISO", "ERCO", "MISO", "PJM", "NYIS", "ISNE", "SWPP", "FPL", "SE", "NW", "SW"];
/** Trailing window per fetch — covers lag + restarts without bulk. */
export const HOURS_PER_FETCH = 48;
/** Generous headroom over US48's own observed ~16 fuel-type rows/hour —
 *  a respondent reporting more codes than this in one fetch is unlikely
 *  but the length param just caps rows returned, never errors. */
const FUEL_TYPES_PER_HOUR_MAX = 20;
const PAGE_LENGTH = HOURS_PER_FETCH * FUEL_TYPES_PER_HOUR_MAX;
const CALL_SPACING_MS = 300;

export interface GenerationObs {
  period: string;       // "YYYY-MM-DDTHH" (UTC hour as published)
  respondent: string;   // BA code
  fueltype: string;     // EIA-930 fuel-type code (COL, NG, NUC, SUN, WND, ...)
  mwh: number | null;   // net generation for this respondent+fueltype+hour
  rt: string;            // as-seen UTC date
}

const num = (v: unknown): number | null => {
  if (v == null || v === "") return null;
  const n = typeof v === "number" ? v : parseFloat(String(v));
  return Number.isFinite(n) ? n : null;
};

/** EIA v2 envelope -> GenerationObs (defensive against malformed rows). */
export function parseGeneration(json: unknown, rt: string): GenerationObs[] {
  const data = (json as { response?: { data?: unknown[] } } | null)?.response?.data;
  if (!Array.isArray(data)) return [];
  const out: GenerationObs[] = [];
  for (const row of data) {
    const r = row as Record<string, unknown>;
    const period = r?.period;
    const respondent = r?.respondent;
    const fueltype = r?.fueltype;
    if (typeof period !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}$/.test(period)) continue;
    if (!respondent || !fueltype) continue;
    out.push({ period, respondent: String(respondent), fueltype: String(fueltype), mwh: num(r.value), rt });
  }
  return out;
}

// ── Fetch (key never logged; brackets encoded) ──────────────────────────────

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** `offset` (rows from the newest) is sent only for the pages read after the
 *  first, so the ordinary poll's request is unchanged. */
export function generationUrl(respondent: string, key: string, offset = 0): string {
  return "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/" +
    `?api_key=${encodeURIComponent(key)}` +
    "&frequency=hourly&data%5B0%5D=value" +
    `&facets%5Brespondent%5D%5B%5D=${encodeURIComponent(respondent)}` +
    "&sort%5B0%5D%5Bcolumn%5D=period&sort%5B0%5D%5Bdirection%5D=desc" +
    `&length=${PAGE_LENGTH}` + (offset > 0 ? `&offset=${offset}` : "");
}

/** One page for one respondent; null when it could not be read (logged). */
async function fetchGenerationPage(fetchImpl: FetchFn, resp: string, key: string, rt: string,
                                   offset: number): Promise<SourcePage<GenerationObs> | null> {
  try {
    const r = await fetchImpl(generationUrl(resp, key, offset), {
      headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
      signal: AbortSignal.timeout(30000),
    });
    if (!r.ok) {
      console.error(`[datacore] gridgeneration ${resp}${offset ? ` offset ${offset}` : ""} -> ${r.status}`);
      return null;
    }
    const json = JSON.parse(await r.text());
    const data = (json as { response?: { data?: unknown[] } } | null)?.response?.data;
    return { rows: parseGeneration(json, rt), rawCount: Array.isArray(data) ? data.length : 0 };
  } catch (e: unknown) {
    console.error(`[datacore] gridgeneration ${resp}${offset ? ` offset ${offset}` : ""}:`, e instanceof Error ? e.message : e);
    return null;
  }
}

export async function fetchGeneration(fetchImpl: FetchFn = fetch as any,
                                      env: NodeJS.ProcessEnv = process.env,
                                      nowMs?: number, spacingMs = CALL_SPACING_MS): Promise<GenerationObs[]> {
  const key = env.EIA_API_KEY || "";
  if (!key) return [];
  const rt = new Date(nowMs ?? Date.now()).toISOString().slice(0, 10);
  const out: GenerationObs[] = [];
  for (const resp of RESPONDENTS) {
    const page = await fetchGenerationPage(fetchImpl, resp, key, rt, 0);
    if (page) out.push(...page.rows);
    if (spacingMs > 0) await sleep(spacingMs);
  }
  return out;
}

// ── Archive (event-identity dedup respondent|period|fueltype, day-file per UTC day) ──

const seenObs = new Set<string>();
trackSet("gridGeneration.seenObs", seenObs); // memory audit 2026-11-03 A0
let seeded = false;
/** Respondents the archive holds at least one row for (eia930CatchUp.ts: a
 *  respondent with no history is never read back). */
const respondentsArchived = new Set<string>();

const obsKey = (o: GenerationObs) => `${o.respondent}|${o.period}|${o.fueltype}`;
const markSeen = (o: GenerationObs) => { seenObs.add(obsKey(o)); respondentsArchived.add(o.respondent); };

function generationDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "gridgeneration");
}

/** Same seed-window bound rationale as gridDemand.ts's SEED_WINDOW_DAYS:
 *  the live poll only ever needs a trailing 48h window for dedup, so
 *  seeding a deep archive into the in-memory set on every restart would
 *  cost heap for no benefit. Re-running a future backfill would need the
 *  same "delete the archive dir with the done-marker" re-run contract. */
export const SEED_WINDOW_DAYS = 120;

export function seedFileInWindow(fileName: string, nowMs: number): boolean {
  const day = Date.parse(fileName.slice(0, 10));
  return Number.isFinite(day) && nowMs - day <= SEED_WINDOW_DAYS * 86400_000;
}

// ENOENT (archive dir not created yet) is the routine cold-start case and
// stays silent; any other failure is logged so a real problem is visible.
function isEnoent(e: unknown): boolean {
  return (e as NodeJS.ErrnoException)?.code === "ENOENT";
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
      } catch (e: unknown) {
        console.warn(`[datacore] gridgeneration seed: unreadable archive file ${f} skipped: ${e instanceof Error ? e.message : String(e)}`);
        continue;
      }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try {
          markSeen(JSON.parse(line) as GenerationObs);
        } catch (e: unknown) {
          console.warn(`[datacore] gridgeneration seed: corrupt archive line in ${f} skipped: ${e instanceof Error ? e.message : String(e)}`);
        }
      }
    }
  } catch (e: unknown) {
    if (!isEnoent(e)) console.warn(`[datacore] gridgeneration seed scan: ${e instanceof Error ? e.message : String(e)}`);
  }
}

/** Appends UNSEEN hourly observations to day-files keyed by the OBSERVATION
 *  day (period date), not the fetch day — hours land where they belong. */
export function archiveGeneration(obs: GenerationObs[], baseDir?: string): number {
  if (!obs.length) return 0;
  const dir = generationDir(baseDir);
  if (!seeded) { seedSeen(dir); seeded = true; }
  // data-quality gate: quarantine implausible readings before they enter
  // the archive any future reconciliation/stress reader would consume.
  const valid = obs.filter((o) => validateRecord(o as any, GENERATION_BOUNDS).length === 0);
  const quarantined = obs.length - valid.length;
  if (quarantined > 0) console.warn(`[datacore] gridgeneration: quarantined ${quarantined} implausible row(s) (data-quality gate)`);
  // A read-back hands over several pages read one after another; when EIA
  // publishes between two of them the offsets move and the pages overlap, so
  // a key can be here twice. It is written once.
  const inBatch = new Set<string>();
  const fresh = valid.filter((o) => {
    const k = obsKey(o);
    if (seenObs.has(k) || inBatch.has(k)) return false;
    inBatch.add(k);
    return true;
  });
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const byDay = new Map<string, GenerationObs[]>();
    for (const o of fresh) {
      const day = o.period.slice(0, 10);
      if (!byDay.has(day)) byDay.set(day, []);
      byDay.get(day)!.push(o);
    }
    byDay.forEach((rows, day) => {
      fs.appendFileSync(path.join(dir, `${day}.jsonl`),
                        rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
    });
    fresh.forEach(markSeen);
    return fresh.length;
  } catch (e: unknown) {
    console.error("[datacore] gridgeneration archive:", e instanceof Error ? e.message : e);
    return 0;
  }
}

export function gzipOldGenerationDays(baseDir?: string, nowMs?: number): number {
  const dir = generationDir(baseDir);
  const now = nowMs ?? Date.now();
  let n = 0;
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      // hours for a day keep arriving up to the lag window — gz after 3d
      if (now - Date.parse(f.slice(0, 10)) < 3 * 86400_000) continue;
      const fp = path.join(dir, f);
      gzipDayFile(fp);
      n++;
    }
  } catch (e: unknown) {
    if (!isEnoent(e)) console.warn(`[datacore] gridgeneration gzip scan: ${e instanceof Error ? e.message : String(e)}`);
  }
  return n;
}

// ── Cache + poll ────────────────────────────────────────────────────────────

export interface FuelMixEntry { fueltype: string; latest_mwh: number | null }
export interface RespondentGenerationStat {
  respondent: string;
  latest_period: string;      // the newest hour in which every fuel of this respondent has a reading
  total_mwh: number | null;   // sum of that hour; null when no hour in the window has them all
  fuel_mix: FuelMixEntry[];   // sorted by latest_mwh desc
  hours_in_window: number;    // distinct periods observed for this respondent
}

let cache: { at: number; stats: RespondentGenerationStat[] } | null = null;
let polling = false;
let lastPoll: PollState | null = null;

export function latestGeneration() {
  return cache;
}

/** What the last poll did (served on the stream's route as `poll`). */
export function latestGenerationPoll(): PollState | null {
  return lastPoll;
}

/** How long the newest hours wait for a fuel that reported before. */
const FUEL_WAIT_MS = 24 * 3600_000;

/** Pure aggregation, extracted so a disk-backfilled day's raw obs can be
 *  turned into the same stats shape a live sweep produces (cold-cache-no-
 *  disk-backfill fix thread, research/open_questions.md's module audit
 *  table — gridGeneration.ts was the last "new reader needed" entry).
 *  Same convention as gridDemand.ts's computeDemandStats. */
export function computeGenerationStats(obs: GenerationObs[]): RespondentGenerationStat[] {
  const byResp = new Map<string, GenerationObs[]>();
  for (const o of obs) {
    if (!byResp.has(o.respondent)) byResp.set(o.respondent, []);
    byResp.get(o.respondent)!.push(o);
  }
  const stats: RespondentGenerationStat[] = [];
  byResp.forEach((rows, respondent) => {
    // Fuels arrive one by one, so the newest hour often lacks some and its sum
    // would read as a drop. A fuel that has no reading in the whole window is not waited for.
    const has = new Map<string, Set<string>>(); // period -> fuels with a reading
    for (const r of rows) {
      if (!has.has(r.period)) has.set(r.period, new Set());
      if (r.mwh != null) has.get(r.period)!.add(r.fueltype);
    }
    const periods = Array.from(has.keys()).sort().reverse();
    // Nor is one that stopped reporting more than a day before the newest hour: it would hold every figure back to its last hour.
    const from = Date.parse(`${periods[0]}:00Z`) - FUEL_WAIT_MS;
    const fuels = Array.from(new Set(periods.filter((p) => !(Date.parse(`${p}:00Z`) < from)).flatMap((p) => Array.from(has.get(p)!))));
    const whole = fuels.length > 0 ? periods.find((p) => fuels.every((f) => has.get(p)!.has(f))) : undefined;
    const latestPeriod = whole ?? periods[0];
    const atLatest = rows.filter((r) => r.period === latestPeriod);
    const fuel_mix = atLatest
      .map((r) => ({ fueltype: r.fueltype, latest_mwh: r.mwh }))
      .sort((a, b) => (b.latest_mwh ?? -Infinity) - (a.latest_mwh ?? -Infinity));
    const total_mwh = whole ? atLatest.reduce((sum, r) => sum + (r.mwh ?? 0), 0) : null;
    const distinctPeriods = periods.length;
    stats.push({ respondent, latest_period: latestPeriod, total_mwh, fuel_mix, hours_in_window: distinctPeriods });
  });
  stats.sort((a, b) => a.respondent.localeCompare(b.respondent));
  return stats;
}

/** Most recent archived day's raw obs (plain or gz), walked backward up to
 *  `lookbackDays` — used to backfill the live cache when a cold boot's or
 *  a live EIA outage's sweep returns nothing across every respondent, so a
 *  transport failure doesn't report `warming_up` over a real archived day
 *  already on disk (RENDERING & MOTION LAW, Freshness). Same pattern as
 *  gridDemand.ts's readArchivedDemand — gridGeneration's own per-day
 *  `.jsonl(.gz)` files (keyed by observation day, `archiveGeneration`'s
 *  own convention) are already exactly that shape. Returns one day's raw
 *  obs, not a merged multi-day window: computeGenerationStats needs a
 *  single window's worth of rows per respondent for hours_in_window/
 *  latest_period to mean what they say. 7-day default matches
 *  gridDemand.ts's own lookback rationale (~1-2h source lag, 2h poll —
 *  comfortably covers a multi-day EIA outage without scanning the whole
 *  archive). */
export function readArchivedGeneration(baseDir?: string, nowMs?: number, lookbackDays = 7): GenerationObs[] {
  const now = nowMs ?? Date.now();
  const dir = generationDir(baseDir);
  for (let i = 0; i < lookbackDays; i++) {
    const iso = new Date(now - i * 86400_000).toISOString().slice(0, 10);
    const obs: GenerationObs[] = [];
    for (const fp of [path.join(dir, `${iso}.jsonl`), path.join(dir, `${iso}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { obs.push(JSON.parse(line)); } catch { continue; }
      }
    }
    if (obs.length > 0) return obs;
  }
  return [];
}

/** Test-only: cache/seenObs/seeded/polling are module-level singletons
 *  (same class of problem as gridDemand.ts's own
 *  _resetGridDemandForTests), so a test exercising the cold-cache backfill
 *  path must be able to reset them rather than rely on file execution
 *  order to find `cache` still null. */
export function _resetGridGenerationForTests(): void {
  seenObs.clear();
  respondentsArchived.clear();
  seeded = false;
  cache = null;
  polling = false;
  lastPoll = null;
}

/** One poll: the newest page per respondent, and, where that page does not
 *  reach the archive, the pages behind it (eia930CatchUp.ts). `first` is what
 *  the cache is computed from; `archivable` is what may be written. */
export async function sweepGeneration(fetchImpl: FetchFn, env: NodeJS.ProcessEnv, nowMs?: number,
                                      baseDir?: string, spacingMs = CALL_SPACING_MS): Promise<{
  first: GenerationObs[]; archivable: GenerationObs[]; firstFailed: string[]; catchUp: CatchUpNote[];
}> {
  const key = env.EIA_API_KEY || "";
  const first: GenerationObs[] = [];
  const archivable: GenerationObs[] = [];
  const firstFailed: string[] = [];
  const catchUp: CatchUpNote[] = [];
  if (!key) return { first, archivable, firstFailed, catchUp };
  if (!seeded) { seedSeen(generationDir(baseDir)); seeded = true; }
  const rt = new Date(nowMs ?? Date.now()).toISOString().slice(0, 10);
  const pause = async () => { if (spacingMs > 0) await sleep(spacingMs); };
  for (const resp of RESPONDENTS) {
    const r = await readBackToArchive<GenerationObs>({
      fetchPage: (offset) => fetchGenerationPage(fetchImpl, resp, key, rt, offset),
      pageLength: PAGE_LENGTH,
      // A row the quality gate refuses is never archived, so it is not a
      // missing hour: counting it as one would read back on every poll.
      isSeen: (o) => seenObs.has(obsKey(o)) || validateRecord({ mwh: o.mwh }, GENERATION_BOUNDS).length > 0,
      hasHistory: respondentsArchived.has(resp),
      pause,
    });
    first.push(...r.first);
    if (r.outcome === "first_failed") firstFailed.push(resp);
    if (r.outcome === "failed") {
      console.error(`[datacore] gridgeneration ${resp}: the newest page does not reach the archive and page ${r.extraPages + 2} could not be read; nothing is archived for ${resp} this poll, so the next poll reads back again`);
    } else {
      archivable.push(...r.first, ...r.older);
      if (r.outcome === "capped") {
        console.error(`[datacore] gridgeneration ${resp}: read back ${r.extraPages} pages to ${r.oldestRead} without reaching the archive; hours before ${r.oldestRead} are NOT in the archive`);
      } else if (r.extraPages > 0) {
        console.log(`[datacore] gridgeneration ${resp}: read back ${r.extraPages} page(s) to ${r.oldestRead} (${r.outcome})`);
      }
    }
    if (r.outcome !== "none" && r.outcome !== "first_failed") {
      catchUp.push({ respondent: resp, outcome: r.outcome, extra_pages: r.extraPages, oldest_read: r.oldestRead });
    }
    await pause();
  }
  return { first, archivable, firstFailed, catchUp };
}

export async function refreshGeneration(fetchImpl: FetchFn = fetch as any,
                                        env: NodeJS.ProcessEnv = process.env,
                                        nowMs?: number, baseDir?: string,
                                        spacingMs = CALL_SPACING_MS): Promise<void> {
  try {
    if (!gridGenerationEnabled(env)) return;
    const sweep = await sweepGeneration(fetchImpl, env, nowMs, baseDir, spacingMs);
    const obs = sweep.first;
    const rowsArchived = archiveGeneration(sweep.archivable, baseDir);
    lastPoll = {
      at: Date.now(),
      newest_period: obs.reduce<string | null>((mx, o) => (mx == null || o.period > mx ? o.period : mx), null),
      rows_archived: rowsArchived,
      first_failed: sweep.firstFailed,
      catch_up: sweep.catchUp,
    };
    if (obs.length) {
      cache = { at: Date.now(), stats: computeGenerationStats(obs) };
    } else if (!cache) {
      const archived = readArchivedGeneration(baseDir, nowMs);
      if (archived.length > 0) {
        cache = { at: Date.now(), stats: computeGenerationStats(archived) };
      }
    }
    gzipOldGenerationDays(baseDir, nowMs);
  } catch (e: unknown) {
    console.error("[datacore] gridgeneration refresh:", e instanceof Error ? e.message : e);
  }
}

/** Hourly source; the newest hour was 14 to 17 h behind the poll on
 *  2026-12-27, so no lag is promised anywhere. 2h poll (RESPONDENTS.length spaced calls
 *  per cycle) keeps the archive within ~2h of the source without hammering,
 *  same cadence as gridDemand.ts's sibling series. Eager boot. */
export function bootGridGenerationPoll(intervalMs = 2 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshGeneration().catch((e) => console.error("[datacore] gridgeneration boot:", e?.message || e));
  setInterval(() => { refreshGeneration(); }, intervalMs).unref?.();
}
