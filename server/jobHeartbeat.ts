/**
 * jobHeartbeat.ts — "no silent failures" (human Phase 3, 2026-10-27).
 *
 * Every scheduled job writes a heartbeat with start, finish and status; an
 * independent watchdog OUTSIDE bot.ts and the daemon (a scheduled Claude
 * routine) polls the read-only `heartbeats` diag probe and alerts when any
 * job is missing, late or errored. This module is the server side of that:
 *
 *   - beat(job, "start") / beat(job, "finish", status, detail) record runs,
 *     persisted to ONE small JSON on the volume (same DATA_DIR convention as
 *     crashSafeRefresh.ts / portDwellCapture.ts), written atomically
 *     (tmp + rename) and bounded (last MAX_RUNS_PER_JOB runs per job,
 *     MAX_JOBS jobs, detail capped).
 *   - JOB_REGISTRY names every EXPECTED job with its cadence, grace and
 *     active window — what "late" means for that job.
 *   - evaluate(now, beats, registry, calendar) is PURE: per job
 *     ok | late | missing | errored | not_due, plus last start/finish/status.
 *
 * Why the registry is not inferred from the beats: a job that never runs
 * never beats, so a watchdog that only reads beats cannot see the one
 * failure that matters most (the 2026-10-27 audit, D2: the 4am daily reset,
 * retrain and backup were unreachable since inception and nothing said so).
 *
 * A recording failure must never break the job it observes: beat() never
 * throws.
 */
import fs from "node:fs";
import path from "node:path";
import { tier2Disabled, tier3Disabled } from "./bisectionFlags";
import { swimMissingEnv } from "./swimConnector";

export type BeatPhase = "start" | "finish";
export type BeatStatus = "ok" | "error" | "skipped";
export type JobVerdict = "ok" | "late" | "missing" | "errored" | "not_due";

export const MAX_RUNS_PER_JOB = 12;
export const MAX_JOBS = 64;
export const MAX_DETAIL_CHARS = 200;
export const HEARTBEAT_FILENAME = "voltrade_job_heartbeats.json";

export interface JobRun {
  startedAt: number;
  finishedAt?: number;
  status?: BeatStatus;
  detail?: string;
  /** an error noted mid-run by a step that swallows its own exception */
  notedError?: string;
}

export interface HeartbeatFile {
  version: 1;
  savedAt?: string;
  jobs: Record<string, JobRun[]>;
}

// ── registry ────────────────────────────────────────────────────────────────

export type JobWindow =
  | { kind: "always" }
  /** NYSE regular session on trading days: 9:30 ET to 16:00 (13:00 half days) */
  | { kind: "market_hours" }
  /** an ET wall-clock range every day; endMin < startMin wraps midnight */
  | { kind: "et_range"; startMin: number; endMin: number };

export interface IntervalJobSpec {
  id: string;
  label: string;
  /** where its beat() calls live (pinned by jobHeartbeat.test.ts) */
  source: string;
  kind: "interval";
  window: JobWindow;
  /** the longest gap the scheduler itself leaves between run starts */
  cadenceMs: number;
  /** tolerance on top of the cadence before the job reads "late" */
  graceMs: number;
  /** a run open longer than this reads "late" (stuck) */
  maxRunMs: number;
  enabledWhen?: (env: Record<string, string | undefined>) => boolean;
  disabledReason?: string;
}

export interface DailyJobSpec {
  id: string;
  label: string;
  source: string;
  kind: "daily";
  tz: "UTC" | "America/New_York";
  /** minutes after local midnight the job becomes due */
  dueMin: number;
  /** due + grace = the deadline; no run since `due` by then = late */
  graceMs: number;
  maxRunMs: number;
  tradingDaysOnly: boolean;
  enabledWhen?: (env: Record<string, string | undefined>) => boolean;
  disabledReason?: string;
}

export type JobSpec = IntervalJobSpec | DailyJobSpec;

const SEC = 1000;
const MIN = 60 * SEC;
const HOUR = 60 * MIN;

/** Boot warm-up: right after a restart a job that has not had its first
 *  tick yet is not late. Capped so a long-cadence job (ml_retrain, 24h)
 *  cannot hide a miss behind frequent deploys. */
export const BOOT_WARMUP_CAP_MS = 30 * MIN;

/**
 * EVERY scheduled job the trading process runs. Cadences are read from the
 * code that schedules them (bot.ts / optionsChainArchive.ts) — change the
 * scheduler, change this table; jobHeartbeat.test.ts pins that every id here
 * has start AND finish beats in its source file.
 */
export const JOB_REGISTRY: readonly JobSpec[] = [
  {
    // bot.ts TIER 1 setInterval(45000). Outside market hours / killed /
    // inactive the tick still beats "skipped", so the timer itself is seen.
    id: "tier1_reflex", label: "Tier 1 reflex (stale orders, position sync, morning queue)",
    source: "server/bot.ts", kind: "interval", window: { kind: "market_hours" },
    cadenceMs: 45 * SEC, graceMs: 3 * MIN, maxRunMs: 5 * MIN,
  },
  {
    // bot.ts scheduleTier2: adaptive 1-15 min inside clock-open || 04:00-20:00
    // ET (every day — the gate does not check the weekday); max interval in
    // that window is 15 min (16-20 ET), failure back-off caps at 10 min.
    // Grace covers a 300s daemon scan + trade execution.
    id: "tier2_scan", label: "Tier 2 scan (adaptive 1-15 min)",
    source: "server/bot.ts", kind: "interval", window: { kind: "et_range", startMin: 4 * 60, endMin: 20 * 60 },
    cadenceMs: 15 * MIN, graceMs: 20 * MIN, maxRunMs: 20 * MIN,
    enabledWhen: (env) => !tier2Disabled(env), disabledReason: "VOLTRADE_DISABLE_TIER2=1 (bisection flag)",
  },
  {
    // bot.ts TIER 3 setInterval(3600000) + the startup run 30s after boot.
    id: "tier3_strategic", label: "Tier 3 strategic (hourly: retrain check, manipulation, diagnostics, COT, Form 4, port dwell)",
    source: "server/bot.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: HOUR, graceMs: 15 * MIN, maxRunMs: 45 * MIN,
    enabledWhen: (env) => !tier3Disabled(env), disabledReason: "VOLTRADE_DISABLE_TIER3=1 (bisection flag)",
  },
  {
    // ml_retrain_safe.py, run from Tier 3 when the model file is >24h old
    // (so roughly every 25h) — a retrain start more than 30h apart means the
    // retrain path stopped running.
    id: "ml_retrain", label: "ML retrain (model older than 24h)",
    source: "server/bot.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 24 * HOUR, graceMs: 6 * HOUR, maxRunMs: 20 * MIN,
    enabledWhen: (env) => !tier3Disabled(env), disabledReason: "VOLTRADE_DISABLE_TIER3=1 (the retrain runs from Tier 3)",
  },
  {
    // bot.ts setInterval(60000) around syncMonitoredPositions().
    id: "position_sync", label: "Position monitor sync (60s)",
    source: "server/bot.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 60 * SEC, graceMs: 3 * MIN, maxRunMs: 5 * MIN,
  },
  {
    // bot.ts checkShadowBackfill: 5-min poll, works in UTC hour 22 only,
    // retried each poll until it succeeds -> deadline 23:00 UTC.
    id: "shadow_backfill", label: "Shadow outcome backfill (22:00 UTC)",
    source: "server/bot.ts", kind: "daily", tz: "UTC", dueMin: 22 * 60,
    graceMs: 60 * MIN, maxRunMs: 5 * MIN, tradingDaysOnly: false,
  },
  {
    // bot.ts checkShadowBackfill's second slot (same hour, its own flag).
    id: "lookup_ledger_backfill", label: "Look-up ledger outcome backfill (22:00 UTC)",
    source: "server/bot.ts", kind: "daily", tz: "UTC", dueMin: 22 * 60,
    graceMs: 60 * MIN, maxRunMs: 5 * MIN, tradingDaysOnly: false,
  },
  {
    // bot.ts checkShadowBackfill's third slot (same hour, its own flag): the
    // ticker dossier's calibration ledger scorer (dossier_ranges.score_ledger).
    id: "dossier_ledger_score", label: "Ticker dossier range/plan ledger scorer (22:00 UTC)",
    source: "server/bot.ts", kind: "daily", tz: "UTC", dueMin: 22 * 60,
    graceMs: 60 * MIN, maxRunMs: 5 * MIN, tradingDaysOnly: false,
  },
  {
    // bot.ts checkShadowBackfill's fourth slot (same hour, its own flag): the
    // instrument counterfactual's outcome job (instrument_counterfactual.backfill,
    // 2026-11-06) — the passed-over instrument priced at +1/+5/+20 trading days.
    id: "instrument_cf_backfill", label: "Instrument counterfactual outcome backfill (22:00 UTC)",
    source: "server/bot.ts", kind: "daily", tz: "UTC", dueMin: 22 * 60,
    graceMs: 60 * MIN, maxRunMs: 5 * MIN, tradingDaysOnly: false,
  },
  {
    // bot.ts checkShadowBackfillExitAligned: 5-min poll, UTC hour 22 (after
    // the old ruler succeeds) or 23, max 3 attempts a night.
    id: "shadow_backfill_exit_aligned", label: "Exit-aligned shadow backfill (22-23 UTC)",
    source: "server/bot.ts", kind: "daily", tz: "UTC", dueMin: 22 * 60,
    graceMs: 105 * MIN, maxRunMs: 5 * MIN, tradingDaysOnly: false,
  },
  {
    // optionsChainArchive.ts bootChainArchive: hourly tick, runs once per
    // trading day after 16:15 ET, retries the same day until it claims it.
    id: "options_chain_archive", label: "Options chain archive (trading days, after 16:15 ET)",
    source: "server/optionsChainArchive.ts", kind: "daily", tz: "America/New_York", dueMin: 16 * 60 + 15,
    graceMs: 135 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: true,
    enabledWhen: (env) => Boolean(env.ALPACA_KEY && env.ALPACA_SECRET),
    disabledReason: "ALPACA_KEY/ALPACA_SECRET unset (bootChainArchive no-ops)",
  },
  {
    // optionsOiArchive.ts bootOiArchive: same post-close window as the chain
    // archive; Alpaca /v2/options/contracts open interest for SPY/QQQ/IWM.
    id: "options_oi_archive", label: "Options open-interest archive (trading days, after 16:30 ET)",
    source: "server/optionsOiArchive.ts", kind: "daily", tz: "America/New_York", dueMin: 16 * 60 + 30,
    graceMs: 135 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: true,
    enabledWhen: (env) => Boolean(env.ALPACA_KEY && env.ALPACA_SECRET),
    disabledReason: "ALPACA_KEY/ALPACA_SECRET unset (bootOiArchive no-ops)",
  },
  {
    // optionsPaperLog.ts bootPaperLog: once per trading day, after the chain
    // archive publishes (or after its window closes); places no orders.
    id: "options_paper_log", label: "Options log-only test, no orders (trading days, after 16:30 ET)",
    source: "server/optionsPaperLog.ts", kind: "daily", tz: "America/New_York", dueMin: 16 * 60 + 30,
    graceMs: 180 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: true,
    enabledWhen: (env) => Boolean(env.ALPACA_KEY && env.ALPACA_SECRET && env.FINNHUB_KEY) &&
      !["off", "0", "false", "no"].includes(String(env.VOLTRADE_OPTIONS_PAPER_LOG || "").trim().toLowerCase()),
    disabledReason: "VOLTRADE_OPTIONS_PAPER_LOG=off, or an Alpaca / Finnhub key is unset (bootPaperLog no-ops)",
  },
  // (overnight_research — the 20:00-04:00 ET overnight research engine — was
  // removed 2026-11-06 with the engine: it never ran, so this entry read
  // "missing" every night; rule call "overnight research window off".)
  {
    // bot.ts runDailyMaintenance (the old runOvernightResearch 4am branch):
    // daily state reset + daily ML retrain + nightly backup.
    id: "daily_reset", label: "Daily reset + 4am retrain + nightly backup (04:00 ET)",
    source: "server/bot.ts", kind: "daily", tz: "America/New_York", dueMin: 4 * 60,
    graceMs: 2 * HOUR, maxRunMs: 30 * MIN, tradingDaysOnly: false,
  },
  {
    // bot.ts daemon liveness probe: pythonRpc("health") every 5 min.
    id: "daemon_liveness", label: "Python daemon liveness (health RPC, 5 min)",
    source: "server/bot.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 5 * MIN, graceMs: 5 * MIN, maxRunMs: 2 * MIN,
    enabledWhen: (env) => env.VOLTRADE_DAEMON_ENABLED !== "false",
    disabledReason: "VOLTRADE_DAEMON_ENABLED=false",
  },
  {
    // pricePanel.ts bootPricePanel: 15-min tick, works 20:15-04:00 ET only
    // (dueMin = the window start). A session runs until the build completes
    // or the window closes; afterwards one "skipped" beat per night while the
    // build is fresh (< 30 days). Disk-floor / window pauses beat "skipped",
    // API failures "error"; one attempt per night.
    id: "price_panel_build", label: "Price panel build (2016+ daily bars incl. delisted, 20:15-04:00 ET)",
    source: "server/pricePanel.ts", kind: "daily", tz: "America/New_York", dueMin: 20 * 60 + 15,
    graceMs: 45 * MIN, maxRunMs: 8 * HOUR, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_PRICE_PANEL;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return (v === "1" || v === "true" || v === "on" || v === "yes") && Boolean(env.ALPACA_KEY && env.ALPACA_SECRET);
    },
    disabledReason: "VOLTRADE_PRICE_PANEL off or ALPACA_KEY/ALPACA_SECRET unset",
  },
  {
    // walkforward.ts bootWalkforward: 30-min tick, acts Sat/Sun 06:00-16:00 ET
    // once per ISO week — a run (walkforward.py, up to 3 h) or, with no
    // complete panel / a fresh result, one "skipped" beat. Either way a start
    // lands every ~7 days; the 2-day grace covers a Saturday deploy gap.
    id: "walkforward_weekly", label: "Long-term walk-forward of the stock score (weekly, Sat/Sun 06:00-16:00 ET)",
    source: "server/walkforward.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 4 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_WALKFORWARD;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_WALKFORWARD off",
  },
  {
    // edgeP2.ts bootEdgeP2: 30-min tick, acts Sunday 10:00-16:00 ET once per ISO
    // week — a run (edge_p2_insider.py, up to 3 h) or one "skipped" beat (no
    // panel / low disk / fresh result). A start lands every ~7 days.
    id: "edge_p2_weekly", label: "Opportunistic-insider gate-2 test, pre-registration P2 (weekly, Sun 10:00-16:00 ET)",
    source: "server/edgeP2.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 4 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_EDGE_P2;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_EDGE_P2 off",
  },
  {
    // lazyPrices.ts bootLazyPrices: 30-min tick, acts Sunday 16:00-18:00 ET once
    // per ISO week — a run (lazy_prices_run.py, up to 2 h) or one "skipped" beat
    // (no panel / no backfill rows yet / low disk / fresh result).
    id: "lazy_prices_weekly", label: "Lazy Prices 10-K similarity gate-2 test (weekly, Sun 16:00-18:00 ET)",
    source: "server/lazyPrices.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 3 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_LAZY_PRICES;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_LAZY_PRICES off",
  },
  {
    // earningsQoq.ts bootEarningsQoq: 30-min tick, acts Sunday 18:00-19:00 ET
    // once per ISO week — a run (earnings_language_qoq_gate2.py, 75-min
    // budget: the pre-registered 8-K QoQ language-delta gate 2 over the volume's
    // earnings8k archive) or one "skipped" beat (low disk / fresh result).
    id: "earnings_qoq_weekly", label: "8-K earnings-language QoQ delta gate-2 test (weekly, Sun 18:00-19:00 ET)",
    source: "server/earningsQoq.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 2 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_EARNINGS_QOQ;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_EARNINGS_QOQ off",
  },
  {
    // edgarForm4Completeness.ts bootForm4Completeness: 30-min tick, one pass per
    // ET night inside 02:00-06:00 — EDGAR's daily form index (types 4, 4/A)
    // minus what the Form 4 archive holds is fetched and appended. Up to 2,500
    // filings at 400 ms spacing (about 35 min); a quiet night is seconds. The
    // same run then refills older weekdays back to the archive's first day,
    // up to 3,000 filings (about 31 min more) until every day is settled.
    id: "form4_completeness_nightly", label: "Form 4 archive completeness pass (EDGAR daily form index, 02:00-06:00 ET)",
    source: "server/edgarForm4Completeness.ts", kind: "daily", tz: "America/New_York", dueMin: 2 * 60,
    graceMs: 90 * MIN, maxRunMs: 2 * HOUR, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_FORM4_COMPLETENESS;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_FORM4_COMPLETENESS off",
  },
  {
    // faaTfrList.ts bootFaaTfrList: first pass 90 s after boot, then every
    // 30 min, day and night: the FAA's public list of flight restrictions
    // (one request) and the detail file of each listed notice not yet read
    // (about 50 on a first boot at 1.5 s spacing, two to four a day after).
    id: "faa_tfr_list", label: "FAA flight-restriction list read (tfr.faa.gov, every 30 min)",
    source: "server/faaTfrList.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 30 * MIN, graceMs: 20 * MIN, maxRunMs: 10 * MIN,
    enabledWhen: (env) => {
      const v = String(env.VOLTRADE_FAA_TFR_LIST ?? "").trim().toLowerCase();
      return !(v === "off" || v === "0" || v === "false" || v === "no") && swimMissingEnv("SWIM_NOTAM", env as NodeJS.ProcessEnv).length === 0;
    },
    disabledReason: "VOLTRADE_FAA_TFR_LIST off, or the FAA notice feed is not configured",
  },
  {
    // chokepointTransits.ts bootChokepointTransits: first pass 3 min after
    // boot, then every 10 min, day and night: up to 6 closed vessel hours
    // per pass counted against the six S-23 strait gate lines (a 30-day
    // backfill on first boot, then one or two hours a pass).
    id: "chokepoint_transits", label: "Strait gate-line crossings from the vessel archive (every 10 min)",
    source: "server/chokepointTransits.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 10 * MIN, graceMs: 20 * MIN, maxRunMs: 15 * MIN,
    enabledWhen: (env) => {
      const v = String(env.VOLTRADE_CHOKEPOINTS ?? "").trim().toLowerCase();
      return !(v === "off" || v === "0" || v === "false" || v === "no");
    },
    disabledReason: "VOLTRADE_CHOKEPOINTS off",
  },
  {
    // disruptionEvents.ts bootDisruptionEvents: first pass 4 min after boot,
    // then every 10 min: up to 6 closed aircraft hours a pass (1 during the
    // US session) summarized into 2-degree GPS integrity cell counts for the
    // disruption rules' baselines (a 16-day backfill on first boot).
    id: "gnss_cells_hourly", label: "Hourly GPS integrity cell counts for the disruption rules (every 10 min)",
    source: "server/disruptionEvents.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 10 * MIN, graceMs: 20 * MIN, maxRunMs: 15 * MIN,
    enabledWhen: (env) => {
      const v = String(env.VOLTRADE_DISRUPTIONS ?? "").trim().toLowerCase();
      return !(v === "off" || v === "0" || v === "false" || v === "no");
    },
    disabledReason: "VOLTRADE_DISRUPTIONS off",
  },
  {
    // firesCompleteness.ts bootFiresCompleteness: first tick 2 min after boot,
    // then every 30 min; one pass per UTC day from 06:00 UTC (the day is kept
    // in the job's ledger, so a restart does not run it again). Asks NASA
    // FIRMS for yesterday by date and for up to 20 days that have no day file.
    id: "fires_completeness_daily", label: "Fire-detection archive completeness pass (NASA FIRMS dated request, from 06:00 UTC)",
    source: "server/firesCompleteness.ts", kind: "daily", tz: "UTC", dueMin: 6 * 60,
    graceMs: 90 * MIN, maxRunMs: 1 * HOUR, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_FIRES_COMPLETENESS;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return (v === "1" || v === "true" || v === "on" || v === "yes") && Boolean(env.NASA_FIRMS_MAP_KEY || env.FIRMS_MAP_KEY);
    },
    disabledReason: "VOLTRADE_FIRES_COMPLETENESS off, or no FIRMS key",
  },
  {
    // edgar13fCompleteness.ts boot13FCompleteness: 30-min tick, one pass per ET
    // morning inside 06:00-09:00 — EDGAR's daily form index (types 13F-HR,
    // 13F-HR/A) minus what the 13F archive holds is fetched and appended, for
    // every weekday back to the archive's first day that the ledger has not
    // settled. Up to 600 filings at 400 ms spacing (about 8 min); a quiet
    // night is one index read.
    id: "filings13f_completeness_nightly", label: "13F archive completeness pass (EDGAR daily form index, 06:00-09:00 ET)",
    source: "server/edgar13fCompleteness.ts", kind: "daily", tz: "America/New_York", dueMin: 6 * 60,
    graceMs: 90 * MIN, maxRunMs: 2 * HOUR, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_13F_COMPLETENESS;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_13F_COMPLETENESS off",
  },
  {
    // xbrlFrames.ts bootXbrlFrames: 20-min tick, one read per ET night inside
    // 02:00-05:00 of SEC's XBRL frames (about 100 requests, under a minute),
    // recording first sightings and revisions. A night interrupted by a
    // restart is tried once more inside the window.
    id: "xbrl_frames_nightly", label: "Company fundamentals record (SEC XBRL frames, 02:00-05:00 ET)",
    source: "server/xbrlFrames.ts", kind: "daily", tz: "America/New_York", dueMin: 2 * 60,
    graceMs: 90 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_XBRL_FRAMES;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_XBRL_FRAMES off",
  },
  {
    // filings13fClusters.ts bootFilings13fClusters: 20-min tick, one run per ET
    // day started inside 05:00-06:00 (filings13f_clusters.py over the volume's
    // 13F archive, seconds): the list of securities several focused managers
    // newly reported in a quarter. No price is read. A day whose run finished
    // before a restart is not run again (last_run.json).
    id: "filings13f_clusters_nightly", label: "13F new-position clusters (nightly, 05:00-06:00 ET)",
    source: "server/filings13fClusters.ts", kind: "daily", tz: "America/New_York", dueMin: 5 * 60,
    graceMs: 90 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_13F_CLUSTERS;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_13F_CLUSTERS off",
  },
  {
    // snapshotRefresh.ts bootSnapshotRefresh: 20-min tick, one run per ET day
    // started inside 01:00-03:00 (snapshot_refresh_job.py: the EIA weekly, CPC
    // degree-day, STB rail and JODI snapshots fetched and written to the volume
    // when the served copy is over 20 h old; about 20 s). "error" when any
    // source could not be fetched or its file was refused: the detail names it.
    // A day whose run finished before a restart is not run again (last_run.json).
    id: "snapshot_refresh_nightly", label: "Bundled snapshots refresh: EIA weekly, CPC degree days, STB rail, JODI (nightly, 01:00-03:00 ET)",
    source: "server/snapshotRefresh.ts", kind: "daily", tz: "America/New_York", dueMin: 1 * 60,
    graceMs: 150 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_SNAPSHOT_REFRESH;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_SNAPSHOT_REFRESH off",
  },
  {
    // gtrendsArchive.ts bootGtrendsArchive (2026-12-19): 20-min tick, one run
    // per ET day started inside 21:00-23:00 (gtrends_archive_job.py: 20 Google
    // Trends pulls 5 s apart, stops at the first 429, ~2 min). "error" when
    // fewer than 16/20 terms came back: that night failed the gate-1 access
    // bar. A day whose run finished before a restart is not run again.
    id: "gtrends_archive_nightly", label: "Google Trends archive, 20 consumer brands (nightly, 21:00-23:00 ET)",
    source: "server/gtrendsArchive.ts", kind: "daily", tz: "America/New_York", dueMin: 21 * 60,
    graceMs: 150 * MIN, maxRunMs: 15 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_GTRENDS_ARCHIVE;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_GTRENDS_ARCHIVE off",
  },
  {
    // skyNight.ts bootSkyNight (2026-12-28), OFF unless SKY_NIGHT=1: 10-min
    // tick, one night's run inside 00:10-03:00 ET, one process a day made: up to
    // six while the last 30 days fill in, then one (about 5 min). It waits while a bot job runs or memory is short, and beats "skipped"
    // when the night closes on it. The detail names the day and what is stored.
    id: "sky_day_nightly", label: "Recorded sky: yesterday's planes, one file a day (nightly, 00:10-03:00 ET)",
    source: "server/skyNight.ts", kind: "daily", tz: "America/New_York", dueMin: 10,
    graceMs: 200 * MIN, maxRunMs: 200 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => (env.SKY_NIGHT ?? "").trim() === "1",
    disabledReason: "SKY_NIGHT not set to 1",
  },
  {
    // nasrRefresh.ts bootNasrRefresh (2026-12-06): 20-min tick, one run per ET
    // day inside 00:00-01:00 ET; builds the FAA NASR cycle in effect and the
    // next one (nasr_refresh_job.py). The detail names each cycle's state.
    id: "nasr_refresh_nightly", label: "FAA NASR cycle refresh: fixes, airways, ATC frequencies (nightly, 00:00-01:00 ET)",
    source: "server/nasrRefresh.ts", kind: "daily", tz: "America/New_York", dueMin: 0,
    graceMs: 90 * MIN, maxRunMs: 20 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_NASR_REFRESH;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_NASR_REFRESH off",
  },
  {
    // procCycleRollover.ts (2026-12-09 replay): 5-min tick; staging the next
    // AIRAC cycle's d-TPP + CIFP and the R2 plate pre-warm run only inside
    // 00:00-04:00 ET, and the first tick of each night beats once. The detail
    // names the staging, the pre-warm and any shrink-guard refusal.
    id: "plate_rollover_nightly", label: "FAA d-TPP plates + CIFP: next-cycle staging and plate pre-warm (nightly, 00:00-04:00 ET)",
    source: "server/procCycleRollover.ts", kind: "daily", tz: "America/New_York", dueMin: 0,
    graceMs: 90 * MIN, maxRunMs: 30 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_PLATE_ROLLOVER;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_PLATE_ROLLOVER off",
  },
  {
    // dtccTrsPanel.ts bootDtccTrsPanel: 20-min tick, acts 20:00-04:00 ET only
    // (the hours with no Tier-2 scan). One run per night
    // (dtcc_trs_panel_job.py: the vendor's newest dated equity-swap file folded
    // to one row per US underlier, then the event list); while old vendor days
    // are owed a run starts every tick in that window. "error" when a day
    // could not be read or the event list could not be written.
    id: "dtcc_trs_panel_daily", label: "DTCC equity-swap event panel for the registered gate-2 test (nightly from 20:00 ET; catch-up runs until 04:00 ET)",
    source: "server/dtccTrsPanel.ts", kind: "daily", tz: "America/New_York", dueMin: 20 * 60,
    graceMs: 4 * HOUR, maxRunMs: 25 * MIN, tradingDaysOnly: false,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_DTCC_TRS_PANEL;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_DTCC_TRS_PANEL off",
  },
  {
    // dtccTrsGate2.ts bootDtccTrsGate2: 10-min tick, acts Sunday 18:00-19:15 ET
    // once per ISO week — a run (dtcc_trs_gate2.py, 40-min budget: the
    // pre-registered gate-2 test of the DTCC equity-swap root over the event
    // panel and the price panel) or one "skipped" beat (a verdict of record,
    // no price panel, low disk). A run that ends before a statistic beats
    // "skipped" with the reason and spends no look.
    id: "dtcc_trs_gate2_weekly", label: "DTCC equity-swap gate-2 test, pre-registered 2026-11-25 (weekly, Sun 18:00-19:15 ET, until its verdict)",
    source: "server/dtccTrsGate2.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 1 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_DTCC_TRS_GATE2;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_DTCC_TRS_GATE2 off",
  },
  {
    // githubGate2.ts bootGithubGate2: 30-min tick, acts Sunday 19:00-20:00 ET
    // once per ISO week — an in-process run (the pre-registered gate-2 test of
    // github_org_engineering_momentum: archive weeks + Alpaca daily bars,
    // seconds long, 15-min budget) or one "skipped" beat (low disk / fresh
    // result / no Alpaca keys). A Sunday attempt that errored with no result
    // may repeat Mon/Tue 19:00-20:00 ET, once per day (gateCatchup.ts).
    id: "github_gate2_weekly", label: "GitHub org engineering-momentum gate-2 test (weekly, Sun 19:00-20:00 ET)",
    source: "server/githubGate2.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 30 * MIN,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_GITHUB_GATE2;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_GITHUB_GATE2 off",
  },
  {
    // lazyPricesBackfill.ts bootLazyPricesBackfill: 30-min tick (the first 2 min after
    // boot, so a short-lived container still starts the night), acts every night
    // from 21:00 ET, once per night PER PROCESS (a redeploy re-attempts) — a run
    // (lazy_prices_backfill.py, <= 3.5 h budget clamped to end by 03:30 ET, kill
    // +30 min: the gate-2 INPUT rows accumulating on the volume) or one "skipped"
    // beat (low disk). A start lands every ~24 h; after a late restart up to ~30 h.
    id: "lazy_prices_backfill_nightly", label: "Lazy Prices 10-K similarity rows backfill (nightly, 21:00-03:10 ET start, ends by 03:30 ET)",
    source: "server/lazyPricesBackfill.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 24 * HOUR, graceMs: 6 * HOUR, maxRunMs: 5 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_LAZY_PRICES_BACKFILL;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_LAZY_PRICES_BACKFILL off",
  },
  {
    // eventStudy.ts bootEventStudy: 30-min tick, acts Saturday 07:00-15:00 ET
    // once per ISO week — a run (event_reaction_panel.py, up to 5 h) or one
    // "skipped" beat (no panel / low disk / fresh result). A tick that finds
    // another panel reader running waits without a beat, so the 2-day grace
    // also covers a Saturday spent waiting.
    id: "event_study_weekly", label: "Pre-registered event-reaction study on the delisting-inclusive panel (weekly, Sat 07:00-15:00 ET)",
    source: "server/eventStudy.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 6 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_EVENT_STUDY;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_EVENT_STUDY off",
  },
  {
    // imageryWeekly.ts bootImageryWeekly (Map Master Prompt Part 18, 2026-12-16):
    // 30-min tick, acts Saturday 16:00-22:00 ET once per ISO week (read from
    // last_run.json, written at a run's end, so a cut run retries) — Sentinel-2
    // capture dates per watched site, the GIBS polar bake date, and the
    // tower-detector retrain asked of the cost-cap gate (skipped without a key).
    id: "imagery_weekly", label: "Imagery refresh + GRID VISION retrain attempt (weekly, Sat 16:00-22:00 ET)",
    source: "server/imageryWeekly.ts", kind: "interval", window: { kind: "always" },
    cadenceMs: 7 * 24 * HOUR, graceMs: 2 * 24 * HOUR, maxRunMs: 1 * HOUR,
    enabledWhen: (env) => {
      const raw = env.VOLTRADE_IMAGERY_WEEKLY;
      const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
      return v === "1" || v === "true" || v === "on" || v === "yes";
    },
    disabledReason: "VOLTRADE_IMAGERY_WEEKLY off",
  },
];

// ── calendar ────────────────────────────────────────────────────────────────

/** ET dates (YYYY-MM-DD). Built by the caller from market_calendar.py via
 *  optionsChainArchive's marketHolidays()/marketHalfDays() — the frozen
 *  Python file stays the one holiday source. */
export interface MarketCalendar {
  holidays: ReadonlySet<string>;
  halfDays: ReadonlySet<string>;
}

const PARTS_FMT = new Map<string, Intl.DateTimeFormat>();
function fmt(tz: string): Intl.DateTimeFormat {
  let f = PARTS_FMT.get(tz);
  if (!f) {
    f = new Intl.DateTimeFormat("en-US", {
      timeZone: tz, hourCycle: "h23", weekday: "short",
      year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
    });
    PARTS_FMT.set(tz, f);
  }
  return f;
}

interface ZonedParts { date: string; weekday: string; minutes: number; y: number; mo: number; d: number; h: number; mi: number; s: number }

export function zonedParts(ms: number, tz: string): ZonedParts {
  const parts = fmt(tz).formatToParts(ms);
  const get = (t: string) => parts.find((p) => p.type === t)?.value || "";
  const y = +get("year"), mo = +get("month"), d = +get("day");
  const h = +get("hour") % 24, mi = +get("minute"), s = +get("second");
  return {
    date: `${get("year")}-${get("month")}-${get("day")}`,
    weekday: get("weekday"), minutes: h * 60 + mi, y, mo, d, h, mi, s,
  };
}

/** The epoch ms of `minutes` after local midnight of `date` (YYYY-MM-DD) in tz. */
export function zonedInstant(date: string, minutes: number, tz: string): number {
  const [y, mo, d] = date.split("-").map(Number);
  const naive = Date.UTC(y, mo - 1, d, 0, 0) + minutes * MIN;
  let guess = naive;
  for (let i = 0; i < 2; i++) {
    const p = zonedParts(guess, tz);
    const asUtc = Date.UTC(p.y, p.mo - 1, p.d, p.h, p.mi, p.s);
    guess = naive - (asUtc - guess);
  }
  return guess;
}

function shiftDate(date: string, days: number): string {
  const [y, mo, d] = date.split("-").map(Number);
  return new Date(Date.UTC(y, mo - 1, d + days)).toISOString().slice(0, 10);
}

export function isTradingDay(etDate: string, cal: MarketCalendar): boolean {
  const [y, mo, d] = etDate.split("-").map(Number);
  const dow = new Date(Date.UTC(y, mo - 1, d)).getUTCDay();
  return dow !== 0 && dow !== 6 && !cal.holidays.has(etDate);
}

const ET = "America/New_York";
const OPEN_MIN = 9 * 60 + 30;
const CLOSE_MIN = 16 * 60;
const HALF_CLOSE_MIN = 13 * 60;

/** Is `window` active at nowMs, and when did the current active stretch open? */
export function windowState(window: JobWindow, nowMs: number, cal: MarketCalendar): { active: boolean; openedAt: number; why: string } {
  if (window.kind === "always") return { active: true, openedAt: -Infinity, why: "always" };
  const p = zonedParts(nowMs, ET);
  if (window.kind === "market_hours") {
    if (!isTradingDay(p.date, cal)) return { active: false, openedAt: NaN, why: `${p.date} is not a trading day` };
    const close = cal.halfDays.has(p.date) ? HALF_CLOSE_MIN : CLOSE_MIN;
    if (p.minutes < OPEN_MIN || p.minutes >= close) {
      return { active: false, openedAt: NaN, why: `outside market hours (09:30-${close === CLOSE_MIN ? "16:00" : "13:00"} ET)` };
    }
    return { active: true, openedAt: zonedInstant(p.date, OPEN_MIN, ET), why: "market hours" };
  }
  const { startMin, endMin } = window;
  const label = `${hhmm(startMin)}-${hhmm(endMin)} ET`;
  if (startMin <= endMin) {
    const active = p.minutes >= startMin && p.minutes < endMin;
    return { active, openedAt: active ? zonedInstant(p.date, startMin, ET) : NaN, why: active ? label : `outside ${label}` };
  }
  // wraps midnight (e.g. 20:00-04:00)
  if (p.minutes >= startMin) return { active: true, openedAt: zonedInstant(p.date, startMin, ET), why: label };
  if (p.minutes < endMin) return { active: true, openedAt: zonedInstant(shiftDate(p.date, -1), startMin, ET), why: label };
  return { active: false, openedAt: NaN, why: `outside ${label}` };
}

function hhmm(min: number): string {
  return `${String(Math.floor(min / 60)).padStart(2, "0")}:${String(min % 60).padStart(2, "0")}`;
}

// ── evaluate (pure) ─────────────────────────────────────────────────────────

export interface JobEvaluation {
  job: string;
  label: string;
  status: JobVerdict;
  reason: string;
  schedule: string;
  lastStartAt: string | null;
  lastFinishAt: string | null;
  lastStatus: BeatStatus | "running" | null;
  lastDetail: string | null;
  /** seconds since the last run started (null = never) */
  ageSec: number | null;
  running: boolean;
  /** error runs among the stored history (last MAX_RUNS_PER_JOB) */
  recentErrors: number;
}

export interface EvaluateContext {
  calendar: MarketCalendar;
  /** process boot time; jobs get a capped warm-up after a restart */
  bootAtMs?: number;
  env?: Record<string, string | undefined>;
}

function iso(ms: number | undefined): string | null {
  return typeof ms === "number" && Number.isFinite(ms) ? new Date(ms).toISOString() : null;
}

function scheduleText(spec: JobSpec): string {
  if (spec.kind === "daily") {
    return `daily${spec.tradingDaysOnly ? " (trading days)" : ""} due ${hhmm(spec.dueMin)} ${spec.tz === "UTC" ? "UTC" : "ET"}, grace ${Math.round(spec.graceMs / MIN)}m`;
  }
  const w = spec.window.kind === "always" ? "always" : spec.window.kind === "market_hours" ? "market hours" : `${hhmm(spec.window.startMin)}-${hhmm(spec.window.endMin)} ET`;
  return `every ${fmtDur(spec.cadenceMs)} (${w}), grace ${fmtDur(spec.graceMs)}`;
}

function fmtDur(ms: number): string {
  if (ms >= HOUR && ms % HOUR === 0) return `${ms / HOUR}h`;
  if (ms >= MIN && ms % MIN === 0) return `${ms / MIN}m`;
  return `${Math.round(ms / SEC)}s`;
}

export function evaluateJob(spec: JobSpec, runs: readonly JobRun[] | undefined, nowMs: number, ctx: EvaluateContext): JobEvaluation {
  const list = Array.isArray(runs) ? runs : [];
  const last = list.length > 0 ? list[list.length - 1] : undefined;
  const lastFinished = [...list].reverse().find((r) => typeof r.finishedAt === "number");
  const running = !!last && last.finishedAt === undefined;
  const base: JobEvaluation = {
    job: spec.id, label: spec.label, status: "ok", reason: "", schedule: scheduleText(spec),
    lastStartAt: iso(last?.startedAt), lastFinishAt: iso(lastFinished?.finishedAt),
    lastStatus: running ? "running" : (last?.status ?? null),
    lastDetail: (running ? last?.notedError : last?.detail) ?? null,
    ageSec: last ? Math.max(0, Math.round((nowMs - last.startedAt) / SEC)) : null,
    running, recentErrors: list.filter((r) => r.status === "error").length,
  };
  const out = (status: JobVerdict, reason: string): JobEvaluation => ({ ...base, status, reason });

  if (spec.enabledWhen && !spec.enabledWhen(ctx.env ?? {})) {
    return out("not_due", `disabled: ${spec.disabledReason ?? "not enabled in this environment"}`);
  }
  if (running && last && nowMs - last.startedAt > spec.maxRunMs) {
    return out("late", `run started ${fmtDur(nowMs - last.startedAt)} ago has not finished (max ${fmtDur(spec.maxRunMs)})`);
  }

  if (spec.kind === "daily") {
    const p = zonedParts(nowMs, spec.tz);
    if (spec.tradingDaysOnly) {
      const etDate = zonedParts(nowMs, ET).date;
      if (!isTradingDay(etDate, ctx.calendar)) return out("not_due", `${etDate} is not a trading day`);
    }
    const dueAt = zonedInstant(p.date, spec.dueMin, spec.tz);
    if (nowMs < dueAt) return out("not_due", `due ${iso(dueAt)}`);
    const sinceDue = list.filter((r) => r.startedAt >= dueAt);
    const latest = sinceDue[sinceDue.length - 1];
    if (latest) {
      if (latest.finishedAt === undefined) return out("ok", "running");
      if (latest.status === "error") return out("errored", `last run since ${iso(dueAt)} errored: ${latest.detail ?? "no detail"}`);
      return out("ok", `ran ${iso(latest.startedAt)} (${latest.status ?? "ok"})`);
    }
    const deadline = dueAt + spec.graceMs;
    if (nowMs <= deadline) return out("not_due", `due ${iso(dueAt)}, deadline ${iso(deadline)}`);
    return last
      ? out("late", `no run since ${iso(dueAt)} (deadline ${iso(deadline)} passed; last run ${iso(last.startedAt)})`)
      : out("missing", `never ran (deadline ${iso(deadline)} passed)`);
  }

  const w = windowState(spec.window, nowMs, ctx.calendar);
  if (!w.active) return out("not_due", w.why);
  const limit = spec.cadenceMs + spec.graceMs;
  const boot = typeof ctx.bootAtMs === "number" ? ctx.bootAtMs : -Infinity;
  const anchor = Math.max(last ? last.startedAt : boot, w.openedAt);
  if (nowMs - anchor > limit) {
    const warmup = Math.min(limit, BOOT_WARMUP_CAP_MS);
    if (nowMs - boot < warmup) return out("not_due", `warming up after boot (${fmtDur(nowMs - boot)} < ${fmtDur(warmup)})`);
    return last
      ? out("late", `last start ${fmtDur(nowMs - last.startedAt)} ago > ${fmtDur(limit)} (cadence + grace)`)
      : out("missing", `never ran; expected every ${fmtDur(spec.cadenceMs)}`);
  }
  if (lastFinished?.status === "error" && lastFinished === last) {
    return out("errored", `last run errored: ${lastFinished.detail ?? "no detail"}`);
  }
  return out("ok", last ? `last start ${fmtDur(nowMs - last.startedAt)} ago` : "within first cadence of its window");
}

export interface HeartbeatReport {
  evaluatedAt: string;
  verdict: "ok" | "degraded";
  failing: string[];
  counts: Record<JobVerdict, number>;
  jobs: JobEvaluation[];
  /** jobs that beat but are not in the registry (a scheduler nobody registered) */
  unregistered: string[];
}

export function evaluate(
  nowMs: number, beats: HeartbeatFile | null | undefined, registry: readonly JobSpec[], ctx: EvaluateContext,
): HeartbeatReport {
  const jobs = registry.map((spec) => evaluateJob(spec, beats?.jobs?.[spec.id], nowMs, ctx));
  const counts: Record<JobVerdict, number> = { ok: 0, late: 0, missing: 0, errored: 0, not_due: 0 };
  for (const j of jobs) counts[j.status] += 1;
  const failing = jobs.filter((j) => j.status === "late" || j.status === "missing" || j.status === "errored").map((j) => j.job);
  const known = new Set(registry.map((s) => s.id));
  return {
    evaluatedAt: new Date(nowMs).toISOString(),
    verdict: failing.length > 0 ? "degraded" : "ok",
    failing, counts, jobs,
    unregistered: Object.keys(beats?.jobs ?? {}).filter((k) => !known.has(k)),
  };
}

/** Closed-enum cause of an errored job — derived from the detail text but
 *  never echoing it, so the public /api/health block can say WHY a job
 *  errored without leaking free text (paths, stderr). */
export type JobErrorClass = "timeout" | "memory_budget" | "unparseable_output" | "nonzero_exit" | "interrupted" | "other";
export function classifyJobError(detail: string | null | undefined): JobErrorClass {
  const d = String(detail ?? "").toLowerCase();
  if (/exceeded the .*budget|timed? ?out|process group killed/.test(d)) return "timeout";
  if (/\brss\b.*budget|memorybudget|out of memory|\boom\b/.test(d)) return "memory_budget";
  if (/unparseable/.test(d)) return "unparseable_output";
  if (/interrupted|no finish beat/.test(d)) return "interrupted";
  if (/code=|signal=|exit/.test(d)) return "nonzero_exit";
  return "other";
}

/** The compact, unauthenticated-safe block for /api/health: names, counts
 *  and a closed-enum cause per errored job — no free-text detail (that
 *  stays behind the diag token). */
export function healthJobsBlock(r: HeartbeatReport): { status: "ok" | "degraded"; failing: string[]; counts: Record<JobVerdict, number>; error_class: Record<string, JobErrorClass>; gates_top_level_status: false } {
  const error_class: Record<string, JobErrorClass> = {};
  for (const j of r.jobs) if (j.status === "errored") error_class[j.job] = classifyJobError(j.lastDetail);
  return { status: r.verdict, failing: r.failing, counts: r.counts, error_class, gates_top_level_status: false };
}

/** One job as the public /data Pipeline health panel may show it. */
export interface PublicJob {
  id: string;
  label: string;
  status: JobVerdict;
  schedule: string;
  last_start_at: string | null;
  last_finish_at: string | null;
  last_status: BeatStatus | "running" | null;
  running: boolean;
  /** switched off on this server (an environment switch), so it is not expected to run */
  disabled: boolean;
  recent_errors: number;
  /** set only while the job's verdict is "errored" */
  error_class: JobErrorClass | null;
  /** what the last good run did, for the jobs in PUBLIC_RESULT; null otherwise */
  result: string | null;
}

/** The jobs whose finish line may be shown, each with the ONLY form it may
 *  have: fixed words, a date and numbers. Anything else is withheld. */
const PUBLIC_RESULT: Record<string, RegExp> = {
  options_chain_archive: /^\d{4}-\d\d-\d\d published: \d+ contracts, \d+ underlyings, \d+ failed$/,
  options_paper_log: /^\d{4}-\d\d-\d\d: \d+ opened, \d+ closed; (\d+ puts logged, \d+ open; tested rule \d+ of \d+ finished|test over on \d{4}-\d\d-\d\d: (not )?passed on \d+ puts, \d+ still open)$/,
};
function publicResult(j: { job: string; lastStatus: string | null; lastDetail: string | null }): string | null {
  return j.lastStatus === "ok" && j.lastDetail !== null && PUBLIC_RESULT[j.job]?.test(j.lastDetail) ? j.lastDetail : null;
}
export interface PublicJobsView {
  evaluated_at: string;
  verdict: "ok" | "degraded";
  counts: Record<JobVerdict, number>;
  jobs: PublicJob[];
}

/** Every registered job for an UNAUTHENTICATED reader (the /data Pipeline
 *  health panel, 2026-11-21): the registry's own label and schedule, the
 *  verdict, the last start and finish, and a closed-enum cause for an
 *  errored job. It never carries `reason` or free text: a failed run's
 *  detail can hold paths, stderr or the name of an environment switch, and
 *  those stay behind the diag token. `result` is the one exception: a good
 *  run's line that matches PUBLIC_RESULT whole. */
export function publicJobsView(r: HeartbeatReport): PublicJobsView {
  return {
    evaluated_at: r.evaluatedAt,
    verdict: r.verdict,
    counts: { ...r.counts },
    jobs: r.jobs.map((j) => ({
      id: j.job,
      label: j.label,
      status: j.status,
      schedule: j.schedule,
      last_start_at: j.lastStartAt,
      last_finish_at: j.lastFinishAt,
      last_status: j.lastStatus,
      running: j.running,
      disabled: j.status === "not_due" && j.reason.startsWith("disabled:"),
      recent_errors: j.recentErrors,
      error_class: j.status === "errored" ? classifyJobError(j.lastDetail) : null,
      result: publicResult(j),
    })),
  };
}

// ── pure transitions ────────────────────────────────────────────────────────

function clip(s: unknown): string | undefined {
  if (s === undefined || s === null) return undefined;
  const t = String(s).replace(/\s+/g, " ").trim();
  return t ? t.slice(0, MAX_DETAIL_CHARS) : undefined;
}

/** Apply one beat to a job's run list (returns a NEW list, bounded). */
export function applyBeat(runs: readonly JobRun[] | undefined, phase: BeatPhase, nowMs: number, status?: BeatStatus, detail?: unknown): JobRun[] {
  const list = (Array.isArray(runs) ? runs : []).map((r) => ({ ...r }));
  const open = list.length > 0 && list[list.length - 1].finishedAt === undefined ? list[list.length - 1] : undefined;
  if (phase === "start") {
    if (open) {
      open.finishedAt = nowMs;
      open.status = "error";
      open.detail = clip(open.notedError ?? "no finish beat before the next start");
      delete open.notedError;
    }
    list.push({ startedAt: nowMs });
  } else if (open) {
    const noted = open.notedError;
    open.finishedAt = nowMs;
    // a step that swallowed its exception still makes the run an error,
    // even a gated ("skipped") tick whose protective half failed
    open.status = noted ? "error" : (status ?? "ok");
    const d = clip(status === "error" ? (detail ?? noted) : (noted ?? detail));
    if (d) open.detail = d; else delete open.detail;
    delete open.notedError;
  } else {
    // a finish with no open run: a one-shot beat (e.g. a skipped tick)
    const d = clip(detail);
    list.push({ startedAt: nowMs, finishedAt: nowMs, status: status ?? "ok", ...(d ? { detail: d } : {}) });
  }
  return list.slice(-MAX_RUNS_PER_JOB);
}

/** Note an error inside an open run whose step swallows its own exception;
 *  the run's finish then records "error". No open run -> a one-shot error. */
export function applyNoteError(runs: readonly JobRun[] | undefined, nowMs: number, detail: unknown): JobRun[] {
  const list = (Array.isArray(runs) ? runs : []).map((r) => ({ ...r }));
  const open = list.length > 0 && list[list.length - 1].finishedAt === undefined ? list[list.length - 1] : undefined;
  const d = clip(detail) ?? "error";
  if (open) {
    open.notedError = open.notedError ? clip(`${open.notedError}; ${d}`) : d;
    return list;
  }
  list.push({ startedAt: nowMs, finishedAt: nowMs, status: "error", detail: d });
  return list.slice(-MAX_RUNS_PER_JOB);
}

/** A run left open by a previous process (crash, deploy) is closed as an
 *  error on load: the process never wrote its finish. */
export function closeInterruptedRuns(file: HeartbeatFile): HeartbeatFile {
  const jobs: Record<string, JobRun[]> = {};
  for (const [k, runs] of Object.entries(file.jobs)) {
    jobs[k] = runs.map((r) => (r.finishedAt === undefined
      ? { startedAt: r.startedAt, finishedAt: r.startedAt, status: "error" as const, detail: clip(`interrupted: the process exited before this run finished${r.notedError ? ` (${r.notedError})` : ""}`) }
      : r));
  }
  return { ...file, jobs };
}

export function parseHeartbeatFile(raw: unknown): HeartbeatFile {
  const empty: HeartbeatFile = { version: 1, jobs: {} };
  if (!raw || typeof raw !== "object") return empty;
  const jobsRaw = (raw as { jobs?: unknown }).jobs;
  if (!jobsRaw || typeof jobsRaw !== "object") return empty;
  const jobs: Record<string, JobRun[]> = {};
  for (const [k, v] of Object.entries(jobsRaw as Record<string, unknown>).slice(0, MAX_JOBS)) {
    if (!Array.isArray(v)) continue;
    const runs: JobRun[] = [];
    for (const r of v) {
      if (!r || typeof r !== "object") continue;
      const o = r as Record<string, unknown>;
      if (typeof o.startedAt !== "number" || !Number.isFinite(o.startedAt)) continue;
      const run: JobRun = { startedAt: o.startedAt };
      if (typeof o.finishedAt === "number" && Number.isFinite(o.finishedAt)) run.finishedAt = o.finishedAt;
      if (o.status === "ok" || o.status === "error" || o.status === "skipped") run.status = o.status;
      const d = clip(o.detail); if (d) run.detail = d;
      const n = clip(o.notedError); if (n) run.notedError = n;
      runs.push(run);
    }
    jobs[k] = runs.slice(-MAX_RUNS_PER_JOB);
  }
  return { version: 1, jobs };
}

// ── persistence ─────────────────────────────────────────────────────────────

export function heartbeatDir(env: Record<string, string | undefined> = process.env): string {
  return env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
}

export interface HeartbeatStore {
  beat(job: string, phase: BeatPhase, status?: BeatStatus, detail?: unknown): void;
  noteError(job: string, detail: unknown): void;
  snapshot(): HeartbeatFile;
  readonly file: string;
  /** last persistence error (null when the last write succeeded) */
  lastWriteError(): string | null;
}

/** Atomic write: a reader (or a crash mid-write) sees the old file or the
 *  new one, never a torn one. */
export function writeHeartbeatFileAtomic(file: string, data: HeartbeatFile): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  try {
    fs.writeFileSync(tmp, JSON.stringify({ ...data, savedAt: new Date().toISOString() }));
    fs.renameSync(tmp, file);
  } catch (e) {
    // the original file is untouched either way; force: a missing tmp is fine
    try { fs.rmSync(tmp, { force: true }); } catch (cleanupErr) {
      console.error("[jobHeartbeat] could not remove tmp file:", cleanupErr instanceof Error ? cleanupErr.message : cleanupErr);
    }
    throw e;
  }
}

export function readHeartbeatFile(file: string): HeartbeatFile {
  try {
    return parseHeartbeatFile(JSON.parse(fs.readFileSync(file, "utf8")));
  } catch {
    return { version: 1, jobs: {} };
  }
}

export function createHeartbeatStore(file: string, now: () => number = Date.now): HeartbeatStore {
  let state: HeartbeatFile | null = null;
  let writeErr: string | null = null;
  const load = (): HeartbeatFile => {
    if (!state) state = closeInterruptedRuns(readHeartbeatFile(file));
    return state;
  };
  const persist = () => {
    try { writeHeartbeatFileAtomic(file, load()); writeErr = null; } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (writeErr === null) console.error("[jobHeartbeat] could not persist heartbeats:", msg);
      writeErr = msg;
    }
  };
  const update = (job: string, fn: (runs: JobRun[] | undefined) => JobRun[]) => {
    try {
      const s = load();
      if (!(job in s.jobs) && Object.keys(s.jobs).length >= MAX_JOBS) return;
      s.jobs[job] = fn(s.jobs[job]);
      persist();
    } catch (e) {
      console.error("[jobHeartbeat] beat failed:", e instanceof Error ? e.message : e);
    }
  };
  return {
    file,
    beat: (job, phase, status, detail) => update(job, (r) => applyBeat(r, phase, now(), status, detail)),
    noteError: (job, detail) => update(job, (r) => applyNoteError(r, now(), detail)),
    snapshot: () => {
      try { return JSON.parse(JSON.stringify(load())) as HeartbeatFile; } catch { return { version: 1, jobs: {} }; }
    },
    lastWriteError: () => writeErr,
  };
}

let defaultStore: HeartbeatStore | null = null;
export function heartbeatStore(): HeartbeatStore {
  if (!defaultStore) defaultStore = createHeartbeatStore(path.join(heartbeatDir(), HEARTBEAT_FILENAME));
  return defaultStore;
}

/** Record a heartbeat. Never throws. */
export function beat(job: string, phase: BeatPhase, status?: BeatStatus, detail?: unknown): void {
  try { heartbeatStore().beat(job, phase, status, detail); } catch (e) {
    console.error("[jobHeartbeat] beat failed:", e instanceof Error ? e.message : e);
  }
}

/** Mark the job's open run as errored (for steps that swallow their own
 *  exception). Never throws. */
export function noteJobError(job: string, detail: unknown): void {
  try { heartbeatStore().noteError(job, detail); } catch (e) {
    console.error("[jobHeartbeat] noteError failed:", e instanceof Error ? e.message : e);
  }
}

/** start beat, run, finish beat ("ok", or "error" + message and rethrow).
 *  Behavior of `fn` is unchanged: its result and its exception pass through. */
export async function withJobBeat<T>(job: string, fn: () => Promise<T>): Promise<T> {
  beat(job, "start");
  try {
    const r = await fn();
    beat(job, "finish", "ok");
    return r;
  } catch (e) {
    beat(job, "finish", "error", e instanceof Error ? e.message : String(e));
    throw e;
  }
}
