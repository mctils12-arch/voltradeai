/**
 * jobRerun.ts — "a deploy cut my run": one rule for running an interrupted
 * scheduled job again, once (pure; no I/O).
 *
 * WHY ([REPAIR] 2026-12-10, open_questions.md jw-1). job:earnings_qoq_weekly
 * started at 2026-12-06 23:57Z (18:57 ET, inside its Sunday 18:00-19:00 ET
 * window); a merge restarted the server mid-run, and its scheduler keeps
 * "attempted this week" in memory with a first tick 30 min after boot, so
 * the new process's first tick landed at 19:27 ET, outside the window, and
 * the job waited a whole week, reading "interrupted". The merge queue
 * restarts the server many times a night.
 *
 * WHAT THE HEARTBEAT ALREADY KNOWS. A run the previous process started and
 * never finished is closed on load as status "error" with the detail
 * "interrupted: the process exited before this run finished"
 * (jobHeartbeat.closeInterruptedRuns). `interruptedSince` reads exactly that,
 * and only for the job's LAST run started before this process booted.
 *
 * THE RULE (`rerunDecision`), for a job that opts in:
 *   1. its last run was interrupted (above) — never a run that finished ok,
 *      skipped, or errored on its own;
 *   2. now is inside the job's daily clock window [startMin, endMin) in its
 *      tz, on the interrupted run's own day (the window may still be open)
 *      or on one of the next RERUN_MAX_DAYS_LATER days — the first such
 *      window a tick lands in. Counted from the FIRST of a trailing streak of
 *      interrupted runs, so reruns that are themselves cut cannot walk it on;
 *   3. this process has not rerun the job yet (one rerun per process; a rerun
 *      that is itself interrupted may rerun again in the NEXT process).
 * The job's own checks (disk floor, a result fresher than its stale rule —
 * e.g. a run whose result file was written just before the process died)
 * still apply: the rule only reopens the clock window.
 *
 * WHO OPTS IN is per job (RERUN_OPT_IN), with the write path that makes a
 * second run safe cited; every other registered job is in RERUN_NOT_OPTED
 * with its reason. jobRerun.test.ts pins both lists.
 */
import { JOB_REGISTRY, zonedInstant, zonedParts, type HeartbeatFile, type JobRun } from "./jobHeartbeat";

export const INTERRUPTED_DETAIL = /^interrupted: the process exited before this run finished/;
/** A weekly job's rerun may land at most this many days after the cut run. */
export const RERUN_MAX_DAYS_LATER = 6;

const DAY_MS = 86_400_000;

/** The run the previous process started and never finished, when it is the
 *  job's last run and started before `bootMs`; null otherwise. Reads the
 *  file as stored (an open run) or as loaded (closed as "interrupted"). A run
 *  started at or after `bootMs` is this process's own (still running, or
 *  done) and is never "interrupted". */
export function interruptedSince(file: HeartbeatFile, jobId: string, bootMs: number): JobRun | null {
  const runs = file.jobs[jobId];
  const last = runs && runs.length ? runs[runs.length - 1] : undefined;
  if (!last || last.startedAt >= bootMs) return null;
  return isInterrupted(last) ? last : null;
}

function isInterrupted(r: JobRun): boolean {
  if (r.finishedAt === undefined) return true;
  return r.status === "error" && INTERRUPTED_DETAIL.test(r.detail ?? "");
}

/** The first run of the trailing streak of interrupted runs (the original cut). */
function firstOfStreak(runs: readonly JobRun[]): JobRun {
  let i = runs.length - 1;
  while (i > 0 && isInterrupted(runs[i - 1])) i--;
  return runs[i];
}

export interface RerunWindow {
  tz: "UTC" | "America/New_York";
  /** minutes after local midnight, [startMin, endMin) */
  startMin: number;
  endMin: number;
}

export type RerunDecision =
  | { due: false; reason: string }
  | { due: true; reason: string; interruptedAt: number; detailPrefix: string };

function hhmmUtc(ms: number): string {
  return new Date(ms).toISOString().slice(11, 16);
}

/** "rerun after an interrupted run at HH:MM UTC" (date added when not today). */
export function rerunDetailPrefix(interruptedAt: number, nowMs: number): string {
  const day = new Date(interruptedAt).toISOString().slice(0, 10);
  const same = day === new Date(nowMs).toISOString().slice(0, 10);
  return `rerun after an interrupted run at ${same ? "" : `${day} `}${hhmmUtc(interruptedAt)} UTC`;
}

/** Pure: may this tick rerun the job's interrupted run? */
export function rerunDecision(nowMs: number, s: {
  file: HeartbeatFile; jobId: string; bootMs: number; window: RerunWindow; rerunThisProcess: boolean;
}): RerunDecision {
  if (s.rerunThisProcess) return { due: false, reason: "already rerun once in this process" };
  const cut = interruptedSince(s.file, s.jobId, s.bootMs);
  if (!cut) return { due: false, reason: "the last run was not interrupted" };
  const origin = firstOfStreak(s.file.jobs[s.jobId] ?? [cut]);
  const p = zonedParts(nowMs, s.window.tz);
  if (p.minutes < s.window.startMin || p.minutes >= s.window.endMin) return { due: false, reason: "outside the job's clock window" };
  const originDay = zonedParts(origin.startedAt, s.window.tz).date;
  const daysLater = Math.round((zonedInstant(p.date, 0, s.window.tz) - zonedInstant(originDay, 0, s.window.tz)) / DAY_MS);
  if (daysLater < 0 || daysLater > RERUN_MAX_DAYS_LATER) {
    return { due: false, reason: `the cut run (${originDay}) is more than ${RERUN_MAX_DAYS_LATER} days old` };
  }
  return {
    due: true, interruptedAt: cut.startedAt, detailPrefix: rerunDetailPrefix(cut.startedAt, nowMs),
    reason: `the run started ${new Date(cut.startedAt).toISOString()} was interrupted by a restart`,
  };
}

/** This process's boot time (epoch ms). */
export function processBootMs(): number {
  return Date.now() - Math.round(process.uptime() * 1000);
}

/**
 * Jobs that rerun an interrupted run, each with what a second run writes and
 * spends (the citation that makes it safe).
 */
export const RERUN_OPT_IN: Readonly<Record<string, { window: RerunWindow; safe_because: string }>> = {
  earnings_qoq_weekly: {
    window: { tz: "America/New_York", startMin: 18 * 60, endMin: 19 * 60 },
    safe_because:
      "earnings_language_qoq_gate2.py writes latest.json, samples_latest.json and last_run.json only at the end, each through _write_atomic (tmp + os.replace); an error never replaces the last good latest.json; first_sufficient_run (the registered verdict) is carried forward from the previous latest.json, so a second run cannot change it. A run whose result was written before the cut reads 'fresh' and skips (decideEarningsQoq). Cost: the same ~1,000 Alpaca/Yahoo daily-bar requests as its Sunday run (no daily cap; the bars cache is per container).",
  },
};

/** Every other registered job, and why it does not opt in. */
export const RERUN_NOT_OPTED: Readonly<Record<string, string>> = {
  tier1_reflex: "bot.ts (off limits); 45 s interval: the next tick is the rerun",
  tier2_scan: "bot.ts (off limits); 1-15 min interval: the next scan is the rerun",
  tier3_strategic: "bot.ts (off limits); runs 30 s after boot, then hourly",
  ml_retrain: "bot.ts (off limits); Tier 3 starts it whenever the model file is >24 h old, so the next hour retries",
  position_sync: "bot.ts (off limits); 60 s interval",
  shadow_backfill: "bot.ts (off limits); in-memory done-flag: a restart inside 22:00 UTC retries on the next 5-min poll",
  lookup_ledger_backfill: "bot.ts (off limits); same 22:00 UTC poll as shadow_backfill",
  dossier_ledger_score: "bot.ts (off limits); same 22:00 UTC poll as shadow_backfill",
  instrument_cf_backfill: "bot.ts (off limits); same 22:00 UTC poll as shadow_backfill",
  shadow_backfill_exit_aligned: "bot.ts (off limits); in-memory attempts: a restart inside 22-23 UTC retries",
  daily_reset: "bot.ts (off limits); the day is CLAIMED on disk before the work (claimDailyMaintenance), so a cut run is not repeated that day by design — a second reset/retrain/backup is not idempotent to reason about here",
  daemon_liveness: "bot.ts (off limits); 5-min probe",
  options_chain_archive: "already reruns: the day is claimed only AFTER success (_captured sidecar), 5-min ticks in 16:30-18:30 ET retry the same day",
  options_oi_archive: "already reruns: claimed only after a capture, same post-close ticks",
  price_panel_build: "already reruns: in-memory lastAttemptNight, an 8-hour 20:15-04:00 ET window and 15-min ticks resume the build",
  walkforward_weekly: "not verified: 3-hour panel job in a 10-hour Sat/Sun window (a cut run already retries in-window); its look semantics not read this session",
  edge_p2_weekly: "not verified: registered pre-registration P2 look; 1.5 GB, hours — a weekday lane is not shown free (gateCatchup.ts)",
  lazy_prices_weekly: "not verified: registered gate-2 look; panel reader, hours — a weekday lane is not shown free (gateCatchup.ts)",
  form4_completeness_nightly: "already reruns: in-memory lastNight, 02:00-06:00 ET window, 30-min ticks; the pass is idempotent (archive minus held, append-only)",
  faa_tfr_list: "interval: first pass 90 s after boot, then every 30 min",
  chokepoint_transits: "interval: first pass 3 min after boot, then every 10 min",
  gnss_cells_hourly: "interval: first pass 4 min after boot, then every 10 min",
  fires_completeness_daily: "already reruns: the ledger's last_run_day is written at the END of a pass, so a cut pass runs again on the next 30-min tick",
  filings13f_completeness_nightly: "already reruns: in-memory lastNight, 06:00-09:00 ET window, 30-min ticks; idempotent ledger",
  xbrl_frames_nightly: "already reruns: attempt_day/attempts in its run file, 'a night interrupted by a restart is tried once more inside the window'",
  filings13f_clusters_nightly: "already reruns: last_run.json finished_at is written only when the run finishes; 20-min ticks in 05:00-06:00 ET",
  snapshot_refresh_nightly: "already reruns: last_run.json finished_at written at the end; 20-min ticks in 01:00-03:00 ET",
  nasr_refresh_nightly: "already reruns: last_run.json finished_at written at the end; 20-min ticks in 00:00-01:00 ET",
  plate_rollover_nightly: "5-min ticks all night 00:00-04:00 ET; staging and pre-warm resume on the next tick",
  dtcc_trs_panel_daily: "already reruns: in-memory night flag; catch-up runs every tick until 04:00 ET while vendor days are owed",
  dtcc_trs_gate2_weekly: "not verified: pre-registered single look 'until its verdict'; whether a cut run can have written its statistic was not read this session",
  github_gate2_weekly: "has its own Mon/Tue catch-up (gateCatchup.ts) for an errored Sunday run, which an interrupted run is",
  lazy_prices_backfill_nightly: "already reruns: once per night PER PROCESS by design ('a redeploy re-attempts'), 21:00-03:10 ET",
  event_study_weekly: "not verified: 5-hour panel job in an 8-hour Saturday window with its own in-week retry record (eventStudy.ts); a cut run already retries in-window",
};

/** Ids the two lists cover, for the ratchet test. */
export function rerunCoverage(): { registry: string[]; optedIn: string[]; notOpted: string[] } {
  return { registry: JOB_REGISTRY.map((j) => j.id), optedIn: Object.keys(RERUN_OPT_IN), notOpted: Object.keys(RERUN_NOT_OPTED) };
}
