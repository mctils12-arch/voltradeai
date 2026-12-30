/**
 * job_windows.ts — before a merge: which scheduled jobs would a deploy cut?
 * (open_questions.md jw-1, option (b); [PIPELINE] tooling 2026-12-10)
 *
 * A merge to main deploys and restarts the server; a run in progress is cut
 * ("interrupted"). Nightly jobs recover on their next tick inside their
 * window; a weekly job whose window closes before the new process's first
 * tick (about 2 min after boot since 2026-12-29, server/firstTick.ts) waits a
 * WEEK (2026-12-06: earnings_qoq_weekly, cut at 18:57 ET). A run that a deploy
 * cuts earlier starts again from the beginning in the same window.
 *
 *   npx tsx scripts/job_windows.ts [--at ISO] [--deploy-min 20] [--base URL] [--strict] [--json]
 *
 * Prints the jobs whose window is open at any minute of [at, at + deploy],
 * weekly ones first and marked LOSES A WEEK IF CUT; with --base, the jobs
 * the public job view (/api/data/pipeline-health-dashboard, one GET,
 * read-only) shows as running; and the next moment a deploy of that length
 * would open no weekly window. Advice, not a gate: exit 0, unless --strict
 * and a losing weekly window is open or a weekly job is running (exit 1).
 *
 * ONE SOURCE: the job list is server/jobHeartbeat.ts JOB_REGISTRY; each
 * window is the job module's OWN exported predicate or constants. A job
 * whose window lives only inside its module (or bot.ts) is shown with the
 * registry's due time and grace and the words "window not in the registry".
 */
import { JOB_REGISTRY, zonedParts, type JobSpec } from "../server/jobHeartbeat";
import { inEarningsQoqWindow } from "../server/earningsQoq";
import { inDtccTrsGate2Window } from "../server/dtccTrsGate2";
import { inWalkforwardWindow } from "../server/walkforward";
import { inEdgeP2Window } from "../server/edgeP2";
import { inLazyPricesWindow } from "../server/lazyPrices";
import { inEventStudyWindow } from "../server/eventStudy";
import { inImageryWeeklyWindow } from "../server/imageryWeekly";
import { inGithubGate2Window } from "../server/githubGate2";
import { inCompletenessWindow as inForm4Window } from "../server/edgarForm4Completeness";
import { in13FCompletenessWindow } from "../server/edgar13fCompleteness";
import { inFilings13fClustersWindow } from "../server/filings13fClusters";
import { inSnapshotRefreshWindow } from "../server/snapshotRefresh";
import { inSkyNightWindow } from "../server/skyNight";
import { inSmallStockWindow } from "../server/smallStockStudy";
import { inNasrRefreshWindow } from "../server/nasrRefresh";
import { inPlateNightWindow } from "../server/plateRolloverFlags";
import { inBuildWindow as inPricePanelWindow } from "../server/pricePanel";
import { inLazyPricesBackfillWindow } from "../server/lazyPricesBackfill";
import { DTCC_TRS_PANEL_WINDOW_END_MIN, DTCC_TRS_PANEL_WINDOW_START_MIN } from "../server/dtccTrsPanel";
import { shouldRunNow as optionsArchiveDue } from "../server/optionsChainArchive";

const ET = "America/New_York";
const MIN = 60_000;
export const DEFAULT_DEPLOY_MIN = 20; // merge to live measured 13-19 min
const SCAN_LIMIT_MS = 8 * 24 * 60 * MIN;

/** Weekly jobs (registry cadence >= 7 days) that recover a cut run before
 *  the next week, with the citation. Every other weekly job LOSES A WEEK:
 *  its "attempted this ISO week" is in memory and its window is its only
 *  chance (experiments.md 2026-12-10 jw-1 table). */
export const WEEKLY_RECOVERS: Readonly<Record<string, string>> = {
  github_gate2_weekly: "Mon/Tue 19:00-20:00 ET catch-up for an errored Sunday run (gateCatchup.ts)",
  imagery_weekly: "imageryWeekly.ts: the week is read from last_run.json, written at a run's end, so a cut run retries on the next 30-min tick inside Sat 16:00-22:00 ET (a cut in the window's last half hour still waits a week)",
};
export const LOSES_A_WEEK: Readonly<Record<string, string>> = {
  walkforward_weekly: "walkforward.ts: in-memory lastAttemptWeek, Sat/Sun 06:00-16:00 ET",
  edge_p2_weekly: "edgeP2.ts: in-memory lastAttemptWeek, Sun 10:00-16:00 ET",
  lazy_prices_weekly: "lazyPrices.ts: in-memory lastAttemptWeek, Sun 16:00-18:00 ET",
  event_study_weekly: "eventStudy.ts: in-memory lastAttemptWeek, Sat 07:00-15:00 ET",
  dtcc_trs_gate2_weekly: "dtccTrsGate2.ts: in-memory lastAttemptWeek, Sun 18:00-19:15 ET",
  earnings_qoq_weekly: "earningsQoq.ts: in-memory lastAttemptWeek, Sun 18:00-19:00 ET, cut 2026-12-06",
};

export const WEEK_MS = 7 * 24 * 60 * MIN;
export function isWeekly(spec: JobSpec): boolean {
  return spec.kind === "interval" && spec.cadenceMs >= WEEK_MS;
}

type WindowSource =
  | { kind: "module"; open: (ms: number) => boolean; where: string }
  | { kind: "not_in_registry"; open: (ms: number) => boolean; where: string }
  | { kind: "tick"; where: string };

function wrapRange(startMin: number, endMin: number) {
  return (ms: number) => {
    const m = zonedParts(ms, ET).minutes;
    return startMin <= endMin ? m >= startMin && m < endMin : m >= startMin || m < endMin;
  };
}

/** The registry's due time + grace, for a daily job whose window is not exported. */
function registryDue(spec: JobSpec): (ms: number) => boolean {
  if (spec.kind !== "daily") return () => false;
  const end = spec.dueMin + Math.round(spec.graceMs / MIN);
  return (ms: number) => {
    const m = zonedParts(ms, spec.tz).minutes;
    return end <= 1440 ? m >= spec.dueMin && m < end : m >= spec.dueMin || m < end - 1440;
  };
}

const MODULE_WINDOWS: Readonly<Record<string, { open: (ms: number) => boolean; where: string }>> = {
  earnings_qoq_weekly: { open: inEarningsQoqWindow, where: "earningsQoq.inEarningsQoqWindow" },
  dtcc_trs_gate2_weekly: { open: inDtccTrsGate2Window, where: "dtccTrsGate2.inDtccTrsGate2Window" },
  walkforward_weekly: { open: inWalkforwardWindow, where: "walkforward.inWalkforwardWindow" },
  edge_p2_weekly: { open: inEdgeP2Window, where: "edgeP2.inEdgeP2Window" },
  lazy_prices_weekly: { open: inLazyPricesWindow, where: "lazyPrices.inLazyPricesWindow" },
  event_study_weekly: { open: inEventStudyWindow, where: "eventStudy.inEventStudyWindow" },
  imagery_weekly: { open: inImageryWeeklyWindow, where: "imageryWeekly.inImageryWeeklyWindow" },
  github_gate2_weekly: { open: inGithubGate2Window, where: "githubGate2.inGithubGate2Window" },
  form4_completeness_nightly: { open: inForm4Window, where: "edgarForm4Completeness.inCompletenessWindow" },
  filings13f_completeness_nightly: { open: in13FCompletenessWindow, where: "edgar13fCompleteness.in13FCompletenessWindow" },
  filings13f_clusters_nightly: { open: inFilings13fClustersWindow, where: "filings13fClusters.inFilings13fClustersWindow" },
  snapshot_refresh_nightly: { open: inSnapshotRefreshWindow, where: "snapshotRefresh.inSnapshotRefreshWindow" },
  sky_day_nightly: { open: inSkyNightWindow, where: "skyNight.inSkyNightWindow" },
  small_stock_study_nightly: { open: inSmallStockWindow, where: "smallStockStudy.inSmallStockWindow" },
  nasr_refresh_nightly: { open: inNasrRefreshWindow, where: "nasrRefresh.inNasrRefreshWindow" },
  plate_rollover_nightly: { open: inPlateNightWindow, where: "plateRolloverFlags.inPlateNightWindow" },
  price_panel_build: { open: inPricePanelWindow, where: "pricePanel.inBuildWindow" },
  lazy_prices_backfill_nightly: { open: inLazyPricesBackfillWindow, where: "lazyPricesBackfill.inLazyPricesBackfillWindow" },
  dtcc_trs_panel_daily: { open: wrapRange(DTCC_TRS_PANEL_WINDOW_START_MIN, DTCC_TRS_PANEL_WINDOW_END_MIN), where: "dtccTrsPanel.DTCC_TRS_PANEL_WINDOW_*" },
  options_chain_archive: { open: (ms) => optionsArchiveDue(null, ms).run, where: "optionsChainArchive.shouldRunNow (trading days)" },
  options_oi_archive: { open: (ms) => optionsArchiveDue(null, ms).run, where: "optionsChainArchive.shouldRunNow (same gate, optionsOiArchive)" },
};

export function windowOf(spec: JobSpec): WindowSource {
  const mod = MODULE_WINDOWS[spec.id];
  if (mod) return { kind: "module", ...mod };
  if (spec.kind === "daily") {
    const hh = `${String(Math.floor(spec.dueMin / 60)).padStart(2, "0")}:${String(spec.dueMin % 60).padStart(2, "0")}`;
    return { kind: "not_in_registry", open: registryDue(spec), where: `window not in the registry; shown as due ${hh} ${spec.tz === "UTC" ? "UTC" : "ET"} + ${Math.round(spec.graceMs / MIN)} min grace (${spec.source})` };
  }
  return { kind: "tick", where: `interval job: a cut run recovers on its next tick (${spec.source})` };
}

export interface JobAtRisk { id: string; label: string; weekly: boolean; losesAWeek: boolean; where: string; registryWindow: boolean; firstOpen: string }

/** Jobs whose window is open at any minute of [atMs, atMs + deployMin]. */
export function jobsAtRisk(atMs: number, deployMin = DEFAULT_DEPLOY_MIN, registry: readonly JobSpec[] = JOB_REGISTRY): JobAtRisk[] {
  const out: JobAtRisk[] = [];
  for (const spec of registry) {
    const w = windowOf(spec);
    if (w.kind === "tick") continue;
    let firstOpen: number | null = null;
    for (let t = atMs; t <= atMs + deployMin * MIN; t += MIN) if (w.open(t)) { firstOpen = t; break; }
    if (firstOpen === null) continue;
    const weekly = isWeekly(spec);
    out.push({
      id: spec.id, label: spec.label, weekly, losesAWeek: weekly && spec.id in LOSES_A_WEEK,
      where: w.where, registryWindow: w.kind === "module", firstOpen: new Date(firstOpen).toISOString(),
    });
  }
  return out.sort((a, b) => Number(b.losesAWeek) - Number(a.losesAWeek) || Number(b.weekly) - Number(a.weekly) || a.id.localeCompare(b.id));
}

/** The first minute from `atMs` at which a deploy of `deployMin` opens no
 *  window of a job that LOSES A WEEK; null if none within 8 days. */
export function nextClearMoment(atMs: number, deployMin = DEFAULT_DEPLOY_MIN, registry: readonly JobSpec[] = JOB_REGISTRY): number | null {
  const losing = registry.filter((s) => s.id in LOSES_A_WEEK).map((s) => windowOf(s)).filter((w): w is Exclude<WindowSource, { kind: "tick" }> => w.kind !== "tick");
  const start = Math.floor(atMs / MIN) * MIN;
  // a minute is "blocked" when any losing window is open in it; a moment is
  // clear when the next deployMin+1 minutes are all unblocked
  let clearRun = 0;
  for (let t = start; t <= start + SCAN_LIMIT_MS; t += MIN) {
    clearRun = losing.some((w) => w.open(t)) ? 0 : clearRun + 1;
    if (clearRun === deployMin + 1) return t - deployMin * MIN;
  }
  return null;
}

export interface PublicJobRow { id: string; last_start_at: string | null; last_finish_at: string | null }
/** Running per the public job view: a start newer than the last finish. */
export function runningJobs(jobs: readonly PublicJobRow[]): string[] {
  return jobs.filter((j) => j.last_start_at && (!j.last_finish_at || Date.parse(j.last_finish_at) < Date.parse(j.last_start_at))).map((j) => j.id);
}

function et(ms: number): string {
  const p = zonedParts(ms, ET);
  return `${p.weekday} ${p.date} ${String(p.h).padStart(2, "0")}:${String(p.mi).padStart(2, "0")} ET`;
}

export function report(atMs: number, deployMin: number, running: string[] | null): { text: string; strictFail: boolean } {
  const risk = jobsAtRisk(atMs, deployMin);
  const lines: string[] = [];
  lines.push(`Deploy at ${et(atMs)} (${new Date(atMs).toISOString()}), restarting for up to ${deployMin} min:`);
  if (!risk.length) lines.push("  no job window with a clock is open in that span");
  for (const r of risk) {
    const tag = r.losesAWeek ? "LOSES A WEEK IF CUT" : r.weekly ? "weekly, recovers" : "daily, recovers on its next tick";
    lines.push(`  ${tag.padEnd(36)} ${r.id}  (window open from ${et(Date.parse(r.firstOpen))}; ${r.where})`);
  }
  const intervalCount = JOB_REGISTRY.filter((s) => windowOf(s).kind === "tick").length;
  lines.push(`  (${intervalCount} interval jobs recover on their next tick and are not listed)`);
  const weeklyIds = new Set(JOB_REGISTRY.filter(isWeekly).map((s) => s.id));
  let runningWeekly: string[] = [];
  if (running) {
    runningWeekly = running.filter((id) => weeklyIds.has(id));
    lines.push(running.length ? `Running now (public job view): ${running.map((id) => (weeklyIds.has(id) ? `${id} [WEEKLY]` : id)).join(", ")}` : "Running now (public job view): none");
  }
  const clear = nextClearMoment(atMs, deployMin);
  lines.push(clear === null ? "Next clear moment: none within 8 days" : clear <= atMs ? "Next clear moment: now (no weekly window opens during the deploy)" : `Next clear moment: ${et(clear)} (${new Date(clear).toISOString()})`);
  return { text: lines.join("\n"), strictFail: risk.some((r) => r.losesAWeek) || runningWeekly.length > 0 };
}

async function main(argv: string[]): Promise<number> {
  const arg = (name: string) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; };
  const atMs = arg("--at") ? Date.parse(arg("--at") as string) : Date.now();
  if (!Number.isFinite(atMs)) { console.error("--at: not a date"); return 2; }
  const deployMin = Number(arg("--deploy-min") ?? DEFAULT_DEPLOY_MIN);
  let running: string[] | null = null;
  const base = arg("--base");
  if (base) {
    try {
      const r = await fetch(`${base.replace(/\/$/, "")}/api/data/pipeline-health-dashboard`, { headers: { "User-Agent": "job-windows-check/1.0" }, signal: AbortSignal.timeout(20_000) });
      const j = (await r.json()) as { jobs?: { jobs?: PublicJobRow[] } | null };
      running = runningJobs(j.jobs?.jobs ?? []);
    } catch (e) {
      console.error(`could not read the job view: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  const { text, strictFail } = report(atMs, deployMin, running);
  console.log(text);
  return argv.includes("--strict") && strictFail ? 1 : 0;
}

if (process.argv[1] && /job_windows\.ts$/.test(process.argv[1])) {
  main(process.argv.slice(2)).then((code) => process.exit(code), (e) => { console.error(e); process.exit(0); });
}
