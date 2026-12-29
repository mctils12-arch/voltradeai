/**
 * smallStockStudy.ts — the night job that runs small_stock_direction.py ONCE:
 * the pre-registered test of whether anything predicts up or down on US small
 * stocks, delisted names included (research/small_stock_direction_prereg_2026-12-29.md,
 * [RESEARCH], ladder gate 2). Research plumbing: it schedules and reports.
 * Nothing it produces is read by a trading path.
 *
 * ONE LOOK. The registration allows one run. With latest.json on the volume the
 * night beats "skipped" and starts nothing, whatever the code version. A run
 * that ends before a statistic (no panel, no asset names, too few stocks, a
 * crash, a release) spends no look and is tried again the next night.
 *
 * WHEN: starts between 00:30 and 03:15 ET with a 40-minute kill, so it is over
 * before the bot's own day begins at 04:00 ET and never runs in market hours.
 * It waits, without spending the night, while a job that reads or writes the
 * price panel or the recorded-sky night has an open run, and while the
 * container has less than NEED_FREE_MB free. At most MAX_STARTS starts a night,
 * counted from the job log on the volume so a restart does not reset it.
 * HOW: walkforward.ts's long-job lane (detached process group, thread caps,
 * niceness 19, a peak-RSS budget enforced by the Python).
 * NETWORK: two GETs of Alpaca's asset list, for the names that tell a fund from
 * a stock. OUTPUT (DATA_DIR/small_stock_direction, KB-sized): latest.json,
 * last_run.json, statistics only: no ticker or price (Alpaca data licence).
 * Read by the owner's Forecast page through forecast.py daily_report.
 * FLAG: VOLTRADE_SMALL_STOCK_STUDY, default ON; present env var wins.
 */
import fs from "fs";
import path from "path";
import { scheduleFirstTick } from "./firstTick";
import { busyPanelReader, PANEL_READER_JOBS } from "./eventStudy";
import { beat, heartbeatStore, zonedParts, type JobRun } from "./jobHeartbeat";
import { memoryCeiling } from "./memoryCeiling";
import { execGroupKill } from "./pythonExec";
import { pricePanelRoot } from "./pricePanel";
import { WALKFORWARD_ENV_CAPS, currentPanelBuild, type RunOutcome, type WalkforwardExec } from "./walkforward";
import { version as pkgVersion } from "../package.json";

export const SMALL_STOCK_JOB = "small_stock_study_nightly";
export const SMALL_STOCK_SUBDIR = "small_stock_direction";
export const SMALL_STOCK_TIMEOUT_MS = 40 * 60_000;
export const SMALL_STOCK_TICK_MS = 10 * 60_000;
export const SMALL_STOCK_MAX_RSS_MB = 1500;
export const SMALL_STOCK_WINDOW_START_MIN = 30;
export const SMALL_STOCK_WINDOW_END_MIN = 3 * 60 + 15;
/** The night's one line in the job log when nothing could start: written after the window closes, before 04:00 ET. */
export const SMALL_STOCK_CLOSE_MIN = 4 * 60;
export const MAX_STARTS = 2;
/** The run's own budget twice over, as the recorded-sky night asks for. */
export const NEED_FREE_MB = 3000;
export const SMALL_STOCK_WAITS_FOR: readonly string[] = [
  ...PANEL_READER_JOBS, "event_study_weekly", "lazy_prices_weekly", "dtcc_trs_gate2_weekly", "sky_day_nightly", "ml_retrain", "daily_reset",
];
const ET = "America/New_York";

export function smallStockFlag(env: Record<string, string | undefined>): { value: string; source: "env" | "default"; on: boolean } {
  const raw = env.VOLTRADE_SMALL_STOCK_STUDY;
  const value = raw === undefined ? "1" : String(raw);
  const v = value.trim().toLowerCase();
  return { value, source: raw === undefined ? "default" : "env", on: v === "1" || v === "true" || v === "on" || v === "yes" };
}

export function smallStockRoot(env: Record<string, string | undefined> = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), SMALL_STOCK_SUBDIR);
}

export function smallStockCmd(codeVersion: string = pkgVersion): string {
  const v = /^[0-9A-Za-z.+-]{1,40}$/.test(codeVersion) ? codeVersion : "unknown";
  return `python3 small_stock_direction.py --run --nice 19 --max-rss-mb ${SMALL_STOCK_MAX_RSS_MB} --code-version ${v}`;
}

const minuteAt = (ms: number): number => zonedParts(ms, ET).minutes;
/** 00:30-03:15 ET, any day: the starts. */
export const inSmallStockWindow = (ms: number): boolean => minuteAt(ms) >= SMALL_STOCK_WINDOW_START_MIN && minuteAt(ms) < SMALL_STOCK_WINDOW_END_MIN;

export type SmallStockDecision = { action: "idle" | "skip" | "run"; reason: string };

/** Pure: what this tick should do. `runs` = this job's own log, oldest first. */
export function decideSmallStock(nowMs: number, s: {
  enabled: boolean; done: string | null; panelBuildId: string | null; busy: string | null; headroomMB: number | null; runs: readonly JobRun[];
}): SmallStockDecision {
  if (!s.enabled) return { action: "idle", reason: "VOLTRADE_SMALL_STOCK_STUDY off" };
  const m = minuteAt(nowMs);
  if (m < SMALL_STOCK_WINDOW_START_MIN || m >= SMALL_STOCK_CLOSE_MIN) return { action: "idle", reason: "outside 00:30-04:00 ET" };
  const tonight = s.runs.filter((r) => r.startedAt >= nowMs - (m + 1) * 60_000);
  if (s.done) return tonight.length ? { action: "idle", reason: "done" } : { action: "skip", reason: `the one registered run is done: ${s.done}` };
  const wait = s.busy ? `waiting for ${s.busy}`
    : !s.panelBuildId ? "no complete price-panel build yet"
    : s.headroomMB !== null && s.headroomMB < NEED_FREE_MB ? `memory was short (${s.headroomMB} MB free)` : null;
  if (m >= SMALL_STOCK_WINDOW_END_MIN) {
    return tonight.length ? { action: "idle", reason: "tried tonight" } : { action: "skip", reason: `no start tonight: ${wait ?? "the server was not up inside 00:30-03:15 ET"}` };
  }
  if (tonight.length >= MAX_STARTS) return { action: "idle", reason: "tried twice tonight" };
  if (wait) return { action: "idle", reason: wait };
  return { action: "run", reason: "the registered run is owed" };
}

function readJson(file: string): Record<string, unknown> | null {
  try {
    const v = JSON.parse(fs.readFileSync(file, "utf8"));
    return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[small_stock] unreadable", file, e instanceof Error ? e.message : e);
    return null;
  }
}

/** The verdict of record, or null while the run is owed. */
export function smallStockVerdict(root: string): string | null {
  const v = readJson(path.join(root, "latest.json"))?.verdict;
  return typeof v === "string" ? v : null;
}

/** Parse the Python's one-line JSON summary (its last stdout line). */
export function parseSmallStockSummary(stdout: string): RunOutcome {
  const last = stdout.trim().split("\n").pop() ?? "";
  let j: Record<string, unknown>;
  try { j = JSON.parse(last) as Record<string, unknown>; } catch (e) {
    return { status: "error", detail: `unparseable summary: ${last.slice(0, 120)} (${e instanceof Error ? e.message : String(e)})` };
  }
  if (j.status === "ok") return { status: "ok", detail: `verdict ${String(j.verdict)}: ${String(j.predicts)} predict, ${String(j.pays)} pay, build ${String(j.build_id)} (${String(j.elapsed_s)}s, peak ${String(j.peak_rss_mb)} MB)` };
  const reason = typeof j.reason === "string" ? j.reason : `status ${String(j.status)}`;
  return { status: j.status === "skipped" || j.status === "insufficient" ? j.status : "error", detail: reason };
}

/** Run the study once (process-group kill on timeout). Never throws. */
export async function runSmallStock(env: NodeJS.ProcessEnv, exec: WalkforwardExec = execGroupKill): Promise<RunOutcome> {
  try {
    const { stdout } = await exec(smallStockCmd(pkgVersion), {
      timeout: SMALL_STOCK_TIMEOUT_MS, killSignal: "SIGKILL", env: { ...env, ...WALKFORWARD_ENV_CAPS }, maxBuffer: 1024 * 1024, encoding: "utf8",
    });
    return parseSmallStockSummary(stdout);
  } catch (e) {
    const err = e as { killed?: boolean; signal?: string | null; code?: unknown; stdout?: string; stderr?: string; message?: string };
    if (err.killed) return { status: "error", detail: `exceeded the ${SMALL_STOCK_TIMEOUT_MS / 60_000}-minute budget — process group killed (no look is spent)` };
    const said = err.stdout ? parseSmallStockSummary(err.stdout) : null;
    if (said && said.status === "error" && !said.detail.startsWith("unparseable")) return said;
    return { status: "error", detail: `code=${String(err.code ?? "?")} signal=${String(err.signal ?? "none")}: ${String(err.stderr || err.message || "").trim().slice(-160)}` };
  }
}

let booted = false;

/** 10-minute tick (unref'd; first tick 2 to 5 min after boot, firstTick.ts). One run at a time. */
export function bootSmallStockStudy(env: NodeJS.ProcessEnv = process.env): void {
  if (booted) return;
  booted = true;
  let running = false;
  const tick = async () => {
    if (running) return;
    const now = Date.now();
    if (minuteAt(now) >= SMALL_STOCK_CLOSE_MIN) return;
    const log = heartbeatStore().snapshot();
    const d = decideSmallStock(now, {
      enabled: smallStockFlag(env).on, done: smallStockVerdict(smallStockRoot(env)), panelBuildId: currentPanelBuild(pricePanelRoot(env)),
      busy: busyPanelReader(log, now, SMALL_STOCK_WAITS_FOR), headroomMB: memoryCeiling().cgroupHeadroomMB, runs: log.jobs[SMALL_STOCK_JOB] ?? [],
    });
    if (d.action === "idle") return;
    if (d.action === "skip") {
      beat("small_stock_study_nightly", "finish", "skipped", d.reason);
      return;
    }
    running = true;
    beat("small_stock_study_nightly", "start");
    try {
      const out = await runSmallStock(env);
      beat("small_stock_study_nightly", "finish", out.status === "error" ? "error" : out.status === "ok" ? "ok" : "skipped", `${out.status}: ${out.detail}`);
    } catch (e) {
      beat("small_stock_study_nightly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  scheduleFirstTick("small_stock_study_nightly", () => { void tick(); });
  setInterval(() => { void tick(); }, SMALL_STOCK_TICK_MS).unref?.();
}
