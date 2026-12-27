/**
 * imageryWeekly.ts — the weekly imagery refresh + GRID VISION retrain attempt
 * (Map Master Prompt Part 18; the owner chose WEEKLY on 2026-12-15).
 *
 * Runs imagery_weekly_job.py (repo root: the production image ships root *.py,
 * never scripts/) once per ISO week. The Python's header has the steps; in
 * short, on Railway:
 *   - Sentinel-2: the capture date, cloud cover and tile of every new scene
 *     over each watched site, from keyless Element84 STAC, appended to
 *     <DATA_DIR>/imagery_weekly/captures.jsonl (metadata, no pixels);
 *   - NASA GIBS: the newest polar bake date (polarImagery.ts bakes every 6 h);
 *     a bake older than 3 days makes the run "error";
 *   - the Cushing tank-fill refresh: stated as session-run every week
 *     (rasterio and the git-versioned archive are not in the image);
 *   - the tower-detector retrain: asked only of the existing cost-cap gate.
 *     With no RUNPOD_API_KEY the step reads "skipped: no RunPod key in this
 *     runtime"; the gate itself and its spend ledger are session-side, so on
 *     Railway no retrain is ever authorized (scripts/imagery_weekly_session.py
 *     runs the same job with both gates injected). Nothing here launches a pod.
 * Every run writes a heartbeat (imagery_weekly) and a ledger line
 * (<DATA_DIR>/imagery_weekly/runs.jsonl; written here too when the Python died
 * before writing its own). The heartbeat registry gives the job its freshness
 * row, so a missed week reads late on /api/data/freshness and /api/health.
 *
 * WHEN: Saturday 16:00-22:00 ET, 30-min tick (after walkforward's and the
 * event study's Saturday windows; the job reads no price panel). The week's
 * attempt is read from last_run.json, which is written at the END of a run, so
 * a run cut by a deploy is retried on the next tick inside the window.
 * FLAG: VOLTRADE_IMAGERY_WEEKLY, default ON; present env var wins.
 */
import fs from "fs";
import path from "path";
import { beat, zonedParts } from "./jobHeartbeat";
import { execGroupKill } from "./pythonExec";
import { WALKFORWARD_ENV_CAPS, isoWeekKey, type WalkforwardExec } from "./walkforward";

export const IMAGERY_WEEKLY_JOB = "imagery_weekly";
export const IMAGERY_WEEKLY_SUBDIR = "imagery_weekly";
export const IMAGERY_WEEKLY_TIMEOUT_MS = 30 * 60_000;
export const IMAGERY_WEEKLY_TICK_MS = 30 * 60_000;
export const IMAGERY_WEEKLY_WINDOW_START_MIN = 16 * 60;
export const IMAGERY_WEEKLY_WINDOW_END_MIN = 22 * 60;
export const IMAGERY_WEEKLY_CMD = "python3 imagery_weekly_job.py --run";
const ET = "America/New_York";

export function imageryWeeklyFlag(env: Record<string, string | undefined>): { value: string; source: "env" | "default"; on: boolean } {
  const raw = env.VOLTRADE_IMAGERY_WEEKLY;
  const value = raw === undefined ? "1" : String(raw);
  const v = value.trim().toLowerCase();
  return { value, source: raw === undefined ? "default" : "env", on: v === "1" || v === "true" || v === "on" || v === "yes" };
}

export function imageryWeeklyRoot(env: Record<string, string | undefined> = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), IMAGERY_WEEKLY_SUBDIR);
}

/** Saturday, 16:00-22:00 ET. */
export function inImageryWeeklyWindow(nowMs: number): boolean {
  const p = zonedParts(nowMs, ET);
  return p.weekday === "Sat" && p.minutes >= IMAGERY_WEEKLY_WINDOW_START_MIN && p.minutes < IMAGERY_WEEKLY_WINDOW_END_MIN;
}

export type ImageryWeeklyDecision = { action: "idle"; reason: string } | { action: "run"; reason: string; week: string };

/** Pure: what this tick should do. `lastRunWeek` is last_run.json's week (a
 *  FINISHED run, any status); `inFlightWeek` is this process's own attempt. */
export function decideImageryWeekly(nowMs: number, s: { enabled: boolean; lastRunWeek: string | null; inFlightWeek: string }): ImageryWeeklyDecision {
  if (!s.enabled) return { action: "idle", reason: "VOLTRADE_IMAGERY_WEEKLY off" };
  if (!inImageryWeeklyWindow(nowMs)) return { action: "idle", reason: "outside Saturday 16:00-22:00 ET" };
  const week = isoWeekKey(zonedParts(nowMs, ET).date);
  if (s.lastRunWeek === week) return { action: "idle", reason: `already ran ${week}` };
  if (s.inFlightWeek === week) return { action: "idle", reason: `already attempted ${week} in this process` };
  return { action: "run", week, reason: s.lastRunWeek ? `last run ${s.lastRunWeek}` : "no run yet" };
}

export interface ImageryWeeklyOutcome { status: "ok" | "skipped" | "error"; detail: string }

const obj = (v: unknown): Record<string, unknown> => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

/** Parse the Python's one-line JSON summary (its last stdout line). Errored
 *  steps first: the heartbeat detail is cut at 200 characters. */
export function parseImageryWeeklySummary(stdout: string): ImageryWeeklyOutcome {
  const last = stdout.trim().split("\n").pop() ?? "";
  let j: Record<string, unknown>;
  try { j = obj(JSON.parse(last)); } catch (e) {
    return { status: "error", detail: `unparseable summary: ${last.slice(0, 120)} (${e instanceof Error ? e.message : String(e)})` };
  }
  const st = str(j.status);
  const steps = Array.isArray(j.steps) ? j.steps.map(obj) : [];
  if ((st !== "ok" && st !== "skipped" && st !== "error") || steps.length === 0) {
    return { status: "error", detail: `status ${String(st)}, no steps reported` };
  }
  const rank = (s: Record<string, unknown>) => (s.status === "error" ? 0 : s.status === "ok" ? 1 : 2);
  const detail = [...steps].sort((a, b) => rank(a) - rank(b))
    .map((s) => `${str(s.step) ?? "?"} ${str(s.status) ?? "?"}: ${(str(s.detail) ?? "").slice(0, 90)}`).join("; ");
  return { status: st, detail };
}

/** Run the job once (process-group kill on timeout). Never throws. The Python
 *  exits 1 on an errored step with a full summary: that summary is the outcome. */
export async function runImageryWeekly(env: NodeJS.ProcessEnv, exec: WalkforwardExec = execGroupKill): Promise<ImageryWeeklyOutcome & { summarized: boolean }> {
  try {
    const { stdout } = await exec(IMAGERY_WEEKLY_CMD, {
      timeout: IMAGERY_WEEKLY_TIMEOUT_MS, killSignal: "SIGKILL", env: { ...env, ...WALKFORWARD_ENV_CAPS }, maxBuffer: 1024 * 1024, encoding: "utf8",
    });
    const out = parseImageryWeeklySummary(stdout);
    return { ...out, summarized: !out.detail.startsWith("unparseable") };
  } catch (e) {
    const err = e as { killed?: boolean; signal?: string | null; code?: unknown; stdout?: string; stderr?: string; message?: string };
    if (err.killed) return { status: "error", summarized: false, detail: `exceeded the ${Math.round(IMAGERY_WEEKLY_TIMEOUT_MS / 60_000)}-minute budget — process group killed` };
    const fromStdout = err.stdout ? parseImageryWeeklySummary(err.stdout) : null;
    if (fromStdout && !fromStdout.detail.startsWith("unparseable") && !fromStdout.detail.includes("no steps reported")) return { ...fromStdout, summarized: true };
    const tail = String(err.stderr || err.message || "").trim().slice(-160);
    return { status: "error", summarized: false, detail: `code=${String(err.code ?? "?")} signal=${String(err.signal ?? "none")}: ${tail}` };
  }
}

export function readLastRunWeek(root: string): string | null {
  try {
    return str(obj(JSON.parse(fs.readFileSync(path.join(root, "last_run.json"), "utf8"))).week);
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[imagery_weekly] last_run.json unreadable:", e instanceof Error ? e.message : e);
    return null;
  }
}

/** Record a finished run: last_run.json (atomic) always; a runs.jsonl ledger
 *  line only when the Python did not write its own (it died or timed out). */
export function recordImageryWeeklyRun(root: string, week: string, nowMs: number, out: ImageryWeeklyOutcome & { summarized: boolean }): void {
  try {
    fs.mkdirSync(root, { recursive: true });
    const finishedAt = new Date(nowMs).toISOString();
    if (!out.summarized) {
      const line = { schema: "imagery_weekly_run/1", at: finishedAt, week, runtime: "server", status: out.status, detail: `the job wrote no ledger line: ${out.detail}`, steps: [] };
      fs.appendFileSync(path.join(root, "runs.jsonl"), JSON.stringify(line) + "\n");
    }
    const tmp = path.join(root, "last_run.json.tmp");
    fs.writeFileSync(tmp, JSON.stringify({ week, finished_at: finishedAt, status: out.status, detail: out.detail.slice(0, 400) }));
    fs.renameSync(tmp, path.join(root, "last_run.json"));
  } catch (e) {
    console.error("[imagery_weekly] could not record the run:", e instanceof Error ? e.message : e);
  }
}

/** One tick: decide, run, beat, record. Exported for the test (exec injected). */
export async function imageryWeeklyTick(nowMs: number, env: NodeJS.ProcessEnv, state: { inFlightWeek: string; running: boolean }, exec?: WalkforwardExec): Promise<ImageryWeeklyDecision> {
  const root = imageryWeeklyRoot(env);
  const d = decideImageryWeekly(nowMs, { enabled: imageryWeeklyFlag(env).on, lastRunWeek: readLastRunWeek(root), inFlightWeek: state.inFlightWeek });
  if (d.action !== "run" || state.running) return d;
  state.inFlightWeek = d.week;
  state.running = true;
  beat("imagery_weekly", "start");
  try {
    const out = await runImageryWeekly(env, exec);
    recordImageryWeeklyRun(root, d.week, Date.now(), out);
    beat("imagery_weekly", "finish", out.status, `${out.status}: ${out.detail}`);
  } catch (e) {
    beat("imagery_weekly", "finish", "error", e instanceof Error ? e.message : String(e));
  } finally {
    state.running = false;
  }
  return d;
}

let booted = false;

/** Weekly tick (unref'd; first tick 2 min after boot so a Saturday deploy still runs). */
export function bootImageryWeekly(env: NodeJS.ProcessEnv = process.env): void {
  if (booted) return;
  booted = true;
  const state = { inFlightWeek: "", running: false };
  const tick = () => { void imageryWeeklyTick(Date.now(), env, state); };
  setTimeout(tick, 2 * 60_000).unref?.();
  setInterval(tick, IMAGERY_WEEKLY_TICK_MS).unref?.();
}
