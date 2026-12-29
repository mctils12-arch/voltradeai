// skyNight.ts: makes yesterday's recorded sky each night, when it is safe to (2026-12-28).
//
// OFF unless SKY_NIGHT=1. Off, it sets no timer and starts nothing.
//
// On, it looks every ten minutes between 00:10 and 03:00 ET, when the markets are
// shut and the bot's own scan sleeps (20:00 to 04:00 ET), and starts skyNightJob.ts
// as a process of its own, at low priority, with one worker: one day (about five
// minutes) a process, one after the other, newest first, at most DAYS_A_NIGHT while
// the last 30 are filling and one a night after that. Before each it waits while any
// of the bot's jobs is running or memory is short; it ends the job if memory gets
// short under it, and stops at 03:00 or after two failures. A night that stored nothing,
// or could not make yesterday, is an error in the job log (so the health page shows it)
// and is tried again NIGHT_AGAIN_MS later. Its
// record is the server's own job log (jobHeartbeat.ts), read and never changed for
// other jobs, so a restart does not start the night over. One line a night is logged.
//
// A release that stops the server in the middle costs the day being made and nothing
// else: the run is marked as stopped by us, does not count as a try, and the night goes
// on RESUME_MS after the new server's start with the newest day still missing (the
// bucket itself says which are in). A server that was killed or crashed writes no such
// mark, so a run that brings it down is not started a third time.
import { spawn, type ChildProcess } from "child_process";
import fs from "fs";
import path from "path";
import { beat, heartbeatStore, noteJobError, zonedParts, type HeartbeatFile, type JobRun } from "./jobHeartbeat";
import { memoryCeiling, memoryPressure, type MemoryCeiling } from "./memoryCeiling";
import { HELPER_ENV } from "./skyHelper";
import type { DayResult } from "./skyNightJob";

export const SKY_NIGHT_JOB = "sky_day_nightly";
export const SKY_TICK_MS = 10 * 60_000;
/** the first look after a start: past the busy first minute of a boot, well before the first tick */
export const RESUME_MS = 3 * 60_000;
/** written into the open run when a release stops the server; jobHeartbeat.ts keeps it when the next start closes that run */
export const STOPPED_BY_US = "a release stopped the server";
/** minutes after midnight, New York */
export const OPEN_MIN = 10;
export const CLOSE_MIN = 3 * 60;
/** failed days that end a run, and runs a night that ended with the server */
export const MAX_TRIES = 2;
/** from a failed run to the next, until 03:00 */
export const NIGHT_AGAIN_MS = 30 * 60_000;
/** the 30 days fill in five nights */
export const DAYS_A_NIGHT = 6;
/** between two days, while the bot is busy or memory is short */
export const LOOK_AGAIN_MS = 60_000;
export const KILL_AFTER_MS = 25 * 60_000;
export const WATCH_MS = 10_000;
/** measured 2026-12-28: 822 MB at its highest with one worker */
export const NEED_FREE_MB = 3_000;
export const END_BELOW_MB = 1_500;
export const NICE = 15;
/** the trading side's own jobs, as jobHeartbeat.ts names them */
export const BOT_JOBS = ["tier1_reflex", "tier2_scan", "tier3_strategic", "ml_retrain", "daily_reset"] as const;
/** an open run older than this never wrote its end */
const OPEN_RUN_MAX_MS = 60 * 60_000;

export function skyNightEnabled(env: Record<string, string | undefined> = process.env): boolean {
  return (env.SKY_NIGHT ?? "").trim() === "1";
}
const minuteAt = (ms: number): number => zonedParts(ms, "America/New_York").minutes;
export const inSkyNightWindow = (ms: number): boolean => minuteAt(ms) >= OPEN_MIN && minuteAt(ms) < CLOSE_MIN;
export type NightChoice = { do: "idle" | "run" } | { do: "wait"; why: string };
/** Pure: why a day may not be started now; null = it may */
export function notNow(nowMs: number, jobs: HeartbeatFile["jobs"], mem: MemoryCeiling, heapUsedMB: number): string | null {
  const busy = BOT_JOBS.find((id) => { const r = jobs[id]?.at(-1); return r && r.finishedAt === undefined && nowMs - r.startedAt < OPEN_RUN_MAX_MS; });
  if (busy) return `the bot was busy (${busy})`;
  if (mem.cgroupHeadroomMB == null) return "free memory could not be read";
  if (mem.cgroupHeadroomMB < NEED_FREE_MB || memoryPressure(heapUsedMB, mem) !== "ok") return `memory was short (${mem.cgroupHeadroomMB} MB free)`;
  return null;
}
/** Pure: a run that was open when its server ended (jobHeartbeat.ts closes it so at the next start) */
const ended = (r: JobRun): boolean => r.status === "error" && !!r.detail?.startsWith("interrupted:");
/** Pure: a run that a release cut off, not one that failed or brought the server down */
export const cutByRelease = (r: JobRun): boolean => ended(r) && !!r.detail?.includes(STOPPED_BY_US);
/** Pure: what this tick does */
export function chooseNight(nowMs: number, jobs: HeartbeatFile["jobs"], mem: MemoryCeiling, heapUsedMB: number): NightChoice {
  if (!inSkyNightWindow(nowMs)) return { do: "idle" };
  const since = nowMs - (minuteAt(nowMs) + 1) * 60_000;
  const tonight = (jobs[SKY_NIGHT_JOB] ?? []).filter((r) => r.startedAt >= since && !cutByRelease(r)), last = tonight.at(-1);
  // done, or running; "skipped" = no day made (written until 2026-12-29), which is not done
  if (tonight.some((r) => r.status !== "error" && r.status !== "skipped") || tonight.filter(ended).length >= MAX_TRIES) return { do: "idle" };
  if (last && nowMs - (last.finishedAt ?? last.startedAt) < NIGHT_AGAIN_MS) return { do: "idle" };
  const why = notNow(nowMs, jobs, mem, heapUsedMB);
  if (why) return { do: "wait", why };
  return { do: "run" };
}

export function jobFile(dir: string = typeof __dirname === "string" ? __dirname : ""): string {
  const built = path.join(dir || path.resolve("dist"), "sky-night.cjs");
  return dir && fs.existsSync(built) ? built : path.resolve("server/skyNightJob.ts");
}
/** `nice` starts it, so every thread of it is low from its first moment */
function start(tried: readonly string[], rest?: number): ChildProcess {
  const env: NodeJS.ProcessEnv = { SKY_NIGHT_CHILD: "1", SKY_NIGHT_TRIED: tried.join(","), ...(rest == null ? {} : { SKY_NIGHT_REST: String(rest) }) }, file = jobFile();
  for (const k of HELPER_ENV) if (process.env[k] !== undefined) env[k] = process.env[k];
  return spawn("nice", ["-n", String(NICE), process.execPath, "--max-old-space-size=768", ...(file.endsWith(".ts") ? ["--import", "tsx"] : []), file], { env, stdio: ["ignore", "inherit", "inherit", "ipc"] });
}
/** one run, start to end: always settles, and the process is always gone by then */
export function runChild(o: { tried?: readonly string[]; rest?: number; start?: () => ChildProcess; mem?: () => MemoryCeiling; killAfterMs?: number; watchMs?: number } = {}): Promise<DayResult> {
  return new Promise((done) => {
    const c = (o.start ?? (() => start(o.tried ?? [], o.rest)))(), mem = o.mem ?? memoryCeiling;
    let said: DayResult | null = null, over = false;
    const end = (r: DayResult) => { if (over) return; over = true; clearTimeout(late); clearInterval(watch); c.kill("SIGKILL"); done(r); };
    const late = setTimeout(() => end({ status: "error", line: "took too long and was ended" }), o.killAfterMs ?? KILL_AFTER_MS);
    const watch = setInterval(() => { const f = mem().cgroupHeadroomMB; if (f != null && f < END_BELOW_MB) end({ status: "error", line: `ended early: memory got short (${f} MB free)` }); }, o.watchMs ?? WATCH_MS);
    c.on("message", (m) => { said = m as DayResult; });
    c.on("error", (e) => end({ status: "error", line: `could not start: ${e.message}` }));
    c.on("exit", (code, sig) => end(said ?? { status: "error", line: `ended without an answer (${sig ?? code})` }));
  });
}

export interface NightDeps { run: (tried: readonly string[], rest?: number) => Promise<DayResult>; notNow: () => string | null; open: () => boolean; wait: (ms: number) => Promise<void> }
/** one night: day after day while some are missing, each only when it may start; one result, one line */
export async function runNight(d: NightDeps): Promise<{ status: DayResult["status"]; line: string }> {
  const tried: string[] = [], lines: string[] = [];
  let stored = 0, failed = 0, done = false, newest = true, rest: number | undefined;
  while (tried.length < DAYS_A_NIGHT) {
    let why = tried.length || failed ? d.notNow() : null; // the tick has just looked for the first
    while (why && d.open()) { await d.wait(LOOK_AGAIN_MS); why = d.notNow(); }
    if (!d.open()) { lines.push(why ? `stopped at 03:00: ${why}` : "stopped at 03:00"); break; }
    const r = await d.run(tried, rest);
    if (r.status !== "ok" && !lines.length) newest = false;
    done ||= r.status === "ok";
    rest = r.rest ?? rest;
    lines.push(r.line);
    if (r.stored) stored++;
    if (r.status === "error" && ++failed >= MAX_TRIES) break;
    if (!r.day || !r.more) break;
    tried.push(r.day);
  }
  // done = the newest missing day is in (or none is missing); an older one that failed comes up again tomorrow
  return { status: done && newest ? "ok" : "error", line: `${stored > 1 ? `${stored} days; ` : ""}${lines.join("; ")}` };
}

let booted = false;
export function bootSkyNight(env: NodeJS.ProcessEnv = process.env, mem: () => MemoryCeiling = memoryCeiling): void {
  if (booted || !skyNightEnabled(env)) return;
  booted = true;
  let running = false, waited = "", inRun = false, stopping = false;
  const say = (r: { status: string; line: string }) => console.log(`[sky-night] ${r.status}: ${r.line}`);
  const heap = () => Math.round(process.memoryUsage().heapUsed / (1024 * 1024)), jobs = () => heartbeatStore().snapshot().jobs;
  const deps: NightDeps = {
    run: (tried, rest) => runChild({ tried, rest, mem }), notNow: () => notNow(Date.now(), jobs(), mem(), heap()),
    open: () => !stopping && inSkyNightWindow(Date.now()), wait: (ms) => new Promise((ok) => { setTimeout(ok, ms).unref?.(); }),
  };
  const tick = async () => {
    if (running || stopping) return;
    running = true;
    try {
      const go = chooseNight(Date.now(), jobs(), mem(), heap());
      if (go.do === "wait") { waited = go.why; return; }
      if (go.do === "idle") {
        if (waited) { // the window closed while it waited
          beat("sky_day_nightly", "finish", "error", `no day made tonight: ${waited}`);
          say({ status: "error", line: `no day made tonight: ${waited}` });
          waited = "";
        }
        return;
      }
      waited = "";
      beat("sky_day_nightly", "start");
      inRun = true;
      const r = await runNight(deps);
      if (stopping) return; // the run stays open with its mark; the next start closes it
      beat("sky_day_nightly", "finish", r.status, r.line);
      say(r);
    } catch (e) {
      if (!stopping) beat("sky_day_nightly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally { running = false; inRun = false; }
  };
  // bot.ts ends the server after its own network call, so this is written in time
  process.on("SIGTERM", () => {
    if (stopping) return;
    stopping = true;
    if (inRun) noteJobError("sky_day_nightly", STOPPED_BY_US);
  });
  setTimeout(() => { void tick(); }, RESUME_MS).unref?.();
  setInterval(() => { void tick(); }, SKY_TICK_MS).unref?.();
}
