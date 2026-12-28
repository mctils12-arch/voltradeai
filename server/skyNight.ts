// skyNight.ts: makes yesterday's recorded sky each night, when it is safe to (2026-12-28).
//
// OFF unless SKY_NIGHT=1. Off, it sets no timer and starts nothing.
//
// On, it looks every ten minutes between 00:10 and 03:00 ET, when the markets are
// shut and the bot's own scan sleeps (20:00 to 04:00 ET), and starts skyNightJob.ts
// as a process of its own, at low priority, with one worker, once a night. It waits
// while any of the bot's jobs is running or memory is short, ends the job if memory
// gets short under it, and gives the night up after 03:00 or two failed tries. Its
// record is the server's own job log (jobHeartbeat.ts), read and never changed for
// other jobs, so a restart does not start the night over. One line a night is logged.
import { spawn, type ChildProcess } from "child_process";
import fs from "fs";
import path from "path";
import { beat, heartbeatStore, zonedParts, type HeartbeatFile } from "./jobHeartbeat";
import { memoryCeiling, memoryPressure, type MemoryCeiling } from "./memoryCeiling";
import { HELPER_ENV } from "./skyHelper";
import type { NightResult } from "./skyNightJob";

export const SKY_NIGHT_JOB = "sky_day_nightly";
export const SKY_TICK_MS = 10 * 60_000;
/** minutes after midnight, New York */
export const OPEN_MIN = 10;
export const CLOSE_MIN = 3 * 60;
export const MAX_TRIES = 2;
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
/** Pure: what this tick does */
export function chooseNight(nowMs: number, jobs: HeartbeatFile["jobs"], mem: MemoryCeiling, heapUsedMB: number): NightChoice {
  if (!inSkyNightWindow(nowMs)) return { do: "idle" };
  const since = nowMs - (minuteAt(nowMs) + 1) * 60_000;
  const tonight = (jobs[SKY_NIGHT_JOB] ?? []).filter((r) => r.startedAt >= since);
  if (tonight.some((r) => r.status !== "error") || tonight.length >= MAX_TRIES) return { do: "idle" }; // a cut-off run is an error there
  const busy = BOT_JOBS.find((id) => { const r = jobs[id]?.at(-1); return r && r.finishedAt === undefined && nowMs - r.startedAt < OPEN_RUN_MAX_MS; });
  if (busy) return { do: "wait", why: `the bot was busy (${busy})` };
  if (mem.cgroupHeadroomMB == null) return { do: "wait", why: "free memory could not be read" };
  if (mem.cgroupHeadroomMB < NEED_FREE_MB || memoryPressure(heapUsedMB, mem) !== "ok") return { do: "wait", why: `memory was short (${mem.cgroupHeadroomMB} MB free)` };
  return { do: "run" };
}

export function jobFile(dir: string = typeof __dirname === "string" ? __dirname : ""): string {
  const built = path.join(dir || path.resolve("dist"), "sky-night.cjs");
  return dir && fs.existsSync(built) ? built : path.resolve("server/skyNightJob.ts");
}
/** `nice` starts it, so every thread of it is low from its first moment */
function start(): ChildProcess {
  const env: NodeJS.ProcessEnv = { SKY_NIGHT_CHILD: "1" }, file = jobFile();
  for (const k of HELPER_ENV) if (process.env[k] !== undefined) env[k] = process.env[k];
  return spawn("nice", ["-n", String(NICE), process.execPath, "--max-old-space-size=768", ...(file.endsWith(".ts") ? ["--import", "tsx"] : []), file], { env, stdio: ["ignore", "inherit", "inherit", "ipc"] });
}
/** one run, start to end: always settles, and the process is always gone by then */
export function runChild(o: { start?: () => ChildProcess; mem?: () => MemoryCeiling; killAfterMs?: number; watchMs?: number } = {}): Promise<NightResult> {
  return new Promise((done) => {
    const c = (o.start ?? start)(), mem = o.mem ?? memoryCeiling;
    let said: NightResult | null = null, over = false;
    const end = (r: NightResult) => { if (over) return; over = true; clearTimeout(late); clearInterval(watch); c.kill("SIGKILL"); done(r); };
    const late = setTimeout(() => end({ status: "error", line: "took too long and was ended" }), o.killAfterMs ?? KILL_AFTER_MS);
    const watch = setInterval(() => { const f = mem().cgroupHeadroomMB; if (f != null && f < END_BELOW_MB) end({ status: "error", line: `ended early: memory got short (${f} MB free)` }); }, o.watchMs ?? WATCH_MS);
    c.on("message", (m) => { said = m as NightResult; });
    c.on("error", (e) => end({ status: "error", line: `could not start: ${e.message}` }));
    c.on("exit", (code, sig) => end(said ?? { status: "error", line: `ended without an answer (${sig ?? code})` }));
  });
}

let booted = false;
export function bootSkyNight(env: NodeJS.ProcessEnv = process.env): void {
  if (booted || !skyNightEnabled(env)) return;
  booted = true;
  let running = false, waited = "";
  const say = (r: NightResult) => console.log(`[sky-night] ${r.status}: ${r.line}`);
  const tick = async () => {
    if (running) return;
    running = true;
    try {
      const go = chooseNight(Date.now(), heartbeatStore().snapshot().jobs, memoryCeiling(), Math.round(process.memoryUsage().heapUsed / (1024 * 1024)));
      if (go.do === "wait") { waited = go.why; return; }
      if (go.do === "idle") {
        if (waited) { // the window closed while it waited
          beat("sky_day_nightly", "finish", "skipped", `night skipped: ${waited}`);
          say({ status: "skipped", line: `night skipped: ${waited}` });
          waited = "";
        }
        return;
      }
      waited = "";
      beat("sky_day_nightly", "start");
      const r = await runChild();
      beat("sky_day_nightly", "finish", r.status, r.line);
      say(r);
    } catch (e) {
      beat("sky_day_nightly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally { running = false; }
  };
  setInterval(() => { void tick(); }, SKY_TICK_MS).unref?.();
}
