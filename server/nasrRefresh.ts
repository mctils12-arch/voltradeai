/**
 * nasrRefresh.ts — the nightly job that runs nasr_refresh_job.py (repo root:
 * the production image ships root *.py, never scripts/) and switches the NASR
 * readers to the cycle in effect (GridVision overhaul, after G.3, 2026-12-06).
 *
 * WHAT IT REPLACES: the three NASR tables (fixes, airways, ATC frequencies)
 * were refreshed only when a session ran scripts/refresh_nasr.py and committed
 * the files. They sat 9 days behind before #1945 (2026-12-05).
 *
 * WHEN: once per ET day, start inside 00:00-01:00 ET (before the 01:00-03:00
 * snapshot refresh, so the two never stack). The day's attempt is read from
 * the Python's own last_run.json, so a restarted container does not fetch
 * again. The Python builds the cycle in effect and the next one (the FAA posts
 * a cycle about four weeks early); a run against two cycles measured 3.9 s,
 * 56 MB peak, 2 x ~22 MB downloads (session machine, 2026-12-06).
 *
 * ROLLOVER: every tick (20 min, also outside the window) compares what the
 * readers should serve (nasrTables.nasrChoice: the newest complete cycle IN
 * EFFECT, never one staged ahead) with what they were last switched to, and
 * resets the three readers when it changed: at the 0901Z cycle change the
 * staged cycle is served within one tick, with no download.
 *
 * NOT KNOWN AT BUILD TIME: whether Railway reaches nfdc.faa.gov (the session
 * machine does; HEAD answers 503, GET 200, so the job uses GET only). The
 * first night's job row answers it; until a cycle is built the bundled tables
 * stay served.
 *
 * FLAG: VOLTRADE_NASR_REFRESH, default ON; off stops the job AND makes the
 * readers ignore the volume copies (nasrTables.ts).
 */
import fs from "fs";
import path from "path";
import { scheduleFirstTick } from "./firstTick";
import { beat, zonedParts } from "./jobHeartbeat";
import { execGroupKill } from "./pythonExec";
import { WALKFORWARD_ENV_CAPS, type RunOutcome, type WalkforwardExec } from "./walkforward";
import { bundledNasrPath, nasrChoice, nasrRefreshEnabled, nasrRefreshRoot } from "./nasrTables";
import { resetNavFixes } from "./navFixes";
import { resetNavAirways } from "./navAirways";
import { _resetAtcData } from "./atcFrequencies";

export const NASR_REFRESH_JOB = "nasr_refresh_nightly";
export const NASR_REFRESH_TIMEOUT_MS = 15 * 60_000;
export const NASR_REFRESH_TICK_MS = 20 * 60_000;
export const NASR_REFRESH_MAX_RSS_MB = 400;
export const NASR_REFRESH_WINDOW_START_MIN = 0;
export const NASR_REFRESH_WINDOW_END_MIN = 60;
/** two cycles of three tables are ~7 MB; a download is staged on the volume too */
export const NASR_REFRESH_MIN_FREE_BYTES = 100_000_000;
const ET = "America/New_York";

export function nasrRefreshCmd(root: string, bundledDir: string): string {
  const q = (s: string) => `'${s.replace(/'/g, "'\\''")}'`;
  return `python3 nasr_refresh_job.py --run --nice 19 --max-rss-mb ${NASR_REFRESH_MAX_RSS_MB} --out-root ${q(root)} --bundled-dir ${q(bundledDir)}`;
}

export function inNasrRefreshWindow(nowMs: number): boolean {
  const m = zonedParts(nowMs, ET).minutes;
  return m >= NASR_REFRESH_WINDOW_START_MIN && m < NASR_REFRESH_WINDOW_END_MIN;
}

export type NasrRefreshDecision =
  | { action: "idle"; reason: string }
  | { action: "skip" | "run"; reason: string; day: string };

/** Pure: what this tick should do about the download. */
export function decideNasrRefresh(nowMs: number, s: { enabled: boolean; lastFinishedAt: string | null; lastAttemptDay: string; freeBytes: number | null }): NasrRefreshDecision {
  if (!s.enabled) return { action: "idle", reason: "VOLTRADE_NASR_REFRESH off" };
  if (!inNasrRefreshWindow(nowMs)) return { action: "idle", reason: "outside 00:00-01:00 ET" };
  const day = zonedParts(nowMs, ET).date;
  if (s.lastAttemptDay === day) return { action: "idle", reason: `already attempted ${day}` };
  const last = s.lastFinishedAt ? Date.parse(s.lastFinishedAt) : NaN;
  if (Number.isFinite(last) && zonedParts(last, ET).date === day) return { action: "idle", reason: `already ran ${day} (before a restart)` };
  if (s.freeBytes !== null && s.freeBytes < NASR_REFRESH_MIN_FREE_BYTES) {
    return { action: "skip", day, reason: `only ${Math.floor(s.freeBytes / 1e6)} MB free on the volume (< ${NASR_REFRESH_MIN_FREE_BYTES / 1e6} MB)` };
  }
  return { action: "run", day, reason: s.lastFinishedAt ? `last finished ${s.lastFinishedAt}` : "no run yet" };
}

const obj = (v: unknown): Record<string, unknown> => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

export function nasrLastFinishedAt(root: string): string | null {
  try { return str(obj(JSON.parse(fs.readFileSync(path.join(root, "last_run.json"), "utf8"))).finished_at); } catch { return null; }
}

export interface NasrRefreshOutcome extends RunOutcome { built: number }

/** Parse the Python's last stdout line into the job row (failures first; the row is cut at 200 characters). */
export function parseNasrRefreshSummary(stdout: string): NasrRefreshOutcome {
  const last = stdout.trim().split("\n").pop() ?? "";
  let j: Record<string, unknown>;
  try { j = obj(JSON.parse(last)); } catch (e) {
    return { status: "error", built: 0, detail: `unparseable summary: ${last.slice(0, 120)} (${e instanceof Error ? e.message : String(e)})` };
  }
  const st = str(j.status);
  const cycles = obj(j.cycles);
  const keys = Object.keys(cycles).sort();
  if ((st !== "ok" && st !== "error") || !keys.length) return { status: "error", built: 0, detail: str(j.reason) ?? `status ${String(st)}, no cycles reported` };
  const describe = (k: string) => {
    const r = obj(cycles[k]);
    const s = str(r.status) ?? "?";
    if (s === "built") return `${k} built (${String(r.fixes)} fixes)`;
    if (s === "present" || s === "not_posted") return `${k} ${s.replace("_", " ")}`;
    return `${k} ${s}: ${(str(r.reason) ?? "no reason given").slice(0, 70)}`;
  };
  const bad = keys.filter((k) => ["error", "rejected"].includes(str(obj(cycles[k]).status) ?? ""));
  const good = keys.filter((k) => !bad.includes(k));
  const built = keys.filter((k) => str(obj(cycles[k]).status) === "built").length;
  return { status: st, built, detail: `${[...bad, ...good].map(describe).join("; ")} (${String(j.elapsed_s)}s, peak ${String(j.peak_rss_mb)} MB)` };
}

export async function runNasrRefresh(env: NodeJS.ProcessEnv, exec: WalkforwardExec = execGroupKill): Promise<NasrRefreshOutcome> {
  const root = nasrRefreshRoot(env);
  try {
    fs.mkdirSync(root, { recursive: true });
    const { stdout } = await exec(nasrRefreshCmd(root, path.dirname(bundledNasrPath("nasr_fixes.json"))), {
      timeout: NASR_REFRESH_TIMEOUT_MS, killSignal: "SIGKILL", env: { ...env, ...WALKFORWARD_ENV_CAPS }, maxBuffer: 1024 * 1024, encoding: "utf8",
    });
    return parseNasrRefreshSummary(stdout);
  } catch (e) {
    const err = e as { killed?: boolean; signal?: string | null; code?: unknown; stdout?: string; stderr?: string; message?: string };
    if (err.killed) return { status: "error", built: 0, detail: `exceeded the ${Math.round(NASR_REFRESH_TIMEOUT_MS / 60_000)}-minute budget — process group killed` };
    const fromStdout = err.stdout ? parseNasrRefreshSummary(err.stdout) : null;
    if (fromStdout && !fromStdout.detail.startsWith("unparseable")) return fromStdout;
    const tail = String(err.stderr || err.message || "").trim().slice(-160);
    return { status: "error", built: 0, detail: `code=${String(err.code ?? "?")} signal=${String(err.signal ?? "none")}: ${tail}` };
  }
}

/** What the readers were last switched to ("bundled" or a cycle date). */
let adopted: string | null = null;

/** Reset the three readers when the copy they should serve changed. Returns
 *  the new key when it did. The first call only records the key: the readers
 *  load lazily from nasrTablePath, so there is nothing to reset at boot. */
export function adoptNasrChoice(nowMs = Date.now(), env: NodeJS.ProcessEnv = process.env, reset = resetNasrReaders): string | null {
  const c = nasrChoice(nowMs, env);
  const key = c.cycle ?? "bundled";
  if (adopted === null) { adopted = key; return null; }
  if (key === adopted) return null;
  adopted = key;
  reset();
  console.log(`[nasr-refresh] readers switched to ${key} (cycle in effect ${c.inEffect}${c.staged ? `, ${c.staged} staged` : ""})`);
  return key;
}

export function resetNasrReaders(): void {
  resetNavFixes();
  resetNavAirways();
  _resetAtcData();
}

/** test hook */
export function _resetNasrAdoption(): void { adopted = null; }

let booted = false;

/** 20-min tick (unref'd; first tick 2 to 5 min after boot, firstTick.ts). One run at a time. */
export function bootNasrRefresh(env: NodeJS.ProcessEnv = process.env): void {
  if (booted) return;
  booted = true;
  let running = false;
  let lastAttemptDay = "";
  adoptNasrChoice(Date.now(), env);
  const tick = async () => {
    try { adoptNasrChoice(Date.now(), env); } catch (e) { console.error("[nasr-refresh] adopt:", e instanceof Error ? e.message : e); }
    if (running) return;
    const root = nasrRefreshRoot(env);
    let free: number | null = null;
    try { const s = fs.statfsSync(root.startsWith("/data") ? "/data" : path.dirname(root)); free = Number(s.bavail) * Number(s.bsize); } catch { free = null; }
    const d = decideNasrRefresh(Date.now(), { enabled: nasrRefreshEnabled(env), lastFinishedAt: nasrLastFinishedAt(root), lastAttemptDay, freeBytes: free });
    if (d.action === "idle") return;
    lastAttemptDay = d.day;
    running = true;
    beat("nasr_refresh_nightly", "start");
    try {
      if (d.action === "skip") { beat("nasr_refresh_nightly", "finish", "skipped", d.reason); return; }
      const out = await runNasrRefresh(env);
      if (out.built > 0) adoptNasrChoice(Date.now(), env);
      beat("nasr_refresh_nightly", "finish", out.status === "error" ? "error" : "ok", out.detail);
    } catch (e) {
      beat("nasr_refresh_nightly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  scheduleFirstTick("nasr_refresh_nightly", () => { void tick(); });
  setInterval(() => { void tick(); }, NASR_REFRESH_TICK_MS).unref?.();
}
