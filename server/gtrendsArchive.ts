/**
 * gtrendsArchive.ts — the nightly job that runs gtrends_archive_job.py (repo
 * root: the production image ships root *.py, never scripts/).
 *
 * WHY (research/open_questions.md 2026-12-19 GOOGLE TRENDS RE-PROBE): the
 * google_trends_pytrends root died at gate 1 on 2026-07-05 for ACCESS (429s
 * after ~45 pulls in ~35 min), with its data stable (r 0.998). Two single
 * 20-pull rounds from a session machine on 2026-12-19 both returned 20/20.
 * Whether ONE round a night from production keeps meeting the probe's 80%
 * bar is the open gate-1 question; each night of this job answers it, and the
 * nights that meet it are the archive (<DATA_DIR>/datacore_archive/gtrends/
 * <UTC date>.jsonl, the archive's day-file layout, so the freshness table and
 * stream inventory read its age like every other stream).
 *
 * WHEN: once per ET day, start inside 21:00-23:00 ET (after the bot's
 * after-hours cadence ends at 20:00 ET; away from the 01:00-06:00 ET nightly
 * jobs). About 20 requests 5 s apart, ~2 minutes, ~100 MB. The day's attempt
 * is read from the Python's last_run.json, so a restart does not pull again,
 * and the Python itself refuses a date already on file. HOW: the long-job
 * lane's exec (detached process group, nice 19).
 *
 * The row says "error" when fewer than 16 of 20 terms came back, naming the
 * first 429. Raw Google index values, unchanged; nothing a trading path or a
 * public route reads. FLAG: VOLTRADE_GTRENDS_ARCHIVE, default ON.
 */
import fs from "fs";
import path from "path";
import { scheduleFirstTick } from "./firstTick";
import { beat, zonedParts } from "./jobHeartbeat";
import { execGroupKill } from "./pythonExec";
import { WALKFORWARD_ENV_CAPS, type RunOutcome, type WalkforwardExec } from "./walkforward";
import { version as pkgVersion } from "../package.json";

export const GTRENDS_ARCHIVE_JOB = "gtrends_archive_nightly";
export const GTRENDS_ARCHIVE_ENV = "VOLTRADE_GTRENDS_ARCHIVE";
export const GTRENDS_ARCHIVE_SUBDIR = "gtrends";
/** Beside the day files; the "_" keeps it out of the newest-file read. */
export const GTRENDS_ARCHIVE_LAST_RUN = "_last_run.json";
export const GTRENDS_ARCHIVE_TIMEOUT_MS = 10 * 60_000;
export const GTRENDS_ARCHIVE_TICK_MS = 20 * 60_000;
export const GTRENDS_ARCHIVE_WINDOW_START_MIN = 21 * 60;
export const GTRENDS_ARCHIVE_WINDOW_END_MIN = 23 * 60;
/** One night's file is ~40 KB; below this the job writes nothing. */
export const GTRENDS_ARCHIVE_MIN_FREE_BYTES = 16_000_000;
const ET = "America/New_York";

/** Unset or "1"/"true"/"on"/"yes" = on (default); anything else = off. */
export function gtrendsArchiveEnabled(env: Record<string, string | undefined> = process.env): boolean {
  const raw = env[GTRENDS_ARCHIVE_ENV];
  const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
  return v === "1" || v === "true" || v === "on" || v === "yes";
}

export function gtrendsArchiveRoot(env: Record<string, string | undefined> = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "datacore_archive", GTRENDS_ARCHIVE_SUBDIR);
}

export function gtrendsArchiveCmd(codeVersion: string = pkgVersion): string {
  const v = /^[0-9A-Za-z.+-]{1,40}$/.test(codeVersion) ? codeVersion : "unknown";
  return `python3 gtrends_archive_job.py --run --nice 19 --code-version ${v}`;
}

/** Any day, 21:00-23:00 ET. */
export function inGtrendsArchiveWindow(nowMs: number): boolean {
  const p = zonedParts(nowMs, ET);
  return p.minutes >= GTRENDS_ARCHIVE_WINDOW_START_MIN && p.minutes < GTRENDS_ARCHIVE_WINDOW_END_MIN;
}

export type GtrendsArchiveDecision =
  | { action: "idle"; reason: string }
  | { action: "skip" | "run"; reason: string; day: string };

/** Pure: what this tick should do. `lastFinishedAt` is _last_run.json's
 *  finished_at (any status: one attempt a night, also after an error — a
 *  second try into a rate limit is what the job exists to avoid). */
export function decideGtrendsArchive(nowMs: number, s: {
  enabled: boolean; lastFinishedAt: string | null; lastAttemptDay: string; freeBytes: number | null;
}): GtrendsArchiveDecision {
  if (!s.enabled) return { action: "idle", reason: `${GTRENDS_ARCHIVE_ENV} off` };
  if (!inGtrendsArchiveWindow(nowMs)) return { action: "idle", reason: "outside 21:00-23:00 ET" };
  const day = zonedParts(nowMs, ET).date;
  if (s.lastAttemptDay === day) return { action: "idle", reason: `already attempted ${day}` };
  const last = s.lastFinishedAt ? Date.parse(s.lastFinishedAt) : NaN;
  if (Number.isFinite(last) && zonedParts(last, ET).date === day) return { action: "idle", reason: `already ran ${day} (before a restart)` };
  if (s.freeBytes !== null && s.freeBytes < GTRENDS_ARCHIVE_MIN_FREE_BYTES) {
    return { action: "skip", day, reason: `only ${Math.floor(s.freeBytes / 1e6)} MB free on the volume (< ${GTRENDS_ARCHIVE_MIN_FREE_BYTES / 1e6} MB)` };
  }
  return { action: "run", day, reason: s.lastFinishedAt ? `last finished ${s.lastFinishedAt}` : "no run yet" };
}

const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function gtrendsArchiveLastFinishedAt(root: string): string | null {
  try {
    const v = JSON.parse(fs.readFileSync(path.join(root, GTRENDS_ARCHIVE_LAST_RUN), "utf8"));
    return v && typeof v === "object" ? str((v as Record<string, unknown>).finished_at) : null;
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error(`[gtrends_archive] unreadable ${GTRENDS_ARCHIVE_LAST_RUN}`, e instanceof Error ? e.message : e);
    return null;
  }
}

/** Parse the Python's one-line JSON summary (its last stdout line). The row
 *  leads with the night's count and the access record so far, which is the
 *  gate-1 question this job exists to answer. */
export function parseGtrendsArchiveSummary(stdout: string): RunOutcome {
  const last = stdout.trim().split("\n").pop() ?? "";
  let j: Record<string, unknown>;
  try {
    const v = JSON.parse(last);
    if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("not an object");
    j = v as Record<string, unknown>;
  } catch (e) {
    return { status: "error", detail: `unparseable summary: ${last.slice(0, 120)} (${e instanceof Error ? e.message : String(e)})` };
  }
  const st = str(j.status);
  const rec = num(j.nights) !== null ? `; access record ${num(j.nights_met_bar) ?? 0}/${num(j.nights)} nights met the 80% bar` : "";
  if (st === "skipped") return { status: "skipped", detail: `${str(j.reason) ?? "skipped"}${rec}` };
  if (st !== "ok" && st !== "error") return { status: "error", detail: str(j.reason) ?? `status ${String(st)}` };
  if (num(j.ok) === null) return { status: "error", detail: str(j.reason) ?? "no count reported" };
  const head = `${num(j.ok)}/${num(j.of) ?? "?"} terms`;
  const why = st === "error" && str(j.reason) ? ` — ${str(j.reason)}` : "";
  return { status: st, detail: `${head}${why}${rec} (${String(j.elapsed_s)}s, peak ${String(j.peak_rss_mb)} MB)` };
}

/** Run once (process-group kill on timeout). Never throws. */
export async function runGtrendsArchive(env: NodeJS.ProcessEnv, exec: WalkforwardExec = execGroupKill): Promise<RunOutcome> {
  try {
    const { stdout } = await exec(gtrendsArchiveCmd(pkgVersion), {
      timeout: GTRENDS_ARCHIVE_TIMEOUT_MS, killSignal: "SIGKILL", env: { ...env, ...WALKFORWARD_ENV_CAPS }, maxBuffer: 256 * 1024, encoding: "utf8",
    });
    return parseGtrendsArchiveSummary(stdout);
  } catch (e) {
    const err = e as { killed?: boolean; signal?: string | null; code?: unknown; stdout?: string; stderr?: string; message?: string };
    if (err.killed) return { status: "error", detail: `exceeded the ${Math.round(GTRENDS_ARCHIVE_TIMEOUT_MS / 60_000)}-minute budget — process group killed` };
    // Below the bar the Python exits 1 with a full summary: that is the outcome.
    const fromStdout = err.stdout ? parseGtrendsArchiveSummary(err.stdout) : null;
    if (fromStdout && !fromStdout.detail.startsWith("unparseable")) return fromStdout;
    const tail = String(err.stderr || err.message || "").trim().slice(-160);
    return { status: "error", detail: `code=${String(err.code ?? "?")} signal=${String(err.signal ?? "none")}: ${tail}` };
  }
}

let booted = false;

/** Nightly tick (unref'd; first tick 2 to 5 min after boot, firstTick.ts). One run at a time. */
export function bootGtrendsArchive(env: NodeJS.ProcessEnv = process.env): void {
  if (booted) return;
  booted = true;
  let running = false;
  let lastAttemptDay = "";
  const tick = async () => {
    if (running) return;
    const root = gtrendsArchiveRoot(env);
    let free: number | null = null;
    try { const s = fs.statfsSync(root.startsWith("/data") ? "/data" : path.dirname(root)); free = Number(s.bavail) * Number(s.bsize); } catch { free = null; }
    const d = decideGtrendsArchive(Date.now(), {
      enabled: gtrendsArchiveEnabled(env), lastFinishedAt: gtrendsArchiveLastFinishedAt(root), lastAttemptDay, freeBytes: free,
    });
    if (d.action === "idle") return;
    lastAttemptDay = d.day;
    running = true;
    beat("gtrends_archive_nightly", "start");
    try {
      if (d.action === "skip") {
        beat("gtrends_archive_nightly", "finish", "skipped", d.reason);
        return;
      }
      const out = await runGtrendsArchive(env);
      beat("gtrends_archive_nightly", "finish", out.status === "ok" ? "ok" : out.status === "error" ? "error" : "skipped", out.detail);
    } catch (e) {
      beat("gtrends_archive_nightly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  scheduleFirstTick("gtrends_archive_nightly", () => { void tick(); });
  setInterval(() => { void tick(); }, GTRENDS_ARCHIVE_TICK_MS).unref?.();
}
