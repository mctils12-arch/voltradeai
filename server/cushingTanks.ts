/**
 * cushingTanks.ts: how full each open-roof oil tank at Cushing is (the "Oil tank levels" map layer).
 *
 * cushing_tanks.py (repo root) reads the tanks from free Sentinel-2 pictures; its header has the
 * method and research/cushing_tank_levels_2026-12-29.md the test. This file runs it once a day and
 * serves the result:
 *   GET /api/data/cushing-tanks            every tank with its newest level, the hub's total after
 *                                          each picture, EIA's weekly count and how good the readings are
 *   GET /api/data/cushing-tanks?tank=<id>  one tank's levels, picture by picture
 *
 * THE FILE. The build ships readings.json with every picture since 2017. The job goes on from it on
 * the volume (<DATA_DIR>/cushing_tanks/readings.json, about 330 KB, one copy, rewritten in place).
 * The volume copy is used while it is of the same method and at least as far along.
 *
 * LIGHT ON THE SERVER. A new clear picture comes about once a week. A day without one lists two folders and
 * reads EIA's file: a few seconds. A picture takes about 15 s and under 250 MB in a process of its own
 * at the lowest priority, outside market hours. The parsed file is kept only while someone uses it.
 *
 * NOT a trading signal: ladder gate 2 has not been run. Nothing here is read by the bot.
 * FLAG: VOLTRADE_CUSHING_TANKS, default on. 0 stops the job and the use of the volume copy.
 */
import type { Express } from "express";
import fs from "fs";
import path from "path";
import { scheduleFirstTick } from "./firstTick";
import { beat, zonedParts } from "./jobHeartbeat";
import { execGroupKill } from "./pythonExec";
import { repoDataPath } from "./repoFiles";
import { WALKFORWARD_ENV_CAPS, type WalkforwardExec } from "./walkforward";

export const CUSHING_TANKS_JOB = "cushing_tanks_daily";
export const CUSHING_TANKS_ENV = "VOLTRADE_CUSHING_TANKS";
export const CUSHING_TANKS_TIMEOUT_MS = 10 * 60_000;
export const CUSHING_TANKS_TICK_MS = 20 * 60_000;
export const CUSHING_TANKS_WINDOW_START_MIN = 5 * 60;
export const CUSHING_TANKS_WINDOW_END_MIN = 7 * 60 + 30;
export const CUSHING_TANKS_CMD = "nice -n 19 python3 cushing_tanks.py --run";
const ET = "America/New_York";
const REL = "datacore/cushing_tanks";
/** the parsed file is dropped this long after its last use */
export const CUSHING_TANKS_KEEP_MS = 10 * 60_000;

/** What the test of 2026-12-29 found (research/cushing_tank_levels_2026-12-29.md). Shown with the layer. */
export const CUSHING_TANKS_ACCURACY = {
  tank: { typicalPoints: 5, within10Share: 0.8, over20Share: 0.1, tanks: 105, against: "the laser survey of Dec 31, 2022, a day after the picture" },
  hub: { averageMbbl: 2.1, readings: 129, from: "2023-01", to: "2026-10" },
} as const;

export interface TankRow { id: string; lon: number; lat: number; r: number; wall: number; roof: "floating" | "fixed" | "none"; survey?: number }
export interface Picture { date: string; name: string; sun: number; mbbl: number }
export interface HubPoint { date: string; mbbl: number; pictures: number }
export interface TankReadings {
  method: number; checked: string; pictures: Picture[]; tanks: Record<string, Array<number | null>>;
  hub: HubPoint[]; eia: Array<[string, number]>;
}

export function cushingTanksEnabled(env: Record<string, string | undefined> = process.env): boolean {
  const v = (env[CUSHING_TANKS_ENV] ?? "1").trim().toLowerCase();
  return v === "1" || v === "true" || v === "on" || v === "yes";
}

export function cushingTanksRoot(env: Record<string, string | undefined> = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "cushing_tanks");
}

// ── reading the file ────────────────────────────────────────────────────────

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Pure: the file when it is whole, else null. Every tank row must have one entry per picture. */
export function checkReadings(v: unknown): TankReadings | null {
  if (!isObj(v) || !Array.isArray(v.pictures) || v.pictures.length === 0 || !isObj(v.tanks) || !Array.isArray(v.hub) || !Array.isArray(v.eia)) return null;
  const n = v.pictures.length;
  if (v.hub.length !== n || typeof v.method !== "number") return null;
  for (const row of Object.values(v.tanks)) if (!Array.isArray(row) || row.length !== n) return null;
  return v as unknown as TankReadings;
}

/** Pure: which copy to serve. The volume's while it is of the bundled method and not behind it. */
export function pickReadings(bundled: TankReadings | null, volume: TankReadings | null): TankReadings | null {
  if (!volume) return bundled;
  if (!bundled) return volume;
  const last = (r: TankReadings) => r.pictures[r.pictures.length - 1].date;
  return volume.method === bundled.method && last(volume) >= last(bundled) ? volume : bundled;
}

function readJson(file: string): unknown {
  try { return JSON.parse(fs.readFileSync(file, "utf8")); } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error(`[cushing_tanks] unreadable ${path.basename(file)}:`, e instanceof Error ? e.message : e);
    return null;
  }
}

let memo: { key: string; readings: TankReadings | null; tanks: TankRow[]; usedAt: number } | null = null;

const stampOf = (f: string): string => { try { const s = fs.statSync(f); return `${s.mtimeMs}:${s.size}`; } catch { return "-"; } };

export function loadCushingTanks(env: Record<string, string | undefined> = process.env, now: number = Date.now()): { readings: TankReadings | null; tanks: TankRow[] } {
  const vol = path.join(cushingTanksRoot(env), "readings.json");
  const useVol = cushingTanksEnabled(env);
  const key = `${useVol ? stampOf(vol) : "off"}|${vol}`;
  if (!memo || memo.key !== key) {
    const bundled = checkReadings(readJson(repoDataPath(`${REL}/readings.json`)));
    const volume = useVol ? checkReadings(readJson(vol)) : null;
    const list = readJson(repoDataPath(`${REL}/tanks.json`));
    memo = { key, readings: pickReadings(bundled, volume), tanks: isObj(list) && Array.isArray(list.tanks) ? (list.tanks as TankRow[]) : [], usedAt: now };
  }
  memo.usedAt = now;
  return memo;
}

/** Smallest radius shown with a number; the same figure as READ_MIN_R_M in cushing_tanks.py. */
export const READ_MIN_R_M = 20;
/** A tank's newest level older than this behind the newest picture is not shown as its level. */
export const LEVEL_MAX_AGE_DAYS = 45;

export interface TankOut { id: string; lon: number; lat: number; r: number; wall: number; /** r: read, n: no clear reading lately, f: closed roof, s: too small to show */ k: "r" | "n" | "f" | "s"; pct?: number; date?: string }

/** Pure: the answer the map draws. */
export function cushingTanksPayload(r: TankReadings, tanks: readonly TankRow[]): {
  checked: string; picture: string; tanks: TankOut[]; hub: HubPoint[]; eia: Array<[string, number]>; accuracy: typeof CUSHING_TANKS_ACCURACY; counts: Record<string, number>;
} {
  const n = r.pictures.length;
  const newest = Date.parse(r.pictures[n - 1].date);
  const out: TankOut[] = [];
  const counts: Record<string, number> = { r: 0, n: 0, f: 0, s: 0 };
  for (const t of tanks) {
    if (t.roof === "none") continue;
    const o: TankOut = { id: t.id, lon: t.lon, lat: t.lat, r: t.r, wall: t.wall, k: t.roof === "fixed" ? "f" : t.r < READ_MIN_R_M ? "s" : "n" };
    const row = r.tanks[t.id];
    if (o.k === "n" && row) {
      for (let i = n - 1; i >= 0 && newest - Date.parse(r.pictures[i].date) <= LEVEL_MAX_AGE_DAYS * 86_400_000; i--) {
        const v = row[i];
        if (v == null) continue;
        o.k = "r"; o.pct = v; o.date = r.pictures[i].date;
        break;
      }
    }
    counts[o.k]++;
    out.push(o);
  }
  return { checked: r.checked, picture: r.pictures[n - 1].date, tanks: out, hub: r.hub, eia: r.eia, accuracy: CUSHING_TANKS_ACCURACY, counts };
}

/** Pure: one tank's levels, oldest first. null = no such tank among those shown with a number. */
export function tankHistory(r: TankReadings, tanks: readonly TankRow[], id: string): { id: string; levels: Array<[string, number]> } | null {
  const t = tanks.find((x) => x.id === id);
  const row = r.tanks[id];
  if (!t || !row || t.roof !== "floating" || t.r < READ_MIN_R_M) return null;
  const levels: Array<[string, number]> = [];
  row.forEach((v, i) => { if (v != null) levels.push([r.pictures[i].date, v]); });
  return { id, levels };
}

export function registerCushingTanks(app: Express): void {
  app.get("/api/data/cushing-tanks", (req, res) => {
    const { readings, tanks } = loadCushingTanks();
    if (!readings || !tanks.length) return res.status(503).json({ error: "The tank readings could not be loaded" });
    res.setHeader("Cache-Control", "private, max-age=300");
    if (req.query.tank !== undefined) {
      const h = tankHistory(readings, tanks, String(req.query.tank));
      return h ? res.json(h) : res.status(404).json({ error: "No level is read for this tank" });
    }
    return res.json(cushingTanksPayload(readings, tanks));
  });
}

// ── the daily run ───────────────────────────────────────────────────────────

/** Any day, 05:00-07:30 ET: after the evening's jobs, before the market opens. */
export function inCushingTanksWindow(nowMs: number): boolean {
  const p = zonedParts(nowMs, ET);
  return p.minutes >= CUSHING_TANKS_WINDOW_START_MIN && p.minutes < CUSHING_TANKS_WINDOW_END_MIN;
}

export type CushingTanksDecision = { action: "idle"; reason: string } | { action: "run"; reason: string; day: string };

/** Pure: what this tick should do. `lastFinishedAt`: last_run.json's; one attempt a day, whatever its end. */
export function decideCushingTanks(nowMs: number, s: { enabled: boolean; lastFinishedAt: string | null; lastAttemptDay: string }): CushingTanksDecision {
  if (!s.enabled) return { action: "idle", reason: `${CUSHING_TANKS_ENV} off` };
  if (!inCushingTanksWindow(nowMs)) return { action: "idle", reason: "outside 05:00-07:30 ET" };
  const day = zonedParts(nowMs, ET).date;
  if (s.lastAttemptDay === day) return { action: "idle", reason: `already attempted ${day}` };
  const last = s.lastFinishedAt ? Date.parse(s.lastFinishedAt) : NaN;
  if (Number.isFinite(last) && zonedParts(last, ET).date === day) return { action: "idle", reason: `already ran ${day} (before a restart)` };
  return { action: "run", day, reason: s.lastFinishedAt ? `last finished ${s.lastFinishedAt}` : "no run yet" };
}

export interface CushingTanksOutcome { status: "ok" | "error"; detail: string }

/** Pure: the Python's one-line JSON summary (its last stdout line). */
export function parseCushingTanksSummary(stdout: string): CushingTanksOutcome | null {
  try {
    const j = JSON.parse(stdout.trim().split("\n").pop() ?? "") as unknown;
    if (!isObj(j) || (j.status !== "ok" && j.status !== "error")) return null;
    const head = typeof j.last_picture === "string" ? `newest picture ${j.last_picture}, EIA to ${String(j.last_eia)}; ` : "";
    return { status: j.status, detail: `${head}${String(j.detail ?? "")}`.slice(0, 300) };
  } catch { return null; }
}

/** Run once (process-group kill on timeout). Never throws. */
export async function runCushingTanks(env: NodeJS.ProcessEnv, exec: WalkforwardExec = execGroupKill): Promise<CushingTanksOutcome> {
  try {
    const { stdout } = await exec(`${CUSHING_TANKS_CMD} --out ${JSON.stringify(cushingTanksRoot(env))}`, {
      timeout: CUSHING_TANKS_TIMEOUT_MS, killSignal: "SIGKILL", env: { ...env, ...WALKFORWARD_ENV_CAPS }, maxBuffer: 256 * 1024, encoding: "utf8",
    });
    return parseCushingTanksSummary(stdout) ?? { status: "error", detail: `unparseable summary: ${stdout.trim().slice(-120)}` };
  } catch (e) {
    const err = e as { killed?: boolean; code?: unknown; stdout?: string; stderr?: string; message?: string };
    if (err.killed) return { status: "error", detail: `exceeded the ${CUSHING_TANKS_TIMEOUT_MS / 60_000}-minute budget, process group killed` };
    const said = err.stdout ? parseCushingTanksSummary(err.stdout) : null; // the Python exits 1 with a full summary
    return said ?? { status: "error", detail: `code=${String(err.code ?? "?")}: ${String(err.stderr || err.message || "").trim().slice(-160)}` };
  }
}

export function cushingTanksLastFinishedAt(root: string): string | null {
  const v = readJson(path.join(root, "last_run.json"));
  return isObj(v) && typeof v.finished_at === "string" ? v.finished_at : null;
}

let booted = false;

/** Daily tick (unref'd; the first look four minutes after boot, server/firstTick.ts). One run at a time. */
export function bootCushingTanks(env: NodeJS.ProcessEnv = process.env): void {
  if (booted) return;
  booted = true;
  let running = false;
  let lastAttemptDay = "";
  const tick = async () => {
    if (memo && Date.now() - memo.usedAt > CUSHING_TANKS_KEEP_MS) memo = null;
    if (running) return;
    const root = cushingTanksRoot(env);
    const d = decideCushingTanks(Date.now(), { enabled: cushingTanksEnabled(env), lastFinishedAt: cushingTanksLastFinishedAt(root), lastAttemptDay });
    if (d.action === "idle") return;
    lastAttemptDay = d.day;
    running = true;
    beat("cushing_tanks_daily", "start");
    try {
      const out = await runCushingTanks(env);
      fs.mkdirSync(root, { recursive: true });
      const tmp = path.join(root, "last_run.json.tmp");
      fs.writeFileSync(tmp, JSON.stringify({ finished_at: new Date().toISOString(), ...out }));
      fs.renameSync(tmp, path.join(root, "last_run.json"));
      beat("cushing_tanks_daily", "finish", out.status, out.detail);
    } catch (e) {
      beat("cushing_tanks_daily", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  scheduleFirstTick("cushing_tanks_daily", () => { void tick(); });
  setInterval(() => { void tick(); }, CUSHING_TANKS_TICK_MS).unref?.();
}
