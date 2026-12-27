// nasrTables.ts — which copy of the three FAA NASR tables the server reads
// (2026-12-06, the NASR automatic rollover; the job is nasr_refresh_job.py,
// scheduled by server/nasrRefresh.ts).
//
// Candidates: the bundled files (dist/datacore/aircraft/, staged by
// script/build.ts) and the nightly job's per-cycle directories on the volume
// (<DATA_DIR>/nasr_refresh/<YYYY-MM-DD>/). A volume cycle is served when it is
// complete (complete.json written last), IN EFFECT (its date is on or before
// the AIRAC cycle in force, so a cycle staged ahead is never served early),
// and newer than the bundled fix table's cycle. Otherwise the bundled file is
// served, which is also the rollback: VOLTRADE_NASR_REFRESH=0.
//
// One decision for all three tables (fixes, airways, ATC), so they always come
// from the same cycle's build. The readers (navFixes.ts, navAirways.ts,
// atcFrequencies.ts) memoize; nasrRefresh.ts resets them when the decision
// changes (a rollover while the process stays up, or a new build).
import fs from "fs";
import path from "path";
import { cycleAt } from "./cifp";
import { repoDataPath } from "./repoFiles";

export const NASR_REFRESH_ENV = "VOLTRADE_NASR_REFRESH";
export const NASR_REFRESH_SUBDIR = "nasr_refresh";
export type NasrFile = "nasr_fixes.json" | "nasr_airways.json" | "nasr_atc.json";

export function nasrRefreshEnabled(env: Record<string, string | undefined> = process.env): boolean {
  const raw = env[NASR_REFRESH_ENV];
  const v = (raw === undefined ? "1" : raw).trim().toLowerCase();
  return v === "1" || v === "true" || v === "on" || v === "yes";
}

export function nasrRefreshRoot(env: Record<string, string | undefined> = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), NASR_REFRESH_SUBDIR);
}

/** The bundled copy. Literal joins on purpose: the build-staging ratchet
 *  (repoFiles.test.ts) reads repoDataPath(path.join("datacore", ...)) call sites. */
export function bundledNasrPath(file: NasrFile): string {
  if (file === "nasr_fixes.json") return repoDataPath(path.join("datacore", "aircraft", "nasr_fixes.json"));
  if (file === "nasr_airways.json") return repoDataPath(path.join("datacore", "aircraft", "nasr_airways.json"));
  return repoDataPath(path.join("datacore", "aircraft", "nasr_atc.json"));
}

/** The `cycle` a NASR table names, read from its first bytes (the builders
 *  write it first), without parsing the whole file. null when unreadable. */
export function headCycle(file: string): string | null {
  let fd: number | null = null;
  try {
    fd = fs.openSync(file, "r");
    const b = Buffer.alloc(200);
    const n = fs.readSync(fd, b, 0, 200, 0);
    return /"cycle"\s*:\s*"(\d{4}-\d{2}-\d{2})"/.exec(b.toString("utf8", 0, n))?.[1] ?? null;
  } catch {
    return null;
  } finally {
    if (fd !== null) fs.closeSync(fd);
  }
}

/** Complete cycle directories on the volume, oldest first. */
export function completeVolumeCycles(root: string): string[] {
  let names: string[] = [];
  try { names = fs.readdirSync(root); } catch { return []; }
  return names.filter((n) => /^\d{4}-\d{2}-\d{2}$/.test(n) && fs.existsSync(path.join(root, n, "complete.json"))).sort();
}

export interface NasrChoice {
  origin: "bundled" | "refreshed";
  /** the cycle directory served, or null for the bundled files */
  cycle: string | null;
  bundledCycle: string | null;
  inEffect: string;
  /** a complete cycle on the volume that is not in effect yet (staged ahead) */
  staged: string | null;
}

let bundledCycleMemo: string | null | undefined;

/** Pure over its inputs: which copy to serve. */
export function chooseNasr(volumeCycles: readonly string[], bundledCycle: string | null, inEffect: string, enabled: boolean): NasrChoice {
  const staged = volumeCycles.filter((c) => c > inEffect).pop() ?? null;
  const usable = enabled ? volumeCycles.filter((c) => c <= inEffect && (bundledCycle == null || c > bundledCycle)) : [];
  const cycle = usable.length ? usable[usable.length - 1] : null;
  return { origin: cycle ? "refreshed" : "bundled", cycle, bundledCycle, inEffect, staged };
}

export function nasrChoice(nowMs = Date.now(), env: Record<string, string | undefined> = process.env): NasrChoice {
  if (bundledCycleMemo === undefined) bundledCycleMemo = headCycle(bundledNasrPath("nasr_fixes.json"));
  const inEffect = cycleAt(nowMs).effective.slice(0, 10);
  return chooseNasr(completeVolumeCycles(nasrRefreshRoot(env)), bundledCycleMemo, inEffect, nasrRefreshEnabled(env));
}

/** The path a reader should load for this table now. */
export function nasrTablePath(file: NasrFile, nowMs = Date.now(), env: Record<string, string | undefined> = process.env): string {
  const c = nasrChoice(nowMs, env);
  return c.cycle ? path.join(nasrRefreshRoot(env), c.cycle, file) : bundledNasrPath(file);
}

/** test hook */
export function _resetNasrBundledCycle(): void { bundledCycleMemo = undefined; }
