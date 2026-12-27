/**
 * aircraftArchiveWarm.ts — builds the /hexes list and the fleet series in the
 * BACKGROUND, from ONE pass over the aircraft archive (2026-12-09, cold-scan
 * [REPAIR]).
 *
 * WHY: production v1.0.1669, 2026-12-09 10:16Z, each route asked once after a
 * deploy: /api/data/aircraft/hexes 25.97 s to the first byte (6.6 MB),
 * /api/data/fleet-utilization 25.90 s (42 KB). Each route ran its own full
 * scan of the 30-day archive inside the first request after a boot, and the
 * two scans read the same files separately.
 *
 * NOW: the first pass starts WARM_FIRST_DELAY_MS after boot (7 min: the
 * 2-5 min slots hold eventStudy, the fires-completeness and lazy-prices first
 * ticks, chokepoint transits, peak catch-up, the GNSS summary, the archive
 * offload and the global-aircraft intent fold; 10 min holds the aero prefetch
 * and the decision backfill), then every WARM_INTERVAL_MS (the old 6 h TTL).
 * One pass feeds both accumulators; each line is parsed once. The routes
 * never start a scan: until the first pass installs, they answer 503 with
 * Retry-After and the archive routes' "warming up" body; after it, the held
 * copy (with its true as_of) while the next pass runs.
 *
 * CRASH GUARD: the pass runs inside crashSafeRefresh.guardedRefresh, like the
 * shadowstats and portdwell folds: a pass that kills the process is not
 * retried on the next boot for 6 h.
 */
import { archiveBaseDir } from "./datacoreArchive";
import { guardedRefresh } from "./crashSafeRefresh";
import { passAircraftArchive } from "./aircraftArchivePass";
import { foldRecord, hexSummaries, installAircraftHexes, type HexSummary } from "./aircraftEntities";
import { foldAirborne, assembleFleetSeries, installFleetSeries, type HexAcc } from "./fleetUtilization";

export const WARM_FIRST_DELAY_MS = 7 * 60_000;
export const WARM_INTERVAL_MS = 6 * 60 * 60_000;
export const WARM_CRASH_COOLDOWN_MS = 6 * 3600_000;
/** Seconds a client is told to wait while the first pass runs. */
export const WARMING_RETRY_AFTER_S = 60;
/** The body the archive routes already send while their first scan runs. */
export const WARMING_BODY = { error: "warming up — first archive scan in progress" } as const;

export interface WarmState {
  running: boolean;
  passes: number;
  lastStartedAt: number | null;
  lastFinishedAt: number | null;
  lastMs: number | null;
  lastFiles: number | null;
  lastLines: number | null;
  lastDeferred: string | null;
  bootAt: number;
  firstDueAt: number | null;
}

const state: WarmState = {
  running: false, passes: 0, lastStartedAt: null, lastFinishedAt: null, lastMs: null,
  lastFiles: null, lastLines: null, lastDeferred: null, bootAt: Date.now(), firstDueAt: null,
};

export function aircraftWarmState(): Readonly<WarmState> { return { ...state }; }

/** One pass over the archive, both builders fed from it, both caches
 *  installed with the same `at`. Returns what it installed. */
export async function runAircraftArchivePass(base = archiveBaseDir(), spineFp?: string, now = () => Date.now()):
    Promise<{ hexes: HexSummary[]; seriesCount: number; files: number; lines: number }> {
  const hexAcc = new Map<string, HexSummary>();
  const airAcc = new Map<string, HexAcc>();
  const counts = await passAircraftArchive(base, [(r) => foldRecord(hexAcc, r), (r) => foldAirborne(airAcc, r)]);
  const hexes = hexSummaries(hexAcc);
  hexAcc.clear();
  const series = assembleFleetSeries(airAcc, base, spineFp);
  airAcc.clear();
  const at = now();
  installAircraftHexes(at, hexes);
  installFleetSeries(at, series);
  return { hexes, seriesCount: series.length, ...counts };
}

/** The guarded, single-flight refresh the timers call. Never throws. */
export async function refreshAircraftArchive(opts: { base?: string; spineFp?: string; stateDir?: string } = {}): Promise<void> {
  if (state.running) return;
  state.running = true;
  const t0 = Date.now();
  state.lastStartedAt = t0;
  try {
    const result = await guardedRefresh("aircraft-archive-pass", WARM_CRASH_COOLDOWN_MS, async () => {
      const r = await runAircraftArchivePass(opts.base ?? archiveBaseDir(), opts.spineFp);
      state.passes++;
      state.lastFiles = r.files;
      state.lastLines = r.lines;
      state.lastFinishedAt = Date.now();
      state.lastMs = state.lastFinishedAt - t0;
      state.lastDeferred = null;
      console.log(`[datacore] aircraft archive pass: ${r.files} files, ${r.lines} lines, ${r.hexes.length} hexes, ${r.seriesCount} owners in ${state.lastMs} ms`);
    }, opts.stateDir);
    if (!result.ran) {
      state.lastDeferred = result.detail ?? "deferred";
      console.warn(`[datacore] aircraft archive pass deferred: ${result.detail}`);
    }
  } catch (e: unknown) {
    console.error("[datacore] aircraft archive pass:", (e as Error)?.message || e);
  } finally {
    state.running = false;
  }
}

let booted = false;
/** Schedule the first pass WARM_FIRST_DELAY_MS after boot, then every
 *  WARM_INTERVAL_MS. Idempotent; timers are unref'd. */
export function bootAircraftArchiveWarm(opts: { firstDelayMs?: number; intervalMs?: number } = {}): void {
  if (booted) return;
  booted = true;
  const first = opts.firstDelayMs ?? WARM_FIRST_DELAY_MS;
  state.bootAt = Date.now();
  state.firstDueAt = state.bootAt + first;
  const t = setTimeout(() => {
    void refreshAircraftArchive();
    const iv = setInterval(() => { void refreshAircraftArchive(); }, opts.intervalMs ?? WARM_INTERVAL_MS);
    iv.unref?.();
  }, first);
  t.unref?.();
}

/** Send the warming answer: 503 + Retry-After + the shared body, plus when
 *  the first pass is due or running (so a reader can tell "soon" from "stuck"). */
export function sendWarming(res: { status: (n: number) => { set: (k: string, v: string) => { json: (b: unknown) => unknown } } }): void {
  const s = state;
  res.status(503).set("Retry-After", String(WARMING_RETRY_AFTER_S)).json({
    ...WARMING_BODY,
    warming_up: true,
    pass_running: s.running,
    first_pass_due_at: s.firstDueAt ? new Date(s.firstDueAt).toISOString() : null,
    deferred: s.lastDeferred,
  });
}

export function _resetAircraftWarmForTests(): void {
  booted = false;
  Object.assign(state, {
    running: false, passes: 0, lastStartedAt: null, lastFinishedAt: null, lastMs: null,
    lastFiles: null, lastLines: null, lastDeferred: null, bootAt: Date.now(), firstDueAt: null,
  });
}
