// procCycleRollover.ts — the PROACTIVE side of the AIRAC cycle change for the
// procedures + plates stack (GridVision overhaul G.2b, 2026-12-06).
//
// WHAT ALREADY EXISTED (do not re-fix): DtppStore.get() and CifpStore.get()
// re-check cycleAt(now) on every call and load the new cycle on the first
// request after 0901Z, keeping the old index until the new one has parsed.
// What that left: (1) the first user after 0901Z waited on a 16 MB metafile
// and a 9 MB zip from the FAA; (2) every plate of the new cycle was first
// fetched from the FAA by a user; (3) R2's plates/<cycle>/ prefixes were
// never removed.
//
// THIS JOB (one unref'd timer, first tick 10 min after boot, then every 5):
//   STAGE  within STAGE_LEAD_MS of the next cycle (the FAA publishes both
//          files ~3 weeks early: 2613's were up on 2026-12-03 for 12-24),
//          download the next d-TPP metafile and CIFP to the container's disk
//          (/tmp, never the /data volume, no index held in memory). A failed
//          stage is logged loudly and retried hourly.
//   SWAP   when a loaded store's cycle is no longer the cycle in force, call
//          its get(): the new index is built from the staged file on disk;
//          the old index serves until the new one parses (unchanged rule).
//   WARM   R2 only: make sure plates/<cycle>/ holds the airport diagram of
//          the top 200 US airports by FAA CY2025 enplanements, then their
//          approach plates in rank order — HEAD first, FAA fetch + PUT only
//          for a missing object, one at a time. Hard budgets: bytes per
//          cycle, wall time and files per run, a pause between FAA requests,
//          and five consecutive errors stop the run. The current cycle first,
//          then the staged next one.
//   EXPIRE once a day: delete plates/<c>/ for every cycle older than the
//          previous one, so a cycle's plates stay one cycle after it stops
//          being served (an old pinned URL redirects anyway). OFF by default
//          (VOLTRADE_PLATE_EXPIRY, the owner's decision: those objects can be
//          the only copy); off, it only reports what it would remove.
//
// REPLAY CHANGES (2026-12-09, lead review): VOLTRADE_PLATE_ROLLOVER switch
// (default on; off = the stores behave as before this job), staging and
// pre-warm only inside 00:00-04:00 ET (a run still going at 04:00 stops at its
// next loop check), the heartbeat job plate_rollover_nightly, and a shrink
// guard in the d-TPP store (a new cycle under 90% of the served plates is
// refused and the served cycle stays). server/plateRolloverFlags.ts.
import fs from "fs";
import path from "path";
import { cycleAt, type AiracCycle, type CifpStore } from "./cifp";
import type { DtppIndex, DtppStore, PlateCache } from "./dtpp";
import { repoDataPath } from "./repoFiles";
import { zonedParts } from "./jobHeartbeat";
import { decidePlateWork, inPlateNightWindow, plateExpiryEnabled, plateRolloverEnabled, PLATE_EXPIRY_ENV, PLATE_ROLLOVER_ENV } from "./plateRolloverFlags";

export const PLATE_ROLLOVER_JOB = "plate_rollover_nightly";

const MIN = 60_000;
const DAY_MS = 86_400_000;
export const ROLLOVER_FIRST_TICK_DELAY_MS = 10 * MIN; // never inside boot
export const ROLLOVER_TICK_MS = 5 * MIN;
/** stage the next cycle this long before it takes effect */
export const STAGE_LEAD_MS = 7 * DAY_MS;
export const STAGE_RETRY_MS = 60 * MIN;
export const EXPIRY_INTERVAL_MS = DAY_MS;
/** the job retries a swap this long after the cycle change (0901Z + 2 h = 06:01 ET in winter, 07:01 in summer: before 09:30) */
export const SWAP_RETRY_MS = 2 * 60 * MIN;

export interface PrewarmLimits {
  airports: number;
  /** R2 bytes held for a cycle's pre-warm list before it stops (held + fetched) */
  maxBytesPerCycle: number;
  maxMsPerRun: number;
  maxFilesPerRun: number;
  /** pause after each FAA fetch (politeness; HEADs of held objects do not pause) */
  pauseMs: number;
  maxConsecutiveErrors: number;
}
/** ~200 airport diagrams (~80 MB at the ~400 KB measured on 2026-12-06)
 *  then approaches (~300 KB each) by rank until 200 MB. R2 holds at most the
 *  previous, current and (in the lead window) next cycle: <= 600 MB of
 *  pre-warmed plates, beside the plates users pulled themselves. */
export const PREWARM_LIMITS: PrewarmLimits = {
  airports: 200,
  maxBytesPerCycle: 200 * 1024 * 1024,
  maxMsPerRun: 20 * MIN,
  maxFilesPerRun: 600,
  pauseMs: 250,
  maxConsecutiveErrors: 5,
};

/** FAA location ids in enplanement rank order (empty when the file is unreadable). */
// the literal join form keeps the build-staging ratchet (repoFiles.test.ts) able to see this read
export function loadAirportRank(file = repoDataPath(path.join("datacore", "aircraft", "airport_rank_faa_cy2025.json"))): string[] {
  try {
    const j = JSON.parse(fs.readFileSync(file, "utf8")) as { airports?: Array<{ rank: number; locid: string }> };
    return (j.airports ?? []).slice().sort((a, b) => a.rank - b.rank).map((a) => String(a.locid).toUpperCase()).filter((x) => /^[A-Z0-9]{3,4}$/.test(x));
  } catch (e: unknown) {
    console.error(`[proc-rollover] airport rank unreadable (${file}): ${e instanceof Error ? e.message : e} — no pre-warm`);
    return [];
  }
}

export interface WarmItem { airport: string; code: string; pdf: string }
/** Pass 1: every ranked airport's diagram (APD). Pass 2: approaches (IAP),
 *  airport by airport in rank order. A PDF shared by two entries once. */
export function prewarmPlan(idx: DtppIndex, rank: string[], airports = PREWARM_LIMITS.airports): WarmItem[] {
  const aps = rank.slice(0, airports).map((id) => ({ id, ap: idx.airports.get(id) ?? null })).filter((x) => x.ap);
  const out: WarmItem[] = [];
  const seen = new Set<string>();
  const add = (airport: string, code: string, pdf: string) => {
    const k = pdf.toUpperCase();
    if (seen.has(k)) return;
    seen.add(k);
    out.push({ airport, code, pdf: k });
  };
  for (const { id, ap } of aps) for (const c of ap!.charts) if (c.code === "APD" && c.userAction !== "D") add(id, c.code, c.pdf);
  for (const { id, ap } of aps) for (const c of ap!.charts) if (c.code === "IAP" && c.userAction !== "D") add(id, c.code, c.pdf);
  return out;
}

export interface PrewarmState {
  cycle: string;
  planned: number;
  pos: number;
  heldBytes: number;
  held: number;
  fetched: number;
  errors: number;
  lastError: string | null;
  done: boolean;
  stoppedBy: string | null;
  runs: number;
  lastRunAt: string | null;
}

export interface RolloverDeps {
  stores: () => { dtpp: DtppStore; cifp: CifpStore; plates: PlateCache };
  now?: () => number;
  rank?: () => string[];
  sleep?: (ms: number) => Promise<void>;
  limits?: Partial<PrewarmLimits>;
  log?: (m: string) => void;
  logError?: (m: string) => void;
  /** the switches (default process.env) */
  env?: Record<string, string | undefined>;
  /** the staging + pre-warm window (default 00:00-04:00 ET); tests may widen it */
  window?: (nowMs: number) => boolean;
  /** heartbeat sink (production: jobHeartbeat.beat); default none */
  beat?: (job: string, phase: "start" | "finish", status?: "ok" | "error" | "skipped", detail?: string) => void;
}

type StageResult = { ok: boolean; already?: boolean; bytes?: number; error?: string };

export function createProcRollover(deps: RolloverDeps) {
  const now = deps.now ?? (() => Date.now());
  const sleep = deps.sleep ?? ((ms: number) => new Promise<void>((r) => { const t = setTimeout(r, ms); t.unref?.(); }));
  const L: PrewarmLimits = { ...PREWARM_LIMITS, ...(deps.limits ?? {}) };
  const log = deps.log ?? ((m: string) => console.log(`[proc-rollover] ${m}`));
  const logError = deps.logError ?? ((m: string) => console.error(`[proc-rollover] ${m}`));
  const env = deps.env ?? process.env;
  const inWindow = deps.window ?? inPlateNightWindow;
  const beat = deps.beat ?? (() => {});
  let lastBeatNight = "";
  let rankCache: string[] | null = null;
  const rank = () => (rankCache ??= (deps.rank ?? loadAirportRank)());

  const st = {
    lastTickAt: null as number | null,
    stage: null as null | { cycle: string; at: number; dtpp: StageResult; cifp: StageResult },
    stageAttemptAt: new Map<string, number>(),
    swaps: [] as Array<{ at: string; store: "dtpp" | "cifp"; from: string | null; to: string | null }>,
    warm: new Map<string, PrewarmState & { plan: WarmItem[] | null }>(),
    expiry: null as null | { at: string; keepFrom: string; cycles: string[]; deleted: number; errors: string[]; truncated: boolean }
      | { at: string; keepFrom: string; off: true; note: string; wouldRemove: Array<{ cycle: string; objects: number; bytes: number; atLeast: boolean }>; errors: string[] },
    lastExpiryAt: null as number | null,
    lastError: null as null | { at: string; message: string },
  };
  let running = false;
  let timers: NodeJS.Timeout[] = [];

  const fail = (m: string) => { st.lastError = { at: new Date(now()).toISOString(), message: m }; logError(m); };

  async function swap(): Promise<void> {
    const { dtpp, cifp } = deps.stores();
    const cur = cycleAt(now()).ident;
    const d0 = dtpp.status().cycle;
    if (dtpp.isLoaded() && d0 !== cur) {
      try { await dtpp.get(); } catch (e: unknown) { fail(`d-TPP swap to ${cur}: ${e instanceof Error ? e.message : e}`); }
      const d1 = dtpp.status().cycle;
      if (d1 !== d0) { st.swaps.push({ at: new Date(now()).toISOString(), store: "dtpp", from: d0, to: d1 }); log(`d-TPP ${d0} -> ${d1}`); }
      if (d1 !== cur) fail(`d-TPP still serves ${d1} after ${cur} took effect (the old cycle stays until the new one parses)`);
    }
    const c0 = cifp.status().cycle?.ident ?? null;
    if (cifp.isLoaded() && c0 !== cur) {
      try { await cifp.get(); } catch (e: unknown) { fail(`CIFP swap to ${cur}: ${e instanceof Error ? e.message : e}`); }
      const c1 = cifp.status().cycle?.ident ?? null;
      if (c1 !== c0) { st.swaps.push({ at: new Date(now()).toISOString(), store: "cifp", from: c0, to: c1 }); log(`CIFP ${c0} -> ${c1}`); }
      if (c1 !== cur) fail(`CIFP still serves ${c1} after ${cur} took effect (the old cycle stays until the new one parses)`);
    }
    while (st.swaps.length > 20) st.swaps.shift();
  }

  async function stageNext(): Promise<void> {
    const t = now();
    const next = cycleAt(t, 1);
    if (next.effectiveMs - t > STAGE_LEAD_MS) return;
    if (st.stage?.cycle === next.ident && st.stage.dtpp.ok && st.stage.cifp.ok) return;
    const last = st.stageAttemptAt.get(next.ident);
    if (last != null && t - last < STAGE_RETRY_MS) return;
    st.stageAttemptAt.set(next.ident, t);
    const { dtpp, cifp } = deps.stores();
    const d = await dtpp.stage(next);
    const c = await cifp.stage(next);
    st.stage = { cycle: next.ident, at: t, dtpp: d, cifp: c };
    if (!d.ok || !c.ok) fail(`staging ${next.ident} (effective ${next.effective}) failed: ${[d.error, c.error].filter(Boolean).join("; ")} — retry in ${STAGE_RETRY_MS / MIN} min; without it the rollover falls back to fetching from the FAA on demand`);
    else if (!d.already || !c.already) log(`staged ${next.ident}: d-TPP ${d.already ? "already on disk" : `${d.bytes} bytes`}, CIFP ${c.already ? "already on disk" : `${c.bytes} bytes`}`);
  }

  function warmState(cycle: string) {
    let w = st.warm.get(cycle);
    if (!w) {
      w = { cycle, planned: 0, pos: 0, heldBytes: 0, held: 0, fetched: 0, errors: 0, lastError: null, done: false, stoppedBy: null, runs: 0, lastRunAt: null, plan: null };
      st.warm.set(cycle, w);
      // only the current and next cycles are tracked
      const keep = new Set([cycleAt(now()).ident, cycleAt(now(), 1).ident]);
      for (const k of Array.from(st.warm.keys())) if (!keep.has(k)) st.warm.delete(k);
    }
    return w;
  }

  /** One bounded pre-warm run for a cycle. Resumes where the last run stopped. */
  async function prewarm(c: AiracCycle): Promise<PrewarmState> {
    const { dtpp, plates } = deps.stores();
    const w = warmState(c.ident);
    if (w.done) return w;
    const t0 = now();
    w.runs++;
    w.lastRunAt = new Date(t0).toISOString();
    if (plates.backend !== "r2") { w.done = true; w.stoppedBy = "no R2: the /tmp plate cache is a small LRU, not pre-warmed"; return w; }
    if (!w.plan) {
      // the index is built from the metafile on disk and dropped after the plan
      const s = await dtpp.stage(c);
      const idx = s.ok ? await dtpp.readStaged(c) : null;
      if (!idx) { w.stoppedBy = `no d-TPP metafile for ${c.ident}${s.error ? `: ${s.error}` : ""}`; w.lastError = w.stoppedBy; return w; }
      w.plan = prewarmPlan(idx, rank(), L.airports);
      w.planned = w.plan.length;
      if (!w.plan.length) { w.done = true; w.stoppedBy = "empty plan (no ranked airport found in the metafile)"; return w; }
    }
    let files = 0;
    let consecutive = 0;
    w.stoppedBy = null;
    while (w.pos < w.plan.length) {
      if (w.heldBytes >= L.maxBytesPerCycle) { w.done = true; w.stoppedBy = `byte budget (${L.maxBytesPerCycle} bytes) reached at ${w.pos} of ${w.plan.length}`; break; }
      if (now() - t0 >= L.maxMsPerRun) { w.stoppedBy = "time budget for this run; resumes next tick"; break; }
      if (!inWindow(now())) { w.stoppedBy = "the 00:00-04:00 ET window ended; resumes next night"; break; }
      if (files >= L.maxFilesPerRun) { w.stoppedBy = "file budget for this run; resumes next tick"; break; }
      const it = w.plan[w.pos];
      files++;
      try {
        const r = await plates.warm(c.ident, it.pdf);
        if (r.state === "held") { w.held++; w.heldBytes += r.bytes; }
        else if (r.state === "fetched") { w.fetched++; w.heldBytes += r.bytes; await sleep(L.pauseMs); }
        consecutive = 0;
      } catch (e: unknown) {
        w.errors++;
        consecutive++;
        w.lastError = `${it.airport} ${it.pdf}: ${e instanceof Error ? e.message : String(e)}`;
        if (consecutive >= L.maxConsecutiveErrors) {
          w.stoppedBy = `${consecutive} consecutive errors (last: ${w.lastError}); retries next tick`;
          fail(`plate pre-warm ${c.ident} stopped: ${w.stoppedBy}`);
          break;
        }
      }
      w.pos++;
    }
    if (w.pos >= w.plan.length) { w.done = true; w.stoppedBy = w.stoppedBy ?? "plan complete"; }
    if (w.done) { w.plan = null; log(`pre-warm ${c.ident}: ${w.held} held, ${w.fetched} fetched, ${w.heldBytes} bytes, ${w.errors} errors — ${w.stoppedBy}`); }
    return w;
  }

  async function expire(): Promise<void> {
    const t = now();
    if (st.lastExpiryAt != null && t - st.lastExpiryAt < EXPIRY_INTERVAL_MS) return;
    const { plates } = deps.stores();
    if (plates.backend !== "r2") return;
    st.lastExpiryAt = t;
    const keepFrom = cycleAt(t, -1).ident; // the previous cycle and everything newer stay
    if (!plateExpiryEnabled(env)) {
      // the owner's decision: not one delete is issued; say what it would remove
      const p = await plates.previewExpiryBefore(keepFrom);
      st.expiry = { at: new Date(t).toISOString(), keepFrom, off: true, note: `expiry off (owner decision, ${PLATE_EXPIRY_ENV})`, wouldRemove: p.cycles, errors: p.errors };
      return;
    }
    const r = await plates.expireBefore(keepFrom);
    st.expiry = { at: new Date(t).toISOString(), keepFrom, ...r };
    if (r.errors.length) fail(`plate expiry: ${r.errors.slice(0, 3).join("; ")}`);
    else if (r.deleted) log(`plate expiry: deleted ${r.deleted} objects of cycles ${r.cycles.join(", ")} (keeping ${keepFrom} and newer)`);
  }

  /** one line for the heartbeat row: staging, pre-warm, the guard */
  function nightDetail(): string {
    const parts: string[] = [];
    if (st.stage) parts.push(`stage ${st.stage.cycle}: ${st.stage.dtpp.ok ? "d-TPP ok" : `d-TPP ${st.stage.dtpp.error}`}, ${st.stage.cifp.ok ? "CIFP ok" : `CIFP ${st.stage.cifp.error}`}`);
    for (const w of st.warm.values()) parts.push(`pre-warm ${w.cycle}: ${w.held} held, ${w.fetched} fetched${w.stoppedBy ? ` (${w.stoppedBy})` : ""}`);
    if (!parts.length) parts.push("nothing to stage or warm tonight");
    return parts.join("; ");
  }

  async function tick(): Promise<void> {
    if (running) return;
    running = true;
    const d = decidePlateWork(now(), env);
    // one heartbeat per ET night: the first tick inside the window (decidePlateWork's window unless a test widens it)
    const nightKey = zonedParts(now(), "America/New_York").date;
    const beating = d.swap && inWindow(now()) && nightKey !== lastBeatNight;
    if (beating) { lastBeatNight = nightKey; beat("plate_rollover_nightly", "start"); }
    let tickError: string | null = null;
    try {
      st.lastTickAt = now();
      if (!d.swap) return; // VOLTRADE_PLATE_ROLLOVER off: nothing at all
      // the swap: at the change (0901Z) and its retries for SWAP_RETRY_MS after it, or inside the night window, so a
      // failed or refused swap is not re-fetched and re-parsed all day (outside, the stores reload lazily, as on main)
      if (inWindow(now()) || now() - cycleAt(now()).effectiveMs < SWAP_RETRY_MS) await swap();
      if (inWindow(now())) {
        await stageNext();
        const t = now();
        const cur = cycleAt(t);
        const next = cycleAt(t, 1);
        const nextStaged = next.effectiveMs - t <= STAGE_LEAD_MS && !!st.stage && st.stage.cycle === next.ident && st.stage.dtpp.ok;
        if (!warmState(cur.ident).done) await prewarm(cur);
        else if (nextStaged && !warmState(next.ident).done) await prewarm(next);
      }
      await expire();
    } catch (e: unknown) {
      tickError = e instanceof Error ? e.message : String(e);
      fail(`tick: ${tickError}`);
    } finally {
      running = false;
      if (beating) {
        const refusal = (() => { try { const g = deps.stores().dtpp.status().shrinkGuard; return typeof g === "object" && g ? g.message : null; } catch { return null; } })();
        const bad = tickError ?? (st.stage && (!st.stage.dtpp.ok || !st.stage.cifp.ok) ? "staging failed" : null) ?? refusal;
        beat("plate_rollover_nightly", "finish", bad ? "error" : "ok", `${refusal ? `${refusal}; ` : ""}${nightDetail()}`.slice(0, 400));
      }
    }
  }

  function status() {
    const t = now();
    return {
      enabled: plateRolloverEnabled(env),
      switches: { [PLATE_ROLLOVER_ENV]: plateRolloverEnabled(env) ? "on" : "off", [PLATE_EXPIRY_ENV]: plateExpiryEnabled(env) ? "on" : "off (owner decision)" },
      window: "staging and pre-warm 00:00-04:00 ET; the swap at the cycle change",
      inWindowNow: inWindow(t),
      shrinkGuard: (() => { try { return deps.stores().dtpp.status().shrinkGuard; } catch { return null; } })(),
      cycleInForce: cycleAt(t).ident,
      nextCycle: { ident: cycleAt(t, 1).ident, effective: cycleAt(t, 1).effective, stagesFrom: new Date(cycleAt(t, 1).effectiveMs - STAGE_LEAD_MS).toISOString() },
      lastTickAt: st.lastTickAt ? new Date(st.lastTickAt).toISOString() : null,
      stage: st.stage ? { ...st.stage, at: new Date(st.stage.at).toISOString() } : null,
      swaps: st.swaps.slice(-5),
      prewarm: Array.from(st.warm.values()).map(({ plan: _plan, ...w }) => w),
      prewarmLimits: L,
      expiry: st.expiry,
      lastError: st.lastError,
    };
  }

  return {
    tick,
    status,
    start(): void {
      if (timers.length) return;
      if (!plateRolloverEnabled(env)) { log(`${PLATE_ROLLOVER_ENV} off: no staging, no pre-warm, no proactive swap`); return; }
      const first = setTimeout(() => { void tick(); }, ROLLOVER_FIRST_TICK_DELAY_MS);
      const every = setInterval(() => { void tick(); }, ROLLOVER_TICK_MS);
      first.unref?.();
      every.unref?.();
      timers = [first, every];
    },
    stop(): void {
      for (const x of timers) { clearTimeout(x); clearInterval(x); }
      timers = [];
    },
  };
}

export type ProcRollover = ReturnType<typeof createProcRollover>;
