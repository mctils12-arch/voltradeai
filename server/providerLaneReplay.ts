// A stand-in for adsb.fi and for time, used by server/aircraftProviderLane.test.ts
// (2026-12-27). Nothing in production imports this file.
//
// The REAL sweep failover, tracked backup and viewport chain run against it on
// a virtual clock. The provider answers 429 to any request that ARRIVES less
// than 1 s after the one before (its published limit; refused requests count,
// as its README says). What makes arrivals differ from our turns is modelled
// on the production logs: a new connection costs extra time (Node closes an
// idle one after about 4 s, so the backup's request every 30 s always opens
// one), and now and then this process stands still for a while.

import { UpstreamGovernor } from "./adsbGovernor";
import { fetchDiscs, planDiscs, type DiscProvider } from "./aircraftTiling";
import { createGroundWatch } from "./cltGround";
import { createGapFiller } from "./coverageGapFill";
import type { PlanDisc } from "./globalDiscPlan";
import { ProviderBudget } from "./providers/aircraft/budget";
import type { ProviderLane } from "./providers/aircraft/lane";
import { FAILOVER_PROVIDERS, createSweepFailover } from "./sweepFailover";
import { createTrackedBackup } from "./trackedBackup";
import type { TrackedRegistry } from "./trackedPlanes";

/** a small seeded generator (mulberry32): the same run every time */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

export class VirtualTime {
  t: number;
  private seq = 0;
  private due: { at: number; seq: number; run: () => void }[] = [];
  constructor(start: number) { this.t = start; }
  now = (): number => this.t;
  at(when: number, run: () => void): void { this.due.push({ at: Math.max(this.t, when), seq: this.seq++, run }); }
  sleep = (ms: number): Promise<void> => new Promise((resolve) => this.at(this.t + Math.max(0, ms), resolve));
  /** run everything due up to `end`, letting each step's promises settle first */
  async runTo(end: number): Promise<void> {
    for (;;) {
      await new Promise<void>((r) => setImmediate(r));
      let next = -1;
      for (let i = 0; i < this.due.length; i++) {
        const d = this.due[i];
        if (next < 0 || d.at < this.due[next].at || (d.at === this.due[next].at && d.seq < this.due[next].seq)) next = i;
      }
      if (next < 0 || this.due[next].at > end) break;
      const [d] = this.due.splice(next, 1);
      this.t = d.at;
      d.run();
    }
    this.t = end;
  }
}

export interface ReplayResult {
  arrivals: { at: number; who: string; status: number }[];
  refused: number;
  /** smallest time between two arrivals (ms) */
  minArrivalGapMs: number;
  /** disc id -> times it was answered */
  answered: Map<number, number[]>;
  /** discs of the wide viewports that were answered, of those asked */
  viewport: { asked: number; answered: number };
  /** the views of `views`, in order: when each disc was answered, ms after the view was opened */
  views: { at: number; until: number; wanted: number; answeredAfter: number[] }[];
  /** turns the budget did not give, by caller */
  turnsRefused: Record<string, number>;
  /** places in the line given up to somebody ahead, by caller */
  gaveWay: Record<string, number>;
  /** the followed plane (`follow`): ms after the start of every answer about it, and how often it was asked for */
  followed: { asked: number; answeredAt: number[] };
  /** the worldwide pass: requests sent */
  sweepSent: number;
}

/** one view a person opens: it is looked at from `at` until `until` (ms after the start) */
export interface ReplayView { at: number; until: number; box: [number, number, number, number] }

export async function replayAdsbFi(o: {
  start: number; minutes: number; seed: number;
  /** null = as it was before the lane */
  lane: (vt: VirtualTime, random: () => number) => ProviderLane | null;
  plan: PlanDisc[];
  /** aircraft each disc holds (drives the order of the sweep) */
  countOf?: (d: PlanDisc) => number;
  /** the order of the sweep, when not the failover's own */
  order?: { weightK: number; emptyMaxAgeMs: number };
  /** a wide map view every this many ms (0 = none) */
  viewportEveryMs?: number;
  /** what a person looks at (the box: lamin, lamax, lomin, lomax); while one is looked at it is asked again every 30 s */
  views?: ReplayView[];
  /** somebody follows one plane, asked for every 2 s, one question at a time, as the page does */
  follow?: boolean;
  /** also run the Charlotte ground watch, as production does */
  ground?: boolean;
  /** false = turns first come, first served, as they were before 2026-12-28 (default: the line's own order) */
  viewersFirst?: boolean;
}): Promise<ReplayResult> {
  const vt = new VirtualTime(o.start);
  const rnd = seeded(o.seed);
  const budget = new ProviderBudget({ perSecond: 1, perMinute: null, perHour: null, perDay: null });
  if (o.viewersFirst === false) {
    const acquire = budget.acquire.bind(budget);
    budget.acquire = (caller, maxWaitMs, sleep, now) => acquire(caller, maxWaitMs, sleep, now);
  }
  const lane = o.lane(vt, rnd);
  const arrivals: ReplayResult["arrivals"] = [];
  const answered = new Map<number, number[]>();
  let lastArrival = -Infinity;
  let connectionIdleSince = -Infinity;
  const fetchAs = (who: string) => (async (url: string) => {
    const fresh = vt.t - connectionIdleSince > 4_000;
    const stall = rnd() < 0.02 ? 300 + rnd() * 1_500 : 0;
    await vt.sleep(20 + rnd() * 60 + (fresh ? 120 + rnd() * 250 : 0) + stall);
    const status = vt.t - lastArrival < 1_000 ? 429 : 200;
    lastArrival = vt.t;
    arrivals.push({ at: vt.t, who, status });
    await vt.sleep(150 + rnd() * 350);
    connectionIdleSince = vt.t;
    const m = /lat\/(-?[\d.]+)\/lon\/(-?[\d.]+)/.exec(String(url));
    const disc = m && who === "sweep" ? o.plan.find((d) => d.lat.toFixed(3) === m[1] && d.lon.toFixed(3) === m[2]) : undefined;
    if (disc && status === 200) answered.set(disc.id, [...(answered.get(disc.id) ?? []), vt.t]);
    const n = disc ? (o.countOf?.(disc) ?? 1) : 0;
    const aircraft = Array.from({ length: n }, (_, i) => ({ hex: (0xa00000 + i).toString(16), lat: disc!.lat, lon: disc!.lon, alt_baro: 30_000, gs: 400, seen_pos: 1 }));
    return { ok: status === 200, status, headers: { get: () => null }, json: async () => ({ now: vt.t / 1000, aircraft, ac: [] }) };
  }) as unknown as typeof fetch;

  const governor = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 100 });
  governor.noteResult("bg", 0, o.start - 1); // adsb.lol is not answering the sweep: the failover has its reason
  const adsbfi: DiscProvider = FAILOVER_PROVIDERS.find((p) => p.key === "adsbfi")!;
  const env = {} as NodeJS.ProcessEnv;
  const sweep = createSweepFailover({
    env, governor, plan: o.plan, start: false, providers: [adsbfi], now: vt.now, publish: () => {}, airportPoints: () => [],
    fetchImpl: fetchAs("sweep"), budgets: () => budget, lanes: () => lane, ...o.order,
  });
  // the failover's loop: 50 ms looks stand for its own "sleep until due"
  void (async () => {
    for (;;) { if (!(await sweep.tick(vt.t))) await vt.sleep(50); }
  })();
  const backup = createTrackedBackup({ env, now: vt.now, sleep: vt.sleep, fetchImpl: fetchAs("backup"), budget, lane });
  const registry: TrackedRegistry = { planes: [{ reg: "N12345", added_at: 1, hex: "a061d9" }] };
  void (async () => {
    for (;;) { await backup.poll(registry, vt.t); await vt.sleep(30_000); }
  })();
  const viewport = { asked: 0, answered: 0 };
  if (o.viewportEveryMs) {
    let backoffUntil = 0;
    let failures = 0;
    const wide = planDiscs(25, 50, -125, -65);
    void (async () => {
      for (;;) {
        await vt.sleep(o.viewportEveryMs!);
        viewport.asked += wide.centers.length;
        await fetchDiscs(wide, {
          providers: [adsbfi], fetchImpl: fetchAs("viewport"), governor: null, budgets: () => budget, lanes: () => lane, now: vt.now, sleep: vt.sleep, env,
          backoffActive: () => vt.t < backoffUntil,
          backoffBump: () => { failures++; backoffUntil = vt.t + 30_000 * 2 ** (failures - 1); },
          backoffClear: () => { failures = 0; backoffUntil = 0; },
        }).then((r) => { viewport.answered += r.discsOk; }).catch(() => undefined);
      }
    })();
  }
  const views: ReplayResult["views"] = [];
  for (const v of o.views ?? []) {
    const plan = planDiscs(...v.box);
    const seen = { at: v.at, until: v.until, wanted: plan.centers.length, answeredAfter: [] as number[] };
    views.push(seen);
    for (let at = v.at; at < v.until; at += 30_000) {
      const first = at === v.at;
      vt.at(o.start + at, () => {
        viewport.asked += plan.centers.length;
        void fetchDiscs(plan, {
          providers: [adsbfi], fetchImpl: fetchAs("viewport"), governor: null, budgets: () => budget, lanes: () => lane, now: vt.now, sleep: vt.sleep, env,
          onDisc: (ok) => { if (ok) { viewport.answered++; if (first) seen.answeredAfter.push(vt.t - o.start - at); } },
        }).catch(() => undefined);
      });
    }
  }
  const followed: ReplayResult["followed"] = { asked: 0, answeredAt: [] };
  if (o.follow) {
    const filler = createGapFiller({ env, enabled: true, now: vt.now, sleep: vt.sleep, fetchImpl: fetchAs("selected"), budget, lane });
    void (async () => {
      for (;;) {
        await vt.sleep(2_000);
        const sent = filler.stats().hex_requests;
        followed.asked++;
        await filler.fetchHex("a1b2c3");
        if (filler.stats().hex_requests > sent) followed.answeredAt.push(vt.t - o.start);
      }
    })();
  }
  if (o.ground) {
    const watch = createGroundWatch({ center: { lat: 35.214, lon: -80.95 }, tz: "America/New_York", env, now: vt.now, sleep: vt.sleep, publish: () => {}, fetchImpl: fetchAs("ground"), budget, lane });
    void (async () => {
      for (;;) { await watch.round(); await vt.sleep(15_000); }
    })();
  }
  const end = o.start + o.minutes * 60_000;
  await vt.runTo(end);
  sweep.stop();
  let minArrivalGapMs = Infinity;
  for (let i = 1; i < arrivals.length; i++) minArrivalGapMs = Math.min(minArrivalGapMs, arrivals[i].at - arrivals[i - 1].at);
  return { arrivals, refused: arrivals.filter((a) => a.status === 429).length, minArrivalGapMs, answered, viewport,
    views, followed, turnsRefused: budget.stats(vt.t).refused, gaveWay: budget.stats(vt.t).gave_way, sweepSent: arrivals.filter((a) => a.who === "sweep").length };
}
