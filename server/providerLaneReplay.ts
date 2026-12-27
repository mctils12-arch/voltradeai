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
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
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
}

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
}): Promise<ReplayResult> {
  const vt = new VirtualTime(o.start);
  const rnd = seeded(o.seed);
  const budget = new ProviderBudget({ perSecond: 1, perMinute: null, perHour: null, perDay: null });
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
  const end = o.start + o.minutes * 60_000;
  await vt.runTo(end);
  sweep.stop();
  let minArrivalGapMs = Infinity;
  for (let i = 1; i < arrivals.length; i++) minArrivalGapMs = Math.min(minArrivalGapMs, arrivals[i].at - arrivals[i - 1].at);
  return { arrivals, refused: arrivals.filter((a) => a.status === 429).length, minArrivalGapMs, answered, viewport };
}
