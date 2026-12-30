// ONE BUDGET PER PROVIDER (server/providers/aircraft/budget.ts, 2026-12-06).
//
// The break it prevents, measured on production 2026-12-06: adsb.fi publishes
// 1 request a second, and four of our paths asked it, each pacing itself. With
// the sweep failover running at 0.5 a second, a wide viewport (several discs at
// once) on top left the viewport chain holding adsb.fi "in backoff", and the
// next five viewports were answered "aircraft feed unavailable".
//
// What these tests hold: built from the registry's published ceiling, a budget
// never grants more than 90% of it, whoever asks and however they interleave;
// a viewer's burst becomes a queue; background callers yield to viewers and
// keep to their share; and each of the four paths takes its turn from it.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  TURN_ORDER,
  BACKGROUND_SHARE, BUDGET_FRACTION, ProviderBudget, budgetFromSpec, hasBudgetableCeiling, providerBudget,
  providerBudgetStats, resetProviderBudgets,
} from "./providers/aircraft/budget";
import { AIRCRAFT_PROVIDERS, aircraftProvider, declaredTier } from "./providers/aircraft/index";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import { UpstreamGovernor } from "./adsbGovernor";
import { VIEWPORT_BUDGET_WAIT_MS, fetchDiscs, planDiscs, type DiscProvider } from "./aircraftTiling";
import { createGapFiller } from "./coverageGapFill";
import { FAILOVER_PROVIDERS, createSweepFailover } from "./sweepFailover";
import { createTrackedBackup } from "./trackedBackup";
import { ProviderLane } from "./providers/aircraft/lane";
import { VirtualTime, replayAdsbFi, seeded } from "./providerLaneReplay";
import type { PlanDisc } from "./globalDiscPlan";
import type { TrackedRegistry } from "./trackedPlanes";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 6, 12, 0, 0);
const FI = aircraftProvider("adsbfi")!;
const fiBudget = () => budgetFromSpec(FI)!;
/** the most requests any window of `windowMs` holds, given the grant times */
function maxInWindow(times: number[], windowMs: number): number {
  const ts = [...times].sort((a, b) => a - b);
  let best = 0;
  let j = 0;
  for (let i = 0; i < ts.length; i++) {
    while (ts[i] - ts[j] >= windowMs) j++;
    best = Math.max(best, i - j + 1);
  }
  return best;
}
const minGap = (times: number[]): number => {
  const ts = [...times].sort((a, b) => a - b);
  let g = Infinity;
  for (let i = 1; i < ts.length; i++) g = Math.min(g, ts[i] - ts[i - 1]);
  return g;
};

// ── the budget itself ──

test("built from the registry: adsb.fi and airplanes.live at 90% of 1 request a second; no budget where there is nothing to hold", () => {
  assert.equal(BUDGET_FRACTION, 0.9);
  assert.equal(BACKGROUND_SHARE, 0.5);
  assert.equal(declaredTier(FI)!.ceilings.perSecond, 1, "adsb.fi's published public ceiling");
  assert.equal(fiBudget().gapMs, 1112, "one request per 1,112 ms = 0.9 a second, rounded against us");
  assert.equal(budgetFromSpec(aircraftProvider("airplaneslive")!)!.gapMs, 1112);
  // OpenSky meters credits, ADS-B Exchange a month: no request budget here
  assert.equal(budgetFromSpec(aircraftProvider("opensky")!), null);
  assert.equal(budgetFromSpec(aircraftProvider("adsbexchange")!), null);
  assert.equal(hasBudgetableCeiling({ perSecond: null, perMinute: null, perHour: null, perDay: null, perMonth: 10_000 }), false);
  // the process-wide ones: adsb.lol is the governor's, an unknown provider has none
  resetProviderBudgets();
  assert.ok(providerBudget("adsbfi"));
  assert.equal(providerBudget("adsbfi"), providerBudget("adsbfi"), "one budget per provider, shared");
  assert.notEqual(providerBudget("adsbfi"), providerBudget("airplaneslive"), "a provider's budget is its own");
  assert.equal(providerBudget("adsblol"), null, "adsb.lol is governed by adsbGovernor.ts");
  assert.equal(providerBudget("somebody-new"), null);
  // health lists the providers a code path asks, not the ones only declared
  assert.deepEqual(Object.keys(providerBudgetStats(T0)).sort(), ["adsbfi", "airplaneslive"]);
  resetProviderBudgets();
});

test("never over the ceiling: a greedy foreground caller gets at most 0.9 a second, 54 a minute", () => {
  const b = fiBudget();
  const granted: number[] = [];
  // ask every 100 ms for two minutes, each willing to wait 2 s
  for (let t = T0; t < T0 + 120_000; t += 100) {
    const w = b.reserve(t, "viewport", 2_000);
    if (w != null) granted.push(t + w);
  }
  assert.ok(minGap(granted) >= 1112, `no two turns closer than 1,112 ms (${minGap(granted)})`);
  assert.equal(maxInWindow(granted, 1_000), 1, "never two in one second");
  assert.ok(maxInWindow(granted, 60_000) <= 54, `at most 54 in any minute (${maxInWindow(granted, 60_000)})`);
  assert.ok(granted.length >= 105, `and the budget is used, not wasted (${granted.length} in two minutes)`);
});

test("a viewer's burst becomes a queue: eight discs at once wait 0 to 7.8 s; one more than fits is told no and reserves nothing", () => {
  const b = fiBudget();
  const waits = Array.from({ length: 8 }, () => b.reserve(T0, "viewport", VIEWPORT_BUDGET_WAIT_MS));
  assert.deepEqual(waits, [0, 1112, 2224, 3336, 4448, 5560, 6672, 7784]);
  assert.equal(b.reserve(T0, "viewport", VIEWPORT_BUDGET_WAIT_MS), 8896, "the ninth still fits in 9 s");
  assert.equal(b.reserve(T0, "viewport", VIEWPORT_BUDGET_WAIT_MS), null, "the tenth would wait 10 s: refused");
  assert.equal(b.reserve(T0, "viewport", VIEWPORT_BUDGET_WAIT_MS), null);
  const st = b.stats(T0);
  assert.equal(st.granted.viewport, 9);
  assert.equal(st.refused.viewport, 2);
  assert.equal(st.queued_ms, 9 * 1112, "a refusal did not lengthen the queue");
  assert.equal(st.max_wait_ms, 8896);
});

// ── the line's order (2026-12-28): who is waiting goes first, and no turn is ever added ──

/** a clock the test moves: every caller that waits is let on when its time comes */
function lineRig() {
  const vt = new VirtualTime(T0), b = fiBudget(), got: { who: string; at: number }[] = [], no: string[] = [];
  const ask = (who: string, caller: string, maxWaitMs: number, rank: number, asked = vt.t) =>
    void b.acquire(caller, maxWaitMs, vt.sleep, vt.now, { rank, asked }).then((ok) => { if (ok) got.push({ who, at: vt.t - T0 }); else no.push(who); });
  return { vt, b, got, no, ask };
}

test("the line: a new view goes ahead of the one that was left; its middle first; the watched planes and then Charlotte after it", async () => {
  const { vt, b, got, no, ask } = lineRig();
  for (let i = 0; i < 6; i++) ask(`old${i}`, "viewport", 9_000, i ? TURN_ORDER.view : TURN_ORDER.first);
  await vt.runTo(T0 + 1_500); // two of the old view's turns have come
  ask("clt", "clt-ground", 60_000, TURN_ORDER.ground);
  ask("watched", "tracked-backup", 60_000, TURN_ORDER.tracked);
  for (let i = 0; i < 4; i++) ask(`new${i}`, "viewport", 9_000, i ? TURN_ORDER.view : TURN_ORDER.first);
  await vt.runTo(T0 + 60_000);
  assert.deepEqual(got.map((g) => g.who), ["old0", "old1", "new0", "new1", "new2", "new3", "old2", "old3", "old4", "watched", "clt"]);
  assert.deepEqual(no, ["old5"], "the left view's last one would have waited over 9 s");
  assert.deepEqual(got.map((g) => g.at), got.map((_, i) => i * 1112), "a turn is taken by the next in line, none is lost and none is added");
  const st = b.stats(vt.t);
  assert.deepEqual(st.gave_way, { viewport: 1 });
  assert.deepEqual(st.refused, {});
  assert.deepEqual(st.granted, { viewport: 9, "tracked-backup": 1, "clt-ground": 1 });
});

test("the line: a caller that cannot be served in time is told at once and moves nobody", async () => {
  const { vt, b, got, no, ask } = lineRig();
  for (let i = 0; i < 5; i++) ask(`v${i}`, "viewport", 9_000, TURN_ORDER.view);
  ask("clt", "clt-ground", 3_000, TURN_ORDER.ground);
  await vt.runTo(T0 + 1);
  assert.deepEqual(no, ["clt"]);
  assert.deepEqual(b.stats(vt.t).refused, { "clt-ground": 1 });
  assert.equal(b.tryTake(T0 + 1, "sweep-failover", "bg"), false, "the worldwide pass waits while anyone is in the line");
  await vt.runTo(T0 + 5 * 1112);
  assert.deepEqual(got.map((g) => g.at), [0, 1112, 2224, 3336, 4448]);
  assert.equal(b.tryTake(vt.t, "sweep-failover", "bg"), true, "and has its turn when the line is empty: the refused place is not held");
});

test("the line: whatever arrives, turns stay 1,112 ms apart and everybody is answered once", async () => {
  for (let seed = 1; seed <= 25; seed++) {
    const { vt, b, got, no, ask } = lineRig();
    const r = seeded(seed), bg: number[] = [];
    let n = 0;
    for (let t = 0; t < 90_000; t += Math.round(r() * 900)) {
      await vt.runTo(T0 + t);
      const k = r();
      if (k < 0.4) ask(`${n++}`, "viewport", 9_000, r() < 0.2 ? TURN_ORDER.first : TURN_ORDER.view, vt.t - Math.round(r() * 3_000));
      else if (k < 0.5) ask(`${n++}`, "tracked-backup", 5_000, TURN_ORDER.tracked);
      else if (k < 0.6) ask(`${n++}`, "clt-ground", 3_000, TURN_ORDER.ground);
      else if (k < 0.9) { if (b.tryTake(vt.t, "sweep-failover", "bg")) bg.push(vt.t - T0); }
      else if (b.tryTake(vt.t, "gapfill", "fg")) bg.push(vt.t - T0);
    }
    await vt.runTo(T0 + 200_000);
    assert.equal(got.length + no.length, n, "nobody is left waiting");
    const all = [...got.map((g) => g.at), ...bg];
    assert.ok(minGap(all) >= 1112, `seed ${seed}: ${minGap(all)}`);
    assert.equal(b.stats(vt.t).queued_ms, 0);
  }
});

test("the watched planes give way to viewers, but not twice running", async () => {
  const vt = new VirtualTime(T0), b = fiBudget(), sent: number[] = [];
  const fetchImpl = (async () => { sent.push(vt.t - T0); return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ac: [], now: vt.t }) }; }) as unknown as typeof fetch;
  const backup = createTrackedBackup({ fetchImpl, env: {} as NodeJS.ProcessEnv, now: vt.now, budget: b, sleep: vt.sleep });
  const registry: TrackedRegistry = { planes: [{ reg: "N1", added_at: 1, hex: "a061d9" }] };
  // somebody who never stops moving the map: the line is always longer than the backup's 5 s
  const view = () => { for (let i = 0; i < 8; i++) void b.acquire("viewport", 9_000, vt.sleep, vt.now, { rank: TURN_ORDER.view, asked: vt.t }); };
  const out: (string | null)[] = [];
  for (let tick = 0; tick < 4; tick++) {
    view();
    void backup.poll(registry, vt.t).then((x) => { out.push(x.skipped); });
    await vt.runTo(vt.t + 5_000);
  }
  assert.deepEqual(out, ["budget", null, "budget", null]);
  assert.equal(sent.length, 2);
});

test("the clicked plane goes to the front of the line and waits for one turn; with none in time, or a refusal by the provider, nothing is sent", async () => {
  const vt = new VirtualTime(T0), b = fiBudget(), sent: number[] = [];
  const fetchImpl = (async () => { sent.push(vt.t - T0); return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ac: [{ hex: "a1b2c3", lat: 35, lon: -80, alt_baro: 9_000, gs: 300, seen_pos: 1 }], now: vt.t }) }; }) as unknown as typeof fetch;
  const lane = new ProviderLane(1050, { now: vt.now, sleep: vt.sleep, random: () => 0 });
  const filler = createGapFiller({ env: {} as NodeJS.ProcessEnv, enabled: true, now: vt.now, sleep: vt.sleep, fetchImpl, budget: b, lane });
  // the worldwide pass has just taken the turn, and eight areas of a view are in the line
  assert.equal(b.tryTake(T0, "sweep-failover", "bg"), true);
  for (let i = 0; i < 8; i++) void b.acquire("viewport", 9_000, vt.sleep, vt.now, { rank: TURN_ORDER.view, asked: T0 });
  await vt.runTo(T0 + 100);
  const rows = filler.fetchHex("a1b2c3");
  await vt.runTo(T0 + 1_500);
  assert.equal((await rows).length, 1);
  assert.deepEqual(sent, [1112], "the next turn, not the ninth");
  // a turn that cannot come in 1.5 s: the page asks again anyway
  for (let i = 0; i < 3; i++) b.reserve(vt.t, "viewport", 60_000);
  const late = filler.fetchHex("a1b2c3");
  await vt.runTo(vt.t + 1_600);
  assert.deepEqual(await late, []);
  assert.equal(filler.stats().skipped_rate, 1);
  // the provider asked us to wait: nobody asks, and no turn is used up
  await vt.runTo(T0 + 60_000);
  void lane.send("viewport", async () => ({ ok: false, status: 429, headers: { get: () => "600" } }), 1_000);
  await vt.runTo(T0 + 61_000);
  const turns = b.stats(vt.t).granted.selected;
  assert.deepEqual(await filler.fetchHex("a1b2c3"), []);
  assert.equal(b.stats(vt.t).granted.selected, turns);
  assert.equal(sent.length, 1);
});

test("following a plane, ten minutes on the real paths: its position is renewed about every 3 s, the ceiling holds, and nobody else is shut out", async () => {
  const plan: PlanDisc[] = Array.from({ length: 60 }, (_, i) => ({ id: i, lat: 26 + (i % 6) * 4, lon: -120 + Math.floor(i / 6) * 6, radiusNm: 250, prior: 5 }));
  const x = await replayAdsbFi({ start: T0, minutes: 10, seed: 3, plan, countOf: () => 3, ground: true, follow: true, lane: (vt, random) => new ProviderLane(1050, { now: vt.now, sleep: vt.sleep, random }) });
  const at = x.followed.answeredAt, gaps = at.slice(1).map((t, i) => t - at[i]).sort((a, b) => a - b);
  assert.ok(gaps[gaps.length >> 1] < 4_000, `median ${gaps[gaps.length >> 1]} ms (8,500 before)`);
  assert.equal(x.refused, 0);
  assert.ok(x.minArrivalGapMs >= 1_050);
  assert.ok(x.arrivals.length <= 540, `at most 54 a minute (${x.arrivals.length} in ten)`);
  const n = (who: string) => x.arrivals.filter((a) => a.who === who).length;
  assert.ok(n("backup") >= 17 && n("ground") >= 25 && n("sweep") >= 120, `watched ${n("backup")}, Charlotte ${n("ground")}, worldwide ${n("sweep")}`);
});

test("the same ten minutes, before and after: a new view has its first planes sooner and is whole, with no more requests", async () => {
  const plan: PlanDisc[] = Array.from({ length: 60 }, (_, i) => ({ id: i, lat: 26 + (i % 6) * 4, lon: -120 + Math.floor(i / 6) * 6, radiusNm: 250, prior: 5 }));
  const us = (d: number): [number, number, number, number] => [25, 50, -125 + d, -65 + d];
  // three times: four wide views, 4 s apart, then the last one is looked at for 45 s
  const views = [20, 210, 400].flatMap((s) => [0, 1, 2, 3].map((i) => ({ at: s * 1000 + i * 4_000, until: s * 1000 + i * 4_000 + (i === 3 ? 45_000 : 4_000), box: us(i) })));
  const run = async (viewersFirst: boolean) => {
    const sum = { first: [] as number[], stayed: 0, sent: 0 };
    for (const seed of [1, 2, 3, 4]) {
      const x = await replayAdsbFi({ start: T0, minutes: 10, seed, plan, countOf: () => 3, views, ground: true, viewersFirst, lane: (vt, random) => new ProviderLane(1050, { now: vt.now, sleep: vt.sleep, random }) });
      assert.equal(x.refused, 0, "the provider refuses nobody");
      assert.ok(x.minArrivalGapMs >= 1_050);
      sum.sent += x.arrivals.length;
      for (const v of x.views) { sum.first.push(v.answeredAfter[0] ?? 30_000); if (v.until - v.at > 10_000) sum.stayed += v.answeredAfter.filter((a) => a < 30_000).length; }
    }
    sum.first.sort((a, b) => a - b);
    return { median: sum.first[sum.first.length >> 1], stayed: sum.stayed, sent: sum.sent };
  };
  const before = await run(false), after = await run(true);
  assert.ok(after.median < 0.75 * before.median, `first planes: ${before.median} -> ${after.median} ms`);
  assert.ok(before.stayed < 80 && after.stayed >= 94, `of 96 areas of the views looked at: ${before.stayed} -> ${after.stayed}`);
  assert.ok(after.sent <= before.sent * 1.01, `requests: ${before.sent} -> ${after.sent}`);
});

test("background callers yield to viewers and keep to half the rate", () => {
  const b = fiBudget();
  // alone, a background caller polling every 50 ms gets one turn per 2,224 ms
  const bg: number[] = [];
  for (let t = T0; t < T0 + 60_000; t += 50) if (b.tryTake(t, "sweep-failover", "bg")) bg.push(t);
  assert.ok(minGap(bg) >= 2224, `background turns at least 2,224 ms apart (${minGap(bg)})`);
  assert.ok(bg.length <= 27 && bg.length >= 26, `about 27 a minute (${bg.length})`);
  // a viewer's queue: no background turn until it is through
  const b2 = fiBudget();
  for (let i = 0; i < 4; i++) b2.reserve(T0, "viewport", 9_000); // turns at 0, 1112, 2224, 3336
  assert.equal(b2.tryTake(T0 + 10, "sweep-failover", "bg"), false);
  assert.equal(b2.tryTake(T0 + 3_400, "tracked-backup", "bg"), false, "the last viewer turn is still inside its gap");
  assert.ok(b2.backgroundWaitMs(T0 + 3_400) > 0);
  assert.equal(b2.tryTake(T0 + 4_448, "tracked-backup", "bg"), true, "free once the queue has passed");
  assert.equal(b2.stats(T0 + 4_448).refused["sweep-failover"], 1);
  // a foreground caller that will not wait (the gap-fill) is not held to the background share
  const b3 = fiBudget();
  assert.equal(b3.tryTake(T0, "gapfill", "fg"), true);
  assert.equal(b3.tryTake(T0 + 1_112, "gapfill", "fg"), true);
  assert.equal(b3.tryTake(T0 + 1_500, "gapfill", "fg"), false);
});

test("the measured break, replayed: failover + tracked backup + a wide viewport + a gap-fill never exceed 1 request a second together", () => {
  const b = fiBudget();
  const sent: { t: number; who: string }[] = [];
  let nextFailover = T0; // wants a disc every 2 s (0.5 a second, its own pace)
  let nextBackup = T0 + 500; // every 10 s
  for (let t = T0; t < T0 + 60_000; t += 50) {
    if (t >= nextFailover) { if (b.tryTake(t, "sweep-failover", "bg")) { sent.push({ t, who: "failover" }); nextFailover = t + 2_000; } }
    if (t >= nextBackup) {
      // the backup reserves its turn and waits up to 5 s for it (trackedBackup.ts)
      const w = b.reserve(t, "tracked-backup", 5_000);
      if (w != null) sent.push({ t: t + w, who: "backup" });
      nextBackup = t + 10_000;
    }
    if (t === T0 + 5_000) {
      // a wide viewport: eight discs asked in the same instant
      for (let i = 0; i < 8; i++) {
        const w = b.reserve(t, "viewport", VIEWPORT_BUDGET_WAIT_MS);
        assert.notEqual(w, null, `disc ${i + 1} of the viewport gets a turn`);
        sent.push({ t: t + w!, who: "viewport" });
      }
    }
    if (t === T0 + 6_000 && b.tryTake(t, "gapfill", "fg")) sent.push({ t, who: "gapfill" });
  }
  const times = sent.map((s) => s.t);
  assert.equal(maxInWindow(times, 1_000), 1, "never two requests to adsb.fi inside one second, whoever sent them");
  assert.ok(minGap(times) >= 1112);
  assert.ok(maxInWindow(times, 60_000) <= 54);
  assert.equal(sent.filter((s) => s.who === "viewport").length, 8, "all eight discs were served");
  assert.equal(sent.filter((s) => s.who === "gapfill").length, 0, "the gap-fill found no free turn behind the viewport and was skipped");
  // while the viewport's eight turns were queued the failover sent nothing
  const vp = sent.filter((s) => s.who === "viewport").map((s) => s.t);
  assert.equal(sent.filter((s) => s.who === "failover" && s.t > Math.min(...vp) && s.t < Math.max(...vp)).length, 0);
  // and afterwards it resumed
  assert.ok(sent.some((s) => s.who === "failover" && s.t > Math.max(...vp)));
  // the tracked backup is never starved by the failover: every one of its six 10-second ticks got a turn
  // except at most the one that fell behind the viewport's queue (a wait over 5 s)
  const backups = sent.filter((s) => s.who === "backup").length;
  assert.ok(backups >= 5, `the backup was served on ${backups} of its 6 ticks`);
  // and the failover still got most of the background share
  assert.ok(sent.filter((s) => s.who === "failover").length >= 15);
});

test("the failover alone cannot starve the tracked backup (the first design did: take-if-free for both)", () => {
  // both take-if-free: the failover is always waiting and wins every turn
  const naive = fiBudget();
  let nf = T0;
  let nb = T0 + 500;
  let naiveBackups = 0;
  for (let t = T0; t < T0 + 120_000; t += 50) {
    if (t >= nf && naive.tryTake(t, "sweep-failover", "bg")) nf = t + 2_000;
    if (t >= nb) { if (naive.tryTake(t, "tracked-backup", "bg")) naiveBackups++; nb = t + 10_000; }
  }
  assert.equal(naiveBackups, 0, "take-if-free: twelve ticks, no turn (this is what the reserve fixes)");
  // the backup reserving: every tick is served
  const b = fiBudget();
  nf = T0; nb = T0 + 500;
  let served = 0;
  for (let t = T0; t < T0 + 120_000; t += 50) {
    if (t >= nf && b.tryTake(t, "sweep-failover", "bg")) nf = t + 2_000;
    if (t >= nb) { if (b.reserve(t, "tracked-backup", 5_000) != null) served++; nb = t + 10_000; }
  }
  assert.equal(served, 12);
});

test("a per-minute ceiling is held at 90% and counted against us (FlyItalyADSB's free plan: 30 a minute)", () => {
  const fly = aircraftProvider("flyitalyadsb")!;
  assert.equal(declaredTier(fly)!.ceilings.perMinute, 30);
  const b = budgetFromSpec(fly)!;
  assert.equal(b.gapMs, null, "no per-second ceiling is published for it");
  const granted: number[] = [];
  for (let t = T0; t < T0 + 300_000; t += 250) if (b.tryTake(t, "x", "fg")) granted.push(t);
  assert.ok(maxInWindow(granted, 60_000) <= 27, `at most 27 in any 60 s (${maxInWindow(granted, 60_000)})`);
  assert.ok(granted.length >= 5 * 27 - 30, "and close to it over five minutes");
  assert.deepEqual(b.stats(T0 + 300_000).windows.minute.ceiling, 27);
  // a full window: the wait is until its oldest second leaves, never 0, never negative
  const c = budgetFromSpec(fly)!;
  for (let i = 0; i < 27; i++) assert.equal(c.tryTake(T0, "x", "fg"), true);
  assert.equal(c.tryTake(T0 + 1, "x", "fg"), false);
  assert.equal(c.reserve(T0 + 1, "x", 10_000), null, "no turn inside 10 s");
  const w = c.reserve(T0 + 1, "x", 120_000);
  assert.ok(w != null && w > 59_000 && w <= 61_000, `the next turn is a minute on (${w})`);
});

test("stats: published ceiling, the share in force, used in the last minute, and who was granted or refused", () => {
  const b = fiBudget();
  b.reserve(T0, "viewport", 0);
  b.reserve(T0, "viewport", 0); // would wait: refused
  b.tryTake(T0 + 5_000, "tracked-backup", "bg");
  const st = b.stats(T0 + 6_000);
  assert.deepEqual(st.published, { per_second: 1, per_minute: null, per_hour: null, per_day: null });
  assert.equal(st.fraction, 0.9);
  assert.equal(st.min_gap_ms, 1112);
  assert.deepEqual(st.last_minute, { used: 2, ceiling: 53 }, "53 turns of 1,112 ms fit a minute");
  assert.deepEqual(st.granted, { viewport: 1, "tracked-backup": 1 });
  assert.deepEqual(st.refused, { viewport: 1 });
  assert.equal(b.stats(T0 + 70_000).last_minute.used, 0, "the minute has passed");
});

// ── the four paths ──

const fiDisc: DiscProvider = FAILOVER_PROVIDERS.find((p) => p.key === "adsbfi")!;
function fetchSpy(status = 200) {
  const urls: string[] = [];
  const impl = (async (url: string) => {
    urls.push(String(url));
    return {
      ok: status === 200, status, headers: { get: () => null },
      json: async () => ({ now: Date.now() / 1000, aircraft: [{ hex: `a${urls.length.toString(16).padStart(5, "0")}`, lat: 40, lon: -75, alt_baro: 30000, gs: 400 }], ac: [] }),
    };
  }) as unknown as typeof fetch;
  return { urls, impl };
}

test("viewport chain: every disc takes its turn from the provider's budget; the ones with no turn in time are not sent and bump no backoff", async () => {
  const plan = planDiscs(25, 50, -125, -65);
  assert.equal(plan.centers.length, 8);
  // patient enough for all eight: they queue 1,112 ms apart
  const b = fiBudget();
  const f = fetchSpy();
  const slept: number[] = [];
  const bumped: string[] = [];
  const out = await fetchDiscs(plan, {
    providers: [fiDisc], fetchImpl: f.impl, governor: null, budgets: () => b, backoffBump: (k) => { bumped.push(k); },
    sleep: async (ms) => { slept.push(ms); }, spacingMs: 0,
  });
  assert.equal(f.urls.length, 8);
  assert.equal(out.discsOk, 8);
  assert.equal(b.stats(Date.now()).granted.viewport, 8);
  const waits = slept.filter((ms) => ms > 500).sort((x, y) => x - y);
  assert.equal(waits.length, 7, "seven of the eight had to wait");
  waits.forEach((ms, i) => assert.ok(Math.abs(ms - (i + 1) * 1112) < 100, `disc ${i + 2} waited about ${(i + 1) * 1112} ms (${ms})`));
  // impatient (2 s): only the discs whose turn comes inside 2 s are sent
  const b2 = fiBudget();
  const f2 = fetchSpy();
  const out2 = await fetchDiscs(plan, {
    providers: [fiDisc], fetchImpl: f2.impl, governor: null, budgets: () => b2, budgetWaitMs: 2_000,
    backoffBump: (k) => { bumped.push(k); }, sleep: async () => {}, spacingMs: 0,
  });
  assert.equal(f2.urls.length, 2, "turns at 0 and 1,112 ms; the third would wait 2,224 ms");
  assert.equal(out2.discsOk, 2);
  assert.equal(out2.errs.filter((e) => e === "adsbfi has no free turn within 2 s (shared budget)").length, 6);
  assert.deepEqual(bumped, [], "a full budget is not the provider's failure");
});

test("viewport chain: a test's injected fetch gets no process-wide budget; production's call does", async () => {
  resetProviderBudgets();
  const f = fetchSpy();
  await fetchDiscs(planDiscs(25, 50, -125, -65), { providers: [fiDisc], fetchImpl: f.impl, governor: null, sleep: async () => {}, spacingMs: 0 });
  assert.equal(f.urls.length, 8);
  assert.deepEqual(providerBudgetStats(Date.now()).adsbfi.granted, {}, "the shared budget was not touched");
  resetProviderBudgets();
  const tiling = fs.readFileSync(path.join(HERE, "aircraftTiling.ts"), "utf8");
  assert.match(tiling, /budgets = deps\.fetchImpl \? \(\) => null : \(key: string\) => providerBudget\(key\)/);
  // the route hands fetchDiscs only what it was itself given, and production
  // (routes.ts) gives it neither a fetch nor a budget: the default applies
  const route = fs.readFileSync(path.join(HERE, "aircraftViewportRoute.ts"), "utf8");
  assert.ok(route.includes("fetchImpl: deps.fetchImpl, governor: deps.governor, env: deps.env, budgets: deps.budgets,"));
  const routes = fs.readFileSync(path.join(HERE, "routes.ts"), "utf8");
  const call = routes.slice(routes.indexOf("registerAircraftViewportRoute(app, {"));
  const args = call.slice(0, call.indexOf("});"));
  assert.ok(args.length > 40, "the registration call was found");
  assert.doesNotMatch(args, /fetchImpl|budgets|governor|env\s*:|heldRows|gapFill|archiveAircraft/);
});

test("viewport chain: adsb.lol never takes a turn from a legacy budget (it has its governor)", async () => {
  const lol: DiscProvider = { key: "adsblol", label: "adsb.lol", arr: "ac", url: (la, lo, r) => `https://api.adsb.lol/v2/point/${la}/${lo}/${r}` };
  let asked = 0;
  const f = fetchSpy();
  await fetchDiscs(planDiscs(39.5, 40.5, -75.5, -74.5), {
    providers: [lol], fetchImpl: f.impl, governor: new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 }),
    budgets: () => { asked++; return fiBudget(); }, sleep: async () => {},
  }).catch(() => undefined);
  assert.equal(asked, 0);
});

test("gap-fill: takes a free turn from the shared budget, and is skipped (not queued) behind a viewport", async () => {
  const b = fiBudget();
  let t = T0;
  const f = fetchSpy();
  const filler = createGapFiller({ fetchImpl: f.impl, now: () => t, enabled: true, env: {} as NodeJS.ProcessEnv, budget: b });
  const plan = { centers: [{ lat: 35.214, lon: -80.943 }], radiusNm: 4 };
  await filler.fillDisc(plan, [{ icao24: "ffffff" }], ["adsb.lol (ADS-B, community)"]);
  assert.equal(f.urls.length, 1);
  assert.equal(b.stats(t).granted.gapfill, 1);
  // a viewport queues three discs; the selected-plane lookup that follows finds no free turn
  t = T0 + 5_000;
  for (let i = 0; i < 3; i++) b.reserve(t, "viewport", 9_000);
  assert.deepEqual(await filler.fetchHex("a1b2c3"), []);
  assert.equal(f.urls.length, 1, "nothing was sent");
  assert.equal(filler.stats().skipped_rate, 1);
  assert.equal(b.stats(t).refused.selected, 1);
  t = T0 + 5_000 + 3 * 1112;
  await filler.fetchHex("a1b2c3");
  assert.equal(f.urls.length, 2, "and it is asked again once the queue has passed");
  // without a budget (a test's own filler) the old 1,100 ms slot still holds
  const own = createGapFiller({ fetchImpl: fetchSpy().impl, now: () => T0, enabled: true, env: {} as NodeJS.ProcessEnv });
  await own.fetchHex("a1b2c3");
  await own.fetchHex("a1b2c3");
  assert.equal(own.stats().hex_requests, 1);
  assert.equal(own.stats().skipped_rate, 1);
});

const PLAN: PlanDisc[] = [
  { id: 0, lat: 40, lon: -74, radiusNm: 250, prior: 9 },
  { id: 1, lat: 51, lon: 0, radiusNm: 250, prior: 5 },
];
/** a governor whose sweep has just failed: the failover has a reason to run */
function failingGovernor(): UpstreamGovernor {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 100 });
  g.noteResult("bg", 0, T0 - 1);
  return g;
}

test("sweep failover: a step with no free turn sends nothing, keeps its disc first, and is counted; viewers are served first", async () => {
  const b = fiBudget();
  let clock = T0;
  const f = fetchSpy();
  const fo = createSweepFailover({
    env: {} as NodeJS.ProcessEnv, governor: failingGovernor(), plan: PLAN, start: false, providers: [fiDisc],
    now: () => clock, publish: () => {}, airportPoints: () => [], fetchImpl: f.impl, budgets: () => b,
  });
  // a viewport has just queued four discs
  for (let i = 0; i < 4; i++) b.reserve(T0, "viewport", 9_000);
  assert.equal(await fo.tick(clock), null, "no free turn: no step");
  assert.equal(f.urls.length, 0);
  assert.equal(fo.status(clock).budget_skips_total, 1);
  assert.equal(fo.status(clock).requests_total, 0, "a skipped step is not a request");
  // still inside the viewers' queue
  clock = T0 + 2_000;
  assert.equal(await fo.tick(clock), null);
  assert.equal(f.urls.length, 0);
  // the queue has passed: the same first disc is asked now
  clock = T0 + 4 * 1112 + 10;
  const r = await fo.tick(clock);
  assert.equal(r?.ok, true);
  assert.equal(f.urls.length, 1);
  assert.match(f.urls[0], /lat\/40\.000/, "the busiest disc was kept first");
  assert.equal(b.stats(clock).granted["sweep-failover"], 1);
  // its own pace still applies on top (0.5 a second), and the budget's background share
  clock += 1_200;
  assert.equal(await fo.tick(clock), null);
  // an injected fetch with no budgets given = none (the existing suite's case)
  const plain = createSweepFailover({
    env: {} as NodeJS.ProcessEnv, governor: failingGovernor(), plan: PLAN, start: false, providers: [fiDisc],
    now: () => T0, publish: () => {}, airportPoints: () => [], fetchImpl: fetchSpy().impl,
  });
  assert.equal((await plain.tick(T0))?.ok, true);
  assert.equal(plain.status(T0).budget_skips_total, 0);
});

test("tracked backup: it reserves its turn and waits for it; behind a queue longer than its patience the tick sends nothing and says why", async () => {
  const b = fiBudget();
  const urls: string[] = [];
  const fetchImpl = (async (url: string) => {
    urls.push(String(url));
    return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ ac: [], now: T0 }) };
  }) as unknown as typeof fetch;
  const slept: number[] = [];
  const backup = createTrackedBackup({ fetchImpl, env: {} as NodeJS.ProcessEnv, now: () => T0, budget: b, sleep: async (ms) => { slept.push(ms); } });
  const registry: TrackedRegistry = { planes: [{ reg: "N843S", added_at: 1, hex: "ab8c8e" }] };
  // behind three viewport discs (turns at 0, 1,112 and 2,224 ms): it waits its turn, then sends
  for (let i = 0; i < 3; i++) b.reserve(T0, "viewport", 9_000);
  const waited = await backup.poll(registry, T0 + 100);
  assert.equal(waited.requests, 1);
  assert.deepEqual(slept, [3 * 1112 - 100], "it slept until the turn after the viewers'");
  assert.equal(urls.length, 1);
  assert.equal(b.stats(T0 + 4_000).granted["tracked-backup"], 1);
  // behind a queue longer than its patience (5 s): the tick sends nothing and says why
  for (let i = 0; i < 6; i++) b.reserve(T0 + 5_000, "viewport", 9_000);
  const skipped = await backup.poll(registry, T0 + 5_100);
  assert.equal(skipped.skipped, "budget");
  assert.equal(skipped.requests, 0);
  assert.equal(urls.length, 1);
  assert.equal(backup.status(registry, T0 + 5_100).skipped_budget_total, 1);
  assert.equal(backup.status(registry, T0 + 5_100).requests_total, 1, "a skipped tick is not a request");
  // a free turn: no wait at all
  const free = await backup.poll(registry, T0 + 60_000);
  assert.equal(free.requests, 1);
  assert.equal(slept.length, 1);
});

test("production wiring: all six paths draw on the process-wide budget, and no seventh caller of adsb.fi exists", () => {
  const src = (f: string) => fs.readFileSync(path.join(HERE, f), "utf8");
  assert.match(src("coverageGapFill.ts"), /deps\.budget !== undefined \? deps\.budget : \(deps\.fetchImpl \? null : providerBudget\(GAPFILL_PROVIDER\)\)/);
  assert.match(src("trackedBackup.ts"), /deps\.budget !== undefined \? deps\.budget : \(deps\.fetchImpl \? null : providerBudget\(TRACKED_BACKUP_PROVIDER\)\)/);
  assert.match(src("sweepFailover.ts"), /deps\.budgets \?\? \(deps\.fetchImpl \? \(\) => null : \(key: string\) => providerBudget\(key\)\)/);
  // production builds them with no fetch of its own (so the defaults above give the shared budget)
  // (routes.ts hands the tracked poller the real fetch, which must not count as one: until 2026-12-28 it did,
  // and this line pinned it; trackedBackup.test.ts now runs the real poller and reads the budget's own count)
  assert.ok(src("trackedPlanes.ts").includes("createTrackedBackup({ fetchImpl: deps.fetchImpl === fetch ? undefined : deps.fetchImpl, env: deps.env })"));
  assert.match(src("globalAircraft.ts"), /createSweepFailover\(\{\s*env, fetchImpl: deps\.fetchImpl,/);
  assert.ok(src("coverageGapFill.ts").includes("if (!shared) shared = createGapFiller();"));
  // the modules that name adsb.fi's or airplanes.live's host are these six, each on the budget
  // CHANGED ASSERTION 2026-12-28: cltGround.ts (one airport, for its landings) is the fifth
  // CHANGED ASSERTION 2026-12-29: usFeedCheck.ts (four measuring rounds, off by default, last in line) is the sixth
  const naming = fs.readdirSync(HERE)
    .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts"))
    .filter((f) => /opendata\.adsb\.fi|api\.airplanes\.live/.test(src(f)))
    .sort();
  assert.deepEqual(naming, ["aircraftViewportRoute.ts", "cltGround.ts", "coverageGapFill.ts", "sweepFailover.ts", "trackedBackup.ts", "usFeedCheck.ts"]);
  for (const f of ["cltGround.ts", "coverageGapFill.ts", "sweepFailover.ts", "trackedBackup.ts", "usFeedCheck.ts"]) assert.ok(src(f).includes("providerBudget("), `${f} takes turns from the budget`);
  assert.ok(src("aircraftTiling.ts").includes('budget.acquire("viewport", budgetWaitMs, sleep, now, { rank, asked })'), "the viewport route's chain takes them inside fetchDiscs");
});

test("health: the budgets of the providers that are asked are in the block, with used vs ceiling for the last minute", () => {
  const b = fiBudget();
  b.reserve(T0, "viewport", 0);
  b.tryTake(T0 + 3_000, "sweep-failover", "bg");
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const out = aircraftProvidersHealth(T0 + 4_000, {} as NodeJS.ProcessEnv, { adsblol: g }, AIRCRAFT_PROVIDERS, null, [], { adsbfi: b.stats(T0 + 4_000) });
  assert.deepEqual(out.budgets.adsbfi.last_minute, { used: 2, ceiling: 53 });
  assert.deepEqual(out.budgets.adsbfi.granted, { viewport: 1, "sweep-failover": 1 });
  assert.equal(out.budgets.adsbfi.published.per_second, 1);
  assert.equal(out.gates_top_level_status, false);
  // the live call builds the block from the process-wide budgets
  resetProviderBudgets();
  assert.deepEqual(Object.keys(aircraftProvidersHealth().budgets).sort(), ["adsbfi", "airplaneslive"]);
  resetProviderBudgets();
});
