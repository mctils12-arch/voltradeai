// ONE LANE PER PROVIDER (server/providers/aircraft/lane.ts, 2026-12-27).
//
// The break it prevents, read in production's logs of 2026-12-25 and -27: with
// the zoomed-out map open, adsb.fi answered 429 to 9 of our 38 requests in 16
// minutes (at about 0.5 requests a second allowed, 1 a second published), each
// path then waited alone, and the United States was served minutes old.
//
// What these tests hold: two requests never arrive less than the published
// second apart, whatever delays one of them; one refusal holds every path;
// nothing is sent while held; and all four paths send through the lane.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { LANE_JITTER, LANE_MARGIN_MS, LANE_MAX_HOLD_MS, ProviderLane, laneFromSpec, providerLane, providerLaneStats, resetProviderLanes } from "./providers/aircraft/lane";
import { aircraftProvider } from "./providers/aircraft/index";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import { FAILOVER_BACKOFF_BASE_MS, FAILOVER_EMPTY_MAX_AGE_MS, FAILOVER_PROVIDERS, FAILOVER_REFUSED_BACKOFF_MS, FAILOVER_WEIGHT_K, createSweepFailover } from "./sweepFailover";
import { DISC_WEIGHT_K, MAX_DISC_AGE_MS, SweepScheduler } from "./globalSweep";
import { UpstreamGovernor } from "./adsbGovernor";
import { createTrackedBackup } from "./trackedBackup";
import { createGapFiller } from "./coverageGapFill";
import { fetchDiscs, planDiscs } from "./aircraftTiling";
import { VirtualTime, replayAdsbFi } from "./providerLaneReplay";
import type { PlanDisc } from "./globalDiscPlan";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 27, 20, 0, 0);
const GAP = 1000 + LANE_MARGIN_MS;
const ok = { ok: true, status: 200, headers: { get: () => null } };
const refusal = (status: number, retryAfter: string | null = null) => ({ ok: false, status, headers: { get: (n: string) => (n === "retry-after" ? retryAfter : null) } });
const laneOn = (vt: VirtualTime, random = () => 0) => new ProviderLane(GAP, { now: vt.now, sleep: vt.sleep, random });

test("built from the registry: one second and a margin for adsb.fi and airplanes.live, none where no per-second limit is published", () => {
  assert.equal(laneFromSpec(aircraftProvider("adsbfi")!)!.gapMs, 1050);
  assert.equal(laneFromSpec(aircraftProvider("airplaneslive")!)!.gapMs, 1050);
  assert.equal(laneFromSpec(aircraftProvider("flyitalyadsb")!), null);
  resetProviderLanes();
  assert.equal(providerLane("adsbfi"), providerLane("adsbfi"), "one lane per provider, shared");
  assert.notEqual(providerLane("adsbfi"), providerLane("airplaneslive"));
  assert.equal(providerLane("adsblol"), null, "adsb.lol has its governor");
  assert.equal(providerLane("somebody-new"), null);
  assert.deepEqual(Object.keys(providerLaneStats(T0)).sort(), ["adsbfi", "airplaneslive"]);
  assert.deepEqual(Object.keys(aircraftProvidersHealth().lanes).sort(), ["adsbfi", "airplaneslive"]);
  resetProviderLanes();
});

test("one at a time: the next request leaves the gap after the ANSWER to the one before, in the order they came", async () => {
  const vt = new VirtualTime(T0);
  const lane = laneOn(vt);
  const sent: [string, number][] = [];
  const ask = (who: string, takes: number) => lane.send(who, async () => { sent.push([who, vt.t - T0]); await vt.sleep(takes); return ok; }, 60_000);
  const all = [ask("a", 3_000), ask("b", 200), ask("c", 200)];
  assert.equal(lane.idle(), false);
  await vt.runTo(T0 + 20_000);
  for (const r of await Promise.all(all)) assert.equal(r.sent, true);
  assert.deepEqual(sent, [["a", 0], ["b", 3_000 + GAP], ["c", 3_200 + 2 * GAP]]);
  assert.equal(lane.idle(), true);
  assert.deepEqual(lane.stats().sent, { a: 1, b: 1, c: 1 });
});

test("a request that is never answered does not hold the lane for ever, and its late answer sends nobody early", async () => {
  const vt = new VirtualTime(T0);
  const lane = laneOn(vt);
  const at: number[] = [];
  void lane.send("hung", async () => { at.push(vt.t - T0); await vt.sleep(5_900); return ok; }, 60_000);
  const next = lane.send("next", async () => { at.push(vt.t - T0); return ok; }, 60_000);
  await vt.runTo(T0 + 30_000);
  assert.equal((await next).sent, true);
  // let go at 5 s; the answer at 5.9 s moves the next request to a full gap after it
  assert.deepEqual(at, [0, 5_900 + GAP]);
  assert.equal(LANE_MAX_HOLD_MS, 5_000);
  const lane2 = laneOn(vt);
  const t2 = vt.t;
  const at2: number[] = [];
  void lane2.send("dead", () => new Promise(() => undefined), 60_000);
  void lane2.send("next", async () => { at2.push(vt.t - t2); return ok; }, 60_000);
  await vt.runTo(t2 + 30_000);
  assert.deepEqual(at2, [LANE_MAX_HOLD_MS + GAP]);
});

test("one backoff: a 429 on any path stops every path, doubles while it lasts, honours Retry-After, and ends with the first success", async () => {
  const vt = new VirtualTime(T0);
  const lane = laneOn(vt);
  let calls = 0;
  const go = async (who: string, answer: { ok: boolean; status: number; headers: { get(n: string): string | null } }) => {
    const p = lane.send(who, async () => { calls++; return answer; }, 60_000);
    await vt.runTo(vt.t + 2_000);
    return p;
  };
  // two are waiting behind the one that is refused: neither is sent
  const first = lane.send("backup", async () => { calls++; await vt.sleep(100); return refusal(429); }, 60_000);
  const queued = [lane.send("viewport", async () => { calls++; return ok; }, 60_000), lane.send("viewport", async () => { calls++; return ok; }, 60_000)];
  await vt.runTo(T0 + 5_000);
  assert.equal((await first).sent, true, "the refused answer goes back to its caller");
  assert.deepEqual(await Promise.all(queued), [{ sent: false, why: "held" }, { sent: false, why: "held" }]);
  assert.equal(calls, 1);
  assert.equal(lane.heldUntil(), T0 + 100 + FAILOVER_BACKOFF_BASE_MS);
  assert.deepEqual(await go("sweep-failover", ok as never), { sent: false, why: "held" });
  assert.equal(calls, 1);
  // refused again after the wait: twice as long
  await vt.runTo(lane.heldUntil());
  let t = vt.t;
  await go("sweep-failover", refusal(429));
  assert.equal(lane.heldUntil(), t + 2 * FAILOVER_BACKOFF_BASE_MS);
  // the provider's own figure wins when it is longer
  await vt.runTo(lane.heldUntil());
  t = vt.t;
  await go("viewport", refusal(503, "600"));
  assert.equal(lane.heldUntil(), t + 600_000);
  assert.deepEqual(lane.stats().refused, { backup: 1, "sweep-failover": 1, viewport: 1 });
  assert.equal(lane.stats().refusals_in_a_row, 3);
  // one success ends it
  await vt.runTo(lane.heldUntil());
  await go("viewport", ok as never);
  assert.equal(lane.stats().refusals_in_a_row, 0);
  assert.equal(lane.stats().held_until, null);
  // refused outright: half an hour for everybody
  t = vt.t;
  await go("viewport", refusal(403));
  assert.equal(lane.heldUntil(), t + FAILOVER_REFUSED_BACKOFF_MS);
  // a bad request or a server error is that path's own business
  const other = laneOn(vt);
  void other.send("x", async () => refusal(400), 1_000);
  await vt.runTo(vt.t + 3_000);
  void other.send("x", async () => refusal(500), 1_000);
  await vt.runTo(vt.t + 3_000);
  assert.equal(other.heldUntil(), 0);
});

test("the shared wait is up to 20% longer at random, so it cannot fall in step with a 30 s timer; it is never shorter", async () => {
  for (const [r, extra] of [[0, 0], [1, LANE_JITTER]] as const) {
    const vt = new VirtualTime(T0);
    const lane = laneOn(vt, () => r);
    void lane.send("x", async () => refusal(429), 1_000);
    await vt.runTo(T0 + 1);
    assert.equal(lane.heldUntil() - T0, FAILOVER_BACKOFF_BASE_MS * (1 + extra));
  }
});

test("patience: a caller whose wait would be too long is told so and nothing is sent; a failed request is passed on and frees the lane", async () => {
  const vt = new VirtualTime(T0);
  const lane = laneOn(vt);
  void lane.send("a", async () => { await vt.sleep(300); return ok; }, 1_000);
  assert.deepEqual(await lane.send("b", async () => { throw new Error("never called"); }, 100), { sent: false, why: "busy" });
  await vt.runTo(T0 + 5_000);
  await assert.rejects(lane.send("c", async () => { throw new Error("network down"); }, 1_000), /network down/);
  assert.equal(lane.idle(vt.t + GAP), true);
  assert.equal(lane.heldUntil(), 0, "a network error is not a refusal");
  // a clock that does not move: it gives up rather than send early
  const stuck = new ProviderLane(GAP, { now: () => T0, sleep: async () => undefined });
  await stuck.send("a", async () => ok, 60_000);
  assert.deepEqual(await stuck.send("b", async () => ok, 60_000), { sent: false, why: "busy" });
});

// ── the measured break, replayed on the real failover, backup and viewport chain ──

const PLAN: PlanDisc[] = Array.from({ length: 60 }, (_, i) => ({ id: i, lat: 26 + (i % 6) * 4, lon: -120 + Math.floor(i / 6) * 6, radiusNm: 250, prior: 5 }));

test("replay, one hour: without the lane the provider refuses us again and again under half its limit; with it, never", async () => {
  const base = { start: T0, minutes: 60, plan: PLAN, countOf: () => 3 };
  for (const viewportEveryMs of [0, 60_000]) {
    for (const seed of [1, 2]) {
      const before = await replayAdsbFi({ ...base, seed, viewportEveryMs, lane: () => null });
      const after = await replayAdsbFi({ ...base, seed, viewportEveryMs, lane: (vt, random) => new ProviderLane(GAP, { now: vt.now, sleep: vt.sleep, random }) });
      assert.ok(before.refused >= 5, `the break is reproduced (${before.refused} refusals)`);
      assert.ok(before.minArrivalGapMs < 1_000);
      assert.equal(after.refused, 0);
      assert.ok(after.minArrivalGapMs >= GAP, `arrivals at least ${GAP} ms apart (${after.minArrivalGapMs})`);
      assert.ok(after.arrivals.some((a) => a.who === "backup") && after.arrivals.some((a) => a.who === "sweep"));
      if (viewportEveryMs) assert.equal(after.viewport.answered, after.viewport.asked, "every disc of every wide view is still answered");
      else assert.ok(after.arrivals.length > before.arrivals.length, "and more of the map is refreshed, because nothing is waited out");
    }
  }
});

test("replay: a provider that really refuses is asked by nobody until the shared wait is over", async () => {
  const vt = new VirtualTime(T0);
  const lane = laneOn(vt);
  const asked: number[] = [];
  const fetchImpl = (async () => { asked.push(vt.t); return { ...refusal(429, "120"), json: async () => ({}) }; }) as unknown as typeof fetch;
  const env = {} as NodeJS.ProcessEnv;
  const governor = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 100 });
  governor.noteResult("bg", 0, T0 - 1);
  const fi = FAILOVER_PROVIDERS[0];
  const sweep = createSweepFailover({ env, governor, plan: PLAN, start: false, providers: [fi], now: vt.now, publish: () => {}, airportPoints: () => [], fetchImpl, lanes: () => lane });
  const backup = createTrackedBackup({ env, now: vt.now, sleep: vt.sleep, fetchImpl, lane });
  const filler = createGapFiller({ env, now: vt.now, fetchImpl, enabled: true, lane });
  const registry = { planes: [{ reg: "N1", added_at: 1, hex: "a061d9" }] };
  const bumped: string[] = [];
  const first = sweep.tick(vt.t);
  await vt.runTo(T0 + 10);
  assert.equal((await first)?.status, 429);
  assert.equal(asked.length, 1);
  for (const at of [5_000, 60_000, 119_000]) {
    await vt.runTo(T0 + at);
    assert.equal(await sweep.tick(vt.t), null);
    assert.equal((await backup.poll(registry, vt.t)).skipped, "backoff");
    assert.deepEqual(await filler.fetchHex("a1b2c3"), []);
    await assert.rejects(fetchDiscs(planDiscs(39, 40, -76, -75), {
      providers: [fi], fetchImpl, governor: null, lanes: () => lane, sleep: vt.sleep, now: vt.now, env, backoffBump: (p) => { bumped.push(p); },
    }), /adsbfi in backoff/);
  }
  assert.equal(asked.length, 1, "nobody asked");
  assert.deepEqual(bumped, [], "and nothing was counted as a failure");
  assert.equal(backup.status(registry, vt.t).requests_total, 0);
  assert.equal(filler.stats().hex_requests, 0);
});

test("production wiring: all four paths send through the process-wide lane", () => {
  const src = (f: string) => fs.readFileSync(path.join(HERE, f), "utf8");
  assert.match(src("coverageGapFill.ts"), /deps\.lane !== undefined \? deps\.lane : \(deps\.fetchImpl \? null : providerLane\(GAPFILL_PROVIDER\)\)/);
  assert.match(src("trackedBackup.ts"), /deps\.lane !== undefined \? deps\.lane : \(deps\.fetchImpl \? null : providerLane\(TRACKED_BACKUP_PROVIDER\)\)/);
  assert.match(src("sweepFailover.ts"), /deps\.lanes \?\? \(deps\.fetchImpl \? \(\) => null : \(key: string\) => providerLane\(key\)\)/);
  assert.match(src("aircraftTiling.ts"), /lanes = deps\.fetchImpl \? \(\) => null : \(key: string\) => providerLane\(key\)/);
  assert.match(src("aircraftViewportRoute.ts"), /lanes: deps\.lanes,/);
});

// ── the order of the sweep: empty discs wait longer ──

test("the failover visits empty discs far less often than discs that hold aircraft; the adsb.lol sweep keeps its own order", () => {
  assert.ok(FAILOVER_WEIGHT_K < DISC_WEIGHT_K);
  assert.ok(FAILOVER_EMPTY_MAX_AGE_MS > MAX_DISC_AGE_MS);
  const run = (opts: { weightK?: number; emptyMaxAgeMs?: number }) => {
    const s = new SweepScheduler(Array.from({ length: 200 }, (_, id) => ({ id, lat: 0, lon: id, radiusNm: 250, prior: 1 })), { now: T0, types: [], ...opts });
    const busy = new Set([0, 1, 2, 3, 4]);
    const visits = new Map<number, number>();
    const longest = new Map<number, number>();
    const last = new Map<number, number>();
    for (let t = T0; t < T0 + 8 * 3_600_000; t += 2_224) {
      const job = s.next(t);
      assert.equal(job?.kind, "disc");
      if (job?.kind !== "disc") return { visits, longest };
      const id = job.state.disc.id;
      visits.set(id, (visits.get(id) ?? 0) + 1);
      if (last.has(id)) longest.set(id, Math.max(longest.get(id) ?? 0, t - last.get(id)!));
      last.set(id, t);
      s.markDisc(job.state, t, busy.has(id) ? 200 : 0, true);
    }
    return { visits, longest };
  };
  const sweep = run({});
  const failover = run({ weightK: FAILOVER_WEIGHT_K, emptyMaxAgeMs: FAILOVER_EMPTY_MAX_AGE_MS });
  assert.ok(failover.visits.get(0)! > 1.4 * sweep.visits.get(0)!, `a busy disc is visited more often (${sweep.visits.get(0)} -> ${failover.visits.get(0)})`);
  for (let id = 0; id < 200; id++) assert.ok((failover.longest.get(id) ?? 0) <= FAILOVER_EMPTY_MAX_AGE_MS + 10 * 60_000, "and no disc is left out");
});
