// FIRST ROWS FIRST (server/aircraftViewportFirst.ts, 2026-12-06; Law V).
//
// A view with no cached answer used to wait for every disc of its plan. With
// each provider held to its published rate that wait would be up to 8 s for a
// wide view. The route now answers with what is already held for the view (or
// with the first disc when nothing is), marks the answer partial, and lets the
// rest fill the cache in budget order.
//
// The timings below are measured in VIRTUAL time: a provider that answers in
// 400 ms, the real disc orchestrator (fetchDiscs), the real budget, the real
// fix bus and the real snapshot. No production request is made.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  FillProgress, HELD_STALE_MS, PARTIAL_RETRY_AFTER_MS, ViewportDeadlineError, answerColdViewport, heldRowsForPlan,
  partialPayload, partialTime, type ColdAnswer, type HeldAircraft,
} from "./aircraftViewportFirst";
import { DISC_SPACING_MS, fetchDiscs, planDiscs, type DiscPlan, type DiscProvider } from "./aircraftTiling";
import { budgetFromSpec, type ProviderBudget } from "./providers/aircraft/budget";
import { aircraftProvider } from "./providers/aircraft/index";
import { FAILOVER_PROVIDERS } from "./sweepFailover";
import { GlobalSnapshot, type SnapRow } from "./globalSnapshot";
import { subscribeFixes } from "./aircraftFixBus";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 6, 12, 0, 0);
/** how long the stand-in provider takes to answer (adsb.fi answered this server in 0.4 s when read on 2026-11-17) */
const LATENCY_MS = 400;
const fiDisc: DiscProvider = FAILOVER_PROVIDERS.find((p) => p.key === "adsbfi")!;
const BOX = {
  1: [39.5, 40.5, -75.5, -74.5],
  4: [36, 44, -84, -72],
  8: [25, 50, -125, -65],
} as const;

/** virtual time: sleeps resolve in time order when the driver advances the clock */
class VClock {
  t = T0;
  private q: { at: number; seq: number; fn: () => void }[] = [];
  private seq = 0;
  now = (): number => this.t;
  sleep = (ms: number): Promise<void> => new Promise<void>((resolve) => {
    this.q.push({ at: this.t + Math.max(0, ms), seq: this.seq++, fn: resolve });
  });
  /** advance until `done()`; every timer due fires in order, with the event loop drained between them */
  async run(done: () => boolean): Promise<void> {
    const drain = () => new Promise<void>((r) => setImmediate(r));
    for (let guard = 0; guard < 100_000; guard++) {
      await drain();
      if (done()) return;
      if (!this.q.length) { await drain(); if (done() || !this.q.length) return; }
      this.q.sort((a, b) => a.at - b.at || a.seq - b.seq);
      const next = this.q.shift()!;
      this.t = Math.max(this.t, next.at);
      next.fn();
    }
    throw new Error("virtual clock did not settle");
  }
}

interface Run { firstMs: number; completeMs: number; first: ColdAnswer<unknown> | null; requests: number; snapshot: GlobalSnapshot; plan: DiscPlan }

/** One cold view, end to end, as the route runs it. `mode`:
 *   "main"       no budget, the answer waits for every disc (what main does);
 *   "budget"     the provider budget, the answer still waits for every disc;
 *   "first-rows" the provider budget and the first-rows answer. */
async function coldView(discs: 1 | 4 | 8, mode: "main" | "budget" | "first-rows", seedHeld: (plan: DiscPlan, nowMs: number) => SnapRow[] = () => []): Promise<Run> {
  const clock = new VClock();
  const [lamin, lamax, lomin, lomax] = BOX[discs];
  const plan = planDiscs(lamin, lamax, lomin, lomax);
  assert.equal(plan.centers.length, discs);
  const snapshot = new GlobalSnapshot();
  const unsubscribe = subscribeFixes((b) => snapshot.ingest(b, clock.now()));
  const seeded = seedHeld(plan, clock.now());
  const budget: ProviderBudget | null = mode === "main" ? null : budgetFromSpec(aircraftProvider("adsbfi")!);
  let requests = 0;
  const fetchImpl = (async (url: string) => {
    const n = ++requests;
    await clock.sleep(LATENCY_MS);
    // five aircraft at the disc's own centre, fixes one second old
    const m = /lat\/(-?[\d.]+)\/lon\/(-?[\d.]+)/.exec(String(url))!;
    const aircraft = Array.from({ length: 5 }, (_, i) => ({
      hex: `a${n.toString(16)}${i.toString(16).padStart(4, "0")}`.slice(0, 6), lat: Number(m[1]) + i * 0.01, lon: Number(m[2]),
      alt_baro: 30000, gs: 400, track: 90, seen_pos: 1, t: "B738", flight: `TST${n}${i}`,
    }));
    return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ now: clock.now() / 1000, aircraft }) };
  }) as unknown as typeof fetch;
  const progress = new FillProgress(plan.centers.length);
  let completeMs = -1;
  let firstMs = -1;
  let first: ColdAnswer<unknown> | null = null;
  const full = fetchDiscs(plan, {
    providers: [fiDisc], fetchImpl, governor: null, budgets: () => budget, sleep: clock.sleep, now: clock.now,
    onDisc: (ok) => progress.note(ok),
  });
  void full.then(() => { completeMs = clock.now() - T0; }, () => { completeMs = clock.now() - T0; });
  const held = (): HeldAircraft[] => heldRowsForPlan([...seeded, ...snapshot.rows({})], plan, clock.now());
  if (mode === "first-rows") {
    void answerColdViewport({ full, progress, held, deadlineMs: 15_000, sleep: clock.sleep, turn: () => clock.sleep(0) })
      .then((a) => { first = a; firstMs = clock.now() - T0; });
  } else {
    // wait-for-all: the first rows a viewer sees are the finished refresh
    void full.then((data) => { first = { kind: "full", data }; firstMs = clock.now() - T0; });
  }
  await clock.run(() => completeMs >= 0 && firstMs >= 0);
  unsubscribe();
  return { firstMs, completeMs, first, requests, snapshot, plan };
}

/** a row the snapshot already holds, `ageMs` old, at a disc centre of the plan */
const heldAt = (plan: DiscPlan, nowMs: number, i: number, ageMs: number, src = "adsbfi"): SnapRow => ({
  hex: `h${i.toString(16).padStart(5, "0")}`, lat: plan.centers[i % plan.centers.length].lat + 0.02 * i, lon: plan.centers[i % plan.centers.length].lon,
  altFt: 35000, gsKt: 450, trk: 270, callsign: `HLD${i}`, type: "A320", cat: "A3", gnd: false, reg: `N${i}`, src, via: "sweep-failover",
  seenAt: nowMs - ageMs,
});

// ── the measurement the lead asked for ──

test("MEASURED (virtual time, 400 ms provider): time to first rows and to complete, for 1, 4 and 8 discs, before and after", async () => {
  const table: Record<string, { first: number; complete: number }> = {};
  for (const discs of [1, 4, 8] as const) {
    for (const mode of ["main", "budget", "first-rows"] as const) {
      const r = await coldView(discs, mode);
      table[`${discs}/${mode}`] = { first: r.firstMs, complete: r.completeMs };
      assert.equal(r.requests, discs, `${discs} discs = ${discs} requests, whatever the mode`);
    }
  }
  // main: no budget; the answer waits for every disc (disc 1 alone, then the rest 175 ms apart)
  assert.deepEqual(table["1/main"], { first: 400, complete: 400 });
  assert.deepEqual(table["4/main"], { first: 400 + 3 * DISC_SPACING_MS + 400, complete: 1325 });
  assert.deepEqual(table["8/main"], { first: 400 + 7 * DISC_SPACING_MS + 400, complete: 2025 });
  // the provider budget alone (the answer still waiting for all): inside 1 request a second, and slow to first paint
  assert.deepEqual(table["1/budget"], { first: 400, complete: 400 });
  assert.deepEqual(table["4/budget"], { first: 3736, complete: 3736 }, "turns at 0, 1,112, 2,224 and 3,336 ms, each answered 400 ms later");
  assert.deepEqual(table["8/budget"], { first: 8184, complete: 8184 }, "the eighth turn is 7,784 ms in");
  // the budget WITH first rows: nothing held for the view, so first rows are the centre disc
  assert.deepEqual(table["1/first-rows"], { first: 400, complete: 400 });
  assert.deepEqual(table["4/first-rows"], { first: 400, complete: 3736 });
  assert.deepEqual(table["8/first-rows"], { first: 400, complete: 8184 });
  // so: first paint is as fast as one disc however wide the view, and never slower than main's
  for (const discs of [1, 4, 8]) assert.ok(table[`${discs}/first-rows`].first <= table[`${discs}/main`].first);
});

test("MEASURED: when the snapshot already holds aircraft for the view, the first rows take no time at all", async () => {
  for (const discs of [1, 4, 8] as const) {
    const r = await coldView(discs, "first-rows", (plan, now) => [heldAt(plan, now, 0, 20_000), heldAt(plan, now, 1, 300_000)]);
    assert.equal(r.firstMs, 0, `${discs} discs: answered before any disc was asked`);
    assert.equal(r.first!.kind, "partial");
    const a = r.first as Extract<ColdAnswer<unknown>, { kind: "partial" }>;
    assert.equal(a.aircraft.length, 2);
    assert.equal(a.pending, discs, "every disc is still to come");
    assert.deepEqual(a.aircraft.map((x) => [x.seen_pos, x.stale]), [[20, false], [300, true]], "each row carries its age; over 2 min is flagged");
    // and the refresh still completes in the background, in the same time
    assert.equal(r.completeMs, discs === 1 ? 400 : discs === 4 ? 3736 : 8184);
  }
});

test("the first answer after nothing was held: the centre disc's rows, the rest pending; a later poll sees more", async () => {
  const r = await coldView(8, "first-rows");
  const a = r.first as Extract<ColdAnswer<unknown>, { kind: "partial" }>;
  assert.equal(a.kind, "partial");
  assert.equal(a.aircraft.length, 5, "the five aircraft of the centre disc");
  assert.equal(a.pending, 7);
  assert.equal(a.total, 8);
  assert.equal(a.discsOk, 1);
  for (const x of a.aircraft) {
    assert.equal(x.provider, "adsbfi");
    assert.equal(x.stale, false);
    assert.ok(x.seen_pos >= 1 && x.seen_pos < 2, `a fix about one second old (${x.seen_pos})`);
  }
  // the centre is asked first: the plan's first disc is the closest to the view centre
  const [lamin, lamax, lomin, lomax] = BOX[8];
  const c = { lat: (lamin + lamax) / 2, lon: (lomin + lomax) / 2 };
  const d = (p: { lat: number; lon: number }) => Math.hypot(p.lat - c.lat, (p.lon - c.lon) * Math.cos((c.lat * Math.PI) / 180));
  for (let i = 1; i < r.plan.centers.length; i++) assert.ok(d(r.plan.centers[i - 1]) <= d(r.plan.centers[i]) + 1e-9, "discs are ordered nearest the centre first");
  // once the refresh is done the snapshot holds all eight discs' rows: a poll in between sees a growing set
  assert.equal(heldRowsForPlan(r.snapshot.rows({}), r.plan, T0 + r.completeMs).length, 40);
});

// ── the decision ──

const P = (total = 3) => new FillProgress(total);
const never = new Promise<never>(() => {});
const noSleep = () => new Promise<void>(() => {});
const row = (o: Partial<HeldAircraft> = {}): HeldAircraft => ({
  icao24: "a1b2c3", callsign: "TST1", registration: "N1", lon: -75, lat: 40, altitude_m: 10000, on_ground: false,
  velocity_ms: 200, heading: 90, type: "B738", category: "A3", provider: "adsbfi", seen_pos: 5, stale: false, ...o,
});

test("decision: a refresh that has already settled is the answer; one that failed gives the held rows, or its error when nothing is held", async () => {
  const done = await answerColdViewport({ full: Promise.resolve({ ok: 1 }), held: () => [row()], progress: P(), deadlineMs: 10, sleep: noSleep });
  assert.deepEqual(done, { kind: "full", data: { ok: 1 } });
  // failed, with rows held: last-known rows, the failure stated, nothing pending
  const failed = Promise.reject(new Error("adsblol held by its daily quota | adsbfi in backoff"));
  failed.catch(() => {});
  const a = await answerColdViewport({ full: failed, held: () => [row()], progress: P(), deadlineMs: 10, sleep: noSleep });
  assert.equal(a.kind, "partial");
  if (a.kind === "partial") {
    assert.equal(a.refreshError, "adsblol held by its daily quota | adsbfi in backoff");
    assert.equal(a.pending, 0);
    assert.equal(a.aircraft.length, 1);
  }
  // failed, nothing held: the failure itself (the route's 502)
  const failed2 = Promise.reject(new Error("all providers failed"));
  failed2.catch(() => {});
  await assert.rejects(answerColdViewport({ full: failed2, held: () => [], progress: P(), deadlineMs: 10, sleep: noSleep }), /all providers failed/);
});

test("decision: rows held = answered at once without waiting; nothing held = the first disc, then whatever is held", async () => {
  let asked = 0;
  const at = await answerColdViewport({ full: never, held: () => { asked++; return [row(), row({ icao24: "ffffff" })]; }, progress: P(4), deadlineMs: 10, sleep: noSleep });
  assert.equal(at.kind, "partial");
  if (at.kind === "partial") { assert.equal(at.pending, 4); assert.equal(at.refreshError, null); }
  assert.equal(asked, 1);
  // nothing held: it waits for the first disc
  const p = P(4);
  let heldNow: HeldAircraft[] = [];
  let settled = false;
  const pending = answerColdViewport({ full: never, held: () => heldNow, progress: p, deadlineMs: 10, sleep: noSleep }).then((a) => { settled = true; return a; });
  await new Promise((r) => setImmediate(r));
  assert.equal(settled, false, "still waiting: no disc has settled");
  heldNow = [row()];
  p.note(true);
  const a = await pending;
  assert.equal(a.kind, "partial");
  if (a.kind === "partial") { assert.equal(a.aircraft.length, 1); assert.equal(a.pending, 3); assert.equal(a.discsOk, 1); }
  // an empty centre disc is an honest empty first answer, with the rest pending
  const p2 = P(2);
  const empty = answerColdViewport({ full: never, held: () => [], progress: p2, deadlineMs: 10, sleep: noSleep });
  p2.note(true);
  const e = await empty;
  assert.equal(e.kind, "partial");
  if (e.kind === "partial") { assert.equal(e.aircraft.length, 0); assert.equal(e.pending, 1); }
});

test("decision: no disc within the deadline and nothing held = a deadline error (the route's 502), never an invented answer", async () => {
  await assert.rejects(
    answerColdViewport({ full: never, held: () => [], progress: P(), deadlineMs: 25, sleep: (ms) => new Promise((r) => setTimeout(r, ms)) }),
    (e: Error) => e instanceof ViewportDeadlineError && /no first rows within 25ms/.test(e.message),
  );
});

// ── the rows and the body ──

test("held rows: only inside the plan's discs, each with its age, stale past 2 min, freshest first, in the shape the map draws", () => {
  const plan = planDiscs(...BOX[1]);
  const c = plan.centers[0];
  const snap = (o: Partial<SnapRow>): SnapRow => ({
    hex: "abc123", lat: c.lat, lon: c.lon, altFt: 35000, gsKt: 450, trk: 270, callsign: "UAL1", type: "B738", cat: "A3",
    gnd: false, reg: "N123", src: "adsbfi", via: "viewport", seenAt: T0 - 30_000, ...o,
  });
  const rows = heldRowsForPlan([
    snap({ hex: "old001", seenAt: T0 - 200_000 }),
    snap({ hex: "new001", seenAt: T0 - 5_000, src: "adsblol" }),
    snap({ hex: "far001", lat: c.lat + 5 }), // 300 nm north: outside the 50 nm disc
    snap({ hex: "gnd001", gnd: true, altFt: null, gsKt: null, trk: null, callsign: null, type: null, cat: null, reg: null, seenAt: T0 - HELD_STALE_MS }),
    snap({ hex: "", seenAt: T0 }),
  ], plan, T0);
  assert.deepEqual(rows.map((r) => r.icao24), ["new001", "gnd001", "old001"]);
  assert.deepEqual(rows[0], {
    icao24: "new001", callsign: "UAL1", registration: "N123", lon: c.lon, lat: c.lat, altitude_m: 10668, on_ground: false,
    velocity_ms: 231, heading: 270, type: "B738", category: "A3", provider: "adsblol", seen_pos: 5, stale: false,
  });
  assert.deepEqual(rows[1], {
    icao24: "gnd001", callsign: "", registration: "", lon: c.lon, lat: c.lat, altitude_m: null, on_ground: true,
    velocity_ms: null, heading: null, type: null, category: null, provider: "adsbfi", seen_pos: 120, stale: false,
  }, "exactly 2 min old is not yet stale; an unknown value stays null, never 0");
  assert.equal(rows[2].stale, true);
  assert.equal(rows[2].seen_pos, 200);
  // the row keys are the ones the map's worldwide adapter produces (client/src/lib/air/globalFeed.ts AdaptedAircraft)
  const client = fs.readFileSync(path.join(HERE, "..", "client", "src", "lib", "air", "globalFeed.ts"), "utf8");
  const iface = client.slice(client.indexOf("export interface AdaptedAircraft"), client.indexOf("export interface AdaptedPayload"));
  for (const k of Object.keys(rows[0])) assert.match(iface, new RegExp(`\\b${k}\\b`), `${k} is a field the map's renderers read`);
  assert.match(client, /STALE_ROW_MS = 2 \* 60_000|STALE_ROW_MS = 120_000/, "the same 2-minute stale rule as the client");
});

test("partial body: the envelope a finished refresh has, plus the markers; `time` can never equal a finished refresh's", () => {
  const plan = planDiscs(...BOX[4]);
  const body = partialPayload({ kind: "partial", aircraft: [row({ seen_pos: 3 }), row({ icao24: "bbbbbb", seen_pos: 250, stale: true, provider: "adsblol" })], pending: 3, total: 4, discsOk: 1, refreshError: null }, plan, T0 + 1234);
  for (const k of ["source", "kind", "time", "coverage", "coverage_note", "tiling", "count", "aircraft"]) assert.ok(k in body, `${k}: the keys the current client reads are all there`);
  assert.equal(body.partial, true);
  assert.equal(body.pending_discs, 3);
  assert.equal(body.discs_total, 4);
  assert.equal(body.held_rows, 2);
  assert.equal(body.held_fresh_rows, 1);
  assert.equal(body.oldest_row_age_s, 250);
  assert.equal(body.retry_after_ms, PARTIAL_RETRY_AFTER_MS);
  assert.equal(body.count, 2);
  assert.equal(body.kind, "raw");
  assert.equal(body.coverage, "partial");
  assert.equal(body.source, "held positions (adsbfi + adsblol)");
  assert.deepEqual(body.tiling, { discs: 1, needed: 4, cappedAt: 8, bboxCovered: false });
  assert.match(String(body.coverage_note), /2 aircraft already held for this view \(1 with a fix under 2 min old\); 3 of 4 coverage discs are still loading/);
  assert.equal(body.time, (T0 + 1234) / 1000);
  // a finished refresh's time is a whole second; a partial one never is
  assert.ok(!Number.isInteger(partialTime(T0)), "a clock on the exact second is nudged");
  assert.ok(!Number.isInteger(partialTime(T0 + 1)));
  assert.equal(String(partialTime(T0)) === String(Math.floor(T0 / 1000)), false);
  // a failed refresh: stated, nothing pending, no retry hint
  const failed = partialPayload({ kind: "partial", aircraft: [row()], pending: 0, total: 4, discsOk: 0, refreshError: "adsbfi in backoff" }, plan, T0);
  assert.equal(failed.refresh_error, "adsbfi in backoff");
  assert.equal(failed.retry_after_ms, 30_000, "a failed refresh: ask again in 30 s unless the route knows better");
  assert.equal(partialPayload({ kind: "partial", aircraft: [row()], pending: 0, total: 4, discsOk: 0, refreshError: "x" }, plan, T0, 12_000).retry_after_ms, 12_000);
  assert.equal(failed.coarse, true);
  assert.equal(body.coarse, true, "held rows are the snapshot's: marked coarse");
  // every disc answered but the refresh not yet merged and cached: still partial, still a hint, and the note says which
  const merging = partialPayload({ kind: "partial", aircraft: [row()], pending: 0, total: 4, discsOk: 4, refreshError: null }, plan, T0);
  assert.equal(merging.retry_after_ms, PARTIAL_RETRY_AFTER_MS);
  assert.match(String(merging.coverage_note), /all 4 coverage discs have answered and the finished refresh arrives on the next poll/);
  assert.match(String(failed.coverage_note), /last-known positions only: the live refresh failed \(adsbfi in backoff\)/);
});

test("route wiring: the cold path answers through answerColdViewport, never caches a partial answer, and tells caches not to keep it", () => {
  const route = fs.readFileSync(path.join(HERE, "aircraftViewportRoute.ts"), "utf8");
  const start = route.indexOf('app.get("/api/data/aircraft"');
  const handler = route.slice(start, route.indexOf("return { fetchAircraft };", start));
  assert.ok(handler.includes('await raceDeadline(coldViewportAnswer(key, lamin, lamax, lomin, lomax, tiled), ROUTE_DEADLINE_MS, "aircraft");'), "the cold path keeps its hard deadline");
  // the guard sits where it sat before this change: well inside the window routeGuards.test.ts reads (4,200 characters from the handler's start)
  assert.ok(handler.indexOf("raceDeadline(") < 3_800, `raceDeadline( is ${handler.indexOf("raceDeadline(")} characters into the handler`);
  const cold = route.slice(route.indexOf("async function coldViewportAnswer("), start);
  assert.ok(cold.includes("const answer = await answerColdViewport({"));
  assert.ok(cold.includes("held: () => heldRowsForPlan(heldRows({ lamin, lamax, lomin, lomax }), plan, Date.now()),"));
  assert.ok(route.includes("const heldRows = deps.heldRows ?? ((bbox: BBox): SnapRow[] => aircraftLiveLookup()?.inBbox(bbox) ?? []);"), "production reads the worldwide snapshot");
  // the refresh is cached when it lands even though nobody waited for it
  assert.ok(cold.includes("full.then((d) => { setAircraftCache(key, d); noteViewportServed(); }).catch(() => {});"));
  const partialBranch = handler.slice(handler.indexOf('if (answer.kind === "partial")'), handler.indexOf("const data = answer.data;"));
  assert.ok(partialBranch.includes('res.set("Cache-Control", "no-store")'));
  assert.ok(partialBranch.includes("partialPayload(answer, plan, Date.now(), retryMs)"));
  // a client is told how long to wait before asking again, on a partial answer and on a 502
  assert.ok(partialBranch.includes('res.set("Retry-After", String(Math.max(1, Math.ceil(retryMs / 1000))));'));
  const failBranch = handler.slice(handler.indexOf("} catch (e: any) {", handler.indexOf("const data = answer.data;")));
  assert.ok(failBranch.includes('res.set("Retry-After", String(retryS));'));
  assert.ok(failBranch.includes("retry_after_s: retryS"));
  assert.ok(failBranch.includes('res.status(502)'), "a 502 is still the answer when there is no cached entry and no held row");
  assert.doesNotMatch(partialBranch, /setAircraftCache/, "a partial answer never becomes the cached answer");
  // the warm path (a cache hit) is as it was
  assert.ok(handler.includes("if (refresh) refreshAircraftInBackground(key, lamin, lamax, lomin, lomax, tiled);"));
  // each refresh reports its discs as they land
  assert.ok(route.includes("onDisc: (ok) => progress?.note(ok),"));
  const tiling = fs.readFileSync(path.join(HERE, "aircraftTiling.ts"), "utf8");
  assert.ok(tiling.includes("onDisc?.(first != null);"));
  // the map page is not edited by this change: the server answer is drawn by the client as it is
  assert.ok(!fs.readFileSync(path.join(HERE, "routes.ts"), "utf8").includes("answerColdViewport"), "the route's logic is all in aircraftViewportRoute.ts");
});

// ── the 2026-12-04 outage, exactly ──
//
// 16:30-18:00Z: GET /api/data/aircraft answered 502 972 times to one browser
// asking every 2 s ("aircraft feed unavailable: adsblol held by its daily
// quota | airplaneslive in backoff | adsbfi in backoff") while the worldwide
// snapshot kept answering 200 with the very aircraft that were asked for.

import { UpstreamGovernor } from "./adsbGovernor";
import { outageRetryAfterS } from "./aircraftViewportFirst";

const CHAIN: DiscProvider[] = [
  { key: "adsblol", label: "adsb.lol (ADS-B, community)", arr: "ac", url: (la, lo, r) => `https://api.adsb.lol/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}` },
  FAILOVER_PROVIDERS.find((p) => p.key === "airplaneslive")!,
  FAILOVER_PROVIDERS.find((p) => p.key === "adsbfi")!,
];
/** adsb.lol as production has it: 500 a day, kept for the watched planes */
function quotaHeldGovernor(): UpstreamGovernor {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const h: Record<string, string> = { "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" };
  g.noteQuota({ get: (n: string) => h[n] ?? null }, Date.now(), 200);
  return g;
}
/** the 12-04 refresh: adsb.lol quota-held, both other providers in backoff. It can ask nobody. */
function refresh1204(plan: DiscPlan, progress: FillProgress, sent: string[]) {
  return fetchDiscs(plan, {
    providers: CHAIN, governor: quotaHeldGovernor(), env: {} as NodeJS.ProcessEnv, budgets: () => null,
    backoffActive: (k) => k === "airplaneslive" || k === "adsbfi",
    fetchImpl: (async (u: string) => { sent.push(String(u)); throw new Error("no request may be sent in this shape"); }) as unknown as typeof fetch,
    sleep: async () => {}, onDisc: (ok) => progress.note(ok),
  });
}

test("REGRESSION 2026-12-04: quota-held + both others in backoff + a fresh snapshot + a cold view = 200 with the snapshot's rows, not a 502", async () => {
  const now = Date.now();
  for (const discs of [1, 4, 8] as const) {
    const plan = planDiscs(...BOX[discs]);
    const progress = new FillProgress(plan.centers.length);
    const sent: string[] = [];
    // the worldwide snapshot holds this footprint's aircraft, fresh (the world sweep kept running that day)
    const rows: SnapRow[] = plan.centers.flatMap((c, i) => [0, 1, 2].map((j) => ({
      hex: `c${i}${j}000`.slice(0, 6).padEnd(6, "0"), lat: c.lat + j * 0.05, lon: c.lon, altFt: 34000, gsKt: 440, trk: 80, callsign: `SNP${i}${j}`,
      type: "B738", cat: "A3", gnd: false, reg: null, src: "adsbfi", via: "sweep-failover", seenAt: now - 15_000 - j * 1000,
    })));
    const full = refresh1204(plan, progress, sent);
    full.catch(() => {}); // the route attaches its own handler
    const answer = await answerColdViewport({
      full, progress, deadlineMs: 15_000, sleep: () => new Promise<void>(() => {}),
      held: () => heldRowsForPlan(rows, plan, now),
    });
    assert.equal(sent.length, 0, "nobody could be asked");
    assert.equal(answer.kind, "partial", `${discs} discs: held rows, not an error`);
    if (answer.kind !== "partial") continue;
    assert.equal(answer.aircraft.length, rows.length, "every snapshot row of the footprint");
    assert.equal(answer.refreshError, "adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff", "the day's own message, now a field of a 200");
    assert.equal(answer.pending, 0, "nothing is pretended to be loading");
    for (const a of answer.aircraft) { assert.equal(a.stale, false); assert.ok(a.seen_pos >= 15 && a.seen_pos < 18); }
    const body = partialPayload(answer, plan, now, outageRetryAfterS([20_000, 400_000]) * 1000);
    assert.equal(body.partial, true);
    assert.equal(body.coarse, true);
    assert.equal(body.count, rows.length);
    assert.equal(body.refresh_error, answer.refreshError);
    assert.equal(body.retry_after_ms, 20_000, "ask again when the first backoff ends, not in 2 s");
    assert.match(String(body.coverage_note), /last-known positions only: the live refresh failed/);
  }
});

test("REGRESSION 2026-12-04: the same shape with NOTHING held for the footprint is still the honest 502 (the refresh's own error)", async () => {
  const plan = planDiscs(...BOX[4]);
  const progress = new FillProgress(plan.centers.length);
  const sent: string[] = [];
  const full = refresh1204(plan, progress, sent);
  full.catch(() => {});
  await assert.rejects(
    answerColdViewport({ full, progress, deadlineMs: 15_000, sleep: () => new Promise<void>(() => {}), held: () => [] }),
    /adsblol held by its daily quota \| airplaneslive in backoff \| adsbfi in backoff/,
  );
  assert.equal(sent.length, 0);
  // rows held for ANOTHER region do not count: the footprint filter keeps the answer honest
  const far: SnapRow = { hex: "ffff01", lat: -33.9, lon: 151.2, altFt: 30000, gsKt: 400, trk: 0, callsign: "QFA1", type: "A388", cat: "A5", gnd: false, reg: null, src: "adsbfi", via: "sweep-failover", seenAt: Date.now() - 5_000 };
  assert.deepEqual(heldRowsForPlan([far], plan, Date.now()), []);
});

test("retry hint through an outage: until the first backoff ends, between 5 s and 60 s; 30 s when only a quota is in the way", () => {
  assert.equal(outageRetryAfterS([20_000, 400_000]), 20);
  assert.equal(outageRetryAfterS([1_200]), 5, "never under 5 s: the 12-04 browser asked every 2 s");
  assert.equal(outageRetryAfterS([900_000]), 60, "never over a minute: the map must find out when the feed is back");
  assert.equal(outageRetryAfterS([-5_000, 0]), 30, "no backoff running (a daily quota): 30 s");
  assert.equal(outageRetryAfterS([]), 30);
  assert.equal(outageRetryAfterS([Number.NaN, 7_400]), 8);
});
