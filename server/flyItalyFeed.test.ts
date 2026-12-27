// FlyItalyADSB for Europe and the Middle East (2026-12-27): off without its
// key, its own region with one, its limits held, its rows never sold.
// No live answer has been seen (no key exists yet): the answers here follow
// the example in the provider's own documentation (docs/adsbx-v2).
// Run: npx tsx --test server/flyItalyFeed.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import {
  FLYITALY_GAP_MS, FLYITALY_KEY_ENV, MonthQuota, flyItalyConfigured, flyItalyDiscProvider, inFlyItalyRegion,
} from "./flyItalyFeed";
import {
  FAILOVER_ORIGIN, FAILOVER_PROVIDERS, FAILOVER_REGION_HANDOVER_MS, FAILOVER_REGION_RULE, FAILOVER_RULE, createSweepFailover, failoverOffReason,
  failoverProviders, type FailoverStepResult,
} from "./sweepFailover";
import { haversineNm, worldPlan, type PlanDisc } from "./globalDiscPlan";
import { UpstreamGovernor } from "./adsbGovernor";
import { GLOBAL_HONESTY, FLYITALY_HONESTY, registerGlobalAircraftRoutes } from "./globalAircraft";
import { NON_COMMERCIAL_AIRCRAFT_PROVIDERS } from "./providerCompliance";
import { FLYITALY_ADSB } from "./providers/aircraft/flyitalyadsb";
import { budgetFromSpec, providerBudgetStats } from "./providers/aircraft/budget";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import type { FixBatch } from "./aircraftFixBus";

const T0 = Date.UTC(2026, 11, 28, 12, 0, 0);
const KEY = "test-key-not-real";
const env = (o: Record<string, string> = {}) => o as NodeJS.ProcessEnv;
const KEYED = env({ [FLYITALY_KEY_ENV]: KEY });
const HOST = "https://api.flyitalyadsb.com/";

const PLAN: PlanDisc[] = [
  { id: 0, lat: 40, lon: -74, radiusNm: 250, prior: 9 },   // New York
  { id: 1, lat: 51, lon: 0, radiusNm: 250, prior: 5 },     // London
  { id: 2, lat: 25, lon: 55, radiusNm: 250, prior: 4 },    // Dubai
  { id: 3, lat: -33, lon: 151, radiusNm: 250, prior: 1 },  // Sydney
];
/** the documentation's own example answer, `n` aircraft */
const flyBody = (n: number, at: number) => ({
  ac: Array.from({ length: n }, (_, i) => ({
    hex: `3460${i.toString(16).padStart(2, "0")}`, type: "adsb_icao", flight: "IBE06CZ ", r: "EC-NAZ", t: "A20N",
    alt_baro: 30625, gs: 154.0, track: 349.0, lat: 51.612255, lon: 0.727882 + i * 0.01, dst: 21.442, dir: 295.4, seen_pos: 1,
  })),
  msg: "No error", now: at, total: n, ctime: at, ptime: 32,
});
const fiBody = (n: number, at: number) => ({
  now: at / 1000, aircraft: Array.from({ length: n }, (_, i) => ({ hex: `a${i.toString(16).padStart(5, "0")}`, lat: 40, lon: -74, alt_baro: 30000, gs: 400, seen_pos: 1 })),
});
const res = (body: unknown, status = 200, h: Record<string, string> = {}) =>
  ({ ok: status < 300, status, headers: { get: (k: string) => h[k.toLowerCase()] ?? null }, json: async () => body }) as unknown as Response;

function watchedOnlyGovernor(): UpstreamGovernor {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  g.noteQuota({ get: (n: string) => ({ "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" } as Record<string, string>)[n] ?? null }, T0 - 1, 200);
  return g;
}

interface Call { url: string; headers: Record<string, string>; at: number }
function harness(o: { env?: NodeJS.ProcessEnv; plan?: PlanDisc[]; answer?: (url: string, at: number) => Response; shared?: boolean } = {}) {
  let clock = T0;
  const calls: Call[] = [];
  const batches: FixBatch[] = [];
  const budgets = new Map([["flyitalyadsb", budgetFromSpec(FLYITALY_ADSB)!]]);
  const f = createSweepFailover({
    env: o.env ?? KEYED, governor: watchedOnlyGovernor(), plan: o.plan ?? PLAN, start: false, now: () => clock,
    publish: (b) => { batches.push(b); }, airportPoints: () => [],
    ...(o.shared ? { budgets: (k: string) => budgets.get(k) ?? null } : {}),
    fetchImpl: (async (u: unknown, init?: { headers?: Record<string, string> }) => {
      calls.push({ url: String(u), headers: { ...(init?.headers ?? {}) }, at: clock });
      if (o.answer) return o.answer(String(u), clock);
      return String(u).startsWith(HOST) ? res(flyBody(2, clock)) : String(u).includes("adsb.fi") ? res(fiBody(3, clock)) : res({ now: clock, ac: [] });
    }) as unknown as typeof fetch,
  });
  /** run the loop body over `ms`, one look every `step` */
  const run = async (ms: number, step = 500): Promise<FailoverStepResult[]> => {
    const out: FailoverStepResult[] = [];
    const end = clock + ms;
    const orig = console.error; console.error = () => {};
    try {
      for (; clock < end; clock += step) for (let r = await f.tick(clock); r; r = await f.tick(clock)) out.push(r);
    } finally { console.error = orig; }
    return out;
  };
  const fly = () => calls.filter((c) => c.url.startsWith(HOST));
  const others = () => calls.filter((c) => !c.url.startsWith(HOST));
  return { f, calls, batches, run, fly, others, now: () => clock };
}
const inRegionUrl = (u: string) => {
  const m = /lat\/(-?[\d.]+)\/lon\/(-?[\d.]+)/.exec(u) ?? /point\/(-?[\d.]+)\/(-?[\d.]+)/.exec(u)!;
  return inFlyItalyRegion(Number(m[1]), Number(m[2]));
};

// ── off without a key ──

test("no key: the failover names exactly the two providers it named before, and nothing is said about a third", async () => {
  for (const e of [env(), env({ [FLYITALY_KEY_ENV]: "" }), env({ [FLYITALY_KEY_ENV]: "   " })]) {
    assert.equal(flyItalyConfigured(e), false);
    assert.equal(flyItalyDiscProvider(e), null);
    assert.equal(failoverProviders(e), FAILOVER_PROVIDERS);
    const h = harness({ env: e });
    await h.run(30_000);
    assert.equal(h.fly().length, 0);
    assert.ok(h.calls.some((c) => inRegionUrl(c.url)), "Europe is still asked of the other two");
    assert.ok(h.calls.every((c) => Object.keys(c.headers).join() === "User-Agent"), "and with the headers it always sent");
    const s = h.f.status(h.now());
    assert.deepEqual(s.providers.map((p) => p.key), ["adsbfi", "airplaneslive"]);
    assert.ok(s.providers.every((p) => !("region" in p)));
    assert.equal(s.rule, FAILOVER_RULE);
  }
});

test("a key a header cannot carry is refused before any request, and the log line does not quote it", () => {
  const said: string[] = [];
  const orig = console.error; console.error = (...a: unknown[]) => { said.push(a.join(" ")); };
  try { assert.equal(flyItalyConfigured(env({ [FLYITALY_KEY_ENV]: "abc\nsecretpart" })), false); } finally { console.error = orig; }
  assert.equal(said.length, 1);
  assert.match(said[0], /FLYITALYADSB_API_KEY is set but/);
  assert.doesNotMatch(said[0], /secretpart|abc/);
});

// ── the region ──

test("region: the plan discs of Europe, Iceland and the Middle East, and they really cover those places", () => {
  const mine = worldPlan().filter((d) => inFlyItalyRegion(d.lat, d.lon));
  assert.ok(mine.length >= 50 && mine.length <= 75, `${mine.length} discs`);
  // at 12 a minute one pass of the whole region fits inside the snapshot's 10 min age limit
  assert.ok((mine.length * FLYITALY_GAP_MS) / 60_000 < 7);
  const covered = (lat: number, lon: number) => mine.some((d) => haversineNm(d.lat, d.lon, lat, lon) <= d.radiusNm);
  for (const [name, lat, lon] of [["London", 51.5, -0.1], ["Dublin", 53.4, -6.3], ["Lisbon", 38.8, -9.1], ["Rome", 41.9, 12.5], ["Athens", 37.9, 23.9],
    ["Oslo", 60.2, 11.1], ["Helsinki", 60.3, 25], ["Istanbul", 41.3, 28.7], ["Tel Aviv", 32, 34.9], ["Larnaca", 34.9, 33.6], ["Riyadh", 24.9, 46.7], ["Dubai", 25.3, 55.4], ["Doha", 25.3, 51.6]] as const) {
    assert.ok(covered(lat, lon), name);
  }
  for (const [name, lat, lon] of [["New York", 40.7, -74], ["Delhi", 28.6, 77.2], ["Lagos", 6.5, 3.4], ["Tokyo", 35.7, 139.7], ["Sydney", -33.9, 151.2]] as const) {
    assert.equal(inFlyItalyRegion(lat, lon), false, name);
  }
  assert.ok(mine.every((d) => d.radiusNm <= FLYITALY_ADSB.maxRadiusNm!), "every disc is inside the free plan's radius");
});

test("with a key: its discs go to it alone, the rest of the plan to the others, and each row says who served it", async () => {
  const h = harness();
  await h.run(60_000);
  assert.ok(h.fly().length >= 2 && h.others().length >= 2);
  assert.ok(h.fly().every((c) => inRegionUrl(c.url)), "asked only for its own region");
  assert.ok(h.others().every((c) => !inRegionUrl(c.url)), "and nobody else is asked for it");
  assert.equal(h.fly()[0].url, "https://api.flyitalyadsb.com/api/aircraft/v2/lat/51.000/lon/0.000/dist/250");
  const b = h.batches.find((x) => x.provider === "flyitalyadsb")!;
  assert.equal(b.origin, FAILOVER_ORIGIN);
  assert.equal(b.aircraft.length, 2);
  assert.ok(b.aircraft.every((a) => a.provider === "flyitalyadsb"));
  assert.equal(b.aircraft[0].icao24, "346000");
  assert.equal(b.upstreamNowMs, T0, "its clock is already in milliseconds");
  const s = h.f.status(h.now());
  assert.deepEqual(s.providers.map((p) => p.key), ["adsbfi", "airplaneslive", "flyitalyadsb"]);
  assert.deepEqual(s.providers[2].region, { discs: 2, asked_now: true, month: { used: null, quota: null, held_until: null } });
  assert.equal(s.rule, FAILOVER_RULE + FAILOVER_REGION_RULE);
});

test("the key goes to FlyItalyADSB only, in its header, and appears in no URL and no status", async () => {
  const h = harness({ answer: (u) => (u.startsWith(HOST) ? res({ msg: "bad key", code: "key-missing" }, 401) : res(fiBody(1, T0))) });
  await h.run(20_000);
  assert.ok(h.fly().length > 0);
  assert.ok(h.fly().every((c) => c.headers["X-Api-Key"] === KEY));
  assert.ok(h.others().every((c) => !("X-Api-Key" in c.headers)));
  assert.ok(h.calls.every((c) => !c.url.includes(KEY)));
  assert.ok(!JSON.stringify(h.f.status(h.now())).includes(KEY));
  assert.ok(!JSON.stringify(aircraftProvidersHealth(T0, KEYED)).includes(KEY));
});

// ── when it cannot be asked ──

test("a refused key: it waits half an hour and the other two take its region back at once", async () => {
  const h = harness({ answer: (u, at) => (u.startsWith(HOST) ? res({ msg: "invalid key" }, 401) : u.includes("adsb.fi") ? res(fiBody(1, at)) : res({ now: at, ac: [] })) });
  await h.run(60_000);
  assert.equal(h.fly().length, 1, "asked once, then left alone");
  assert.ok(h.others().some((c) => inRegionUrl(c.url)), "Europe does not go dark");
  const p = h.f.status(h.now()).providers[2];
  assert.equal(p.region!.asked_now, false);
  assert.equal(p.last_error, "flyitalyadsb 401");
  assert.ok(p.backoff_s > 28 * 60);
});

test("one busy answer (503) does not hand the region over; a lasting failure does", async () => {
  let busy = 1;
  const once = harness({ answer: (u, at) => (u.startsWith(HOST) ? (busy-- > 0 ? res({ code: "busy" }, 503) : res(flyBody(1, at))) : res(fiBody(1, at))) });
  await once.run(90_000);
  assert.ok(once.others().every((c) => !inRegionUrl(c.url)));
  assert.ok(once.fly().length > 2, "asked again after its 30 s");
  const down = harness({ answer: (u, at) => (u.startsWith(HOST) ? res(null, 503) : res(fiBody(1, at))) });
  await down.run(10 * 60_000);
  assert.ok(down.others().some((c) => inRegionUrl(c.url)), "a backoff of two minutes or more is a handover");
  assert.equal(FAILOVER_REGION_HANDOVER_MS, 120_000);
});

// ── the limits ──

test("limits: at most 12 a minute, and never more than 1/31 of 90% of the month in any 24 h (a day replayed)", async () => {
  const h = harness({ shared: true, plan: PLAN.slice(1, 3), answer: (u, at) => (u.startsWith(HOST) ? res(flyBody(0, at)) : res(fiBody(0, at))) });
  await h.run(26 * 3_600_000, 2_500);
  const at = h.fly().map((c) => c.at);
  const most = (windowMs: number) => { let best = 0; for (let i = 0, j = 0; i < at.length; i++) { while (at[i] - at[j] >= windowMs) j++; best = Math.max(best, i - j + 1); } return best; };
  assert.ok(most(60_000) <= 12, `${most(60_000)} in a minute`);
  assert.ok(most(86_400_000) <= 8_709, `${most(86_400_000)} in a day`);
  assert.ok(most(86_400_000) > 8_000, "and close to it when somebody watches all day");
  assert.ok(8_709 * 31 < 300_000 * 0.91, "31 such days fit the free plan's 300,000 a month");
  assert.ok(h.others().some((c) => inRegionUrl(c.url)), "with the day's share used, the other two carry the region");
});

test("month: the provider's own count is read off its answers and it is left alone at 90% until the 1st, 00:00 UTC", async () => {
  const q = new MonthQuota();
  const h = (used: string, quota = "300000") => ({ get: (k: string) => ({ "x-fia-used-month": used, "x-fia-quota-month": quota } as Record<string, string>)[k.toLowerCase()] ?? null });
  q.note(h("269999"), T0);
  assert.equal(q.heldUntil(T0), 0);
  q.note(h("270000"), T0);
  const first = Date.UTC(2027, 0, 1);
  assert.equal(q.heldUntil(T0), first, "December's hold ends on 1 January");
  assert.deepEqual(q.state(T0), { used: 270_000, quota: 300_000, held_until: first });
  assert.equal(q.heldUntil(first), 0);
  assert.deepEqual(q.state(first), { used: null, quota: 300_000, held_until: null });
  // an answer without the headers, or with junk in them, changes nothing
  q.note({ get: () => null }, first); q.note(h("many", "lots"), first); q.note(undefined, first);
  assert.deepEqual(q.state(first), { used: null, quota: 300_000, held_until: null });

  const f = harness({ answer: (u, at) => (u.startsWith(HOST) ? res(flyBody(1, at), 200, { "x-fia-used-month": "295000", "x-fia-quota-month": "300000" }) : res(fiBody(1, at))) });
  await f.run(60_000);
  assert.equal(f.fly().length, 1, "the first answer said the month is nearly used");
  assert.equal(f.batches.filter((b) => b.provider === "flyitalyadsb").length, 1, "and its aircraft are still shown");
  assert.ok(f.others().some((c) => inRegionUrl(c.url)));
  assert.deepEqual(f.f.status(f.now()).providers[2].region, { discs: 2, asked_now: false, month: { used: 295_000, quota: 300_000, held_until: first } });
});

// ── the licence ──

test("billing or commercial mode: only FlyItalyADSB is asked, and without its key the failover is off as before", async () => {
  for (const mode of [{ BILLING_ENABLED: "true" }, { STRIPE_SECRET_KEY: "dummy" }, { AIRCRAFT_MODE: "commercial" }] as Record<string, string>[]) {
    assert.match(String(failoverOffReason(env(mode))), /adsb\.fi and airplanes\.live are non-commercial/);
    const e = env({ ...mode, [FLYITALY_KEY_ENV]: KEY });
    assert.equal(failoverOffReason(e), null);
    const h = harness({ env: e });
    await h.run(60_000);
    assert.ok(h.fly().length > 2, JSON.stringify(mode));
    assert.deepEqual(h.others(), [], `no request to a non-commercial provider (${JSON.stringify(mode)})`);
    assert.ok(h.fly().every((c) => inRegionUrl(c.url)), "and it is not asked for the rest of the world instead");
    assert.deepEqual(h.f.status(h.now()).providers.map((p) => p.key), ["flyitalyadsb"]);
  }
  assert.ok(!NON_COMMERCIAL_AIRCRAFT_PROVIDERS.includes("flyitalyadsb"));
  assert.equal(failoverOffReason(env({ SWEEP_FAILOVER_ENABLED: "0", [FLYITALY_KEY_ENV]: KEY })), "SWEEP_FAILOVER_ENABLED=0", "the ops switch still turns all of it off");
});

test("health: with the key it is named as asked, never as uncleared; its budget has a row only then", () => {
  const off = aircraftProvidersHealth(T0, env()).disabled.find((d) => d.key === "flyitalyadsb")!;
  assert.deepEqual([off.legacy_path_active, off.asked_now], [false, false]);
  for (const e of [KEYED, env({ [FLYITALY_KEY_ENV]: KEY, BILLING_ENABLED: "true" })]) {
    const h = aircraftProvidersHealth(T0, e);
    const on = h.disabled.find((d) => d.key === "flyitalyadsb")!;
    assert.deepEqual([on.legacy_path_active, on.asked_now, on.not_asked_reason], [true, true, null]);
    assert.ok(!h.legacy_uncleared.includes("flyitalyadsb"));
  }
  assert.ok(!("flyitalyadsb" in providerBudgetStats(T0, env())));
  assert.equal(providerBudgetStats(T0, KEYED).flyitalyadsb.windows.month_share.ceiling, 8_709);
});

// ── the worldwide endpoint and the archive /api/v1 sells from ──

test("its aircraft reach the live map and never the shared archive, even with the bulk log on", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "flyitaly-"));
  const app = express();
  const e = env({ GLOBAL_SWEEP_ENABLED: "0", GLOBAL_SWEEP_ARCHIVE: "1", [FLYITALY_KEY_ENV]: KEY });
  const h = registerGlobalAircraftRoutes(app, { env: e, baseDir: dir, readFree: () => 100 * 1_073_741_824, fetchImpl: (async () => res({}, 503)) as unknown as typeof fetch });
  const server = app.listen(0);
  try {
    const at = Date.now();
    const row = (hex: string, provider: string) => ({ icao24: hex, lat: 51.5, lon: 0.1, altitude_m: 9000, velocity_ms: 200, heading: 90, on_ground: false, provider, seen_pos: 1 });
    const send = (hex: string, provider: string) => h.onBatch({
      provider, origin: FAILOVER_ORIGIN, aircraft: [row(hex, provider)] as unknown as FixBatch["aircraft"], fetchedAt: at, upstreamNowMs: at,
    });
    send("346001", "flyitalyadsb");
    send("a00001", "adsbfi");
    const port = (server.address() as { port: number }).port;
    const d = await (await fetch(`http://127.0.0.1:${port}/api/data/aircraft/global`)).json();
    const src = d.fields.indexOf("src");
    assert.deepEqual(d.rows.map((r: unknown[]) => [r[0], r[src]]).sort(), [["346001", "flyitalyadsb"], ["a00001", "adsbfi"]]);
    const meta = d.coverage.sources.find((s: { key: string }) => s.key === "flyitalyadsb");
    assert.deepEqual([meta.license, meta.commercial_ok, meta.active, meta.rows], ["CC BY-SA 4.0", true, true, 1]);
    assert.equal(d.honesty, GLOBAL_HONESTY + FLYITALY_HONESTY);
    assert.equal(d.coverage.archive.fixes_skipped_licence_total, 1);
    assert.equal(d.coverage.archive.lines_archived_total, 1, "the other provider's fix was written");
    const files = (fs.readdirSync(dir, { recursive: true }) as string[]).map((f) => path.join(dir, f)).filter((f) => fs.statSync(f).isFile());
    const text = files.map((f) => fs.readFileSync(f, "utf8")).join("\n");
    assert.match(text, /a00001/i);
    assert.doesNotMatch(text, /346001/i, "nothing of FlyItalyADSB's is on disk for /api/v1 to sell");
    // lawful=1 stays the adsb.lol-only subset
    const lawful = await (await fetch(`http://127.0.0.1:${port}/api/data/aircraft/global?lawful=1`)).json();
    assert.equal(lawful.count, 0);
  } finally {
    h.stop(); server.close(); fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("the worldwide endpoint without a key says nothing new", async () => {
  const app = express();
  const h = registerGlobalAircraftRoutes(app, { env: env({ GLOBAL_SWEEP_ENABLED: "0" }), fetchImpl: (async () => res({}, 503)) as unknown as typeof fetch });
  const server = app.listen(0);
  try {
    const body = await (await fetch(`http://127.0.0.1:${(server.address() as { port: number }).port}/api/data/aircraft/global`)).text();
    const d = JSON.parse(body);
    assert.deepEqual(d.coverage.sources.map((s: { key: string }) => s.key), ["adsblol", "airplaneslive", "adsbfi", "opensky"]);
    assert.equal(d.honesty, GLOBAL_HONESTY);
    assert.ok(!("fixes_skipped_licence_total" in d.coverage.archive));
    assert.doesNotMatch(body.replace(JSON.stringify(d.coverage.licence), ""), /flyitaly/i);
  } finally { h.stop(); server.close(); }
});
