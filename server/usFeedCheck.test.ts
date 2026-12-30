// The hidden US feed measurement (usFeedCheck.ts): off by default, four rounds then nothing, counts only,
// last in every line, and inside each provider's limits. Made-up addresses only.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { UpstreamGovernor } from "./adsbGovernor";
import { MonthQuota, type FailoverDiscProvider } from "./flyItalyFeed";
import { ADSB_FI } from "./providers/aircraft/adsbfi";
import { FLYITALY_ADSB } from "./providers/aircraft/flyitalyadsb";
import { ProviderBudget } from "./providers/aircraft/budget";
import { ProviderLane } from "./providers/aircraft/lane";
import { AREAS, CHECK_CALLER, EXPIRES_MS, LOOKS, LOL_LOOKS, SLOTS, STEP_MS, addLook, checkOffReason, createFeedCheck, dueSlot, newArea, readAnswer, startUsFeedCheck, type CheckState } from "./usFeedCheck";

const env = (o: Record<string, string> = {}): NodeJS.ProcessEnv => ({ US_FEED_CHECK: "on", FLYITALYADSB_API_KEY: "made-up", ...o }) as NodeJS.ProcessEnv;
const DAY = 86_400_000, T8 = Date.parse("2027-01-05T13:06:00Z"); // 8:06 AM in New York
const at = (h: number, day = 0) => T8 + (h - 8) * 3_600_000 + day * DAY;
const tmp = () => path.join(fs.mkdtempSync(path.join(os.tmpdir(), "feedcheck-")), "feed_check", "us.json");

/** a clock that only moves when somebody sleeps */
function rig(o: { file?: string; t?: number; env?: NodeJS.ProcessEnv; answer?: (host: string, url: string, n: number) => { status?: number; body?: unknown; headers?: Record<string, string> }; remaining?: number; month?: MonthQuota } = {}) {
  let t = o.t ?? T8, n = 0;
  const now = () => t, sleep = async (ms: number) => { t += ms; };
  const urls: Array<{ host: string; at: number; url: string; headers: Record<string, string> }> = [], lines: string[] = [];
  const fetchImpl = (async (url: string, init: { headers: Record<string, string> }) => {
    const host = new URL(url).host;
    urls.push({ host, at: t, url, headers: init.headers });
    const a = o.answer?.(host, url, n++) ?? {};
    return new Response(JSON.stringify(a.body ?? { ac: [] }), { status: a.status ?? 200, headers: a.headers });
  }) as unknown as typeof fetch;
  const gov = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const left = o.remaining ?? 480;
  gov.noteQuota({ get: (k) => (({ "x-ratelimit-limit": "500, 500;w=86400", "x-ratelimit-remaining": String(left), "x-ratelimit-reset": String(11 * 3600) }) as Record<string, string>)[k] ?? null }, t, 200);
  const fly: FailoverDiscProvider = { key: "flyitalyadsb", label: "x", arr: "ac", url: (a, b, r) => FLYITALY_ADSB.endpoints.disc!(a, b, r), headers: { "X-Api-Key": "made-up" }, month: o.month ?? new MonthQuota() };
  const fiBudget = new ProviderBudget(ADSB_FI.tiers[0].ceilings), flyBudget = new ProviderBudget(FLYITALY_ADSB.tiers[0].ceilings);
  const fiLane = new ProviderLane(1050, { now, sleep: async () => {}, random: () => 0 });
  const file = o.file ?? tmp();
  const make = () => createFeedCheck({ env: o.env ?? env(), now, sleep, fetchImpl, file, log: (l) => lines.push(l), fly, flyBudget, fiBudget, fiLane: { heldUntil: () => fiLane.heldUntil(), send: async (_c, f) => ({ sent: true, res: await f() }) }, governor: gov });
  return { check: make(), make, urls, lines, file, fiBudget, flyBudget, gov, set: (v: number) => { t = v; }, now };
}
const count = (r: ReturnType<typeof rig>, host: string) => r.urls.filter((u) => u.host === host).length;
const FLY = "api.flyitalyadsb.com", FI = "opendata.adsb.fi", LOL = "api.adsb.lol";

test("off by default: no timer, no file, no request", async () => {
  for (const e of [{}, { US_FEED_CHECK: "" }, { US_FEED_CHECK: "0" }, { US_FEED_CHECK: "1" }, { US_FEED_CHECK: "off" }]) {
    assert.ok(checkOffReason({ FLYITALYADSB_API_KEY: "x", ...e } as NodeJS.ProcessEnv), JSON.stringify(e));
    assert.equal(startUsFeedCheck({ env: { FLYITALYADSB_API_KEY: "x", ...e } as NodeJS.ProcessEnv }), null);
  }
  const r = rig({ env: { FLYITALYADSB_API_KEY: "x" } as NodeJS.ProcessEnv });
  assert.equal(await r.check.tick(), "off");
  assert.equal(r.urls.length, 0);
  assert.equal(fs.existsSync(r.file), false);
  // on, but adsb.fi may not be used, or there is nothing to compare it with
  assert.match(checkOffReason(env({ BILLING_ENABLED: "true" }))!, /non-commercial/);
  assert.match(checkOffReason(env({ AIRCRAFT_MODE: "commercial" }))!, /non-commercial/);
  assert.match(checkOffReason({ US_FEED_CHECK: "on" } as NodeJS.ProcessEnv)!, /key/);
  assert.equal(checkOffReason(env()), null);
});

test("four rounds, each once, then nothing more is asked, whatever restarts", async () => {
  const r = rig();
  r.set(at(7)); assert.equal(await r.check.tick(), "waiting");
  assert.equal(r.urls.length, 0);
  for (const [i, h] of SLOTS.entries()) {
    r.set(at(h));
    assert.equal(await r.check.tick(), "ran", `${h}:00`);
    assert.equal(count(r, FLY), 60 * (i + 1));
    r.set(at(h) + 20 * 60_000);
    // the same hour again, also after a restart
    assert.ok(["waiting", "finished"].includes(await r.make().tick()));
    assert.equal(count(r, FLY), 60 * (i + 1));
  }
  const total = r.urls.length;
  for (let d = 0; d < 6; d++) for (const h of SLOTS) { r.set(at(h, d + 1)); assert.equal(await r.make().tick(), "finished"); }
  assert.equal(r.urls.length, total);
  const kept = JSON.parse(fs.readFileSync(r.file, "utf8")) as CheckState;
  assert.equal(kept.rounds.length, 4);
  assert.equal(kept.finished, "all four rounds are over");
});

test("inside every limit: 240 to FlyItalyADSB in all, at most 10 a minute to any feed, few to adsb.lol", async () => {
  const r = rig();
  for (const h of SLOTS) { r.set(at(h)); await r.check.tick(); }
  assert.deepEqual([count(r, FLY), count(r, FI), count(r, LOL)], [240, 240, 80]);
  for (const host of [FLY, FI, LOL]) {
    const t = r.urls.filter((u) => u.host === host).map((u) => u.at);
    for (const a of t) assert.ok(t.filter((b) => b >= a && b < a + 60_000).length <= Math.ceil(60_000 / STEP_MS), host);
  }
  assert.ok(Math.ceil(60_000 / STEP_MS) + 12 <= 27, "with the live site's own 12 a minute it stays under 90% of the free plan's 30");
  // each took its turn from the budgets the live site uses
  assert.equal(r.fiBudget.stats(r.now()).granted[CHECK_CALLER], 240);
  assert.equal(r.flyBudget.stats(r.now()).granted[CHECK_CALLER], 240);
  // the key goes to its own host only
  for (const u of r.urls) assert.equal("X-Api-Key" in u.headers, u.host === FLY);
});

test("adsb.lol's 500 a day: three rounds fit beside the watched planes, and it is not asked once the day is short", async () => {
  // what the site plans to spend: watched planes 40% of 500, the privacy registry one each 15 minutes
  const planned = 500 * 0.4 + 96, perUtcDay = 3 * LOL_LOOKS.length * AREAS.length; // 23:00 in New York is the next UTC day
  assert.ok(planned + perUtcDay <= 500 * 0.8, `${planned} + ${perUtcDay}`);
  const short = rig({ remaining: 180 }); // 11 h to go: 0.8 x 500 x 11/24 = 183 stay with the others
  await short.check.tick();
  assert.equal(count(short, LOL), 0);
  assert.equal(count(short, FLY), 60, "the comparison of the two main feeds goes on");
  assert.equal(short.check.state().rounds[0].skipped.lol_kept_for_others, 20);
  // its answers are read: the daily quota's own 429 stops it for everybody
  const spent = rig({ answer: (h) => (h === LOL ? { status: 429, headers: { "x-envoy-ratelimited": "true" } } : {}) });
  await spent.check.tick();
  assert.equal(count(spent, LOL), 1);
  assert.ok(spent.gov.quotaBlocked(spent.now()));
});

test("last in line: a viewer who arrives goes first, and without a turn nobody is asked", async () => {
  const b = new ProviderBudget(ADSB_FI.tiers[0].ceilings);
  let t = T8;
  const order: string[] = [];
  b.reserve(t, "someone", 0);
  const sleep = (ms: number) => new Promise<void>((res) => setTimeout(() => { t = Math.max(t, t + ms); res(); }, ms / 100));
  const mine = b.acquire(CHECK_CALLER, 60_000, sleep, () => t, { rank: 4, asked: t }).then(() => order.push("check"));
  const view = b.acquire("viewport", 60_000, sleep, () => t, { rank: 1, asked: t }).then(() => order.push("view"));
  await Promise.all([mine, view]);
  assert.deepEqual(order, ["view", "check"]);
  const r = rig();
  const none = createFeedCheck({ env: env(), now: r.now, sleep: async (ms) => { r.set(r.now() + ms); }, file: tmp(), log: () => {}, fetchImpl: (() => { throw new Error("asked"); }) as never, fiBudget: { acquire: async () => false }, fiLane: { heldUntil: () => 0, send: async () => ({ sent: false, why: "busy" }) as never }, governor: r.gov });
  assert.equal(await none.tick(), "ran");
  assert.equal(none.state().rounds[0].skipped.turn, LOOKS * AREAS.length);
});

test("a feed that refuses is left alone at once; the round is tried once more, another day, and never again", async () => {
  for (const bad of [FLY, FI]) {
    const r = rig({ answer: (h) => (h === bad ? { status: 429 } : {}) });
    await r.check.tick();
    assert.equal(count(r, bad), 1);
    assert.ok(count(r, bad === FLY ? FI : FLY) <= 1, "the other is not asked for nothing");
    r.set(T8 + 20 * 60_000); assert.equal(await r.check.tick(), "waiting");
    r.set(at(8, 1)); assert.equal(await r.check.tick(), "ran");
    r.set(at(8, 2)); assert.equal(await r.check.tick(), "waiting");
    assert.equal(count(r, bad), 2);
  }
  // one lost answer is not a refusal
  const r = rig({ answer: (h, _u, n) => (h === FLY && n < 4 ? { status: 500 } : {}) });
  await r.check.tick();
  assert.equal(count(r, FLY), 60);
  assert.equal(r.check.state().slots[8].done, true);
  // the month nearly used, by the provider's own count
  const full = rig({ answer: (h) => (h === FLY ? { headers: { "x-fia-used-month": "271000", "x-fia-quota-month": "300000" } } : {}) });
  await full.check.tick();
  assert.equal(count(full, FLY), 1);
});

test("it ends by itself after a few days even when rounds are missing, and a damaged file asks nothing", async () => {
  const r = rig();
  await r.check.tick();
  r.set(T8 + EXPIRES_MS + 60_000);
  assert.equal(await r.make().tick(), "finished");
  assert.equal(count(r, FLY), 60);
  const file = tmp();
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, "{broken");
  const d = rig({ file });
  assert.equal(await d.check.tick(), "finished");
  assert.equal(d.urls.length, 0);
});

test("the hours are New York's, in winter and summer", () => {
  const s: CheckState = { v: 1, first_at: null, slots: {}, rounds: [], finished: null };
  assert.equal(dueSlot(s, Date.parse("2027-01-05T13:06:00Z")), 8);
  assert.equal(dueSlot(s, Date.parse("2027-07-05T12:06:00Z")), 8);
  assert.equal(dueSlot(s, Date.parse("2027-01-06T04:30:00Z")), 23);
  for (const no of ["2027-01-05T13:04:59Z", "2027-01-05T13:45:00Z", "2027-01-05T14:10:00Z"]) assert.equal(dueSlot(s, Date.parse(no)), null, no);
});

const row = (i: number, o: Record<string, unknown> = {}) => ({ hex: `00000${i}`, lat: 35.3, lon: -80.94, alt_baro: 9000, seen_pos: 2, t: "B738", r: `TEST${i}`, flight: `TST${i}`, ...o });
test("the counts: who had which plane, jets, low and on the ground, ages and the lowest height", () => {
  const a = AREAS[0], res = newArea(a);
  const F = readAnswer({ ac: [row(1), row(2, { t: "GLF6", alt_baro: 1500, lat: 35.23 }), row(3, { alt_baro: "ground", lat: 35.215 }), row(4, { seen_pos: 90 }), row(5, { hex: "~00005" }), row(6, { lat: undefined }), row(7, { lat: 40 })] }, a)!;
  const A = readAnswer({ aircraft: [row(1, { seen_pos: 0.4 }), row(2, { t: undefined, alt_baro: 1300, lat: 35.23, seen_pos: 20 }), row(8)] }, a)!;
  assert.deepEqual([F.size, A.size], [3, 3], "old positions, made-up addresses, no position and far planes are left out");
  addLook(res, a, { F, A });
  assert.deepEqual(res.looks, { FA: 1 });
  assert.deepEqual(res.seen.FA, { all: { FA: 2, F: 1, A: 1 }, jets: { FA: 1 }, low: { FA: 1 }, ground: { F: 1 } });
  assert.deepEqual(res.age, { F: [0, 3, 0, 0, 0], A: [1, 1, 0, 1, 0] });
  assert.deepEqual(res.lowest, { F: { KCLT: 752 }, A: { KCLT: 552 } });
  addLook(res, a, { F, A, L: readAnswer({ ac: [row(1)] }, a)! });
  assert.equal(res.seen.FAL!.all!.FAL, 1);
  // crossing the edge is not a difference: 97 nm out in one feed only is not counted
  const edge = newArea(a);
  addLook(edge, a, { F: readAnswer({ ac: [row(1, { lat: a.lat + 97 / 60, lon: a.lon })] }, a)!, A: new Map() });
  assert.deepEqual(edge.seen.FA, {});
  assert.equal(readAnswer({ error: "x" }, a), null);
});

test("counts only: no address, registration, callsign, type or position in the file, the log or an error", async () => {
  const r = rig({ answer: (h, _u, n) => (n % 7 === 6 ? { status: 500, body: { ac: [row(1)] } } : { body: { ac: [row(1), row(2, { t: "GLF6" }), row(3, { hex: "abc123" })] } }) });
  await r.check.tick();
  const said = r.lines.join("\n") + fs.readFileSync(r.file, "utf8");
  assert.ok(r.lines.length >= AREAS.length + 2);
  assert.doesNotMatch(said, /00000\d|abc123|TEST\d|TST\d|B738|GLF6|35\.3|80\.94|made-up|https?:/);
  // and it is tied to nothing on the map: no fix bus, no archive writer, no snapshot, no bot
  const src = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "usFeedCheck.ts"), "utf8");
  assert.doesNotMatch(src, /from "\.\/(aircraftFixBus|globalSnapshot|globalAircraft|bot|billing|auth)"|archiveAircraft|publishFixes|app\.(get|post)/);
});
