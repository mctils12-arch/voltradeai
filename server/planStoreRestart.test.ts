// Filed plans survive a restart with their times (2026-12-28).
// Run: npx tsx --test server/planStoreRestart.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { startPlanHistoryPersistence, PLAN_STORE_SNAPSHOT } from "./flightPlans";
import { lookupFiledPlan } from "./aircraftFindFiled";
import { SwimPlanStore, routePointsOf, SWIM_PLAN_TTL_MS, type SwimFlightMessage } from "./swimSfdps";

const MIN = 60_000;
const msg = (o: Partial<SwimFlightMessage>): SwimFlightMessage => ({
  gufi: "g1", callsign: "UPS300", departure: "KSDF", arrival: "MMMY", cruiseAltFt: 36000, routeText: "KSDF.TOC.MMMY",
  routePoints: [{ lat: 38.17, lon: -85.73, name: "KSDF" }, { lat: 32.5, lon: -93.1, altFt: 36000, name: "TOC" }, { lat: 25.77, lon: -100.1 }],
  routeKind: "expanded", messageType: "FH", isAmendment: false, isCancellation: false, isCompleted: false, timestamp: 0,
  departureTime: 0, arrivalTime: 0, arrivalTimeActual: false, position: null, flightStatus: "ACTIVE", ...o,
});
/** what the feed sends for a plane in the air: no times, no route */
const track = (o: Partial<SwimFlightMessage> = {}) => msg({ messageType: "TH", cruiseAltFt: null, routeText: null, routePoints: [], departureTime: null, arrivalTime: null, ...o });
const trip = <T>(v: T): T => JSON.parse(JSON.stringify(v));

test("a plane in the air at a restart keeps its times, route and tail number, and the plan goes on as the same plan", () => {
  const now = Date.now(), dep = now - 40 * MIN, eta = now + 80 * MIN;
  const a = new SwimPlanStore();
  a.upsert(msg({ departureTime: dep, arrivalTime: eta, registration: "N305UP" }), now - 60 * MIN);
  a.upsert(track(), now - MIN);
  const amended: string[] = [];
  const b = new SwimPlanStore({ onAmended: (_p, d) => { amended.push(d); } });
  assert.equal(b.restorePlans(trip(a.exportPlans()), now), 1);
  assert.deepEqual(b.lookup("UPS300", now), a.lookup("UPS300", now), "the same plan, its own update time included");
  assert.equal(b.plansFor("N305UP", now).length, 1, "found by tail number");
  b.upsert(track(), now + MIN);
  const p = b.lookup("UPS300", now + MIN)!;
  assert.deepEqual([p.departureTime, p.arrivalTime, p.firstSeen, p.updatedAt], [dep, eta, now - 60 * MIN, now + MIN]);
  assert.deepEqual(routePointsOf(p).map((x) => x.name ?? null), ["KSDF", "TOC", null]);
  assert.deepEqual(amended, [], "a restart is not an amendment");
  b.upsert(track({ isCompleted: true }), now + 2 * MIN);
  assert.equal(b.size + b.registrationCount, 0, "and it ends as usual");
});

test("a saved plan ages and expires by its own last message; one already heard again wins; the size cap keeps the newest", () => {
  const now = Date.now();
  const a = new SwimPlanStore();
  for (const [i, age] of [[1, SWIM_PLAN_TTL_MS + MIN], [2, 50 * MIN], [3, 5 * MIN]]) a.upsert(msg({ gufi: `g${i}`, callsign: `UAL${i}` }), now - age);
  const rows = trip(a.exportPlans());
  const b = new SwimPlanStore();
  b.upsert(msg({ gufi: "g3", callsign: "UAL3", arrival: "KDEN" }), now);
  assert.equal(b.restorePlans(rows, now), 1, "one expired, one already heard");
  assert.equal(b.lookup("UAL1", now), null);
  assert.equal(b.lookup("UAL3", now)!.arrival, "KDEN");
  assert.equal(b.lookup("UAL2", now + SWIM_PLAN_TTL_MS - 40 * MIN), null, "six hours from its last message, not from the restart");
  assert.ok(b.lookup("UAL3", now + SWIM_PLAN_TTL_MS - 40 * MIN));
  const small = new SwimPlanStore({ max: 1 });
  small.restorePlans(rows.reverse(), now);
  assert.ok(small.lookup("UAL3", now));
  assert.equal(small.size, 1);
});

test("eviction still starts at the oldest plan when some were heard before the saved ones came back", () => {
  const now = Date.now();
  const a = new SwimPlanStore(), b = new SwimPlanStore();
  a.upsert(msg({ gufi: "old", callsign: "UAL1" }), now - 300 * MIN);
  b.upsert(msg({ gufi: "new", callsign: "UAL2" }), now);
  b.restorePlans(trip(a.exportPlans()), now);
  b.evict(now + 70 * MIN);
  assert.equal(b.lookup("UAL1", now), null);
  assert.equal(b.size, 1);
});

test("rows that do not hold together are left out, and a broken route costs only the route", () => {
  const now = Date.now();
  const ok = { key: "gufi:x", callsign: "UAL9", departure: "KORD", arrival: "KDEN", firstSeen: now - MIN, updatedAt: now - MIN, amendments: 0 };
  const s = new SwimPlanStore();
  assert.equal(s.restorePlans("no", now), 0);
  assert.equal(s.restorePlans([null, 7, {}, { ...ok, key: 5 }, { ...ok, updatedAt: now + 9 * MIN }, { ...ok, firstSeen: now }, { ...ok, amendments: -1 }], now), 0);
  assert.equal(s.restorePlans([{ ...ok, route: "AAAA", routeNames: "A|B", routeKind: "nonsense", arrivalTime: "soon", arrival: 12 }], now), 1);
  const p = s.lookup("UAL9", now)!;
  assert.deepEqual([p.route.length, p.routeNames, p.routeKind, p.arrivalTime, p.arrival], [0, "", undefined, undefined, null]);
});

test("the file: written on a stop signal and at the interval, read at the next start, without listed private aircraft", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vt-plans-"));
  const now = Date.now();
  const listed = (cs: string | null) => cs === "N843S" || cs === "N1LIST";
  try {
    const a = new SwimPlanStore();
    const stopA = startPlanHistoryPersistence(a, dir, 3600_000, listed);
    a.upsert(msg({ arrivalTime: now + 60 * MIN }), now);
    a.upsert(msg({ gufi: "g2", callsign: "N843S" }), now);
    a.upsert(msg({ gufi: "g3", callsign: "XYZ1", registration: "N1LIST" }), now);
    const mine = process.listeners("SIGTERM").at(-1) as () => void;
    mine(); // what the stop signal calls
    stopA();
    assert.ok(!process.listeners("SIGTERM").includes(mine), "the listener goes with the store");
    const file = fs.readdirSync(dir).find((f) => f.includes(PLAN_STORE_SNAPSHOT))!;
    assert.doesNotMatch(fs.readFileSync(path.join(dir, file), "utf8"), /N843S|XYZ1|N1LIST/);
    const b = new SwimPlanStore();
    const stopB = startPlanHistoryPersistence(b, dir, 20, listed);
    assert.equal(b.size, 1);
    assert.equal(lookupFiledPlan(b, () => false, "UPS300", null, now) && b.lookup("UPS300", now)!.arrivalTime, now + 60 * MIN);
    b.upsert(msg({ gufi: "g4", callsign: "DAL4" }), now);
    for (let i = 0; i < 100 && !/DAL4/.test(fs.readFileSync(path.join(dir, file), "utf8")); i++) await new Promise((r) => setTimeout(r, 20));
    stopB();
    assert.match(fs.readFileSync(path.join(dir, file), "utf8"), /DAL4/);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("a full day's worth of plans is saved and read back quickly", () => {
  const now = Date.now(), a = new SwimPlanStore();
  const routePoints = Array.from({ length: 45 }, (_, i) => ({ lat: 25 + i / 3, lon: -120 + i, name: `FIX${i}` }));
  for (let i = 0; i < 8000; i++) a.upsert(msg({ gufi: `g${i}`, callsign: `UAL${i}`, routePoints }), now);
  const t0 = performance.now(), text = JSON.stringify(a.exportPlans()), t1 = performance.now();
  const b = new SwimPlanStore(), n = b.restorePlans(JSON.parse(text), now), t2 = performance.now();
  console.log(`8000 plans: ${(text.length / 1e6).toFixed(1)} MB, write ${(t1 - t0).toFixed(0)} ms, read ${(t2 - t1).toFixed(0)} ms`);
  assert.equal(n, 8000);
  assert.ok(text.length < 16e6 && t1 - t0 < 3000 && t2 - t1 < 3000);
});
