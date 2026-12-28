// The filed route of an aircraft with no signal (server/filedRoute.ts) and the
// plan picker it shares with Find (server/aircraftFindFiled.ts).
// Run: npx tsx --test server/filedRoute.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { AddressInfo } from "node:net";
import express from "express";
import { SwimPlanStore, handleSfdpsPayload, lightFlight, parseSfdpsMessages, cleanRegistration, type SwimFlightMessage } from "./swimSfdps";
import { FILED_ARRIVAL_GRACE_MS, FILED_PROPOSED_GRACE_MS, filedPhase, filedPlanFromSwim, pickFiledPlan } from "./aircraftFindFiled";
import { FILED_NOT_LIVE, filedRoute, registerFiledRoute } from "./filedRoute";
import { haversineNm } from "../shared/flightPlanGeometry";

const T0 = Date.UTC(2026, 11, 27, 18, 0);
const MIN = 60_000;
const msg = (o: Partial<SwimFlightMessage> = {}): SwimFlightMessage => ({
  gufi: "g-1", callsign: "N843S", departure: "KCLT", arrival: "KTEB", cruiseAltFt: 41000,
  routeText: "KCLT.KILNS3.AUDII..GVE.J75.MXE..KTEB", routePoints: [], messageType: "FH",
  isAmendment: false, isCancellation: false, isCompleted: false, timestamp: T0 - MIN,
  departureTime: T0 + 30 * MIN, arrivalTime: T0 + 125 * MIN, arrivalTimeActual: false, position: null, flightStatus: "PROPOSED", ...o,
});
const store = (...ms: Partial<SwimFlightMessage>[]) => {
  const s = new SwimPlanStore();
  ms.forEach((m, i) => s.upsert(msg({ gufi: `g-${i}`, ...m }), T0 - MIN + i));
  return s;
};
const open = () => false;
const deps = (s: SwimPlanStore, isLadd: (h: string | null, c: string) => boolean = open) => ({ store: () => s, isLadd, now: () => T0 });

test("the filed route: whole, airport to airport, with the FAA's times, and never a position", () => {
  const r = filedRoute("N843S", "ab8c8e", deps(store({})));
  assert.equal(r.source, "FILED_FAA");
  assert.equal(r.origin?.icao, "KCLT");
  assert.equal(r.destination?.icao, "KTEB");
  assert.ok(r.points.length >= 2);
  assert.ok(haversineNm(r.points[0], r.origin!) < 3, "starts at the departure airport");
  assert.ok(haversineNm(r.points[r.points.length - 1], r.destination!) < 3, "ends at the destination");
  assert.ok(!r.points.some((p) => /present position/i.test(p.name || "")), "nothing is anchored on the aircraft");
  assert.deepEqual(r.deviation, { state: "UNKNOWN", crossTrackNm: null, since: null });
  assert.deepEqual(r.filed, {
    callsign: "N843S", departureMs: T0 + 30 * MIN, arrivalMs: T0 + 125 * MIN, arrivalActual: false,
    status: "PROPOSED", phase: "upcoming", updatedMs: T0 - MIN,
  });
  assert.ok(r.honesty.startsWith(FILED_NOT_LIVE));
});

test("no plan on file: NONE and nothing to draw, never a predicted route", () => {
  const r = filedRoute("N999ZZ", null, deps(store({})));
  assert.equal(r.source, "NONE");
  assert.deepEqual(r.points, []);
  assert.equal(r.filed, null);
  assert.match(r.honesty, /no US flight plan for N999ZZ is held/);
  const src = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "filedRoute.ts"), "utf8");
  assert.doesNotMatch(src, /routeDbCandidate|historyCandidate|resolveFlightPlan|fetch\(/);
});

test("an airport that cannot be placed: the times are kept, no line is drawn", () => {
  const r = filedRoute("N843S", null, { ...deps(store({ arrival: "ZZZZ", routeText: null })) });
  assert.equal(r.source, "NONE");
  assert.deepEqual(r.points, []);
  assert.equal(r.filed?.arrivalMs, T0 + 125 * MIN);
});

test("which plan: under way first, then the next to leave, then the last that ended", () => {
  const s = store(
    { departure: "KTEB", arrival: "KCLT", departureTime: T0 + 300 * MIN, arrivalTime: T0 + 400 * MIN },
    { departure: "KCLT", arrival: "KTEB", departureTime: T0 - 30 * MIN, arrivalTime: T0 + 60 * MIN, flightStatus: "ACTIVE" },
    { departure: "KPBI", arrival: "KCLT", departureTime: T0 - 300 * MIN, arrivalTime: T0 - 200 * MIN, flightStatus: "ACTIVE" },
  );
  assert.equal(filedRoute("N843S", null, deps(s)).destination?.icao, "KTEB", "the flight under way, not the last message");
  assert.equal(pickFiledPlan(s.plansFor("N843S", T0).filter((p) => p.arrival !== "KTEB"), T0)?.departure, "KTEB", "then the next to leave");
  assert.equal(pickFiledPlan([], T0), null);
  // the Find answer names the same flight
  assert.equal((filedPlanFromSwim(() => s, open, () => T0)("N843S", null) as { arrival: string }).arrival, "KTEB");
});

test("phases come from the filed times and status, with grace at both ends", () => {
  const p = (o: object) => ({ departureTime: T0 - 60 * MIN, arrivalTime: T0 + 60 * MIN, arrivalTimeActual: false, flightStatus: "ACTIVE", ...o });
  assert.equal(filedPhase(p({}), T0), "underway");
  assert.equal(filedPhase(p({ arrivalTime: T0 - 10 * MIN }), T0), "underway", "a little late is not over");
  assert.equal(filedPhase(p({ arrivalTime: T0 - FILED_ARRIVAL_GRACE_MS - 1 }), T0), "past");
  assert.equal(filedPhase(p({ arrivalTime: T0 - MIN, arrivalTimeActual: true }), T0), "landed");
  assert.equal(filedPhase(p({ flightStatus: "PROPOSED" }), T0), "upcoming", "still only proposed: it has not left");
  assert.equal(filedPhase(p({ flightStatus: "PROPOSED", departureTime: T0 - FILED_PROPOSED_GRACE_MS - 1 }), T0), "past");
  assert.equal(filedPhase(p({ departureTime: null }), T0), "undated");
});

test("cancelled plans are never offered", () => {
  assert.equal(filedRoute("N843S", null, deps(store({ flightStatus: "CANCELLED" }))).source, "NONE");
  assert.equal(filedRoute("N843S", null, deps(store({ flightStatus: "DROPPED" }))).source, "FILED_FAA", "radar updates stopping is the no-signal case itself");
});

// ── by tail number ──────────────────────────────────────────────────────────
const XML = (attrs: string, src = "FH") => `<ns5:MessageCollection xmlns:ns5="x"><message><flight source="${src}" timestamp="2026-12-27T17:59:00Z">
<aircraftDescription wakeTurbulence="M" ${attrs}/><flightIdentification aircraftIdentification="EJA786"/>
<departure departurePoint="KCLT"><runwayPositionAndTime><runwayTime><estimated time="2026-12-27T18:30:00Z"/></runwayTime></runwayPositionAndTime></departure>
<arrival arrivalPoint="KTEB"><runwayPositionAndTime><runwayTime><estimated time="2026-12-27T20:05:00Z"/></runwayTime></runwayPositionAndTime></arrival>
<agreed><route nasRouteText="KCLT..GVE..KTEB"/></agreed><flightStatus fdpsFlightStatus="PROPOSED"/><gufi>us.fdps.1</gufi></flight></message></ns5:MessageCollection>`;

test("a flight filed under an operator's number is found by the tail the FAA message names", () => {
  assert.equal(parseSfdpsMessages(XML('registration="N786QS"'))[0].registration, "N786QS");
  const s = new SwimPlanStore();
  handleSfdpsPayload(XML('registration="N786QS"'), s, T0);
  assert.equal(s.registrationCount, 1);
  const r = filedRoute("N786QS", null, deps(s));
  assert.equal(r.filed?.callsign, "EJA786");
  assert.equal(r.destination?.icao, "KTEB");
  assert.equal(filedRoute("EJA786", null, deps(s)).destination?.icao, "KTEB", "and still by its flight number");
});

test("tail numbers: kept through messages that name none, dash or no dash, dropped with the plan", () => {
  const s = store({ callsign: "EZY12", registration: "GEZTL" });
  s.upsert(msg({ gufi: "g-0", callsign: "EZY12", routeText: null, cruiseAltFt: null }), T0);
  assert.equal(s.plansFor("G-EZTL", T0).length, 1);
  assert.equal(cleanRegistration("g-eztl"), "GEZTL");
  s.upsert(msg({ gufi: "g-0", callsign: "EZY12", isCancellation: true }), T0);
  assert.equal(s.registrationCount, 0);
  assert.deepEqual(s.plansFor("GEZTL", T0), []);
});

test("the light path reads the tail too, and a message with none stays unchanged", () => {
  const chunk = '<flight source="HZ"><aircraftDescription equipmentQualifier="L" registration="N786QS"/><flightIdentification aircraftIdentification="EJA786"/></flight>';
  assert.equal(lightFlight(chunk, null)?.registration, "N786QS");
  assert.equal("registration" in lightFlight('<flight source="HZ"><flightIdentification aircraftIdentification="EJA786"/></flight>', null)!, false);
});

test("LADD: withheld by the query, by the address, and by the flight number or tail the plan itself names", () => {
  const s = store({ callsign: "EJA786", registration: "N786QS" });
  for (const hit of ["N786QS", "EJA786"]) {
    for (const ask of ["N786QS", "EJA786"]) {
      const r = filedRoute(ask, null, deps(s, (_h, c) => c === hit));
      assert.equal(r.source, "NONE", `${ask} with ${hit} on the list`);
      assert.equal(r.privacy, "LADD");
      assert.equal(r.filed, null);
      assert.doesNotMatch(JSON.stringify(r), /KCLT|KTEB/, "no airport leaks");
      assert.equal(filedPlanFromSwim(() => s, (_h, c) => c === hit, () => T0)(ask, null), "ladd");
    }
  }
  assert.equal(filedRoute("N786QS", "aa9999", deps(s, (h) => h === "aa9999")).privacy, "LADD");
});

test("the route on a real Express app: answers, refuses malformed input, never cached, wired in routes.ts", async () => {
  const app = express();
  registerFiledRoute(app, deps(store({})));
  const srv = app.listen(0);
  try {
    const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}/api/data/aircraft/filed`;
    const ok = await fetch(`${base}/n843s?hex=AB8C8E`);
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get("cache-control"), "no-store");
    assert.equal(((await ok.json()) as { filed: { callsign: string } }).filed.callsign, "N843S");
    assert.equal((await fetch(`${base}/%3Cscript%3E`)).status, 400);
    assert.equal((await fetch(`${base}/N843S?hex=zz`)).status, 400);
  } finally { srv.close(); }
  const src = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "routes.ts"), "utf8");
  assert.match(src, /registerFiledRoute\(app, \{\s*store: \(\) => getFlightPlanContext\(\)\.swim, isLadd: \(h, c\) => laddRegistry\(\)\.isLadd\(h, c\)/);
});
