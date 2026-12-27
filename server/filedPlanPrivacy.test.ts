// Whose filed plans may be shown until the FAA's own private-aircraft list is in
// place, and that the plan texts do not present the feed's data as the FAA's.
// Run: npx tsx --test server/filedPlanPrivacy.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SwimPlanStore, type SwimFlightMessage } from "./swimSfdps";
import { filedPlanFromSwim, lookupFiledPlan } from "./aircraftFindFiled";
import { filedRoute } from "./filedRoute";
import { SCHEDULED_AIRLINES, holdUnlistedPlan, isScheduledAirlineFlight, planHold, PLAN_HELD_NOTE } from "./filedPlanPrivacy";

const here = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 27, 18, 0), MIN = 60_000;
const store = (...ms: Partial<SwimFlightMessage>[]) => {
  const s = new SwimPlanStore();
  ms.forEach((m, i) => s.upsert({
    gufi: `g-${i}`, callsign: "N12345", departure: "KCLT", arrival: "KTEB", cruiseAltFt: 41000,
    routeText: "KCLT.KILNS3.AUDII..GVE.J75.MXE..KTEB", routePoints: [], messageType: "FH",
    isAmendment: false, isCancellation: false, isCompleted: false, timestamp: T0 - MIN,
    departureTime: T0 + 30 * MIN, arrivalTime: T0 + 125 * MIN, arrivalTimeActual: false, position: null, flightStatus: "PROPOSED", ...m,
  }, T0 - MIN + i));
  return s;
};
const open = () => false;
const noList = planHold(() => false), list = planHold(() => true);

test("a scheduled airline's flight number is told from a tail, a charter and a fractional operator", () => {
  for (const cs of ["AAL123", "UAL57", "KLM628", "ABX3135", "SKW12AB", " dal338 "]) assert.equal(isScheduledAirlineFlight(cs), true, cs);
  for (const cs of ["N843S", "N12345", "EJA786", "LXJ420", "EJM188", "VJT555", "JSX5122", "RCH142", "AAL", "AAL12345", "CGABC", "", null]) assert.equal(isScheduledAirlineFlight(cs), false, String(cs));
  // on-demand operators may be on the FAA's list: never in the table
  for (const code of ["EJA", "LXJ", "EJM", "VJT", "XOJ", "WUP", "TWY", "JRE", "GAJ", "JSX"]) assert.equal(SCHEDULED_AIRLINES.has(code), false, code);
  for (const code of SCHEDULED_AIRLINES) assert.match(code, /^[A-Z]{3}$/);
});

test("without the list only airline flights are shown; with it the list decides", () => {
  assert.equal(noList("N12345"), true);
  assert.equal(noList("EJA786"), true);
  assert.equal(noList(null), true);
  assert.equal(noList("AAL123"), false);
  assert.equal(list("N12345"), false);
  // this server has no list in place: the shipped rule holds private flights back
  assert.equal(holdUnlistedPlan("N12345"), true);
  assert.equal(holdUnlistedPlan("AAL123"), false);
});

test("a private flight's plan is held back, and the answer is the same whether or not one is on file", () => {
  const withPlan = store({}), empty = store();
  for (const s of [withPlan, empty]) {
    assert.equal(lookupFiledPlan(s, open, "N12345", null, T0, noList), "held");
    const r = filedRoute("N12345", null, { store: () => s, isLadd: open, hold: noList, now: () => T0 });
    assert.equal(r.source, "NONE");
    assert.deepEqual(r.points, []);
    assert.equal(r.filed, null);
    assert.ok(r.honesty.includes(PLAN_HELD_NOTE));
    assert.equal(r.privacy, undefined, "the owner is not said to have asked for anything");
  }
  assert.deepEqual(
    filedRoute("N12345", null, { store: () => withPlan, isLadd: open, hold: noList, now: () => T0 }),
    filedRoute("N12345", null, { store: () => empty, isLadd: open, hold: noList, now: () => T0 }));
  // the list is in place: the plan is shown, and a listed aircraft still is not
  assert.equal((lookupFiledPlan(withPlan, open, "N12345", null, T0, list) as { callsign: string }).callsign, "N12345");
  assert.equal(lookupFiledPlan(withPlan, (_h, c) => c === "N12345", "N12345", null, T0, list), "ladd");
});

test("a tail number finds its airline flight; a tail whose plan is under a charter number does not show it", () => {
  const s = store({ callsign: "ASA396", registration: "N280AK" }, { callsign: "EJA786", registration: "N777QS" });
  assert.equal((lookupFiledPlan(s, open, "N280AK", null, T0, noList) as { callsign: string }).callsign, "ASA396");
  assert.equal(lookupFiledPlan(s, open, "N777QS", null, T0, noList), "held");
  assert.equal(lookupFiledPlan(s, open, "AAL999", null, T0, noList), null, "an airline flight with nothing on file is just that");
  assert.equal(filedPlanFromSwim(() => s, open, () => T0, noList)("N777QS", null), "held");
});

test("every place that serves a filed plan asks the rule", () => {
  const src = (f: string) => fs.readFileSync(path.join(here, f), "utf8");
  assert.match(src("routes.ts"), /Date\.now, holdUnlistedPlan\)/);
  assert.match(src("routes.ts"), /hold: holdUnlistedPlan, cifp:/);
  assert.match(src("flightPlans.ts"), /holdPlan: holdUnlistedPlan,/);
  assert.match(src("flightPlanHistory.ts"), /ctx\.holdPlan\?\.\(cs\)/);
  assert.match(src("procedures.ts"), /isLadd\(null, cs\) \|\| !!holdFor\(req, holdUnlistedPlan\)\?\.\(cs\)/);
});

test("a filed route's texts do not present the data as the FAA's (Service Access Agreement, Using our Services)", () => {
  const s = store({ callsign: "AAL123" });
  const r = filedRoute("AAL123", null, { store: () => s, isLadd: open, hold: noList, now: () => T0 });
  assert.equal(r.source, "FILED_FAA", "the wire value older clients read is unchanged");
  assert.doesNotMatch(r.label, /FAA|SWIM/);
  assert.doesNotMatch(r.honesty.replace(/FAA (NASR|CIFP)/g, ""), /FAA|SWIM/, "only the FAA's own public charts data is named as its own");
  assert.match(r.honesty, /Not for navigation/);
  const p = filedPlanFromSwim(() => s, open, () => T0, noList)("AAL123", null) as { source: string };
  assert.doesNotMatch(p.source, /FAA|SWIM/);
  const client = (f: string) => fs.readFileSync(path.join(here, "..", "client", "src", f), "utf8");
  assert.match(client("lib/air/filedPlan.ts"), /NOT_LIVE_NOTE = "This is the filed flight plan\. [^"]*Not for navigation/);
  for (const f of ["components/NoSignalPlan.tsx", "components/PlannedRoute.tsx", "components/PlanChanges.tsx"]) {
    assert.doesNotMatch(client(f).replace(/^\s*\/\/.*$/gm, ""), /FAA (filed|flight|FILED|SWIM flight|update|message|feed)|FAA's time/, f);
  }
  assert.doesNotMatch(client("pages/datamap.tsx"), /FAA FILED PLAN|FAA SWIM flight plan/);
});
