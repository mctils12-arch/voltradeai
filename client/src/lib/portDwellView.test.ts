import { test } from "node:test";
import assert from "node:assert/strict";
import { fmtDateTime } from "./timeDisplay";
import {
  LONG_STAY_MIN_VISITS, filterPorts, inPortText, longStayText, longStaysLine, longestShownLine, noLongStaysLine, noPortsLine, portCountNote,
  sortPortsByActivity, totalAnomalies, workedOutLine,
} from "./portDwellView";
import { computePortDwell } from "../../../server/portDwell";
import { dayWords } from "./dayWords";

const base = (over: Partial<{ name: string; in_port_now: number; visits_completed: number; anomaly_count: number }> = {}) => ({
  name: "Port", in_port_now: 0, visits_completed: 0, anomaly_count: 0, ...over,
});

test("sortPortsByActivity puts higher in_port_now first regardless of input order", () => {
  const ports = [base({ name: "B", in_port_now: 1 }), base({ name: "A", in_port_now: 5 })];
  const sorted = sortPortsByActivity(ports);
  assert.deepEqual(sorted.map((p) => p.name), ["A", "B"]);
});

test("sortPortsByActivity breaks an in_port_now tie by higher visits_completed", () => {
  const ports = [
    base({ name: "Low", in_port_now: 2, visits_completed: 3 }),
    base({ name: "High", in_port_now: 2, visits_completed: 9 }),
  ];
  const sorted = sortPortsByActivity(ports);
  assert.deepEqual(sorted.map((p) => p.name), ["High", "Low"]);
});

test("sortPortsByActivity breaks a full tie alphabetically by name", () => {
  const ports = [base({ name: "Zebra" }), base({ name: "Alpha" })];
  const sorted = sortPortsByActivity(ports);
  assert.deepEqual(sorted.map((p) => p.name), ["Alpha", "Zebra"]);
});

test("sortPortsByActivity never mutates the input array", () => {
  const ports = [base({ name: "B", in_port_now: 1 }), base({ name: "A", in_port_now: 5 })];
  const original = ports.slice();
  sortPortsByActivity(ports);
  assert.deepEqual(ports, original);
});

test("filterPorts 'active' keeps only ports with vessels in port now", () => {
  const ports = [base({ name: "A", in_port_now: 0 }), base({ name: "B", in_port_now: 2 })];
  assert.deepEqual(filterPorts(ports, "active").map((p) => p.name), ["B"]);
});

test("filterPorts 'anomaly' keeps only ports with a nonzero anomaly count", () => {
  const ports = [base({ name: "A", anomaly_count: 0 }), base({ name: "B", anomaly_count: 1 })];
  assert.deepEqual(filterPorts(ports, "anomaly").map((p) => p.name), ["B"]);
});

test("filterPorts 'all' returns every port unchanged", () => {
  const ports = [base({ name: "A" }), base({ name: "B" })];
  assert.deepEqual(filterPorts(ports, "all"), ports);
});

test("totalAnomalies sums anomaly_count across all ports, zero on empty input", () => {
  assert.equal(totalAnomalies([base({ anomaly_count: 2 }), base({ anomaly_count: 1 })]), 3);
  assert.equal(totalAnomalies([]), 0);
});

test("a port nothing was heard from shows no count, and one that is really empty shows 0", () => {
  assert.equal(inPortText({ in_port_now: 0, in_port_known: false }), "not available");
  assert.equal(inPortText({ in_port_now: 0, in_port_known: true }), "0");
  assert.equal(inPortText({ in_port_now: 3, in_port_known: true }), "3");
  // an answer from an older server does not say whether a 0 is real
  assert.equal(inPortText({ in_port_now: 0 }), "not available");
  assert.equal(inPortText({ in_port_now: 2 }), "2");
});

test("the note says why there is no count, with the newest position, and is empty when every port has one", () => {
  const silent = { in_port_now: 0, in_port_known: false, last_position_at: "2026-12-25T10:15:00.000Z" };
  const all = portCountNote([silent, { ...silent, last_position_at: "2026-12-26T21:40:00.000Z" }]);
  assert.match(all, /isn't available now/);
  assert.ok(all.includes(`The newest one is from ${dayWords(fmtDateTime(Date.parse("2026-12-26T21:40:00Z")))}.`), all);
  assert.match(portCountNote([silent, { in_port_now: 0, in_port_known: true }]), /1 of the 2 ports/);
  assert.equal(portCountNote([{ in_port_now: 0, in_port_known: true }]), "");
  assert.equal(portCountNote([]), "");
});

test("long stays: the page says they are finished visits, and that ships in port are not counted", () => {
  const line = longStaysLine({ name: "Savannah", visits_completed: 40, anomaly_count: 2 });
  assert.match(line, /^Long stays at Savannah: finished visits/);
  assert.match(line, /still in port are not counted/);
});

test("a port with too few finished visits is 'can't tell', not 'none'", () => {
  const port = (visits_completed: number, anomaly_count = 0) => ({ name: "P", visits_completed, anomaly_count });
  assert.equal(noLongStaysLine(port(4)), "Only 4 visits have finished here, and we need 10 to tell which stays are long.");
  assert.equal(noLongStaysLine(port(1)), "Only 1 visit has finished here, and we need 10 to tell which stays are long.");
  assert.equal(noLongStaysLine(port(0)), "No visit has finished here, and we need 10 to tell which stays are long.");
  assert.equal(noLongStaysLine(port(10)), "None of the finished visits to this port was a long stay.");
  assert.deepEqual([longStayText(port(9)), longStayText(port(10)), longStayText(port(30, 5))], ["—", "0", "5"]);
  // the same minimum as the server's rule
  assert.ok(computePortDwell([], 1, "/nonexistent").caveat.includes(`below ${LONG_STAY_MIN_VISITS} completed`));
});

test("an empty filter says why no port is left", () => {
  const port = (visits_completed: number) => ({ name: "P", visits_completed, anomaly_count: 0 });
  assert.equal(noPortsLine("anomaly", [port(2), port(12)], ""), "No finished visit to these ports was a long stay.");
  assert.match(noPortsLine("anomaly", [port(2)], ""), /^No port has the 10 finished visits yet/);
  assert.equal(noPortsLine("active", [port(12)], ""), "No ship is in any of these ports right now.");
  assert.equal(noPortsLine("active", [port(12)], "No position reaches us."), "No position reaches us.");
});

test("a short list of long stays says how many there are in all", () => {
  assert.equal(longestShownLine(3, 8), "These are the 3 longest of 8.");
  assert.equal(longestShownLine(3, 3), "");
  assert.equal(longestShownLine(0, 0), "");
});

test("the page says when the figures were worked out", () => {
  const iso = "2026-12-28T10:15:00.000Z";
  assert.equal(workedOutLine(iso), `Worked out ${dayWords(fmtDateTime(Date.parse(iso)))}.`);
  assert.equal(workedOutLine(undefined), "");
});

test("the caveat for a reader keeps every fact of the server's note and drops the working words", async () => {
  const { dwellCaveatText } = await import("./portDwellView");
  const { computePortDwell } = await import("../../../server/portDwell");
  const server = computePortDwell([], 168, "/nonexistent-dwell-archive", Date.UTC(2026, 6, 10)).caveat;
  const shown = dwellCaveatText(server) ?? "";
  assert.doesNotMatch(shown, /RAW|ladder|gate|research\/|archive|\.md/);
  assert.match(shown, /since Jul 3, 2026/);
  assert.match(shown, /longer than shown/);
  assert.match(shown, /once a port has 10 finished visits/);
  assert.match(shown, /not a forecast/);
  assert.equal(dwellCaveatText("Another note."), "Another note.");
  assert.equal(dwellCaveatText(undefined), undefined);
});
