import { test } from "node:test";
import assert from "node:assert/strict";
import { fmtCadence, fmtHours, fmtUtc, freshnessSummary, shownFreshRows, type FreshRow, type FreshnessTable } from "./freshnessView";

const row = (id: string, status: FreshRow["status"]): FreshRow => ({ id, group: "archive", label: id, newest: null, cadence_h: 1, age_h: 1, status, note: null });
const table = (rows: FreshRow[]): FreshnessTable => {
  const counts = { fresh: 0, late: 0, stale: 0, dead: 0, idle: 0, event: 0, session: 0, off: 0 };
  for (const r of rows) counts[r.status]++;
  return { evaluated_at: "2026-12-06T21:00:00Z", status: "degraded", counts, not_fresh: [], rows, missing_inputs: [], rules: "" };
};

test("ages and cadences read at a glance", () => {
  assert.equal(fmtHours(null), "—");
  assert.equal(fmtHours(0.25), "15 min");
  assert.equal(fmtHours(0), "1 min");
  assert.equal(fmtHours(6.94), "6.9 h");
  assert.equal(fmtHours(72), "3 d");
  assert.equal(fmtCadence(168), "every 7 d");
  assert.equal(fmtCadence(null), "—");
  assert.equal(fmtUtc("2026-12-06T20:12:43.000Z"), "2026-12-06 20:12 UTC");
  assert.equal(fmtUtc(null), "—");
});

test("summary leads with the problems; only non-zero counts", () => {
  const t = table([row("a", "fresh"), row("b", "fresh"), row("c", "stale"), row("d", "session")]);
  assert.equal(freshnessSummary(t), "1 stale · 2 fresh · 1 session-run");
});

test("the short list always holds every problem, then fills to n", () => {
  const rows = [row("s1", "stale"), row("l1", "late"), ...Array.from({ length: 20 }, (_, i) => row(`f${i}`, "fresh"))];
  const t = table(rows);
  const short = shownFreshRows(t, false, 5);
  assert.deepEqual(short.map((r) => r.id), ["s1", "l1", "f0", "f1", "f2"]);
  const many = table(Array.from({ length: 8 }, (_, i) => row(`d${i}`, "dead")));
  assert.equal(shownFreshRows(many, false, 5).length, 8, "never hides a problem to fit the cap");
  assert.equal(shownFreshRows(t, true).length, rows.length);
});
