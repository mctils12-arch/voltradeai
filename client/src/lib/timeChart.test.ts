// npx tsx --test client/src/lib/timeChart.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { type Frame, type Reading, dayMs, linePath, msAt, nearest, since, timeTicks, valueTicks, xOf, yOf } from "./timeChart.ts";

const P: Reading[] = [["2026-01-01", 10], ["2026-01-11", 20], ["2026-04-01", 30], ["2026-04-11", 20]];
const f: Frame = { x0: dayMs("2026-01-01"), x1: dayMs("2026-04-11"), lo: 0, hi: 40, w: 140, h: 100, left: 30, right: 10, top: 10, bottom: 10 };

test("readings sit where their day and value put them, and a finger's place turns back into the day", () => {
  assert.equal(xOf(f, f.x0), 30); assert.equal(xOf(f, f.x1), 130);
  assert.equal(yOf(f, 0), 90); assert.equal(yOf(f, 40), 10);
  assert.ok(Math.abs(msAt(f, xOf(f, dayMs("2026-02-10"))) - dayMs("2026-02-10")) < 1000);
});
test("the line is lifted over a long gap instead of drawn across it", () => {
  assert.equal(linePath(f, P, 45), "M30.0 70.0L40.0 50.0M120.0 30.0L130.0 50.0");
  assert.equal((linePath(f, P, 400).match(/M/g) ?? []).length, 1);
});
test("round marks hold every value", () => {
  assert.deepEqual(valueTicks(0, 100), [0, 25, 50, 75, 100]);
  for (const [a, b] of [[19.1, 43.4], [22, 26], [0, 3], [5, 5]]) { const t = valueTicks(a, b); assert.ok(t[0] <= a && t[t.length - 1] >= b && t.length >= 2 && t.length <= 7, `${a} ${b}: ${t}`); }
});
test("years over four years, months over one", () => {
  assert.deepEqual(timeTicks(dayMs("2023-01-04"), dayMs("2026-12-24")).map((t) => t.label), ["2024", "2025", "2026"]);
  assert.deepEqual(timeTicks(dayMs("2025-12-24"), dayMs("2026-12-24")).map((t) => t.label), ["2026", "Apr", "Jul", "Oct"]);
});
test("the nearest reading, or none when too far", () => {
  assert.deepEqual(nearest(P, dayMs("2026-01-08")), ["2026-01-11", 20]);
  assert.equal(nearest(P, dayMs("2026-02-20"), 5), null);
  assert.equal(since(P, "2026-04-01").length, 2);
});
