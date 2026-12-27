import { test } from "node:test";
import assert from "node:assert/strict";
import { halfMonthLabel, quarterFileLabel } from "./filePeriod";

test("half-month file names read as dates", () => {
  assert.equal(halfMonthLabel("202607b"), "second half of July 2026");
  assert.equal(halfMonthLabel("202612a"), "first half of December 2026");
  assert.equal(halfMonthLabel("202613a"), "202613a", "an unknown shape is shown as it is");
});

test("quarter file names read as quarters", () => {
  assert.equal(quarterFileLabel("2026q1"), "the first quarter of 2026");
  assert.equal(quarterFileLabel("2025Q4"), "the fourth quarter of 2025");
  assert.equal(quarterFileLabel("odd"), "odd");
});
