import { test } from "node:test";
import assert from "node:assert/strict";
import { analystRating, verdictTone } from "./verdictTone";

test("every verdict analyze.py can give has the colour of its direction", () => {
  for (const a of ["BUY CALLS", "BUY CALL SPREAD", "BUY STOCK"]) assert.equal(verdictTone(a), "up", a);
  for (const a of ["BUY PUTS", "AVOID — WAIT"]) assert.equal(verdictTone(a), "down", a);
  for (const a of ["WAIT", "SELL PREMIUM", "", null]) assert.equal(verdictTone(a), "flat", String(a));
});

test("Yahoo's spelling of a rating is read", () => {
  assert.deepEqual(analystRating("strong_buy"), { label: "Strong buy", tone: "up" });
  assert.deepEqual(analystRating("underperform"), { label: "Underperform", tone: "down" });
  assert.deepEqual(analystRating("none"), { label: "No rating", tone: "flat" });
  assert.equal(analystRating("new_word").label, "new_word");
});
