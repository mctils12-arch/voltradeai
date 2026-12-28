// Grid stress page ([RULE-REVIEW] 2026-12-05): the composite says what it was
// built from, and never mentions forecast strain as an ingredient; a missing
// composite says why instead of showing a blank.
import { test } from "node:test";
import assert from "node:assert/strict";
import { compositeWords } from "./gridstress.tsx";

test("composite words: the ingredients used, and that forecast strain is not one", () => {
  assert.equal(compositeWords({ composite_percentile: 78, composite_ingredients: ["demand", "weather"], composite_note: null }),
    "The average of demand and weather, each counting the same. Forecast strain is not used.");
});

test("composite words: a composite that could not be computed says what is missing", () => {
  assert.equal(compositeWords({ composite_percentile: null, composite_ingredients: ["demand", "weather"], composite_note: "needs two ingredients; available: demand" }),
    "Not worked out. It needs two figures, and this day has only demand.");
  assert.equal(compositeWords({ composite_percentile: null, composite_ingredients: [], composite_note: null }), "Not worked out for this day.");
});
