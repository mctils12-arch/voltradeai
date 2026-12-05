// Grid stress page ([RULE-REVIEW] 2026-12-05): the composite says what it was
// built from, and never mentions forecast strain as an ingredient; a missing
// composite says why instead of showing a blank.
import { test } from "node:test";
import assert from "node:assert/strict";
import { compositeWords } from "./gridstress.tsx";

test("composite words: the ingredients used, and that forecast strain is not one", () => {
  assert.equal(compositeWords({ composite_percentile: 78, composite_ingredients: ["demand", "weather"], composite_note: null }),
    "equal-weighted mean of demand + weather; forecast strain not used");
});

test("composite words: a composite that could not be computed says what is missing", () => {
  assert.equal(compositeWords({ composite_percentile: null, composite_ingredients: ["demand", "weather"], composite_note: "needs two ingredients; available: demand" }),
    "not computed: needs two ingredients; available: demand");
  assert.equal(compositeWords({ composite_percentile: null, composite_ingredients: [], composite_note: null }), "not computed");
});
