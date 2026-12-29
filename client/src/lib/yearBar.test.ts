// Run: npx tsx --test client/src/lib/yearBar.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { HIST_MIN_YEAR, histMaxYear, yearBarName } from "./yearBar.ts";

test("the bar ends at this year, whatever year it is", () => {
  assert.equal(histMaxYear(Date.UTC(2026, 11, 31)), 2026);
  assert.equal(histMaxYear(Date.UTC(2027, 0, 1)), 2027);
  assert.equal(HIST_MIN_YEAR, 1900);
  const page = fs.readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const HIST_MAX_YEAR = histMaxYear\(\);/);
});

test("it is named after what is on the map", () => {
  assert.equal(yearBarName({ quakes: true, tests: false }), "Earthquakes up to the year");
  assert.equal(yearBarName({ quakes: false, tests: true }), "Nuclear tests up to the year");
  assert.match(yearBarName({ quakes: true, tests: true }), /Earthquakes and nuclear tests/);
});
