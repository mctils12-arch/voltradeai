import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SLIDER_LABELS, managementWords, sliderDollars, sliderPosition } from "./etfWords";

test("how a fund is run is said only where it is known", () => {
  assert.equal(managementWords("Passive (index-tracking)"), "Passive");
  assert.equal(managementWords("Active"), "Active");
  assert.equal(managementWords("Not stated"), "Not stated");
  assert.equal(managementWords(undefined), "Not stated");
});

test("the slider's labels stand where their amounts are", () => {
  assert.deepEqual([0, 25, 50, 75, 100].map(sliderDollars), [100, 1_000, 10_000, 100_000, 1_000_000]);
  assert.equal(SLIDER_LABELS.length, 5);
  for (const [i, d] of [100, 1_000, 10_000, 100_000, 1_000_000].entries()) assert.ok(Math.abs(sliderPosition(d) - 25 * i) < 1e-9, String(d));
  assert.deepEqual([0, 5, 5_000_000].map(sliderPosition), [0, 0, 100]);
});

test("every step of the slider moves the amount, from either side", () => {
  for (let p = 1; p <= 100; p++) {
    assert.ok(sliderDollars(p) > sliderDollars(p - 1), `step ${p}`);
    assert.equal(Math.round(sliderPosition(sliderDollars(p))), p, "the thumb stays where it was left");
  }
});

test("the page has no guessed sector and calls the sectors Yahoo's", () => {
  const page = readFileSync(new URL("../pages/ETFBuilderView.tsx", import.meta.url), "utf8");
  assert.doesNotMatch(page, /GICS|h\.sector/);
  assert.match(page, /Sectors as Yahoo Finance groups them/);
});
