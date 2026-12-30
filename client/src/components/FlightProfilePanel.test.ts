// Hermetic tests for the altitude/time panel's pure rules (no DOM/React).
// Run: npx tsx --test client/src/components/FlightProfilePanel.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gridStepM, labelsWithRoom, replaySpeed, profileEdgeSec } from "./FlightProfilePanel.tsx";

test("profileEdgeSec: a live track's axis grows to now; a closed trip ends at its last fix", () => {
  const t1 = 1_000_000;
  const now = t1 + 10 * 3600; // the report's shape: trip flown 10h ago
  // live: the axis follows the wall clock so new fixes have somewhere to land
  assert.equal(profileEdgeSec(false, t1, now), now);
  assert.equal(profileEdgeSec(undefined, t1, now), now);
  // historical: the axis is the trip's own end — the whole 90 minutes of a
  // 10h-old flight must fill the chart, not 13% of it
  assert.equal(profileEdgeSec(true, t1, now), t1);
  // a live track whose newest fix is somehow ahead of the clock never shrinks
  assert.equal(profileEdgeSec(false, now + 5, now), now + 5);
});

test("replaySpeed: a full pass takes ~80s regardless of track length, never below 1x", () => {
  assert.equal(replaySpeed(8000), 100);
  assert.equal(replaySpeed(30), 1, "very short tracks still play at real time or faster");
});

test("gridStepM: at most five labelled lines whatever the height, never finer than the base step", () => {
  const FT5000 = 1524;
  assert.equal(gridStepM(2000, FT5000), FT5000);
  assert.equal(gridStepM(7000, FT5000), FT5000);
  for (const y of [3000, 8000, 11500, 12500, 15500]) {
    let n = 0;
    for (let m = gridStepM(y, FT5000); m < y; m += gridStepM(y, FT5000)) n++;
    assert.ok(n >= 1 && n <= 5, `${y} m: ${n} lines`);
  }
});

test("the timeline: both clocks tick from one place, labels are not stretched with the chart, a drag selects nothing", () => {
  const src = readFileSync(new URL("./FlightProfilePanel.tsx", import.meta.url), "utf8");
  const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");
  // the Zulu reading was written by React alone and stood still beside a ticking local time
  assert.match(src, /const paintClock = \(tSec: number\) => \{[\s\S]{0,300}clockElRef[\s\S]{0,120}zuluElRef/);
  assert.equal(src.match(/clockElRef\.current\.textContent/g)?.length, 1, "one writer");
  // text and circles inside the preserveAspectRatio="none" SVG are squeezed on a phone
  assert.doesNotMatch(src, /<text |<circle /);
  assert.match(css, /\.vt-flight-chartwrap \{[^}]*user-select: none;/);
  // the minimize arrow is a real target (it was a 12 px glyph)
  assert.match(css, /\.vt-flight-profile-toggle \{[^}]*width: 36px; height: 36px;/);
});

test("a short window: the open timeline starts beside the plane card instead of cutting it short", () => {
  const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");
  const card = /\.vt-site-card \{\s*position: absolute; z-index: 11;\s*left: (\d+)px; top: 12px; width: min\((\d+)px/.exec(css)!;
  const dock = /@media \(min-width: 1100px\) and \(max-height: 800px\) \{[\s\S]{0,300}\.vt-flight-profile \{\s*left: (\d+)px;/.exec(css)!;
  assert.ok(Number(dock[1]) >= Number(card[1]) + Number(card[2]) + 4, "clear of the card");
});

test("time-zone names that would print over each other: the first one stays, the next is the one that has room", () => {
  const l = "CST → EST"; // 60 px wide
  assert.deepEqual(labelsWithRoom([100, 120, 158, 167, 400], [l, l, l, l, l]), [true, false, false, true, true]);
  assert.deepEqual(labelsWithRoom([10], [l]), [true]);
  assert.deepEqual(labelsWithRoom([], []), []);
  // at the chart's ends the names are held inside it, so two marks near one end can meet there
  assert.deepEqual(labelsWithRoom([280, 330], [l, l], 336), [true, false]);
  assert.deepEqual(labelsWithRoom([200, 330], [l, l], 336), [true, true]);
  // and right of the height names at its left end: one crossed at takeoff lay over "30k ft" (seen Dec 29)
  assert.deepEqual(labelsWithRoom([4, 90], [l, l], 336), [true, false]);
});
