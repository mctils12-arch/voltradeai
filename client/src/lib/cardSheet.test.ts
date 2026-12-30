// Run: npx tsx --test client/src/lib/cardSheet.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { NO_PAD, SHEET_BAR_PCT, SHEET_PAGE_PCT, SHEET_PCT, samePad, sheetRest, stepPad, viewPadding } from "./cardSheet.ts";

const R = (left: number, top: number, width: number, height: number) => ({ left, top, width, height });

test("sheetRest: it rests where it is let go; near the top it is the page, near the bottom the bar", () => {
  assert.deepEqual(sheetRest(60.4), { at: "part", pct: 60 });
  assert.deepEqual(sheetRest(SHEET_PAGE_PCT), { at: "page" });
  assert.deepEqual(sheetRest(SHEET_BAR_PCT), { at: "bar" });
});

test("sheetRest: a flick goes on to the next stop", () => {
  assert.deepEqual(sheetRest(55, 300), { at: "page" });
  assert.deepEqual(sheetRest(30, 300), { at: "part", pct: SHEET_PCT });
  assert.deepEqual(sheetRest(40, -300), { at: "bar" });
  assert.deepEqual(sheetRest(90, -300), { at: "part", pct: SHEET_PCT });
});

test("viewPadding: a phone's sheet puts the middle between the search field and the sheet", () => {
  const p = viewPadding(R(0, 310, 360, 286), 360, 596, 64);
  assert.deepEqual(p, { left: 0, right: 0, top: 64, bottom: 286 });
  assert.equal((p.top + 596 - p.bottom) / 2, 187, "the object stands above the sheet");
});

test("viewPadding: a side card well clear of the middle moves nothing; one beside or over it does", () => {
  assert.deepEqual(viewPadding(R(68, 64, 352, 600), 1440, 900), NO_PAD);
  assert.deepEqual(viewPadding(R(8, 8, 340, 314), 720, 330), { ...NO_PAD, left: 348 }, "a phone on its side");
  assert.deepEqual(viewPadding(R(700, 64, 352, 600), 1440, 900), { ...NO_PAD, right: 740 });
});

test("viewPadding: the altitude dock raises the middle when it is tall; a full page or no card leaves it alone", () => {
  assert.deepEqual(viewPadding(null, 1440, 900, 0, 197), { ...NO_PAD, bottom: 197 });
  assert.deepEqual(viewPadding(null, 1440, 900, 0, 51), NO_PAD);
  assert.deepEqual(viewPadding(R(0, 0, 360, 596), 360, 596, 64), NO_PAD);
  assert.deepEqual(viewPadding(null, 0, 0), NO_PAD);
  assert.equal(samePad(NO_PAD, { ...NO_PAD, left: 1 }), true);
  assert.equal(samePad(NO_PAD, { ...NO_PAD, left: 20 }), false);
});

test("the page: every new card opens as the part, and the view is fitted to it", () => {
  const src = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  const reset = src.slice(src.indexOf("if (detailsOpenKey !== detailOpenKey) {"));
  assert.match(reset.slice(0, 400), /setCardPage\(false\)/);
  assert.match(src, /padFitRef\.current = fit;/);
  assert.match(src, /if \(flightInRef\.current === go\) padFitRef\.current\?\.\(\);/, "Inspect reads the middle again: a Legend folded by hand left the ship small, near the top");
  assert.match(src, /\}, \[detail, detailMin, cardPage, sheetPct, cardFull, spaceActive, mapReady, profileShown, tripReplay, legendTucked\]\);/);
});

test("a phone's layers sheet ends where the card begins", () => {
  const css = readFileSync(new URL("../mapClear.css", import.meta.url), "utf8");
  assert.match(css, /\.vt-map-page:has\(\.vt-card-part\) \.vt-layer-panel \{ height: calc\(100% - var\(--vt-sheet-pct\)\);/);
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /style=\{\{ "--vt-sheet-pct": `\$\{sheetPct\}%` \} as React\.CSSProperties\}>/); // on the page, for both
});

test("the middle of the view gets to where the page wants it although the flight there was cut short", () => {
  const want = { left: 420, top: 0, right: 0, bottom: 197 };
  let at: Partial<typeof want> = { left: 130, bottom: 60 }, n = 0, last = 130;
  for (;;) {
    const p = stepPad(at, want, 1 / 60);
    if (!p) break;
    assert.ok(p.left >= last && p.left - last < 40, "it slides, without a leap");
    at = p; last = p.left; assert.ok(++n < 90);
  }
  assert.ok(samePad(at as typeof want, want));
  assert.deepEqual(stepPad(want, NO_PAD, 0), want, "no time, no step");
  const nav = readFileSync(new URL("../components/MapNavCluster.tsx", import.meta.url), "utf8"), page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(nav, /const pad = ft && viewPadRef\.current \? stepPad\(map\.getPadding\(\), viewPadRef\.current\(\), dt\) : null;/);
  assert.match(nav, /\.\.\.\(pad \? \{ padding: pad \} : \{\}\)/);
  assert.match(page, /viewPad=\{\(\) => viewPadRef\.current\}/);
});
