// Run: npx tsx --test client/src/lib/dataPageWords.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  airReadingLines, completeDayTotal, newestTotalDay, cropMissingLine, cropsToShow, heldAmountText, listWords, marketMatchesLine, noReadingLine, readAtLine, throughCompleteDay,
} from "./dataPageWords";
import { dayWords } from "./dayWords";

test("a list says when it was read, from a number or a date text, and says nothing without a time", () => {
  const at = Date.UTC(2026, 11, 28, 16, 40);
  assert.equal(readAtLine("List last read", at, { mode: "zulu" }), `List last read ${dayWords("2026-12-28")} 16:40Z.`);
  assert.equal(readAtLine("Detections as of", new Date(at).toISOString(), { mode: "local", localZone: "America/New_York" }), `Detections as of ${dayWords("2026-12-28")} 11:40 AM EST.`);
  for (const none of [undefined, null, NaN, 0, "soon"]) assert.equal(readAtLine("List last read", none), "");
});

test("places without a reading are named, and only then", () => {
  assert.equal(noReadingLine(["Iowa"]), "No reading for: Iowa.");
  assert.equal(noReadingLine(["Iowa", "Kansas"]), "No reading for: Iowa, Kansas.");
  assert.equal(noReadingLine([]), "");
  assert.equal(listWords([]), "");
  assert.equal(listWords(["a", "b", "c"]), "a, b and c");
});

test("both crops are always listed; a missing one is said, without claiming why", () => {
  assert.deepEqual(cropsToShow(["SOYBEANS"]), [{ crop: "CORN", hasRating: false }, { crop: "SOYBEANS", hasRating: true }]);
  assert.deepEqual(cropsToShow(["SOYBEANS", "CORN", "CORN"]).map((c) => c.hasRating), [true, true]);
  assert.deepEqual(cropsToShow(["WHEAT", "CORN"]).map((c) => c.crop), ["CORN", "SOYBEANS", "WHEAT"]);
  assert.equal(cropMissingLine("Corn"), "We have no corn rating for this week. The USDA may not have published one yet, or it didn't load.");
});

test("the latest complete day is the server's own, never the newest day still filling up", () => {
  const trend = [
    { date: "2026-12-25", total_views: 900 }, { date: "2026-12-26", total_views: 1000 }, { date: "2026-12-27", total_views: 40 },
  ];
  assert.equal(completeDayTotal(trend, "2026-12-26"), 1000);
  assert.deepEqual(throughCompleteDay(trend, "2026-12-26").map((t) => t.date), ["2026-12-25", "2026-12-26"]);
  assert.equal(completeDayTotal(trend, null), null, "no complete day known: no figure, not the partial one");
  assert.equal(completeDayTotal(trend, "2026-12-20"), null);
  assert.equal(throughCompleteDay(trend, undefined).length, 3);
});

test("a search that stopped at its cap says it shows the first ones, not how many there are", () => {
  assert.equal(marketMatchesLine(0), "0 matches");
  assert.equal(marketMatchesLine(1), "1 match");
  assert.equal(marketMatchesLine(19), "19 matches");
  assert.equal(marketMatchesLine(20), "Showing the first 20. Use a longer word to narrow the list.");
});

test("a 13F amount: shares carry no code, a bond says face amount", () => {
  assert.equal(heldAmountText(1200, "SH"), "1,200");
  assert.equal(heldAmountText(1200, null), "1,200");
  assert.equal(heldAmountText(5_000_000, "PRN"), "5,000,000 face amount");
  assert.equal(heldAmountText(3, "XX"), "3 XX");
  assert.equal(heldAmountText(null, "SH"), "—");
});

test("air readings: used up for the day is not a place, and a switched-off provider is said once", () => {
  const name = (id: string) => ({ la: "Port of Los Angeles", hou: "Houston" }[id] ?? id);
  assert.deepEqual(airReadingLines({ budget: "today's free calls are used (300 of 300)" }, 0, false, name),
    { missing: "We have used all of today's readings. New ones start again after midnight UTC.", empty: "" });
  assert.deepEqual(airReadingLines({ la: "http 500", hou: "http 500" }, 3, false, name),
    { missing: "No new reading at the last check for: Port of Los Angeles, Houston.", empty: "" });
  assert.deepEqual(airReadingLines({ la: "api_not_enabled" }, 0, true, name), { missing: "", empty: "" });
  assert.deepEqual(airReadingLines({}, 0, false, name), { missing: "", empty: "No site has a reading right now." });
  assert.deepEqual(airReadingLines(undefined, 2, false, name), { missing: "", empty: "" });
});

test("the headline total is of the newest day on which every company reported", () => {
  const trend = [{ date: "2026-12-24", total_views: 900 }, { date: "2026-12-25", total_views: 950 }, { date: "2026-12-26", total_views: null }];
  assert.equal(newestTotalDay(trend), "2026-12-25");
  assert.equal(completeDayTotal(trend, newestTotalDay(trend)), 950);
  assert.equal(newestTotalDay([{ date: "2026-12-26", total_views: null }]), null);
  assert.equal(completeDayTotal([], null), null);
});
