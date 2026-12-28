import { test } from "node:test";
import assert from "node:assert/strict";
import { blockRowsLine, companiesTotalLine, goodExcellentText, largestOfLine, leftSearchLabel, quarterPartLine, trialDateText } from "./figureWords";

test("a quarter that is all there needs no line; a part of one says which part", () => {
  assert.equal(quarterPartLine({ from: "2026-07-01", to: "2026-09-30", days: 92, quarterDays: 92 }), "");
  assert.equal(quarterPartLine(undefined), "");
  const part = quarterPartLine({ from: "2026-07-01", to: "2026-08-15", days: 46, quarterDays: 92 });
  assert.match(part, /^ So far 46 of the quarter's 92 days are in, from .*Jul.* to .*Aug.*\.$/);
});

test("rows of the large-trade file are not called venues", () => {
  assert.equal(blockRowsLine(192, 32), "32 venues reported, in 192 rows. FINRA files one row for each size of trade, so a venue can appear more than once. The sizes overlap (K is thousands of shares or dollars), so don't add its rows together.");
  assert.equal(blockRowsLine(32, 32), "32 venues reported.");
  assert.equal(blockRowsLine(192, undefined), "192 rows.", "an answer saved before venues were counted");
});

test("a total says over how many companies it was added up", () => {
  assert.equal(companiesTotalLine(15, "week"), "Added up over the 15 companies we have figures for. A week with any company's figure missing is left as a gap.");
  assert.equal(companiesTotalLine(undefined, "day"), "A day with any company's figure missing is left as a gap.");
});

test("only the date given as a month carries the mark, and it shows no day", () => {
  // moved from "December 2030" to 15 March 2031
  assert.equal(trialDateText("2030-12-01", true), "~Dec 2030");
  assert.equal(trialDateText("2031-03-15", true), "Mar 15, 2031");
  assert.equal(trialDateText("2030-12-01", false), "Dec 1, 2030");
  assert.equal(trialDateText(null, true), "—");
});

test("a trial that left the search is not called untracked", () => {
  assert.equal(leftSearchLabel("2026-10-20", "2026-12-20"), "finish date over 60 days ago");
  assert.equal(leftSearchLabel("2027-05-01", "2026-12-20"), "no longer in our search");
  assert.equal(leftSearchLabel(null, "2026-12-20"), "no longer in our search");
});

test("a cut list says how many it was cut from", () => {
  assert.equal(largestOfLine(25, 1240), " Showing the 25 largest of 1,240.");
  assert.equal(largestOfLine(12, 12), "");
  assert.equal(largestOfLine(0, 300), "", "no list, no line");
  assert.equal(largestOfLine(25, null), "");
});

test("good or excellent needs both classes", () => {
  assert.equal(goodExcellentText(43, 13), "56% good or excellent");
  assert.equal(goodExcellentText(43, undefined), "good or excellent: not available");
});
