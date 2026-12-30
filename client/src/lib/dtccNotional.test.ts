// Run: npx tsx --test client/src/lib/dtccNotional.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { dtccEmptyLine, dtccNotionalText, dtccRankingLine, dtccCapMarksLine, type DtccCapMarksSummary } from "./dtccNotional";

test("a cell: a number with its currency, a capped value with the source's +, a blank that is not a zero", () => {
  assert.equal(dtccNotionalText(220_000_000, "USD"), "USD 220,000,000");
  assert.equal(dtccNotionalText(220_000_000, "USD", false), "USD 220,000,000");
  assert.equal(dtccNotionalText(250_000_000, "USD", true), "USD 250,000,000+");
  assert.equal(dtccNotionalText(null, "USD"), "— (not reported)");
  assert.equal(dtccNotionalText(null, "USD", true), "— (not reported)");
});

test("no counts from the server: no line", () => {
  assert.equal(dtccRankingLine(undefined, 250_000_000), null);
  assert.equal(dtccRankingLine(null), null);
});

test("the file of 2026-11-26 as the vendor published it: every row is accounted for", () => {
  // 13,376 US-underlier rows: 10,936 USD at or under the cap, 17 capped,
  // 2,422 in other currencies ranked nowhere, 3 blank. (The 700,000,000 MXN
  // row is one of the 2,422, not a placeholder: the cap is a dollar figure.)
  const line = dtccRankingLine({ usd: 10_934, usd_capped: 17, other_currency: 2_422, over_cap_unmarked: 0, blank: 3 }, 250_000_000)!;
  assert.equal(line,
    "Ranked by amount in US dollars. An amount ending in + is 250,000,000 or more, because the source does not publish the exact figure."
    + " Not ranked: 2,422 in other currencies and 3 with no amount.");
});

test("a placeholder day: the unmarked value above the cap is named and counted", () => {
  const line = dtccRankingLine({ usd: 5, usd_capped: 0, other_currency: 0, over_cap_unmarked: 1, blank: 0 }, 250_000_000)!;
  assert.match(line, /Not ranked: 1 with an amount that looks like a placeholder\.$/);
  assert.doesNotMatch(line, /ending in|other currencies|no amount/);
});

test("nothing left out: the line says only what was ranked", () => {
  assert.equal(dtccRankingLine({ usd: 1, usd_capped: 0, other_currency: 0, over_cap_unmarked: 0, blank: 0 }),
    "Ranked by amount in US dollars.");
});

test("an empty list: 'no reports' only when the server counted none", () => {
  assert.equal(dtccEmptyLine(0), "The newest file has no reports on US stocks.");
  assert.equal(dtccEmptyLine(2422), "The newest file has 2,422 reports on US stocks, but none with an amount in US dollars that we can rank.");
  assert.match(dtccEmptyLine(1), /has 1 report on/);
  assert.equal(dtccEmptyLine(undefined), "We have no reports to show from the newest file.");
});

// ── the cap-mark record (open_questions.md (bc1), 2026-11-27) ───────────────
const marks: DtccCapMarksSummary = { enabled: true, days_read: 61, recorded: 61, owed: 0, lost: 0, lost_days: [], capped_events: 1_480 };

test("cap marks: no counts, or no file read: no line", () => {
  assert.equal(dtccCapMarksLine(undefined), null);
  assert.equal(dtccCapMarksLine(null), null);
  assert.equal(dtccCapMarksLine({ ...marks, days_read: 0, recorded: 0 }), null);
});

test("cap marks: 'all' is said only when nothing is owed and nothing was lost", () => {
  assert.equal(dtccCapMarksLine(marks),
    "Reports we saved before 2026-11-27 show no amount where the source wrote its highest one, the kind ending in +. We have since marked which ones those are in all 61 files (1,480 reports).");
  assert.doesNotMatch(dtccCapMarksLine({ ...marks, recorded: 60, owed: 1 })!, /in all/);
  assert.doesNotMatch(dtccCapMarksLine({ ...marks, recorded: 60, lost: 1, lost_days: ["2024-11-25"] })!, /in all/);
});

test("cap marks: the state on the day this shipped: files owed, two lost and named", () => {
  const line = dtccCapMarksLine({ enabled: true, days_read: 62, recorded: 5, owed: 55, lost: 2, lost_days: ["2024-11-24", "2024-11-25"], capped_events: 482 })!;
  assert.equal(line,
    "Reports we saved before 2026-11-27 show no amount where the source wrote its highest one, the kind ending in +. We have since marked which ones those are in 5 of 62 files (482 reports)."
    + " 55 files still to go."
    + " DTCC removed 2 files before we could check (2024-11-24, 2024-11-25), so on those days a missing amount can mean either.");
});

test("cap marks: one lost file, one capped event, the re-read switched off", () => {
  const line = dtccCapMarksLine({ enabled: false, days_read: 3, recorded: 1, owed: 1, lost: 1, lost_days: ["2024-11-25"], capped_events: 1 })!;
  assert.match(line, /1 of 3 files \(1 report\)/);
  assert.match(line, /1 file will not be checked for now/);
  assert.match(line, /removed 1 file before we could check \(2024-11-25\), so on that day a missing amount/);
});

test("cap marks: a long list of lost days is counted, not printed", () => {
  const lost_days = ["2024-11-20", "2024-11-21", "2024-11-22", "2024-11-23", "2024-11-24"];
  assert.match(dtccCapMarksLine({ ...marks, recorded: 56, lost: 5, lost_days })!, /removed 5 files before we could check, so on those days/);
});
