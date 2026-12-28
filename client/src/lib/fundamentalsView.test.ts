import test from "node:test";
import assert from "node:assert/strict";
import {
  ageLabel, amountPair, changedNumbers, changeLine, companyTitle, conceptLabel, conceptRows, countText, factRows, fmtAmount, fmtPct, periodLabel, periodOrder, periodWithEnd,
  LOOKUP_WORDS, lookupProblem, missingCountsLine, revisionPct, runLine, type FundamentalsPayload,
} from "./fundamentalsView";
import { dayWords } from "./dayWords";

const NOW = Date.parse("2026-11-21T12:00:00Z");
const CONCEPTS = [
  { tag: "NetIncomeLoss", label: "Net income", unit: "USD", kind: "duration" },
  { tag: "Assets", label: "Total assets", unit: "USD", kind: "instant" },
];
const run = (over: Record<string, unknown> = {}) => ({
  day: "2026-11-21", started: "2026-11-21T07:10:00Z", finished: "2026-11-21T07:11:00Z", status: "ok", detail: "",
  frames: { roster: 96, read: 89, not_published: 7, failed: 0 }, rows: { first: 0, revised: 0, dropped: 0, refiled: 0, backfill: 0 }, companies: 7606, ...over,
});

test("a period reads as a person would say it", () => {
  assert.equal(periodLabel("CY2026Q3"), "calendar Q3 2026");
  assert.equal(periodLabel("CY2026Q3I"), "calendar Q3 2026 balance");
  assert.equal(periodLabel("CY2025"), "year 2025");
  assert.equal(periodLabel("odd"), "odd");
  assert.ok(periodOrder("CY2026Q1") > periodOrder("CY2025"));
  assert.ok(periodOrder("CY2025") > periodOrder("CY2025Q4"));
  assert.ok(periodOrder("CY2025Q4") > periodOrder("CY2025Q3I"));
});

test("amounts keep their sign and their unit", () => {
  assert.equal(fmtAmount(404548000000, "USD"), "$404.5B");
  assert.equal(fmtAmount(-3531000, "USD"), "-$3.53M");
  assert.equal(fmtAmount(-11828, "USD"), "-$11.83K");
  assert.equal(fmtAmount(950, "USD"), "$950");
  assert.equal(fmtAmount(14532182000, "shares"), "14.53B shares");
  assert.equal(fmtAmount(0, "USD"), "$0");
  assert.equal(fmtAmount(null, "USD"), "—");
  assert.equal(fmtAmount(2.5e12, "USD"), "$2.50T");
});

test("a revision's size is measured against the number first held", () => {
  assert.equal(fmtPct(revisionPct(455000000, 456000000)), "+0.22%");
  assert.equal(fmtPct(revisionPct(-100, -150)), "-50%");
  assert.equal(fmtPct(revisionPct(100, 103.4)), "+3.4%");
  assert.equal(revisionPct(0, 5), null);
  assert.equal(fmtPct(null), "—");
  assert.equal(fmtPct(0), "0.00%");
});

test("age is said in hours, then days", () => {
  assert.equal(ageLabel("2026-11-21T11:30:00Z", NOW), "under an hour ago");
  assert.equal(ageLabel("2026-11-21T07:11:00Z", NOW), "4 h ago");
  assert.equal(ageLabel("2026-11-18T07:11:00Z", NOW), "3 d ago");
  assert.equal(ageLabel(null, NOW), "age unknown");
});

test("the run line states what was read, how old it is, and when a read was not whole", () => {
  assert.equal(runLine({ last_run: null }, NOW), "No read has run yet. The first one runs tonight between 02:00 and 05:00 ET.");
  assert.equal(runLine({ last_run: run() }, NOW), `Last read ${dayWords("2026-11-21")} (4 h ago): 89 of 96 tables read, 7 not published by SEC yet. 7,606 companies on record.`);
  assert.match(runLine({ last_run: run({ frames: { roster: 96, read: 86, not_published: 7, failed: 3 } }) }, NOW), /3 failed and will be read again tonight/);
  assert.match(runLine({ last_run: run({ status: "skipped_low_disk" }) }, NOW), new RegExp(`^The read on ${dayWords("2026-11-21")} \\(4 h ago\\) did not run, because our server was short of storage space\\.$`));
  assert.match(runLine({ last_run: run({ status: "refused", frames: { roster: 96, read: 4, not_published: 0, failed: 1 } }) }, NOW), /SEC refused the request\. 4 of 96/);
});

test("the starting copy is called that, never 'new numbers'", () => {
  const first: FundamentalsPayload = { last_run: run({ rows: { first: 281870, revised: 0, dropped: 0, refiled: 0, backfill: 281870 } }) };
  assert.match(changeLine(first), /starting copy: 281,870 numbers already published before recording began/);
  const later: FundamentalsPayload = { last_run: run({ rows: { first: 412, revised: 9, dropped: 1, refiled: 300, backfill: 0 } }) };
  assert.equal(changeLine(later), "That night: 412 new numbers, 9 changed, 1 removed by SEC.");
  assert.equal(changeLine({ last_run: null }), "");
});

test("a concept's line shows its newest well-filled quarter and leaves the starting copy out of 'added'", () => {
  const p: FundamentalsPayload = { concepts: CONCEPTS, coverage: [
    { tag: "NetIncomeLoss", period: "CY2026Q4", state: "read", held: 12, first: 3, revised: 0, dropped: 0, backfill: false },
    { tag: "NetIncomeLoss", period: "CY2026Q3", state: "read", held: 4618, first: 40, revised: 2, dropped: 0, backfill: false },
    { tag: "NetIncomeLoss", period: "CY2025", state: "read", held: 6000, first: 6000, revised: 0, dropped: 0, backfill: true },
    { tag: "Assets", period: "CY2026Q4I", state: "not_published", held: 0, first: 0, revised: 0, dropped: 0, backfill: false },
  ] };
  assert.deepEqual(conceptRows(p), [
    { tag: "NetIncomeLoss", label: "Net income", newestPeriod: "CY2026Q3", companies: 4618, added: 43, revised: 2 },
    { tag: "Assets", label: "Total assets", newestPeriod: null, companies: 0, added: 0, revised: 0 },
  ]);
});

test("a company's numbers are grouped by concept, newest period first", () => {
  const c = { cik: 320193, name: "Apple Inc.", loc: "US-CA", ticker: "AAPL", facts: [
    { tag: "Assets", label: "Total assets", unit: "USD", period: "CY2026Q3I", end: "2026-09-26", val: 404548000000, filing: "f1" },
    { tag: "NetIncomeLoss", label: "Net income", unit: "USD", period: "CY2026Q2", end: "2026-06-27", val: 1, filing: "f2" },
    { tag: "NetIncomeLoss", label: "Net income", unit: "USD", period: "CY2026Q3", end: "2026-09-26", val: 2, filing: "f3" },
  ] };
  assert.deepEqual(factRows(c, CONCEPTS).map((r) => [r.label, r.period, r.amount]), [
    ["Net income", "calendar Q3 2026", "$2"], ["Net income", "calendar Q2 2026", "$1"], ["Total assets", "calendar Q3 2026 balance", "$404.5B"],
  ]);
  assert.equal(companyTitle(c), "Apple Inc. (AAPL)");
  assert.equal(companyTitle({ cik: 5, name: null, loc: null, ticker: null, facts: [] }), "CIK 5");
  assert.equal(conceptLabel("Assets", CONCEPTS), "Total assets");
  assert.equal(conceptLabel("Other", CONCEPTS), "Other");
});

test("a period with its end date names that date, not the end of a calendar quarter still running", () => {
  assert.equal(periodWithEnd("CY2026Q4I", "2026-11-30"), `balance on ${dayWords("2026-11-30")}`);
  assert.equal(periodWithEnd("CY2026Q4", "2026-11-30"), `three months to ${dayWords("2026-11-30")}`);
  assert.equal(periodWithEnd("CY2025", "2025-09-30"), `year to ${dayWords("2025-09-30")}`);
  assert.equal(periodWithEnd("CY2026Q4I", ""), "calendar Q4 2026 balance");
  for (const p of ["CY2026Q4", "CY2026Q4I"]) assert.doesNotMatch(periodLabel(p), /end of/);
});

test("a change is never printed as 0.00%, and two amounts that round alike are written in full", () => {
  assert.equal(fmtPct(revisionPct(404548000000, 404549000000)), "+0.0002%");
  assert.equal(fmtPct(revisionPct(1000000, 999960)), "-0.004%");
  assert.equal(fmtPct(0.0049), "+0.005%");
  assert.equal(fmtPct(0.005), "+0.01%");
  assert.equal(fmtPct(1e-9), "under 0.000001%");
  assert.deepEqual(amountPair(404548000000, 404549000000, "USD"), ["$404,548,000,000", "$404,549,000,000"]);
  assert.deepEqual(amountPair(-14532182000, -14532183000, "shares"), ["-14,532,182,000 shares", "-14,532,183,000 shares"]);
  assert.deepEqual(amountPair(455000000, 456000000, "USD"), ["$455.0M", "$456.0M"]);
  assert.deepEqual(amountPair(null, 5, "USD"), ["—", "$5"]);
});

test("an entry whose number stayed the same is not listed as a changed number, and is counted", () => {
  const r = (val: number | null, prev_val: number | null) => ({
    seen: "2026-12-26T07:00:00Z", tag: "Assets", period: "CY2026Q3I", cik: 1, name: null, ticker: null, end: "2026-09-30",
    val, prev_val, unit: "USD", filing: "f", prev_filing: null,
  });
  const out = changedNumbers([r(5, 5), r(5, 4), r(7, 7), r(0, 3)]);
  assert.deepEqual(out.changed.map((x) => [x.prev_val, x.val]), [[4, 5], [3, 0]]);
  assert.equal(out.sameNumber, 2);
});

test("an item that the last read did not get shows a dash and one sentence, never 0", () => {
  const f = (tag: string, period: string, state: string, held = 0) => ({ tag, period, state, held, first: 0, revised: 0, dropped: 0, backfill: false });
  const skipped = conceptRows({ concepts: CONCEPTS, last_run: run({ status: "skipped_low_disk" }), coverage: [] });
  assert.deepEqual(skipped.map((r) => [r.companies, r.added, r.revised].map(countText)), [["—", "—", "—"], ["—", "—", "—"]]);
  assert.equal(missingCountsLine(skipped, true), "A dash means that the last read didn't get that figure. It does not mean zero.");
  assert.match(missingCountsLine(skipped, false), /nothing is recorded yet/);

  const part = conceptRows({ concepts: CONCEPTS, coverage: [f("NetIncomeLoss", "CY2026Q3", "read", 4618), f("Assets", "CY2026Q3I", "failed")] });
  assert.deepEqual([part[0].companies, part[0].added], [4618, 0], "a night with nothing new is a real 0");
  assert.deepEqual([part[1].companies, part[1].added, part[1].revised], [null, null, null]);
  assert.equal(missingCountsLine(part.slice(0, 1), true), "");

  // the year was read, but its quarters failed: the count of companies is not known
  const year = conceptRows({ concepts: CONCEPTS.slice(0, 1), coverage: [f("NetIncomeLoss", "CY2025", "read", 6000), f("NetIncomeLoss", "CY2026Q3", "failed")] });
  assert.deepEqual([year[0].companies, year[0].added], [null, 0]);
});

test("a ticker list that did not load is not 'no company matches'", () => {
  assert.equal(lookupProblem(404, { error: "no company for that ticker or CIK" }), "none");
  assert.equal(lookupProblem(503, { reason: "ticker_list" }), "tickers");
  assert.equal(lookupProblem(503, null), "error", "a proxy's own 503 says nothing about tickers");
  assert.equal(lookupProblem(500, {}), "error");
  assert.match(LOOKUP_WORDS.tickers, /list of tickers didn't load.*\(CIK\) still works/);
});
