import { test } from "node:test";
import assert from "node:assert/strict";
import {
  amendmentWords, auctionLabel, auctionRateText, daysToCoverText, gnssResultLine, gnssSinceAugustLine, isShareClassOnly, noHoldingsReason,
  signedWhole, splitByMonthAge, spreadDateNote, underlierLabel,
} from "./pageFigures";

test("a change that rounds to nothing is 0, with no sign", () => {
  assert.deepEqual([-0.4, 0.4, 0, -0, -3.6, 2.5].map(signedWhole), ["0", "0", "0", "0", "-4", "+3"]);
});

test("FINRA's cap reads as a lower bound", () => {
  assert.equal(daysToCoverText(999.99), "1,000 or more"); // what FINRA prints for every row past its ceiling
  assert.equal(daysToCoverText(999.9), "999.9");
  assert.equal(daysToCoverText(12.34), "12.3");
});

test("a share class is not shown as the name of a stock", () => {
  for (const n of ["COM", "SPONSORED ADS", "Common Stock", "CL A", "COM CL B", "ORD SHS", "COM NEW", "SPON ADR"]) assert.ok(isShareClassOnly(n), n);
  for (const n of ["APPLE INC", "COMCAST CORP", "ALPHABET INC CL A", "NEW YORK TIMES CO", "COM E TOYS", "UNITED PARCEL SERVICE", "A", ""]) assert.ok(!isShareClassOnly(n), n);
  assert.equal(underlierLabel("COM", "US0378331005"), "US0378331005 (COM shares, issuer not named)");
  assert.equal(underlierLabel("APPLE INC", "US0378331005"), "APPLE INC");
  assert.equal(underlierLabel("", "US0378331005"), "US0378331005 (no name given)");
  assert.equal(underlierLabel(null, ""), "—");
});

test("a spread says when the yields beside it are for another day", () => {
  const s = (id: string, d: string) => ({ id, label: id, latest: { d } });
  const series = [s("DGS2", "2026-12-22"), s("DGS10", "2026-12-22"), s("DGS3MO", "2026-12-24"), s("T10Y2Y", "2026-12-24"), s("T10Y3M", "2026-12-24")];
  assert.match(spreadDateNote("T10Y2Y", series), /for 2026-12-22, so they don't subtract/);
  assert.match(spreadDateNote("T10Y3M", series), /2026-12-22/);
  assert.equal(spreadDateNote("DGS10", series), "");
  assert.equal(spreadDateNote("T10Y2Y", [s("DGS2", "2026-12-24"), s("DGS10", "2026-12-24"), s("T10Y2Y", "2026-12-24")]), "");
});

test("one empty line worth $0 is not a position", () => {
  const f = { submissionType: "13F-HR", entryTotal: 1, valueTotal: 0, holdings: [{ value: 0, shares: 0 }] };
  assert.equal(noHoldingsReason(f), "none");
  assert.equal(noHoldingsReason({ ...f, holdings: null }), "none");
  assert.equal(noHoldingsReason({ ...f, entryTotal: 0, valueTotal: null, holdings: null }), "none");
  assert.equal(noHoldingsReason({ ...f, submissionType: "13F-NT", entryTotal: null, valueTotal: null, holdings: null }), "notice");
  // a real position rounded down to $0 stays a position
  assert.equal(noHoldingsReason({ ...f, holdings: [{ value: 0, shares: 400 }] }), null);
  assert.equal(noHoldingsReason({ ...f, valueTotal: 5000, holdings: [{ value: 5000, shares: 1 }] }), null);
  assert.equal(noHoldingsReason({ ...f, entryTotal: null, valueTotal: null, holdings: null }), null);
});

test("an inflation-protected note is told apart, and a sale without a rate says n/a", () => {
  const note = { type: "Note", term: "10-Year", reopening: true, high_yield: 2.7, high_discount_rate: null };
  assert.equal(auctionLabel({ ...note, inflation_indexed: true }), "Note 10-Year, inflation-protected (more of an earlier issue)");
  assert.equal(auctionRateText({ ...note, inflation_indexed: true }), "2.700% real yield");
  assert.equal(auctionRateText({ ...note, inflation_indexed: false }), "2.700%");
  assert.equal(auctionRateText({ ...note, type: "Bill", high_yield: null, high_discount_rate: 3.91 }), "3.910% discount");
  assert.equal(auctionLabel({ ...note, reopening: false, floating_rate: true }), "Note 10-Year, floating rate");
  assert.equal(auctionRateText({ ...note, high_yield: null }), "n/a");
  assert.equal(auctionRateText({ ...note, high_yield: null, high_discount_margin: 0.075 }), "0.075% over the 13-week bill");
});

test("a country that stopped reporting years ago is listed apart, newest first", () => {
  const rows = [{ a: "US", period: "2026-08" }, { a: "RU", period: "2009-12" }, { a: "JP", period: "2025-08" }, { a: "AO", period: "2025-07" }];
  const { current, older } = splitByMonthAge(rows, "2026-08");
  assert.deepEqual(current.map((r) => r.a), ["US", "JP"]);
  assert.deepEqual(older.map((r) => r.a), ["AO", "RU"]);
  assert.deepEqual(splitByMonthAge(rows).current.map((r) => r.a), ["US", "JP"]);
  assert.deepEqual(splitByMonthAge([]), { current: [], older: [] });
});

test("the GPS result follows the heights in the table, and a fall shows as a fall", () => {
  const b = (band: string, k: number, n: number, elevated: boolean, expected_to_elevate = true) => ({ band, candidate_k: k, candidate_n: n, elevated, expected_to_elevate });
  assert.match(gnssResultLine([b("cruise", 36, 1000, true), b("mid", 103, 10000, true)]), /higher at cruising and middle height\.$/);
  assert.match(gnssResultLine([b("cruise", 36, 1000, true), b("mid", 1, 1000, false)]), /at cruising height, but not at middle height/);
  assert.match(gnssResultLine([b("cruise", 36, 1000, true), b("ground", 9, 10, true, false)]), /don't count this as a finding/);
  assert.match(gnssResultLine([b("cruise", 0, 1000, false)]), /not clearly higher/);
  const line = gnssSinceAugustLine([b("cruise", 36, 1000, true), b("low", 1, 10, false, false), b("mid", 103, 10000, true)]);
  assert.match(line, /1\.0% at middle height \(4\.3% in August 2026\)/);
  assert.doesNotMatch(line, /strengthen/);
  assert.equal(gnssSinceAugustLine([]), "");
});

test("an amended 13F says whether it adds to the earlier filing or replaces it", () => {
  assert.equal(amendmentWords({ submissionType: "13F-HR" }), null);
  assert.match(amendmentWords({ submissionType: "13F-HR/A", amendmentType: "NEW HOLDINGS" })!, /^adds to/);
  assert.match(amendmentWords({ submissionType: "13F-HR/A", amendmentType: "RESTATEMENT" })!, /^replaces/);
  assert.match(amendmentWords({ submissionType: "13F-HR/A" })!, /^changes/); // saved before the type was read
});
