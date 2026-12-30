import { test } from "node:test";
import assert from "node:assert/strict";
import { contractsHeldLine, contractsLine, contractsLoadedLine, noAwardsLine, shownLine } from "./contractsView";
import { contractsForPage, largestContracts } from "../../../server/usaSpending";

test("the headline says how many of the whole are on the page", () => {
  assert.equal(contractsLine(6432, 500, 120), "The 500 largest of 6,432 contract actions from the last few days. 120 of these 500 match a listed company.");
  assert.equal(contractsLine(2, 2, 1), "2 contract actions from the last few days. 1 matches a listed company.");
});

test("the list says when it is cut", () => {
  assert.equal(shownLine(100, 412), "Showing the 100 largest of 412");
  assert.equal(shownLine(37, 37), "Showing all 37");
});

test("the server really sends the largest, a large cut included, whatever order the feed came in", () => {
  const rows = [30_000, 9_000_000, 25_000, -8_000_000, 40_000].map((amt) => ({ amt }));
  assert.deepEqual(largestContracts(rows, 3).map((r) => r.amt), [9_000_000, -8_000_000, 40_000]);
  assert.equal(rows[0].amt, 30_000, "the held list is not reordered");
});

test("listed companies are picked before the cut, so a smaller one is not lost behind 500 large unlisted ones", () => {
  const rows = [
    ...Array.from({ length: 6 }, (_, i) => ({ amt: 9_000_000 + i, tkr: null })),
    ...Array.from({ length: 4 }, (_, i) => ({ amt: 50_000 + i, tkr: "ABC" })),
  ];
  const p = contractsForPage(rows, 3);
  assert.deepEqual(p.contracts.map((c) => c.amt), [9_000_005, 9_000_004, 9_000_003, 50_003, 50_002, 50_001]);
  assert.deepEqual([p.listedTotal, p.listedSent], [4, 3]);
  assert.equal(contractsForPage(rows, 100).contracts.length, 10, "each row once");
});

test("the page says what it holds and which part the list covers", () => {
  assert.equal(contractsHeldLine(6432, 612), "6,432 contract actions from the last few days, 612 of them by listed companies.");
  const c = { total: 6432, sent: 900, listedTotal: 612, listedSent: 500 };
  assert.equal(contractsLoadedLine(c, true), "This list and its search cover the 500 largest of the 612 by listed companies.");
  assert.equal(contractsLoadedLine(c, false), "This list and its search cover 900 of the 6,432: the largest, and the largest by listed companies.");
  assert.equal(contractsLoadedLine({ ...c, listedTotal: 300, listedSent: 300 }, true), "", "every listed company's award is in the list");
});

test("an empty list says whether the listed-companies box is the reason", () => {
  assert.equal(noAwardsLine(500, true, true, 12), 'None of the listed companies\' awards match your search. Uncheck "Listed companies only" to see the 12 other awards that do.');
  assert.equal(noAwardsLine(500, true, true, 1), 'None of the listed companies\' awards match your search. Uncheck "Listed companies only" to see the one other award that does.');
  assert.equal(noAwardsLine(500, true, false, 500), 'None of these awards went to a listed company. Uncheck "Listed companies only" to see the 500 other awards.');
  assert.equal(noAwardsLine(500, true, true, 0), "None of these awards match your search, from listed companies or any other.");
  assert.equal(noAwardsLine(500, false, true, 0), "None of these awards match your search.");
  assert.equal(noAwardsLine(0, true, false, 0), "No contract actions are on file for the last few days.");
});
