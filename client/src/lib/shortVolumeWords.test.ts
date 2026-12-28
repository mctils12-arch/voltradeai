import { test } from "node:test";
import assert from "node:assert/strict";
import { historyCount, noHistoryLine } from "./shortVolumeWords";

test("an empty record is not blamed on the ticker", () => {
  assert.match(noHistoryLine("AAPL", 0), /hold none of FINRA's daily files yet/);
  assert.doesNotMatch(noHistoryLine("AAPL", 0), /Check the ticker/);
});

test("an unknown ticker says how many trading days were searched", () => {
  assert.match(noHistoryLine("ZZZZ", 90), /for ZZZZ in the last 90 trading days we hold\. Check the ticker\./);
  assert.match(noHistoryLine("ZZZZ", 1), /in the one trading day we hold/);
  assert.match(noHistoryLine("ZZZZ", undefined), /in the files we hold\. Check the ticker\./);
});

test("the count is of trading days", () => {
  assert.equal(historyCount(62, "AAPL"), "62 trading days for AAPL");
  assert.equal(historyCount(1, "AAPL"), "1 trading day for AAPL");
});
