import { test } from "node:test";
import assert from "node:assert/strict";
import { newestTradingDay } from "./alpacaFeed";

test("the screener's day is the newest bar's day in New York, not today", () => {
  // Alpaca stamps a daily bar at midnight New York
  assert.equal(newestTradingDay(["2026-12-23T05:00:00Z", "2026-12-24T05:00:00Z", undefined, "x"]), "2026-12-24");
  assert.equal(newestTradingDay(["2026-07-10T04:00:00Z"]), "2026-07-10");
  assert.equal(newestTradingDay([]), null);
});
