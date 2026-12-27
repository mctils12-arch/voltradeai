import { test } from "node:test";
import assert from "node:assert/strict";
import { buildAppStoreRows, fmtRank, unreadChartLine, type AppStoreRecord } from "./appStoreRows";

const rank = (ticker: string, chart: "top-free" | "top-grossing", r: number | null, storefront: "us" | "gb" = "us"): AppStoreRecord =>
  ({ t: "rank", ticker, company: ticker, storefront, chart, rank: r });

test("a chart that was not read says so, and only a chart that was read can say outside the top 100", () => {
  // 2026-12-27: the grossing chart was never read, yet every app said "outside top 100"
  const rows = buildAppStoreRows([rank("DUOL", "top-free", 12), rank("YELP", "top-free", null), rank("DUOL", "top-grossing", 3, "gb")]);
  assert.deepEqual(rows.map((r) => [r.ticker, fmtRank(r.usFree), fmtRank(r.usGrossing)]),
    [["DUOL", "#12", "not read"], ["YELP", "outside top 100", "not read"]]);
  assert.match(unreadChartLine(rows), /top grossing chart/);
});

test("no note once both charts were read", () => {
  const rows = buildAppStoreRows([rank("DUOL", "top-free", null), rank("DUOL", "top-grossing", 3)]);
  assert.equal(fmtRank(rows[0].usGrossing), "#3");
  assert.equal(unreadChartLine(rows), "");
  assert.equal(unreadChartLine([]), "");
  const ratingOnly = buildAppStoreRows([{ t: "rating", ticker: "DUOL", company: "D", avgRating: 4.7, ratingCount: 9 }]);
  assert.match(unreadChartLine(ratingOnly), /neither/);
});
