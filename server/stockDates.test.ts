import test from "node:test";
import assert from "node:assert/strict";
import { parseDividends, parseReportDays } from "./stockDates";
import { joinShutdownYears, shutdownYear, _resetShutdownsForTests, refreshShutdowns, shutdownsFor, type ReactorStatusRow } from "./nrcReactorStatus";
import { chartBarsQueries } from "./alpacaFeed";

test("report days: only 8-Ks that carry Item 2.02, once a day, with the filing's own address", () => {
  const recent = {
    form: ["8-K", "8-K", "10-Q", "8-K", "8-K/A"], items: ["2.02,9.01", "5.02", "", "2.02", "2.02"], filingDate: ["2026-11-05", "2026-10-01", "2026-11-05", "2026-08-06", "2026-08-07"],
    accessionNumber: ["0001868275-26-000101", "0001868275-26-000090", "x", "0001868275-26-000070", "0001868275-26-000071"], primaryDocument: ["ceg-20261105.htm", "a.htm", "", "../evil", ""],
  };
  assert.deepEqual(parseReportDays({ filings: { recent } }, 1868275), [
    { day: "2026-08-06", url: "https://www.sec.gov/Archives/edgar/data/1868275/000186827526000070/0001868275-26-000070-index.htm" },
    { day: "2026-11-05", url: "https://www.sec.gov/Archives/edgar/data/1868275/000186827526000101/ceg-20261105.htm" },
  ]);
  assert.deepEqual(parseReportDays(null, 1), []);
});

test("dividends: this symbol's cash dividends by ex-date", () => {
  const got = parseDividends({ corporate_actions: { cash_dividends: [
    { symbol: "CEG", rate: 0.3878, ex_date: "2026-11-17" }, { symbol: "CEG", rate: "0.3878", ex_date: "2026-08-18" }, { symbol: "CEGX", rate: 1, ex_date: "2026-08-18" }, { symbol: "CEG", rate: 0, ex_date: "2026-05-18" },
  ] }, next_page_token: "n" }, "CEG");
  assert.deepEqual(got, { days: [{ day: "2026-08-18", amount: 0.3878 }, { day: "2026-11-17", amount: 0.3878 }], next: "n" });
});

const row = (date: string, unit: string, power: number | null): ReactorStatusRow => ({ date, unit, power });
test("shutdowns: runs over report days, joined across New Year, and never across a year that wasn't read", () => {
  const y25 = shutdownYear([row("2025-12-29", "A 1", 100), row("2025-12-30", "A 1", 0), row("2025-12-31", "A 1", 0), row("2025-12-31", "B 1", 0)])!;
  const y26 = shutdownYear([row("2026-01-01", "A 1", 0), row("2026-01-01", "B 1", 90), row("2026-01-02", "A 1", 0), row("2026-01-04", "A 1", 0), row("2026-01-05", "A 1", 3), row("2026-01-06", "A 1", null), row("2026-01-07", "A 1", 0)])!;
  assert.deepEqual(y26.runs, [{ unit: "A 1", from: "2026-01-01", to: "2026-01-04" }, { unit: "A 1", from: "2026-01-07", to: "2026-01-07" }]);
  const all = joinShutdownYears(new Map([[2023, y25], [2025, y25], [2026, y26]]), new Set(["A 1"]))!;
  assert.equal(all.from, "2025-12-29"); assert.equal(all.through, "2026-01-07");
  assert.deepEqual(all.runs, [{ unit: "A 1", from: "2025-12-30", to: "2026-01-04" }, { unit: "A 1", from: "2026-01-07", to: "2026-01-07" }]);
  assert.equal(joinShutdownYears(new Map(), new Set(["A 1"])), null);
});

test("shutdowns: a year that fails to load shortens the record instead of reading as no shutdowns", async () => {
  _resetShutdownsForTests();
  const asked: string[] = [];
  const get = async (url: string) => { asked.push(url); const y = url.match(/(\d{4})PowerStatus/)![1]; return { ok: y !== "2024", status: y !== "2024" ? 200 : 503, text: async () => `ReportDt|Unit|Power\n6/1/${y} 12:00:00 AM|A 1|0\n6/2/${y} 12:00:00 AM|A 1|100\n` }; };
  const now = Date.parse("2026-12-29T18:00:00Z");
  await refreshShutdowns(get, now);
  assert.equal(asked.length, 11); assert.match(asked[0], /2026PowerStatus/);
  const got = shutdownsFor(new Set(["A 1"]));
  assert.equal(got.from, "2025-06-01"); assert.equal(got.runs.length, 2); assert.equal(got.reading, false);
  await refreshShutdowns(get, now + 60_000); assert.equal(asked.length, 11, "not asked again at once");
  await refreshShutdowns(get, now + 7 * 3600_000); assert.deepEqual(asked.slice(11).map((u) => u.match(/(\d{4})PowerStatus/)![1]), ["2026", "2024"], "then only what is missing or may have grown");
  _resetShutdownsForTests();
});

test("chart bars: the whole market's daily bars through yesterday, IEX if refused; everything else as before", () => {
  const now = Date.parse("2026-12-30T01:00:00Z"); // still the 29th in New York
  assert.deepEqual(chartBarsQueries("1Day", 10000, "2016-01-01", now), [
    "timeframe=1Day&limit=10000&start=2016-01-01&adjustment=split&end=2026-12-28&feed=sip", "timeframe=1Day&limit=10000&start=2016-01-01&adjustment=split&feed=iex"]);
  assert.deepEqual(chartBarsQueries("1Hour", 300, undefined, now), ["timeframe=1Hour&limit=300&adjustment=split&feed=iex"]);
  assert.deepEqual(chartBarsQueries("5Min", 2000, "2026-12-19", now), ["timeframe=5Min&limit=2000&start=2026-12-19&adjustment=split&feed=iex"]);
  assert.equal(chartBarsQueries("1Day", 5, "2026-12-29", now).length, 1);
  assert.equal(chartBarsQueries("1Day", 5, "x&feed=sip", now)[0], "timeframe=1Day&limit=5&adjustment=split&feed=iex");
});
