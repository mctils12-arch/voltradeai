import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { filterLine, passesFilter } from "./scannerWords";

test("each filter says what it leaves out, and leaves out just that", () => {
  assert.equal(filterLine("all"), null);
  assert.equal(filterLine("gainers"), "Gainers shows stocks up more than 1%. Smaller moves are left out.");
  assert.equal(filterLine("losers"), "Losers shows stocks down more than 1%. Smaller moves are left out.");
  assert.equal(filterLine("high_volume"), "High volume shows stocks with more than 2 million shares traded.");
  const s = (change_pct: number | null, volume = 0) => ({ change_pct, volume });
  assert.equal(passesFilter("gainers", s(0.8)), false);
  assert.equal(passesFilter("gainers", s(1.2)), true);
  assert.equal(passesFilter("losers", s(-1)), false);
  assert.equal(passesFilter("losers", s(-1.01)), true);
  assert.equal(passesFilter("losers", s(null)), false);
  assert.equal(passesFilter("high_volume", s(0, 2_000_000)), false);
  assert.equal(passesFilter("high_volume", s(0, 2_000_001)), true);
  assert.equal(passesFilter("all", s(null)), true);
});

test("a refresh that fails keeps the stocks on the page, with their time", () => {
  const page = readFileSync(path.resolve(import.meta.dirname, "../pages/scanner.tsx"), "utf8");
  assert.match(page, /isError && tickers\.length === 0 \? \(/, "the failure takes the page only when there is nothing to show");
  assert.match(page, /isError && tickers\.length > 0 && <Notice tone="warn">\{staleLine\(dataUpdatedAt\)\}<\/Notice>/);
});

test("the watchlist changes the cached answer too, so coming back shows the change", () => {
  const page = readFileSync(path.resolve(import.meta.dirname, "../pages/watchlist.tsx"), "utf8");
  assert.match(page, /queryClient\.setQueryData<\{ tickers: string\[\] \}>\(LIST_KEY/);
  assert.match(page, /useState<string\[\]>\(\(\) => readKept\(VISITOR_LIST, asSymbols\) \?\? \[\]\)/);
  assert.match(page, /writeKept\(VISITOR_LIST, next\)/);
});
