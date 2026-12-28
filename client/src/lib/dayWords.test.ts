import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { dayWords, monthWords } from "./dayWords";

test("a day reads the way people write it, and keeps the year only when it is another one", () => {
  assert.equal(dayWords("2026-12-24", 2026), "Dec 24");
  assert.equal(dayWords("2025-12-04", 2026), "Dec 4, 2025");
  assert.equal(dayWords("From 2026-01-02 to 2026-12-24.", 2026), "From Jan 2 to Dec 24.");
  assert.equal(dayWords("2026-12-06 4:40 PM EST", 2026), "Dec 6 4:40 PM EST");
});

test("nothing that isn't a day is touched, and no date stays no date", () => {
  assert.equal(dayWords(null), "");
  assert.equal(dayWords(undefined), "");
  assert.equal(dayWords("2026-13-01", 2026), "2026-13-01");
  assert.equal(dayWords("2026-12-24T10:00:00Z", 2026), "2026-12-24T10:00:00Z");
  assert.equal(dayWords("CY2026Q3"), "CY2026Q3");
});

test("a month reads as a month", () => {
  assert.equal(monthWords("2026-10"), "Oct 2026");
  assert.equal(monthWords("2026-13"), "2026-13");
  assert.equal(monthWords(null), "");
});

test("the data pages don't print a stored date as it is", () => {
  const dir = path.join(import.meta.dirname, "../pages");
  const field = "(?:date|report_date|record_date|settlement_date|trade_date|newest_date|latest_date|fail_date|oos_date|rescind_date|auction_date|last_update_date|map_date|week_start|month_start|base_date|horizon_end|latestWeek)";
  const raw = new RegExp(`(?:>|\\s|\\$|\\()\\{[A-Za-z_][\\w.?!]*\\.${field}(?:\\s*(?:\\?\\?|\\|\\|)\\s*"—")?\\}`);
  const bad: string[] = [];
  for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".tsx") && !x.includes(".test.") && x !== "datamap.tsx")) { // the map has its own formatters
    fs.readFileSync(path.join(dir, f), "utf8").split("\n").forEach((line, i) => {
      if (raw.test(line) && !/\bkey=|\/api\//.test(line)) bad.push(`${f}:${i + 1} ${line.trim().slice(0, 90)}`);
    });
  }
  assert.deepEqual(bad, [], "wrap these in dayWords()");
});
