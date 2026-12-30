// The Trade page names no win rate it has no record for (2026-12-27).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const page = (name: string) => readFileSync(new URL(`./${name}`, import.meta.url), "utf8");

test("no typed-in win rate or profit odds on the analyze panels", () => {
  assert.doesNotMatch(page("analyze.tsx"), /~\s?\d+(-\d+)?%\s*(<\/strong>)?\.?\s*(win rate|profit probability|probability of)|win rate for (selling|buying)/i);
});

test("a report without filings says so", () => {
  assert.match(page("research.tsx"), /!filing && <ReadRow label="Filings" value="Not available right now"/);
});

test("conviction is out of 100 and the row note starts at the 500 it draws", () => {
  assert.match(page("research.tsx"), /conviction\?\.toFixed\(0\)\}\/100/);
  assert.match(page("scanner.tsx"), /sorted\.length > 500/);
});
