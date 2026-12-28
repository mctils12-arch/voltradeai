// Data pages from a keyboard and a screen reader: one heading a page, filters
// that say which one is on, rows that open with Enter and Space.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const read = (f: string) => fs.readFileSync(path.join(import.meta.dirname, f), "utf8");
const pages = fs.readdirSync(import.meta.dirname).filter((f) => f.endsWith(".tsx") && f !== "datamap.tsx" && read(f).includes('className="vt-filings-page"'));

test("every data page has one h1, its title, and its parts are h2", () => {
  assert.ok(pages.length >= 50, `found ${pages.length}`);
  for (const f of pages) {
    const src = read(f);
    assert.equal((src.match(/<h1 className="vt-filings-title">/g) ?? []).length, 1, f);
    assert.equal((src.match(/<h1\b/g) ?? []).length, 1, f);
    assert.doesNotMatch(src, /<div className="vt-filings-title"/, f);
    assert.doesNotMatch(src, /vt-quality-section-head">\s*<span>/, f);
  }
});

test("a filter is a button that is pressed or not; only a row of tabs that opens a panel is a tab", () => {
  for (const f of pages) assert.doesNotMatch(read(f), /role="tab"|role="tablist"/, f);
  for (const f of ["filings.tsx", "portDwell.tsx", "nrcReactorStatus.tsx", "streams.tsx", "graph.tsx", "signalLadder.tsx"]) assert.match(read(f), /aria-pressed=\{/, f);
});

test("a row that opens something does so from the keyboard, with Enter and Space alike", () => {
  assert.match(read("edgar13f.tsx"), /\{\.\.\.pressRow\(\(\) => setSelected\(/);
  assert.match(read("shortvol.tsx"), /\{\.\.\.pressRow\(\(\) => openHistory\(r\.symbol\)\)\}/);
  for (const f of ["edgar13f.tsx", "shortvol.tsx"]) assert.doesNotMatch(read(f), /<tr[^>]*\bonClick=/, f);
});

test("a look-up is still there after a refresh, and its answer is announced", () => {
  for (const f of ["shortvol.tsx", "attention.tsx", "cot.tsx", "xbrlFundamentals.tsx", "graph.tsx"]) {
    const src = read(f);
    assert.match(src, /readKept\(KEPT, as\w+\)/, f);
    assert.match(src, /className="sr-only" role="status"/, f);
  }
  const keys = ["shortvol.tsx", "attention.tsx", "cot.tsx", "xbrlFundamentals.tsx", "graph.tsx"].map((f) => /const KEPT = "([^"]+)"/.exec(read(f))?.[1]);
  assert.equal(new Set(keys).size, 5, "each page keeps its own");
});
