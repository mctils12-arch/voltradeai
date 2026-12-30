// Pages that hid an error or showed an empty box (site review, 2026-12-28).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { parseHops } from "../../../server/entityGraph";
import { needsSymbolLine } from "../trade/tradeSections";
import { etfSourceLine } from "./etfWords";
import { missingLine } from "./insightWords";
import { scannerGapLine } from "./scannerWords";
import { noPriceLine } from "./sectorHeatmapGuards";
import { hasStreamName, streamName } from "./streamWords";

const here = path.dirname(new URL(import.meta.url).pathname);
const page = (rel: string) => readFileSync(path.resolve(here, "..", rel), "utf8");

test("an outage is never told as a fact about the stock", () => {
  for (const r of ["yfinance unavailable", "yfinance fetch failed", "history fetch failed", "options chain fetch failed"]) {
    assert.match(missingLine(r, "No options data for this stock."), /could not be loaded right now/);
  }
  for (const r of ["empty chain", "insufficient history", undefined]) assert.equal(missingLine(r, "None."), "None.");
});

test("the scanner says which list it could not read", () => {
  assert.equal(scannerGapLine([]), null);
  assert.equal(scannerGapLine(undefined), null);
  assert.match(scannerGapLine(["active", "movers"])!, /a few large, well-known stocks/);
  assert.match(scannerGapLine(["movers"])!, /biggest movers didn't load/);
  assert.match(scannerGapLine(["prices"])!, /Some prices/);
});

test("the scanner route checks both lists and never turns an unknown change into 0%", () => {
  const routes = readFileSync(path.resolve(here, "../../../server/routes.ts"), "utf8");
  const r = routes.slice(routes.indexOf('app.get("/api/market/scanner"'), routes.indexOf('app.get("/api/market/sectors"'));
  assert.match(r, /const active = await readList\(activeRes\);\s*const movers = await readList\(moversRes\);/);
  assert.match(r, /prev\.c > 0 \? .* : null;/);
  assert.match(r, /upstreamError = e instanceof Error/, "a price read that throws is an error, not an empty market");
  assert.doesNotMatch(r, /catch \{\}/);
});

test("sectors with no price are named", () => {
  assert.equal(noPriceLine([]), null);
  assert.equal(noPriceLine(["Energy"]), "No price yet for Energy.");
  assert.equal(noPriceLine(["Energy", "Utilities", "Materials"]), "No price yet for Energy, Utilities and Materials.");
});

test("a watchlist, or an account, that did not load is not shown as empty or signed out", () => {
  const w = page("pages/watchlist.tsx");
  assert.ok(w.indexOf("watchlistFailed ?") > 0 && w.indexOf("watchlistFailed ?") < w.indexOf("Your watchlist is empty"));
  const k = page("pages/apikeys.tsx");
  assert.match(k, /\.catch\(\(\) => setMeFailed\(true\)\)/);
  assert.doesNotMatch(k, /catch\(\(\) => setMe\(\{ authenticated: false \}\)\)/);
});

test("zero hops means zero, and rubbish means one", () => {
  assert.deepEqual(["0", "2", "9", "-1", "x", undefined].map(parseHops), [0, 2, 3, 0, 1, 1]);
});

test("a section that needs a symbol says so when the screener opens in its place", () => {
  assert.match(needsSymbolLine("research", null)!, /^Research needs a symbol/);
  assert.equal(needsSymbolLine("research", "AAPL"), null);
  assert.equal(needsSymbolLine("news", null), null);
  assert.equal(needsSymbolLine("options", null), null, "the page opens here, and its heading already asks for a symbol");
});

test("the fund page credits the source that really answered", () => {
  assert.match(etfSourceLine("nasdaq"), /comes from NASDAQ/);
  assert.match(etfSourceLine("yfinance_top_n"), /the full list didn't load/);
  assert.doesNotMatch(etfSourceLine("none"), /NASDAQ|holdings/);
});

test("every source on the data sources page has a name, not an id", () => {
  const dir = path.resolve(here, "../../../datacore/manifests");
  for (const f of readdirSync(dir).filter((x) => x.endsWith(".json"))) {
    const id = f.replace(/\.json$/, "");
    assert.match(streamName(id), /^[A-Z][^_]*$/, id);
    assert.ok(hasStreamName(id), `${id} has no name`);
  }
  assert.equal(streamName("new_source"), "New source");
});

test("no page links to a part of the front page that does not exist", () => {
  const home = page("pages/home.tsx");
  assert.doesNotMatch(home, /href="\/#bot"/);
  assert.match(home, /href="\/about"/);
});
