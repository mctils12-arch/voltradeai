import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { volSpan } from "./VolYear";
import { NOT_A_SYMBOL, lookupStatus, symbolFromInput } from "./lookupWords";

test("a dollar sign and stray spaces are not part of the symbol", () => {
  assert.equal(symbolFromInput("$AAPL"), "AAPL");
  assert.equal(symbolFromInput(" $ brk.b "), "BRK.B");
  assert.equal(symbolFromInput("spy"), "SPY");
});

test("what is not a symbol gives null, so the page can say what to type", () => {
  for (const raw of ["", "$", "apple inc", "123", "$$AAPL", "AAPL?"]) assert.equal(symbolFromInput(raw), null, raw);
  assert.equal(NOT_A_SYMBOL, "Type a symbol such as AAPL or BRK.B");
});

test("the line a screen reader hears", () => {
  assert.equal(lookupStatus(null, false, null), "");
  assert.equal(lookupStatus("AAPL", true, null), "Loading AAPL");
  assert.equal(lookupStatus("AAPL", false, 1230.1), "AAPL loaded, $1,230.10");
  assert.equal(lookupStatus("AAPL", false, null), "", "a failure is said by its own alert");
});

test("the volatility picture says how much time it covers", () => {
  assert.equal(volSpan(252).start, "A year ago");
  assert.deepEqual(volSpan(80), { title: "80 trading days of volatility", over: "the past 80 trading days", start: "79 trading days ago" });
});

test("a chart whose next stock has a shorter history still draws with the mouse at rest on the old end", () => {
  const src = readFileSync(new URL("./VolYear.tsx", import.meta.url), "utf8");
  assert.match(src, /Math\.min\(at \?\? series\.length - 1, series\.length - 1\)/);
});

test("the page's own reader decides what the look-up box accepts, so BRK.B opens from every view", () => {
  const src = readFileSync(new URL("./TradePage.tsx", import.meta.url), "utf8");
  assert.match(src, /<LookupBox .*reads=\{symbolFromInput\} hint=\{NOT_A_SYMBOL\}/);
});
