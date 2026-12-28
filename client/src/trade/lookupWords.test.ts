import { test } from "node:test";
import assert from "node:assert/strict";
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
