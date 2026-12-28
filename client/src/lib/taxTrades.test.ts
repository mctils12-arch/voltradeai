import { test } from "node:test";
import assert from "node:assert/strict";
import { STATES, STATE_RATES_AS_OF, stateListWord, stateNote } from "./stateTax";
import { countedTrades, incomeToFix, tradesToFix, uncertainTrades } from "./taxTrades";

const t = (o: object = {}) => ({ symbol: "AAA", account: "taxable", buy_date: "2025-01-02", sell_date: "2026-03-04", proceeds: "100", cost_basis: "60", ...o });
const blank = t({ buy_date: "", sell_date: "", proceeds: "", cost_basis: "" });

test("a trade with money but no sell date stops the estimate and is named", () => {
  assert.equal(tradesToFix([t(), t({ sell_date: "" })]), "Trade 2 has no sell date. Add it, or enter only the buy date for shares you still hold.");
  assert.match(tradesToFix([t({ sell_date: "" }), t({ sell_date: "" }), t({ sell_date: "" })])!, /^Trades 1, 2 and 3 have no sell date/);
  assert.match(tradesToFix([t({ buy_date: "2026-05-01" })])!, /sold before the buy date/);
});

test("an empty row is no trade: income alone can still be estimated", () => {
  assert.equal(tradesToFix([blank]), null);
  assert.deepEqual(countedTrades([blank, t()]), [t()]);
});

test("shares still held go in with a buy date alone, and need a symbol", () => {
  const held = t({ sell_date: "", proceeds: "" });
  const dateOnly = t({ sell_date: "", proceeds: "", cost_basis: "" });
  assert.equal(tradesToFix([t(), held, dateOnly]), null);
  assert.deepEqual(countedTrades([held, dateOnly, blank]), [held, dateOnly]);
  assert.match(tradesToFix([t({ symbol: "", sell_date: "", proceeds: "" })])!, /^Trade 1 is shares you still hold. Add the symbol/);
});

test("amounts and income below zero, and a rate over 100, are refused", () => {
  assert.match(tradesToFix([t({ proceeds: "-5" })])!, /^Trade 1 has an amount below zero/);
  assert.match(incomeToFix({ w2: "-1", inc1099: "", stateRate: "" })!, /W-2/);
  assert.match(incomeToFix({ w2: "", inc1099: "", stateRate: "450" })!, /between 0 and 100/);
  assert.equal(incomeToFix({ w2: "", inc1099: "", stateRate: "4.5" }), null);
});

test("a missing buy date is said beside the result, except in a sheltered account", () => {
  assert.match(uncertainTrades([t({ buy_date: "" })])!, /^Trade 1 has no buy date, so it is counted as short-term/);
  assert.equal(uncertainTrades([t({ buy_date: "", account: "roth_ira" }), t()]), null);
});

test("fifty states and DC, 2026 rates, and a word for the ones that treat gains differently", () => {
  assert.equal(STATES.length, 51);
  assert.equal(new Set(STATES.map((s) => s.code)).size, 51);
  assert.match(STATE_RATES_AS_OF, /2026/);
  const by = (c: string) => STATES.find((s) => s.code === c)!;
  assert.equal(by("NC").rate, 3.99);
  assert.equal(stateListWord(by("NC")), "3.99%");
  assert.equal(stateListWord(by("TX")), "no tax");
  assert.notEqual(stateListWord(by("WA")), "no tax");
  assert.match(stateNote("WA")!, /leaves that tax out/);
  assert.equal(by("MO").rate, 0);
  assert.equal(stateNote("TX"), null);
});
