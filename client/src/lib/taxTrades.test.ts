import { test } from "node:test";
import assert from "node:assert/strict";
import { STATES, STATE_RATES_AS_OF, stateListWord, stateNote } from "./stateTax";
import { countedTrades, tradesToFix, uncertainTrades } from "./taxTrades";

const t = (o: object = {}) => ({ account: "taxable", buy_date: "2025-01-02", sell_date: "2026-03-04", proceeds: "100", cost_basis: "60", ...o });
const blank = t({ buy_date: "", sell_date: "", proceeds: "", cost_basis: "" });

test("a trade with money but no sell date stops the estimate and is named", () => {
  assert.equal(tradesToFix([t(), t({ sell_date: "" })]), "Trade 2 has no sell date. Add it, or clear the amounts.");
  assert.match(tradesToFix([t({ sell_date: "" }), t({ sell_date: "" }), t({ sell_date: "" })])!, /^Trades 1, 2 and 3 have no sell date/);
  assert.match(tradesToFix([t({ buy_date: "2026-05-01" })])!, /sold before the buy date/);
});

test("an empty row is no trade: income alone can still be estimated", () => {
  assert.equal(tradesToFix([blank]), null);
  assert.deepEqual(countedTrades([blank, t()]), [t()]);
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
