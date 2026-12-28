import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { headlineTarget, planProblem, priceWords, taxShare, type PlanTarget } from "./tradePlan";

const OK = { account: "25000", riskPct: "1", entry: "", stop: "", stopMult: "2", targetPrice: "", direction: "long" };

test("usable inputs pass, with or without prices", () => {
  for (const more of [{}, { stopMult: "" }, { riskPct: "100" }, { entry: "100", stop: "95" }, { entry: "100", stop: "105", direction: "short" }, { stop: "95" }]) {
    assert.equal(planProblem({ ...OK, ...more }), null, JSON.stringify(more));
  }
});

test("each unusable input gets one plain line", () => {
  const risk = "Risk per trade must be more than 0% and no more than 100%.";
  for (const [more, says] of [
    [{ riskPct: "0" }, risk], [{ riskPct: "" }, risk], [{ riskPct: "-1" }, risk], [{ riskPct: "101" }, risk],
    [{ account: "" }, "Enter your account value, above $0."], [{ account: "-5" }, "Enter your account value, above $0."],
    [{ entry: "-1" }, "The entry price must be a price above $0."], [{ stop: "0" }, "The stop must be a price above $0."],
    [{ targetPrice: "0" }, "The target must be a price above $0."], [{ stopMult: "0" }, "The auto stop must be more than 0 daily moves."],
    [{ entry: "100", stop: "110" }, "A long trade needs its stop below the entry price of $100.00. Yours is $110.00."],
    [{ entry: "100", stop: "90", direction: "short" }, "A short trade needs its stop above the entry price of $100.00. Yours is $90.00."],
  ] as const) assert.equal(planProblem({ ...OK, ...more }), says, JSON.stringify(more));
});

test("the visitor's own target leads, then 2R, then what there is", () => {
  const at = (r: number, own = false): PlanTarget => ({ r, own, price: 1, gain_per_share: 1, total_gain: 1, gain_pct: 1 });
  assert.equal(headlineTarget([at(1), at(2), at(3), at(3.7, true)])?.r, 3.7);
  assert.equal(headlineTarget([at(1), at(2), at(3)])?.r, 2);
  assert.equal(headlineTarget([at(1)])?.r, 1);
  assert.equal(headlineTarget([]), null);
});

test("a tax rate is from 0 to 100, and nothing else is one", () => {
  assert.deepEqual(["24", "0", "100"].map(taxShare), [0.24, 0, 1]);
  assert.deepEqual(["", "101", "-1", "x"].map(taxShare), [null, null, null, null]);
});

test("a price under $1 keeps its decimals", () => {
  assert.deepEqual([0.0768, 0.08, 95, 1234.5].map(priceWords), ["$0.0768", "$0.08", "$95.00", "$1,234.50"]);
});

test("the page sends a form, reads the server's sentence, and drops an answer for another ticker", () => {
  const src = readFileSync(new URL("../pages/planner.tsx", import.meta.url), "utf8");
  assert.match(src, /<form noValidate onSubmit=/);
  assert.match(src, /<Button kind="primary" type="submit"/);
  assert.match(src, /extractErrorMessage\(e, /);
  assert.match(src, /if \(mine !== asked\.current\) return;/);
  assert.match(src, /asked\.current \+= 1;[\s\S]{0,120}\}, \[chosen\]\);/);
});
