import { test } from "node:test";
import assert from "node:assert/strict";
import { OCC_BASIS, customerCallShare } from "./occBasis";
import { aggregateOcc, type OccRow } from "../../../server/occVolume";

const row = (actype: string, porc: string, qty: number): OccRow =>
  ({ date: "2026-08-18", underlying: "XYZ", symbol: "XYZ", actype, porc, exchange: "CBOE", qty });

test("customers trading with each other exceed the one-count total: the columns are sides, as the page says", () => {
  // 100 calls change hands between two customers: two sides, one trade each
  const { top } = aggregateOcc([row("C", "C", 100), row("C", "C", 100)]);
  assert.equal(top[0].total_cleared, 100);
  assert.equal(top[0].cust_call, 200);
  assert.match(OCC_BASIS, /bought plus contracts sold/);
});

test("every group together is twice the total, firm accounts included", () => {
  const rows = [row("C", "C", 80), row("M", "C", 50), row("F", "C", 30), row("C", "P", 20), row("M", "P", 20)];
  const { top } = aggregateOcc(rows);
  assert.equal(rows.reduce((s, r) => s + r.qty, 0), 2 * top[0].total_cleared);
  const shown = top[0].cust_call + top[0].cust_put + top[0].mm_call + top[0].mm_put;
  assert.ok(shown < 2 * top[0].total_cleared, "the firm side has no column, and the page says so");
  assert.match(OCC_BASIS, /add up to twice the total/);
  assert.match(OCC_BASIS, /brokerage firms .* no column/);
});

test("customer call share", () => {
  assert.equal(customerCallShare(120000, 40000), "75%");
  assert.equal(customerCallShare(0, 0), "—");
});
