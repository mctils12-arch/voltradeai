import test from "node:test";
import assert from "node:assert/strict";
import { amount, cells, dateOf, matched, readBroker, together, type Read } from "./brokerFile";
import { isoOf } from "./trades";

// made-up trades in the two brokers' own layouts, newest first as they send them
const HOOD = `"Activity Date","Process Date","Settle Date","Instrument","Description","Trans Code","Quantity","Price","Amount"
"8/3/2026","8/3/2026","8/4/2026","CEG","Constellation Energy
CUSIP: 21037T109","Sell","25","$301.00","$7,525.00"
"6/10/2026","6/10/2026","6/11/2026","NVDA","NVIDIA","SPL","45","",""
"5/1/2026","5/1/2026","5/2/2026","NVDA","NVDA 6/19/2026 Call $200.00","BTO","1","$4.10","($410.04)"
"4/13/2026","4/13/2026","4/13/2026","","ACH Withdrawal","ACH","","","($2,000.00)"
"4/9/2026","4/9/2026","4/10/2026","CEG","Constellation Energy","Sell","30","$290.00","$8,699.50"
"3/2/2026","3/2/2026","3/2/2026","CEG","Cash Div","CDIV","","","$12.10"
"2/2/2026","2/2/2026","2/3/2026","CEG","Constellation Energy","Buy","20","$270.00","($5,400.00)"
"2/2/2026","2/2/2026","2/3/2026","NVDA","NVIDIA","Buy","5","$1,000.00","($5,000.00)"
"1/21/2026","1/21/2026","1/22/2026","CEG","Constellation Energy","Buy","35","$260.00","($9,100.00)"
"1/20/2026","1/20/2026","1/20/2026","","ACH Deposit","ACH","","","$20,000.00"
,,,,,,,,
"","","","","","","","","","The data provided is for informational purposes only."
`;
const SCHWAB = `"Transactions  for account Individual ...980 as of 12/29/2026 07:00:00 PM ET"
"Date","Action","Symbol","Description","Quantity","Price","Fees & Comm","Amount"
"10/21/2026","Sell","VST","VISTRA CORP","40","$171.00","$0.12","$6,839.88"
"09/01/2026 as of 08/31/2026","Reinvest Shares","BRK/B","BERKSHIRE","0.5","$480.00","","-$240.00"
"08/05/2026","Buy","VST","VISTRA CORP","40","$199.00","","-$7,960.00"
"07/01/2026","Sell to Close","CEG 08/21/2026 350.00 C","CALL","1","$5.00","$0.65","$499.35"
"06/01/2026","MoneyLink Transfer","","Tfr BANK","","","","-$1,500.00"
"05/01/2026","Stock Plan Activity","ABC","ABC","12","","",""
"04/01/2026","Sell","MSFT","MICROSOFT","10","$450.00","","$4,500.00"
"Transactions Total","","","","","","","$1,838.58"
`;
const ok = (t: string): Read => { const r = readBroker(t); assert.ok(!("problem" in r), JSON.stringify(r)); return r as Read; };

test("cells, amounts and days as brokers write them", () => {
  assert.deepEqual(cells('a,"b, ""c""\nd",e\r\n1,2,3'), [["a", 'b, "c"\nd', "e"], ["1", "2", "3"]]);
  assert.deepEqual(["($2,513.60)", "-$12.34", "1,200", "100S", "", "x", "$.5"].map(amount), [-2513.6, -12.34, 1200, -100, null, null, 0.5]);
  assert.equal(isoOf(dateOf("03/12/2025 as of 03/10/2025")!), "2025-03-10"); assert.equal(dateOf("Transactions Total"), null);
});

test("Robinhood: trades, the split, money out; options are counted, dividends and deposits are not trades", () => {
  const r = ok(HOOD);
  assert.equal(r.broker, "Robinhood"); assert.deepEqual(r.rows.filter((x) => x.kind === "option").map((x) => [x.t, x.q]), [["NVDA", 1]]);
  assert.deepEqual(r.rows.filter((x) => x.kind !== "option").map((x) => [isoOf(x.d), x.kind, x.t]), [["2026-01-21", "buy", "CEG"], ["2026-02-02", "buy", "NVDA"], ["2026-02-02", "buy", "CEG"], ["2026-04-09", "sell", "CEG"], ["2026-04-13", "out", ""], ["2026-06-10", "split", "NVDA"], ["2026-08-03", "sell", "CEG"]]);
  const m = matched(r.rows), f = (t: string) => m.lots.filter((l) => l.t === t).map((l) => [l.q, Math.round(l.bp * 100) / 100, l.s && isoOf(l.s), l.sp && Math.round(l.sp * 100) / 100]);
  assert.deepEqual(f("CEG"), [[5, 260, "2026-08-03", 301], [20, 270, "2026-08-03", 301], [30, 260, "2026-04-09", 289.98]], "the oldest shares go first, and the price has the fee in it");
  assert.deepEqual(f("NVDA"), [[50, 100, null, null]], "5 shares and 45 more from the split");
  assert.deepEqual(m.outs.map((o) => o.a), [2000]); assert.deepEqual(m.missing, []);
});

test("Schwab: the banner, the total row, the second date, a class B share, and a sale whose purchase is not in the file", () => {
  const r = ok(SCHWAB), m = matched(r.rows);
  assert.equal(r.broker, "Schwab"); assert.deepEqual(["option", "moved"].map((k) => r.rows.filter((x) => x.kind === k).length), [1, 1]);
  assert.deepEqual(m.lots.map((l) => [l.t, l.q, isoOf(l.b), l.s && isoOf(l.s)]), [["VST", 40, "2026-08-05", "2026-10-21"], ["BRK.B", 0.5, "2026-08-31", null]]);
  assert.ok(Math.abs(m.lots[0].sp! - 170.997) < 1e-9); assert.deepEqual(m.missing.map((x) => [x.t, x.q]), [["MSFT", 10]]); assert.deepEqual(m.outs.map((o) => o.a), [1500]);
});

test("two files that overlap count each trade once, and two equal trades in one file stay two", () => {
  const twice = HOOD.replace('"1/21/2026"', '"1/21/2026","1/21/2026","1/22/2026","CEG","Constellation Energy","Buy","35","$260.00","($9,100.00)"\n"1/21/2026"');
  assert.equal(together([ok(HOOD).rows, ok(HOOD).rows]).length, 8); assert.equal(together([ok(HOOD).rows, ok(twice).rows]).length, 9); assert.equal(together([ok(twice).rows, ok(HOOD).rows]).length, 9);
  assert.equal(together([ok(HOOD).rows, ok(SCHWAB).rows]).length, 8 + 7); // both brokers, in order of day
  assert.deepEqual(matched(together([ok(SCHWAB).rows, ok(HOOD).rows])).lots.length, 6);
});

test("a purchase in last year's file is matched to a sale in this year's", () => {
  const head = SCHWAB.split("\n")[1], file = (row: string) => ok(`${head}\n${row}\n`).rows;
  const m = matched(together([file('"04/01/2026","Sell","MSFT","M","10","$450.00","","$4,500.00"'), file('"02/03/2025","Buy","MSFT","M","10","$400.00","","-$4,000.00"')]));
  assert.equal(m.missing.length, 0); assert.deepEqual([m.lots.length, m.lots[0].bp, m.lots[0].sp], [1, 400, 450]);
});

test("a file that can't be used says why", () => {
  const no = (t: string) => { const r = readBroker(t); return "problem" in r ? r.problem : "read"; };
  assert.match(no("Date,Description,Amount\n1/1/2026,x,3"), /isn’t one we can read/); assert.match(no(""), /isn’t one we can read/); assert.match(no("PK\u0003\u0004 a zip"), /isn’t one we can read/);
  assert.match(no(HOOD.split("\n")[0] + '\n"5/1/2026","","","NVDA","","BTO","1","$4.10","($410.04)"'), /only option trades/); assert.match(no(HOOD.split("\n")[0]), /no stock trades/);
  assert.match(no(SCHWAB.replace(/"Quantity",/, "")), /missing a column/);
});
