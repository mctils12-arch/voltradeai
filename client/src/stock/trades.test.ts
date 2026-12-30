import test from "node:test";
import assert from "node:assert/strict";
import { adds, billFor, billsFor, compare, dayNo, fit, forSellingEarly, longFrom, lotOf, NO_TRADE, splitOf, yearOf, type Compared, type Filer, type Lot, type Prices, type Sale } from "./trades";
import { num } from "./plan";

const day = dayNo, TODAY = day("2026-12-29");
const me: Filer = { status: "single", pay: 85000, state: 0 };
const near = (a: number, b: number, e = 0.01, m = "") => assert.ok(Math.abs(a - b) <= e, `${m} ${a} is not ${b}`);
const g = (gain: number, long: boolean): Sale => ({ id: "x", t: "X", q: 1, b: 0, s: day("2026-06-01"), bp: 0, sp: 0, made: gain, gain, long, wash: 0, into: null, tack: 0, end: false });
const bill = (sales: Sale[], who = me) => billFor(sales, [], who).total;

type Path = (d: number) => number;
const world = (paths: Record<string, Path>, paid: Record<string, Array<{ d: number; a: number }>> = {}): Prices => ({ today: TODAY, at: (t, d) => paths[t]?.(d) ?? null, paid: (t) => paid[t] ?? null });
const flat: Path = () => 100, up: Path = (d) => 100 * 2 ** ((d - day("2025-03-03")) / 600), down: Path = (d) => 100 * 0.5 ** ((d - day("2025-03-03")) / 600), index: Path = (d) => 500 * 1.15 ** ((d - day("2025-01-02")) / 365);
const W = world({ FLAT: flat, UP: up, DN: down, SPY: index });
const L = (id: string, t: string, q: number, b: string, bp: number, s?: string, sp?: number): Lot => ({ id, t, q, b: day(b), bp, s: s ? day(s) : null, sp: sp ?? null });
const run = (lots: Lot[], outs: Array<[string, number]> = [], w = W, who = me): Compared => compare(lots, outs.map(([d, a]) => ({ d: day(d), a })), who, w)!;

test("one year's tax: short and long gains, brackets, losses, state, surtax", () => {
  near(bill([g(1000, false)]), 220); near(bill([g(1000, true)]), 150);
  near(bill([g(1000, false), g(-400, false)]), 132); near(bill([g(-1000, false), g(3000, true)]), 300);
  near(bill([g(1000, false)], { ...me, pay: 300000 }), 350 + 38);
  near(bill([g(10000, true)], { ...me, pay: 50000 }), 0); near(bill([g(10000, true)], { ...me, pay: 60000 }), (43900 + 10000 - 49450) * 0.15);
  near(bill([g(1000, false)], { ...me, state: 4 }), 260);
  near(bill([g(40000, false)]), (105700 - 68900) * 0.22 + (40000 - 36800) * 0.24);
  near(bill([g(5000, true)], { ...me, pay: 5000 }), 0, 0.01, "pay under the standard deduction");
  near(bill([g(1000, false)], { ...me, status: "mfs", pay: 130000 }), 240 + 38, 0.01, "married separately has a lower surtax line");
});

test("a big loss: 3,000 comes off pay, the rest goes into the next year and keeps its kind", () => {
  const b = billFor([g(-5000, false)], [], me);
  near(b.total, -660); near(b.used, 3000); assert.deepEqual(b.carry, { short: 2000, long: 0 });
  const at = (iso: string, x: Sale): Sale => ({ ...x, s: day(iso) });
  const m = billsFor([at("2024-05-01", g(-9000, true)), at("2026-05-01", g(4000, false))], [], me);
  assert.deepEqual([...m.keys()], [2024, 2025, 2026], "a year with no sale still uses some of the loss");
  near(m.get(2025)!.used, 3000); near(m.get(2025)!.carry.long, 3000);
  near(m.get(2026)!.total, 1000 * 0.22, 0.01, "the 3,000 left takes the gain down to 1,000");
});

test("long-term starts a year and a day after the purchase", () => {
  assert.equal(longFrom(day("2025-03-03")), day("2026-03-04"));
  assert.equal(longFrom(day("2023-03-03")), day("2024-03-04"), "across a leap day");
  assert.equal(longFrom(day("2024-02-28")), day("2025-03-01"), "counting from Feb 29");
  const c = run([L("1", "FLAT", 1, "2025-03-03", 100, "2026-03-03", 150), L("2", "FLAT", 1, "2025-03-03", 100, "2026-03-04", 150)]);
  assert.deepEqual(c.did.sales.map((x) => x.long), [false, true]);
});

test("a stock that goes nowhere makes nothing in any version", () => {
  const c = run([L("1", "FLAT", 10, "2025-03-03", 100, "2026-02-02", 100), L("2", "FLAT", 10, "2026-02-03", 100)]);
  for (const o of [c.did, c.never, c.year]) { near(o.before, 0); near(o.tax, 0); near(o.put, 1000); }
  assert.equal(c.did.n, 1); assert.equal(c.never.n, 0);
});

test("the S&P 500 version puts in the same money on the same days", () => {
  const c = run([L("1", "FLAT", 10, "2025-03-03", 100), L("2", "FLAT", 5, "2026-03-03", 100)]);
  near(c.index.before, 1000 * (index(TODAY) / index(day("2025-03-03")) - 1) + 500 * (index(TODAY) / index(day("2026-03-03")) - 1));
  near(c.index.put, 1500);
});

test("holding longer: better for a stock that rose, worse for one that fell", () => {
  let c = run([L("1", "UP", 10, "2025-03-03", 100, "2026-01-05", up(day("2026-01-05")))]);
  assert.equal(c.did.sales[0].long, false); assert.equal(c.year.sales[0].long, true); assert.equal(c.year.sales[0].s, day("2026-03-04"));
  assert.ok(c.never.after > c.year.after && c.year.after > c.did.after);
  c = run([L("1", "DN", 10, "2025-03-03", 100, "2025-03-04", 100)]);
  assert.ok(c.did.after > c.year.after && c.year.after > c.never.after);
});

test("what was never sold can't pay for the next purchase", () => {
  const c = run([L("1", "FLAT", 10, "2025-03-03", 100, "2026-02-02", 100), L("2", "UP", 5, "2026-02-03", 100)]);
  assert.deepEqual(c.never.open.map((l) => l.t), ["FLAT"]); near(c.never.put, 1000); near(c.never.end, 1000);
});

test("wash sales: the loss waits in the new shares, share for share, within 30 days either way", () => {
  const a = L("1", "FLAT", 10, "2026-03-02", 120, "2026-05-01", 100), wash = (b: Lot) => run([a, b]).did.sales[0].wash;
  const c = run([a, L("2", "FLAT", 10, "2026-05-20", 100)]);
  near(c.did.sales[0].wash, 200); assert.equal(c.did.sales[0].into, "2"); near(c.bills.get(2026)!.total, 0);
  near(c.did.tax, -200 * 0.22, 0.01, "it comes back once everything is sold"); near(c.did.before, -200);
  near(wash(L("2", "FLAT", 4, "2026-05-20", 100)), 80); near(wash(L("2", "FLAT", 10, "2026-06-01", 100)), 0); near(wash(L("2", "FLAT", 10, "2026-05-31", 100)), 200);
  near(wash(L("2", "FLAT", 10, "2026-04-10", 100)), 200, 0.01, "bought before the sale"); near(wash(L("2", "FLAT", 10, "2026-04-10", 100, "2026-04-20", 100)), 0, 0.01, "already sold again");
  near(wash(L("2", "FLAT", 10, "2026-03-02", 120)), 0, 0.01, "the rest of the same purchase"); near(wash(L("2", "DN", 10, "2026-05-20", 100)), 0, 0.01, "another stock");
  near(run([a, L("2", "FLAT", 10, "2026-05-20", 100, "2026-07-01", 130)]).bills.get(2026)!.total, 100 * 0.22, 0.01, "300 made, less the 200 moved in");
});

test("bought and sold on one day", () => {
  const c = run([L("1", "FLAT", 10, "2026-03-02", 100, "2026-03-02", 103)]);
  assert.equal(c.did.sales.length, 1); near(c.did.before, 30); near(c.did.end, 1030); near(c.did.put, 1000);
});

test("money taken out leaves every version on the same day", () => {
  let c = run([L("1", "FLAT", 10, "2025-03-03", 100, "2026-05-01", 110)], [["2026-06-01", 300]]);
  near(c.did.end, 800); near(c.did.took, 300); near(c.did.before, 100); near(c.index.put - c.index.took, 700); assert.equal(c.index.n, 1); near(c.never.took, 300); near(c.never.before, 0);
  c = run([L("1", "FLAT", 10, "2025-03-03", 100)], [["2026-06-01", 300]]);
  near(c.did.took, 0, 0.01, "money that never went into these trades is not taken from them"); assert.equal(c.did.n, 0);
});

test("dividends: paid to who held before the day, reinvested in the index, taxed at the lower rate after 60 days", () => {
  const w = world({ FLAT: flat, SPY: () => 500 }, { FLAT: [{ d: day("2026-02-02"), a: 1 }, { d: day("2026-06-01"), a: 1 }], SPY: [{ d: day("2026-06-01"), a: 5 }] });
  const c = run([L("1", "FLAT", 10, "2026-02-02", 100, "2026-06-01", 100)], [], w);
  assert.deepEqual(c.did.dividends.map((v) => [v.d, v.a, v.low]), [[day("2026-06-01"), 10, true]], "bought on the day: none; sold on the day: paid");
  near(c.did.before, 10); near(c.did.tax, 1.5); near(c.index.before, 10); near(c.index.open.reduce((t, l) => t + l.q, 0), 2.02);
  assert.equal(run([L("1", "FLAT", 10, "2026-05-02", 100)], [], w).did.dividends[0].low, true); assert.equal(run([L("1", "FLAT", 10, "2026-05-02", 100, "2026-06-05", 100)], [], w).did.dividends[0].low, false);
});

test("a stock with no price history stays as it was traded", () => {
  let c = run([L("1", "ZZZ", 10, "2025-03-03", 50, "2026-04-01", 60)]);
  near(c.never.before, 100); near(c.year.before, 100); near(c.index.put, 500);
  c = run([L("1", "ZZZ", 10, "2025-03-03", 50)]); near(c.did.before, 0, 0.01, "still held: at what was paid");
});

test("the line ends where the totals end", () => {
  const c = run([L("1", "UP", 10, "2025-03-03", 101, "2026-04-01", 160), L("2", "FLAT", 20, "2026-05-01", 98)], [["2026-04-15", 100]]);
  near(c.did.line[c.did.line.length - 1][1], c.did.end); near(c.index.line[c.index.line.length - 1][1], c.index.end); assert.equal(c.did.line[0][0], c.first);
  near(c.did.line[0][1], 1000, 1);
});

test("what one sale adds, and what selling early cost", () => {
  const c = run([L("1", "FLAT", 10, "2026-01-05", 100, "2026-02-05", 150), L("2", "UP", 10, "2026-01-05", 100, "2026-03-05", 80)]);
  near(adds(c.did.sales[0], c, me), 500 * 0.22); near(adds(c.did.sales[1], c, me), -200 * 0.22); near(c.bills.get(2026)!.total, 66);
  near(forSellingEarly(2026, c, me), 66 - 45); assert.equal(yearOf(c.did.sales[0].s), 2026);
});

test("prices paid before a split are counted in today's shares, and a wrong price is pointed out", () => {
  const bar = (close: number) => ({ low: close * 0.98, high: close * 1.02, close });
  assert.equal(splitOf(1201, bar(120)), 10); assert.equal(splitOf(5, bar(50)), 0.1); assert.equal(splitOf(121, bar(120)), 1); assert.equal(splitOf(170, bar(120)), null);
  const r = fit([L("1", "NV", 2, "2024-05-01", 900, "2024-07-01", 124), L("2", "NV", 5, "2024-07-01", 124), L("3", "NV", 5, "2024-07-01", 80)], (_t, d) => bar(d < day("2024-06-10") ? 90 : 124));
  assert.deepEqual(r.lots.map((l) => [l.q, l.bp, l.sp]), [[20, 90, 124], [5, 124, null], [5, 80, null]]); assert.deepEqual(r.split, ["NV"]); assert.equal(r.off.length, 1); assert.equal(r.off[0].market, 124);
  const s = fit([L("1", "NV", 2, "2024-05-01", 900, "2024-05-20", 950)], () => bar(92)); assert.deepEqual([s.lots[0].q, s.lots[0].bp, s.lots[0].sp], [20, 90, 95]);
});

test("the form asks for one thing at a time", () => {
  const f = { ...NO_TRADE, t: "nue", q: "50", b: "2026-05-27", bp: "$146.20" }, ask = (o: Partial<typeof f>, own = true) => { const r = lotOf({ ...f, ...o }, own, TODAY, num, "a"); return "ask" in r ? r.ask : r.lot; };
  assert.deepEqual(ask({}), { id: "a", t: "NUE", q: 50, b: day("2026-05-27"), bp: 146.2, s: null, sp: null });
  assert.match(String(ask({ t: "12" })), /letters/); assert.match(String(ask({ q: "0" })), /how many/); assert.match(String(ask({ b: "" })), /day you bought/); assert.match(String(ask({ bp: "x" })), /paid/);
  assert.match(String(ask({ b: "2027-01-05" })), /ahead/); assert.match(String(ask({}, false)), /day you sold/); assert.match(String(ask({ s: "2026-05-01", sp: "3" }, false)), /before the purchase/); assert.match(String(ask({ s: "2026-06-01" }, false)), /sold a share for/);
});
