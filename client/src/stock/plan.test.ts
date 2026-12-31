// The Plan page's sums. Run: npx tsx --test client/src/stock/plan.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterTax, EMPTY, num, sentence, span, startAt, work, type Kind, type Plan, type Typed } from "./plan";

const plan = (k: Kind, t: Partial<Typed>): Plan => { const r = work(k, { ...EMPTY, ...t }); if (!r.ok) assert.fail(r.ask); return r.plan; };
const asked = (k: Kind, t: Partial<Typed>): string => { const r = work(k, { ...EMPTY, ...t }); assert.equal(r.ok, false); return r.ok ? "" : r.ask; };
const near = (a: number | null, b: number) => assert.ok(a !== null && Math.abs(a - b) < 1e-6, `${a} is not ${b}`);

test("numbers as people type them", () => {
  assert.deepEqual(["$1,250.50", " 3 %", ".5", "12.", "", "abc", "-4", "1.2.3"].map(num), [1250.5, 3, 0.5, 12, null, null, null, null]);
});

test("shares: the risk sets how many, and the exit sets the loss", () => {
  const p = plan("shares", { entry: "318.40", stop: "300" });
  assert.equal(p.n, 13); near(p.most, 239.2); near(p.cost, 4139.2); assert.equal(p.best, null); near(p.breakEven, 318.4);
  near(p.pay(340), 280.8); near(p.pay(300), -239.2); near(p.pay(250), -239.2);
  assert.equal(sentence("shares", p, 300), "13 shares for $4,139. If you get out at $300.00, you lose about $239.");
  assert.ok(p.most <= p.cap);
});

test("shares: never more than the account can buy", () => {
  const p = plan("shares", { entry: "100", stop: "99.9", risk: "2" });
  assert.equal(p.n, 250); assert.match(p.note!.text, /buys 250 at most/);
});

test("a call, a put and a call spread on their last day", () => {
  const c = plan("call", { strike: "320", premium: "14.2" });
  near(c.most, 1420); near(c.breakEven, 334.2); assert.equal(c.best, null); near(c.pay(340), 580); near(c.pay(200), -1420);
  assert.match(c.note!.text, /One contract is already over it/);
  const u = plan("put", { strike: "320", premium: "12", contracts: "2" });
  near(u.most, 2400); near(u.breakEven, 308); near(u.best, 61600); near(u.pay(0), 61600); near(u.pay(400), -2400);
  const s = plan("spread", { strike: "320", premium: "14.2", short: "350", collect: "5.9" });
  near(s.most, 830); near(s.best, 2170); near(s.breakEven, 328.3); near(s.pay(340), 1170); near(s.pay(500), 2170); near(s.pay(100), -830);
  assert.match(plan("call", { strike: "20", premium: "0.5", contracts: "9" }).note!.text, /5 contracts fit/);
  assert.equal(plan("call", { strike: "20", premium: "0.5", contracts: "5" }).note, null);
});

test("what is missing or can't be right is asked for in words", () => {
  assert.match(asked("shares", {}), /buy at/);
  assert.match(asked("shares", { entry: "10", stop: "10" }), /below/);
  assert.match(asked("shares", { entry: "900", stop: "100" }), /more than the \$250/);
  assert.match(asked("shares", { entry: "9000", stop: "8999", account: "500" }), /costs more than your account/);
  assert.match(asked("shares", { entry: "10", stop: "9", risk: "150" }), /0 to 100/);
  assert.match(asked("shares", { entry: "10", stop: "9", account: "" }), /account/);
  assert.match(asked("call", { strike: "10" }), /costs per share/);
  assert.match(asked("call", { strike: "10", premium: "1", contracts: "1.5" }), /whole number/);
  assert.match(asked("put", { strike: "10", premium: "11" }), /could ever pay/);
  assert.match(asked("spread", { strike: "10", premium: "1", short: "9", collect: ".5" }), /higher price/);
  assert.match(asked("spread", { strike: "10", premium: "1", short: "12", collect: "1" }), /less than you pay/);
  assert.match(asked("spread", { strike: "10", premium: "3", short: "12", collect: ".5" }), /only lose/);
});

test("the picture holds every bend, the break-even and the price now, for any price", () => {
  for (const now of [0.4, 3, 47, 318.4, 5200, null]) for (const k of ["shares", "call", "put", "spread"] as const) {
    const s = startAt(now ?? 80), prem = String(Number(s.strike) * 0.04), p = plan(k, { ...s, account: "1000000", risk: "5", premium: prem, collect: String(Number(prem) / 3) }), r = span(p, now);
    for (const x of [...p.bends, p.breakEven, now ?? p.breakEven]) assert.ok(x >= r.lo && x <= r.hi, `${k} at ${now}: ${x} outside ${r.lo} to ${r.hi}`);
    const n = (r.hi - r.lo) / r.step; assert.ok(n >= 3 && n <= 9 && Math.abs(n - Math.round(n)) < 1e-6, `${n} steps`);
  }
});

test("tax: a gain within a year, a longer one for shares only, and never on a loss", () => {
  assert.deepEqual(afterTax("shares", 100, EMPTY), { within: 76, over: 85 });
  assert.deepEqual(afterTax("call", 100, EMPTY), { within: 76, over: null });
  assert.equal(afterTax("shares", -5, EMPTY), null);
  assert.equal(afterTax("shares", 5, { ...EMPTY, taxShort: "" }), null);
});

test("nothing typed leaves the page, and the price is asked for only for the owner", () => {
  const src = readFileSync(new URL("./PlanPage.tsx", import.meta.url), "utf8");
  assert.doesNotMatch(src, /fetch\(|apiRequest|localStorage|sessionStorage|"POST"/);
  assert.match(src, /usePrices\(sym \? \[sym\] : \[\], isOwner\)/);
  assert.doesNotMatch(src, /recommend|signal|score|forecast/i);
});
