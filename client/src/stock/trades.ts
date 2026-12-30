// trades: what a person's own trades left after tax, against the same money in the S&P 500 and against holding longer.
// No React and no requests: prices come in from outside, so all of it can be tested (trades.test.ts).
// The 2026 figures are the ones the site's tax engine uses (alphadesk/tax_engine.py, checked against Rev. Proc. 2025-32).
// It looks back only. It never says what to buy, sell or hold.

const DAY = 86_400_000;
export const dayNo = (iso: string): number => Math.round(Date.parse(`${iso}T00:00:00Z`) / DAY);
export const isoOf = (d: number): string => new Date(d * DAY).toISOString().slice(0, 10);
export const yearOf = (d: number): number => new Date(d * DAY).getUTCFullYear();
/** The first day a sale counts as long-term. The count starts the day after the purchase (Pub. 550), so it is a year and a day. */
export function longFrom(bought: number): number {
  const d = new Date((bought + 1) * DAY), y = d.getUTCFullYear() + 1, m = d.getUTCMonth();
  return Math.round(Date.UTC(y, m, d.getUTCDate()) / DAY); // Feb 29 rolls to Mar 1
}

export type Status = "single" | "mfj" | "hoh" | "mfs";
export const STATUSES: ReadonlyArray<readonly [Status, string]> = [["single", "Single"], ["mfj", "Married, together"], ["mfs", "Married, separately"], ["hoh", "Head of household"]];
export interface Filer { status: Status; pay: number; state: number }
export const RATES_YEAR = 2026;
const BRACKETS: Record<Status, ReadonlyArray<readonly [number, number]>> = {
  single: [[0, 0.1], [12400, 0.12], [50400, 0.22], [105700, 0.24], [201775, 0.32], [256225, 0.35], [640600, 0.37]],
  mfj: [[0, 0.1], [24800, 0.12], [100800, 0.22], [211400, 0.24], [403550, 0.32], [512450, 0.35], [768700, 0.37]],
  hoh: [[0, 0.1], [17700, 0.12], [67450, 0.22], [105700, 0.24], [201750, 0.32], [256200, 0.35], [640600, 0.37]],
  mfs: [[0, 0.1], [12400, 0.12], [50400, 0.22], [105700, 0.24], [201775, 0.32], [256225, 0.35], [384350, 0.37]],
};
const LONG: Record<Status, readonly [number, number]> = { single: [49450, 545500], mfj: [98900, 613700], hoh: [66200, 579600], mfs: [49450, 306850] };
const DEDUCTION: Record<Status, number> = { single: 16100, mfj: 32200, hoh: 24150, mfs: 16100 };
const SURTAX_FROM: Record<Status, number> = { single: 200000, mfj: 250000, hoh: 200000, mfs: 125000 };
const LOSS_LIMIT: Record<Status, number> = { single: 3000, mfj: 3000, hoh: 3000, mfs: 1500 };

const ordinary = (x: number, s: Status): number => BRACKETS[s].reduce((t, [lo, r], i) => t + Math.max(0, Math.min(x, BRACKETS[s][i + 1]?.[0] ?? Infinity) - lo) * r, 0);
function longTax(from: number, amount: number, s: Status): number {
  const [a, b] = LONG[s], to = from + amount, seg = (lo: number, hi: number) => Math.max(0, Math.min(to, hi) - Math.max(from, lo));
  return seg(a, b) * 0.15 + seg(b, Infinity) * 0.2;
}

/** Shares bought on one day at one price; sold together, or still held. */
export interface Lot { id: string; t: string; q: number; b: number; bp: number; s: number | null; sp: number | null }
export interface Sale {
  id: string; t: string; q: number; b: number; s: number; bp: number; sp: number;
  /** what was made or lost */
  made: number;
  /** what counts for tax: a wash sale moves a loss from one sale into the shares bought in its place */
  gain: number; long: boolean;
  /** the part of a loss that can't count yet, and the purchase it moved into */
  wash: number; into: string | null;
  /** days held that came along with a moved loss */
  tack: number;
  /** not a real sale: what is still held, as if sold today */
  end: boolean;
}
export interface Dividend { id: string; d: number; a: number; low: boolean }
export interface Carry { short: number; long: number }
export interface Bill {
  total: number; pay: number; long: number; surtax: number; state: number;
  /** results of the year before they cancel each other */
  shortGain: number; longGain: number; dividends: number; wash: number;
  /** loss taken off pay, and what is left for later years */
  used: number; carry: Carry; carriedIn: number;
}
const NONE: Carry = { short: 0, long: 0 };

/** The tax one year's sales and dividends add on top of the tax on pay. Below zero: losses cut the bill. */
export function billFor(sales: readonly Sale[], dividends: readonly Dividend[], who: Filer, before: Carry = NONE): Bill {
  let st = 0, lt = 0, wash = 0, low = 0, plain = 0;
  for (const x of sales) { const g = x.gain + x.wash; wash += x.wash; if (x.long) lt += g; else st += g; }
  for (const v of dividends) { if (v.low) low += v.a; else plain += v.a; }
  const shortGain = st, longGain = lt;
  st -= before.short; lt -= before.long;
  if (st < 0 && lt > 0) { const k = Math.min(-st, lt); st += k; lt -= k; } else if (lt < 0 && st > 0) { const k = Math.min(-lt, st); lt += k; st -= k; }
  const lossS = Math.max(0, -st), lossL = Math.max(0, -lt), used = Math.min(LOSS_LIMIT[who.status], lossS + lossL), fromS = Math.min(used, lossS);
  st = Math.max(0, st); lt = Math.max(0, lt);
  const s = who.status, sd = DEDUCTION[s], base = Math.max(0, who.pay - sd), raw = who.pay + st + plain - used - sd, top = Math.max(0, raw);
  const pay = ordinary(top, s) - ordinary(base, s), long = longTax(top, Math.max(0, lt + low - Math.max(0, -raw)), s);
  const invested = st + lt + low + plain, surtax = 0.038 * Math.min(invested, Math.max(0, who.pay + invested - SURTAX_FROM[s])), state = ((invested - used) * who.state) / 100;
  return { total: pay + long + surtax + state, pay, long, surtax, state, shortGain, longGain, dividends: low + plain, wash, used, carry: { short: lossS - fromS, long: lossL - (used - fromS) }, carriedIn: before.short + before.long };
}

/** One bill a year, oldest first. A loss that is too big for its year goes into the next one. */
export function billsFor(sales: readonly Sale[], dividends: readonly Dividend[], who: Filer): Map<number, Bill> {
  const years = [...sales.map((x) => yearOf(x.s)), ...dividends.map((v) => yearOf(v.d))], out = new Map<number, Bill>();
  if (!years.length) return out;
  let carry = NONE;
  for (let y = Math.min(...years); y <= Math.max(...years); y++) {
    const b = billFor(sales.filter((x) => yearOf(x.s) === y), dividends.filter((v) => yearOf(v.d) === y), who, carry);
    out.set(y, b); carry = b.carry;
  }
  return out;
}
const totalOf = (m: Map<number, Bill>): number => [...m.values()].reduce((t, b) => t + b.total, 0);

/** Wash sales (26 CFR 1.1091-1): a loss moves into the same stock bought within 30 days before or after, share for share, earliest purchase first. */
export function washes(sold: Sale[], open: readonly Lot[]): Sale[] {
  const taken = new Map<object, number>();
  sold.sort((a, b) => a.s - b.s || a.b - b.b);
  const shares = [...sold.map((x) => ({ id: x.id, t: x.t, q: x.q, b: x.b, till: x.end ? Infinity : x.s, sale: x as Sale | null })), ...open.map((l) => ({ id: l.id, t: l.t, q: l.q, b: l.b, till: Infinity, sale: null as Sale | null }))];
  for (const x of sold) {
    if (x.end || x.gain >= -0.005) continue;
    let need = x.q;
    const by = shares.filter((r) => r.sale !== x && r.t === x.t && Math.abs(r.b - x.s) <= 30 && r.b !== x.b && r.till > x.s).sort((a, b) => a.b - b.b);
    const each = -x.gain / x.q;
    for (const r of by) {
      const k = Math.min(need, r.q - (taken.get(r) ?? 0));
      if (k <= 1e-9) continue;
      taken.set(r, (taken.get(r) ?? 0) + k); need -= k;
      x.wash += each * k; x.into ??= r.id;
      const into = r.sale;
      if (into) { into.gain -= each * k; into.tack = Math.max(into.tack, x.s - x.b + x.tack); into.long = into.s >= longFrom(into.b - into.tack); }
      if (need <= 1e-9) break;
    }
  }
  return sold;
}

export interface Prices {
  today: number;
  /** the last closing price on or before a day; null when it is not known */
  at: (t: string, d: number) => number | null;
  /** dividends a share by the day a buyer stops getting them; null when they are not known */
  paid: (t: string) => ReadonlyArray<{ d: number; a: number }> | null;
}
export const INDEX = "SPY";
export type Way = "did" | "never" | "year" | "index";
export interface Money { d: number; a: number }
export interface Outcome {
  sales: Sale[]; open: Lot[]; dividends: Dividend[];
  n: number; put: number; took: number; end: number;
  before: number; tax: number; after: number;
  deposits: Money[]; outs: Money[]; line: Array<[number, number]>;
}

/** What a lot is worth on a day. Between two known prices of a stock we have no history for, the value moves in a straight line. */
function worth(l: Lot, d: number, p: Prices): number {
  const known = p.at(l.t, d);
  if (known !== null) return known;
  if (l.s === null || l.sp === null) return l.bp;
  return l.s === l.b ? l.sp : l.bp + (l.sp - l.bp) * Math.min(1, Math.max(0, (d - l.b) / (l.s - l.b)));
}

/**
 * One version of the story. "did" works out when money had to come in; every other version then gets the same money on
 * the same days, and takes the same money out. Money from a sale waits as cash until the next purchase.
 */
function play(way: Way, lots: readonly Lot[], outs: readonly Money[], who: Filer, p: Prices, given: readonly Money[] | null, marks: readonly number[]): Outcome {
  type Ev = [day: number, order: number, run: () => void];
  const evs: Ev[] = [], own: Lot[] = [], sales: Sale[] = [], deposits: Money[] = [], took: Money[] = [], line: Array<[number, number]> = [];
  const pays: Array<{ lot: Lot; id: string; b: number; d: number; a: number; till: number }> = [];
  let cash = 0, n = 0;
  const has = (t: string) => p.at(t, p.today) !== null;
  const close = (l: Lot, q: number, d: number, price: number, end = false) => {
    sales.push({ id: l.id, t: l.t, q, b: l.b, s: d, bp: l.bp, sp: price, made: q * (price - l.bp), gain: q * (price - l.bp), long: d >= longFrom(l.b), wash: 0, into: null, tack: 0, end });
    cash += q * price; l.q -= q;
    if (l.q < 1e-9) { own.splice(own.indexOf(l), 1); for (const v of pays) if (v.lot === l) v.till = d; }
    if (!end) n++;
  };
  const buyIndex = (d: number, money: number) => { const at = p.at(INDEX, d); if (at && money > 0) { own.push({ id: `i${d}-${own.length}`, t: INDEX, q: money / at, b: d, bp: at, s: null, sp: null }); cash -= money; } };

  for (const t of way === "index" ? [INDEX] : new Set(lots.map((l) => l.t))) for (const v of p.paid(t) ?? []) {
    evs.push([v.d, 0, () => {
      let sum = 0;
      for (const l of own) if (l.t === t && l.b < v.d) { const a = l.q * v.a; pays.push({ lot: l, id: l.id, b: l.b, d: v.d, a, till: Infinity }); sum += a; }
      if (!sum) return;
      cash += sum;
      if (way === "index") buyIndex(v.d, sum);
    }]);
  }
  for (const m of given ?? []) evs.push([m.d, 1, () => { cash += m.a; if (way === "index") buyIndex(m.d, m.a); }]);
  if (way !== "index") for (const l of lots) {
    evs.push([l.b, 3, () => {
      let q = l.q;
      const cost = q * l.bp;
      if (cost > cash + 0.005) {
        if (!given) { deposits.push({ d: l.b, a: cost - cash }); cash = cost; }
        else { q = Math.max(0, cash / l.bp); if (q * l.bp < 25) q = 0; } // the money isn't there: it is still in what was not sold
      }
      if (q > 0) { own.push({ ...l, q }); cash -= q * l.bp; }
    }]);
    let d = l.s;
    if (d !== null && has(l.t)) { if (way === "never") d = null; else if (way === "year") d = Math.max(d, longFrom(l.b)); }
    if (d !== null && d <= p.today) { const day = d; evs.push([day, l.s === l.b && day === l.b ? 4 : 2, () => { const o = own.find((x) => x.id === l.id); if (o) close(o, o.q, day, day === l.s ? l.sp ?? l.bp : worth(l, day, p)); }]); }
  }
  for (const m of outs) evs.push([m.d, 5, () => {
    // what you did: only money that these trades made can leave them. Anything else never came in here.
    const a = way === "did" ? Math.min(m.a, Math.max(0, cash)) : m.a;
    if (a < 0.005) return;
    while (a - cash > 0.005 && own.length) { const l = own[0], at = worth(l, m.d, p); if (!(at > 0)) { close(l, l.q, m.d, 0); continue; } close(l, Math.min(l.q, (a - cash) / at), m.d, at); }
    cash -= a; took.push({ d: m.d, a });
  }]);
  for (const d of marks) evs.push([d, 9, () => { line.push([d, cash + own.reduce((t, l) => t + l.q * worth(l, d, p), 0)]); }]);
  evs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (const e of evs) e[2]();

  const low = (v: { b: number; till: number }) => Math.min(v.till, p.today) - v.b > 60; // held long enough for the lower dividend rate
  const real = washes(sales.map((x) => ({ ...x })), own), open = own.map((l) => ({ ...l }));
  for (const l of [...own]) close(l, l.q, p.today, worth(l, p.today, p), true);
  const dividends = pays.map((v) => ({ id: v.id, d: v.d, a: v.a, low: low(v) }));
  const sum = (m: readonly Money[]) => m.reduce((t, x) => t + x.a, 0), put = sum(given ?? deposits), out = sum(took);
  const tax = totalOf(billsFor(washes(sales, []), dividends, who)), before = cash + out - put;
  return { sales: real, open, dividends, n, put, took: out, end: cash, before, tax, after: before - tax, deposits: given ? [...given] : deposits, outs: took, line };
}

export interface Compared { did: Outcome; never: Outcome; year: Outcome; index: Outcome; bills: Map<number, Bill>; first: number }
export function compare(lots: readonly Lot[], outs: readonly Money[], who: Filer, p: Prices, steps = 110): Compared | null {
  if (!lots.length) return null;
  const first = lots.reduce((m, l) => Math.min(m, l.b), Infinity), span = p.today - first;
  const marks = [...new Set(Array.from({ length: steps + 1 }, (_, i) => Math.round(first + (span * i) / steps)))];
  const did = play("did", lots, outs, who, p, null, marks), go = (w: Way) => play(w, lots, did.outs, who, p, did.deposits, w === "index" ? marks : []);
  return { did, never: go("never"), year: go("year"), index: go("index"), bills: billsFor(did.sales, did.dividends, who), first };
}

/** What one sale adds to its year's bill. A loss usually takes something off. */
export function adds(x: Sale, c: Compared, who: Filer): number {
  const y = yearOf(x.s), b = c.bills.get(y), prev = c.bills.get(y - 1);
  if (!b) return 0;
  return b.total - billFor(c.did.sales.filter((o) => o !== x && yearOf(o.s) === y), c.did.dividends.filter((v) => yearOf(v.d) === y), who, prev?.carry).total;
}
/** How much of a year's bill is there only because winners were sold within a year, at the same prices. */
export function forSellingEarly(y: number, c: Compared, who: Filer): number {
  const b = c.bills.get(y);
  if (!b) return 0;
  return b.total - billFor(c.did.sales.filter((x) => yearOf(x.s) === y).map((x) => (x.gain > 0 ? { ...x, long: true } : x)), c.did.dividends.filter((v) => yearOf(v.d) === y), who, c.bills.get(y - 1)?.carry).total;
}

// ── What was typed against what the market did ───────────────────────────
const SPLITS = [2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100];
/** The split between a price paid then and today's shares: 10 for a 10-for-1, 0.1 for a 1-for-10, 1 for none, null when it is neither. */
export function splitOf(typed: number, bar: { low: number; high: number; close: number }): number | null {
  if (typed >= bar.low * 0.93 && typed <= bar.high * 1.07) return 1;
  const r = typed / bar.close;
  return [...SPLITS, ...SPLITS.map((k) => 1 / k)].find((k) => Math.abs(r / k - 1) < 0.08) ?? null;
}
export interface Off { t: string; d: number; typed: number; market: number }
/** Lots in today's shares, the stocks whose split was counted, and prices that don't fit the day they were given for. */
export function fit(lots: readonly Lot[], bar: (t: string, d: number) => { low: number; high: number; close: number } | null): { lots: Lot[]; split: string[]; off: Off[] } {
  const split = new Set<string>(), off: Off[] = [];
  const out = lots.map((l) => {
    const at = bar(l.t, l.b);
    if (!at) return l;
    const k = splitOf(l.bp, at);
    if (k === null) off.push({ t: l.t, d: l.b, typed: l.bp, market: at.close });
    let sp = l.sp;
    const then = l.s === null || sp === null ? null : bar(l.t, l.s);
    if (then && sp !== null && l.s !== null) {
      const j = splitOf(sp, then);
      if (j === null) off.push({ t: l.t, d: l.s, typed: sp, market: then.close }); else if (j !== 1) sp /= j;
    }
    if (k === null || k === 1) return sp === l.sp ? l : { ...l, sp };
    split.add(l.t);
    return { ...l, q: l.q * k, bp: l.bp / k, sp };
  });
  return { lots: out, split: [...split], off };
}

// ── The form ─────────────────────────────────────────────────────────────
export type TradeField = "t" | "q" | "b" | "bp" | "s" | "sp";
export type TypedTrade = Record<TradeField, string>;
export const NO_TRADE: TypedTrade = { t: "", q: "", b: "", bp: "", s: "", sp: "" };
export const TICKER = /^[A-Z][A-Z0-9.]{0,7}$/;
const YMD = /^(19|20)\d\d-\d\d-\d\d$/;
/** A lot from what was typed, or the one thing to fix. */
export function lotOf(f: TypedTrade, own: boolean, today: number, num: (s: string) => number | null, id: string): { lot: Lot } | { ask: string } {
  const t = f.t.trim().toUpperCase(), q = num(f.q), bp = num(f.bp), sp = num(f.sp);
  if (!TICKER.test(t)) return { ask: "Type the stock’s letters, like NUE." };
  if (!q) return { ask: "Type how many shares." };
  if (!YMD.test(f.b)) return { ask: "Pick the day you bought it." };
  if (!bp) return { ask: "Type what you paid for a share." };
  const b = dayNo(f.b);
  if (b > today) return { ask: "The day you bought it is still ahead." };
  if (own) return { lot: { id, t, q, b, bp, s: null, sp: null } };
  if (!YMD.test(f.s)) return { ask: "Pick the day you sold it, or press I still own it." };
  if (sp === null) return { ask: "Type what you sold a share for." };
  const s = dayNo(f.s);
  if (s > today) return { ask: "The day you sold it is still ahead." };
  if (s < b) return { ask: "The sale is before the purchase. Check the two days." };
  return { lot: { id, t, q, b, bp, s, sp } };
}
