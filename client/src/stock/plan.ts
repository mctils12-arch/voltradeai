// plan: what a trade could lose and make, worked out from what the person types. No React, no requests (plan.test.ts).
// Arithmetic only: it never says whether to trade, and an option's price before its last day is not guessed.
export type Kind = "shares" | "call" | "put" | "spread";
export const KINDS: ReadonlyArray<readonly [Kind, string]> = [["shares", "Shares"], ["call", "Call"], ["put", "Put"], ["spread", "Call spread"]];
export type Field = "account" | "risk" | "entry" | "stop" | "strike" | "premium" | "short" | "collect" | "contracts" | "taxShort" | "taxLong";
export type Typed = Record<Field, string>;
export const EMPTY: Typed = { account: "25000", risk: "1", entry: "", stop: "", strike: "", premium: "", short: "", collect: "", contracts: "1", taxShort: "24", taxLong: "15" };
/** The prices a plan starts from when the price is known. The exit is 5% below, only so that there is something to change. */
export function startAt(price: number | null): Pick<Typed, "entry" | "stop" | "strike" | "short"> {
  if (!price || !(price > 0)) return { entry: "", stop: "", strike: "", short: "" };
  const to = (v: number, step: number) => String(Number((Math.round(v / step) * step).toFixed(2)));
  const listed = price >= 200 ? 5 : price >= 25 ? 1 : 0.5, strike = Math.max(Number(to(price, listed)), listed); // options are listed at round prices
  return { entry: price.toFixed(2), stop: to(price * 0.95, price >= 50 ? 1 : 0.01), strike: String(strike), short: String(Math.max(Number(to(price * 1.1, listed)), strike + listed)) };
}

/** "$1,250.50" and "1250.5" are the same number; anything else is no number. */
export function num(s: string): number | null {
  const t = s.replace(/[$,%\s]/g, "");
  return /^\d*\.?\d+$|^\d+\.$/.test(t) ? Number(t) : null;
}

export interface Plan {
  /** shares, or contracts of 100 */
  n: number; cost: number;
  most: number; best: number | null; breakEven: number;
  /** what the person said they would risk, in dollars */
  cap: number;
  /** why the size is what it is, or that it is over the risk */
  note: { text: string; warn: boolean } | null;
  pay: (price: number) => number;
  /** the prices where the line bends */
  bends: number[];
}
export type Result = { ok: true; plan: Plan } | { ok: false; ask: string };
const ask = (text: string): Result => ({ ok: false, ask: text });
export const dollars = (v: number): string => `$${Math.round(v).toLocaleString("en-US")}`;

export function work(kind: Kind, t: Typed): Result {
  const account = num(t.account), risk = num(t.risk);
  if (!account) return ask("Type the size of your account.");
  if (!risk || risk > 100) return ask("Type how much of it you would risk, from 0 to 100 percent.");
  const cap = (account * risk) / 100;
  if (kind === "shares") {
    const entry = num(t.entry), stop = num(t.stop);
    if (!entry) return ask("Type the price you would buy at.");
    if (stop === null) return ask("Type the price where you would get out.");
    if (stop >= entry) return ask("Set the exit below the price you would buy at.");
    const byRisk = Math.floor(cap / (entry - stop) + 1e-9), byMoney = Math.floor(account / entry + 1e-9), n = Math.min(byRisk, byMoney);
    if (n < 1) return ask(byMoney < 1 ? "One share costs more than your account holds." : `One share could lose ${dollars(entry - stop)}, more than the ${dollars(cap)} you would risk. Move the exit closer or raise the risk.`);
    return { ok: true, plan: {
      n, cost: n * entry, most: n * (entry - stop), best: null, breakEven: entry, cap, bends: [stop, entry], pay: (p) => n * (Math.max(p, stop) - entry),
      note: byMoney < byRisk ? { text: `Your account buys ${n.toLocaleString("en-US")} at most, so less than the ${dollars(cap)} is at risk.`, warn: false } : null,
    } };
  }
  const strike = num(t.strike), premium = num(t.premium), n = num(t.contracts);
  if (!strike) return ask(kind === "put" ? "Type the price the option lets you sell at." : "Type the price the option lets you buy at.");
  if (!premium) return ask("Type what the option costs per share. Your broker shows it as the ask.");
  if (!n || !Number.isInteger(n)) return ask("Type how many contracts, as a whole number.");
  let each = premium, short = Infinity;
  if (kind === "spread") {
    const s = num(t.short), c = num(t.collect);
    if (!s) return ask("Type the higher price, where you sell the right to buy.");
    if (s <= strike) return ask("The option you sell has to be at a higher price than the one you buy.");
    if (c === null) return ask("Type what you collect per share for the one you sell. Your broker shows it as the bid.");
    if (c >= premium) return ask("You should collect less than you pay. Check the two option prices.");
    if (premium - c >= s - strike) return ask("At these prices it can only lose. Check the two option prices.");
    each = premium - c; short = s;
  }
  if (kind === "put" && premium >= strike) return ask("The option costs more than it could ever pay. Check its price.");
  const lots = n * 100, most = lots * each, fits = Math.floor(cap / (each * 100) + 1e-9);
  const value = kind === "put" ? (p: number) => Math.max(strike - p, 0) : (p: number) => Math.min(Math.max(p - strike, 0), short - strike);
  return { ok: true, plan: {
    n, cost: most, most, cap, breakEven: kind === "put" ? strike - each : strike + each,
    best: kind === "put" ? lots * (strike - each) : short < Infinity ? lots * (short - strike - each) : null,
    bends: short < Infinity ? [strike, short] : [strike], pay: (p) => lots * (value(p) - each),
    note: most > cap + 0.5 ? { text: `That is more than the ${dollars(cap)} you said you would risk. ${fits < 1 ? "One contract is already over it." : `${fits === 1 ? "One contract fits" : `${fits.toLocaleString("en-US")} contracts fit`}.`}`, warn: true } : null,
  } };
}

export function sentence(kind: Kind, p: Plan, stop: number | null): string {
  if (kind !== "shares") return `You pay ${dollars(p.cost)}, and you can lose all of it.`;
  return `${p.n.toLocaleString("en-US")} ${p.n === 1 ? "share" : "shares"} for ${dollars(p.cost)}. If you get out at ${price(stop ?? 0)}, you lose about ${dollars(p.most)}.`;
}
export const price = (v: number): string => `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/** The prices the picture covers: a fifth either side, and always every bend and the break-even with room to see them. */
export function span(p: Plan, now: number | null): { lo: number; hi: number; step: number } {
  const mid = now ?? p.bends[p.bends.length - 1], xs = [...p.bends, p.breakEven, mid];
  const raw = { lo: Math.max(0, Math.min(mid * 0.8, Math.min(...xs) * 0.94)), hi: Math.max(mid * 1.2, Math.max(...xs) * 1.06) };
  const rough = (raw.hi - raw.lo) / 5, mag = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= rough) ?? mag * 10;
  return { lo: Math.max(0, Math.floor(raw.lo / step) * step), hi: Math.ceil(raw.hi / step) * step, step };
}

export interface After { within: number; over: number | null }
/** A gain after tax, sold within a year and, for shares, after more than a year. A loss is left as it is. */
export function afterTax(kind: Kind, gain: number, t: Typed): After | null {
  const s = num(t.taxShort), l = num(t.taxLong);
  if (gain <= 0 || s === null || l === null || s > 100 || l > 100) return null;
  return { within: gain * (1 - s / 100), over: kind === "shares" ? gain * (1 - l / 100) : null };
}
