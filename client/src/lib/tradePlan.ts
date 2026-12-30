// The trade planner's inputs and words (pages/planner.tsx). alphadesk/planner.py
// checks the same things again and works out the plan; what can be told here is
// said at once, without a round trip.

export interface PlanTarget {
  r: number; price: number; gain_per_share: number; total_gain: number; gain_pct: number;
  /** the price the visitor typed, not a multiple of the risk */
  own?: boolean;
}

export interface PlanInputs { account: string; riskPct: string; entry: string; stop: string; stopMult: string; targetPrice: string; direction: string }

const num = (s: string): number => (s.trim() ? Number(s) : NaN);

/** A price as it is quoted: to the cent, and to four decimals under $1. */
export function priceWords(n: number): string {
  return n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: Math.abs(n) < 1 ? 4 : 2 });
}

/** The first thing that makes these inputs unusable, in one line, or null. */
export function planProblem(p: PlanInputs): string | null {
  if (!(num(p.account) > 0)) return "Enter your account value, above $0.";
  const risk = num(p.riskPct);
  if (!(risk > 0 && risk <= 100)) return "Risk per trade must be more than 0% and no more than 100%.";
  for (const [typed, name] of [[p.entry, "entry price"], [p.stop, "stop"], [p.targetPrice, "target"]]) {
    if (typed.trim() && !(num(typed) > 0)) return `The ${name} must be a price above $0.`;
  }
  const entry = num(p.entry), stop = num(p.stop), short = p.direction === "short";
  if (!p.stop.trim() && p.stopMult.trim() && !(num(p.stopMult) > 0)) return "The auto stop must be more than 0 daily moves.";
  if (entry > 0 && stop > 0 && (short ? stop <= entry : stop >= entry)) {
    return `A ${short ? "short" : "long"} trade needs its stop ${short ? "above" : "below"} the entry price of ${priceWords(entry)}. Yours is ${priceWords(stop)}.`;
  }
  return null;
}

/** The target the plan is read by: the visitor's own, else 2R, else the first there is. */
export function headlineTarget<T extends PlanTarget>(targets: readonly T[]): T | null {
  return targets.find((t) => t.own) ?? targets.find((t) => t.r === 2) ?? targets[0] ?? null;
}

/** What is typed as a tax rate, as a share of 1; null when it is not a rate from 0 to 100. */
export function taxShare(typed: string): number | null {
  const n = num(typed);
  return n >= 0 && n <= 100 ? n / 100 : null;
}
