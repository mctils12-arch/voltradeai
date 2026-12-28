// Which rows of the tax estimator count (2026-12-28). A trade with money in it
// but no sell date used to be left out without a word, so the page answered $0.
// 2026-12-28, second change: a row with a buy date and no sale is shares still
// held. It is never taxed, but a loss on the same stock within 30 days of that
// purchase is a wash sale, so the estimate has to know about it.
export interface TradeDates { symbol: string; account: string; buy_date: string; sell_date: string; proceeds: string; cost_basis: string }

const hasMoney = (t: TradeDates): boolean => Boolean(t.proceeds || t.cost_basis);

/** Shares bought and not sold: a buy date, and nothing about a sale. */
const stillHeld = (t: TradeDates): boolean => Boolean(t.buy_date) && !t.sell_date && !t.proceeds;

const which = (rows: number[]): string =>
  rows.length === 1 ? `Trade ${rows[0]}` : `Trades ${rows.slice(0, -1).join(", ")} and ${rows[rows.length - 1]}`;

const rowsWhere = (trades: readonly TradeDates[], f: (t: TradeDates) => boolean): number[] =>
  trades.flatMap((t, i) => ((hasMoney(t) || stillHeld(t)) && f(t) ? [i + 1] : []));

/** What has to be filled in before an estimate means anything, or null. */
export function tradesToFix(trades: readonly TradeDates[]): string | null {
  const below = rowsWhere(trades, (t) => Number(t.proceeds) < 0 || Number(t.cost_basis) < 0);
  if (below.length) return `${which(below)} ${below.length === 1 ? "has" : "have"} an amount below zero. Enter what you paid and what you got as plain amounts.`;
  const noSell = rowsWhere(trades, (t) => !t.sell_date && !stillHeld(t));
  if (noSell.length) return `${which(noSell)} ${noSell.length === 1 ? "has" : "have"} no sell date. Add it, or enter only the buy date for shares you still hold.`;
  const backwards = rowsWhere(trades, (t) => Boolean(t.buy_date && t.sell_date) && t.buy_date > t.sell_date);
  if (backwards.length) return `${which(backwards)} ${backwards.length === 1 ? "was" : "were"} sold before the buy date. Check the dates.`;
  const nameless = rowsWhere(trades, (t) => stillHeld(t) && !t.symbol.trim());
  if (nameless.length) return `${which(nameless)} ${nameless.length === 1 ? "is" : "are"} shares you still hold. Add the symbol, so a loss on the same stock can be checked.`;
  return null;
}

/** An income or rate the estimate cannot use, or null. */
export function incomeToFix(p: { w2: string; inc1099: string; stateRate: string }): string | null {
  if (Number(p.w2) < 0) return "W-2 income can't be below zero.";
  if (Number(p.inc1099) < 0) return "Self-employed income can't be below zero.";
  const rate = Number(p.stateRate || 0);
  return rate >= 0 && rate <= 100 ? null : "The state rate has to be between 0 and 100 percent.";
}

export const countedTrades = <T extends TradeDates>(trades: readonly T[]): T[] => trades.filter((t) => (hasMoney(t) && Boolean(t.sell_date)) || stillHeld(t));

/** Said beside the result: taxed as short-term only because the buy date is missing. */
export function uncertainTrades(trades: readonly TradeDates[]): string | null {
  const noBuy = rowsWhere(trades, (t) => Boolean(t.sell_date) && !t.buy_date && t.account === "taxable");
  if (!noBuy.length) return null;
  return `${which(noBuy)} ${noBuy.length === 1 ? "has" : "have"} no buy date, so ${noBuy.length === 1 ? "it is" : "they are"} counted as short-term, at the higher rate.`;
}
