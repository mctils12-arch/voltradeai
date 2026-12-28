// Which rows of the tax estimator count (2026-12-28). A trade with money in it
// but no sell date used to be left out without a word, so the page answered $0.
export interface TradeDates { account: string; buy_date: string; sell_date: string; proceeds: string; cost_basis: string }

const hasMoney = (t: TradeDates): boolean => Boolean(t.proceeds || t.cost_basis);

const which = (rows: number[]): string =>
  rows.length === 1 ? `Trade ${rows[0]}` : `Trades ${rows.slice(0, -1).join(", ")} and ${rows[rows.length - 1]}`;

const rowsWhere = (trades: readonly TradeDates[], f: (t: TradeDates) => boolean): number[] =>
  trades.flatMap((t, i) => (hasMoney(t) && f(t) ? [i + 1] : []));

/** What has to be filled in before an estimate means anything, or null. */
export function tradesToFix(trades: readonly TradeDates[]): string | null {
  const noSell = rowsWhere(trades, (t) => !t.sell_date);
  if (noSell.length) return `${which(noSell)} ${noSell.length === 1 ? "has" : "have"} no sell date. Add it, or clear the amounts.`;
  const backwards = rowsWhere(trades, (t) => Boolean(t.buy_date) && t.buy_date > t.sell_date);
  if (backwards.length) return `${which(backwards)} ${backwards.length === 1 ? "was" : "were"} sold before the buy date. Check the dates.`;
  return null;
}

export const countedTrades = <T extends TradeDates>(trades: readonly T[]): T[] => trades.filter((t) => hasMoney(t) && Boolean(t.sell_date));

/** Said beside the result: taxed as short-term only because the buy date is missing. */
export function uncertainTrades(trades: readonly TradeDates[]): string | null {
  const noBuy = rowsWhere(trades, (t) => !t.buy_date && t.account === "taxable");
  if (!noBuy.length) return null;
  return `${which(noBuy)} ${noBuy.length === 1 ? "has" : "have"} no buy date, so ${noBuy.length === 1 ? "it is" : "they are"} counted as short-term, at the higher rate.`;
}
