// What the short-sale volume page (#/data/short-volume) says about one ticker's
// history. FINRA writes one file each trading day, so every count is of trading
// days, not calendar days.

/** "62 trading days for AAPL" */
export const historyCount = (n: number, symbol: string): string => `${n} trading day${n === 1 ? "" : "s"} for ${symbol}`;

/** Why a ticker has no rows. `daysOnFile` is how many of FINRA's daily files the
 *  search went through: none is an empty record, not a wrong ticker. */
export function noHistoryLine(symbol: string, daysOnFile: number | null | undefined): string {
  if (daysOnFile === 0) return "We hold none of FINRA's daily files yet, so no ticker can be looked up.";
  const where = daysOnFile == null ? "in the files we hold"
    : daysOnFile === 1 ? "in the one trading day we hold" : `in the last ${daysOnFile} trading days we hold`;
  return `FINRA lists no short-sale volume for ${symbol} ${where}. Check the ticker. Stocks that trade only over the counter are not in these files.`;
}
