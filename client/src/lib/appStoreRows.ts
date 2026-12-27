// The rows of the App Store rankings page (#/data/appstore-rankings). Pure, so
// the rule that matters is tested: a chart that was not read is never shown as
// a ranking result.

export interface AppStoreRankRecord {
  t: "rank";
  ticker: string;
  company: string;
  storefront: "us" | "gb" | "ca";
  chart: "top-free" | "top-grossing";
  rank: number | null;
}
export interface AppStoreRatingRecord {
  t: "rating";
  ticker: string;
  company: string;
  avgRating: number | null;
  ratingCount: number | null;
}
export type AppStoreRecord = AppStoreRankRecord | AppStoreRatingRecord;

export interface AppStoreRow {
  ticker: string;
  company: string;
  /** null: read, and outside the top 100; undefined: that chart was not read */
  usFree?: number | null;
  usGrossing?: number | null;
  avgRating: number | null;
  ratingCount: number | null;
}

export const fmtRank = (n: number | null | undefined): string =>
  n === undefined ? "not read" : n === null ? "outside top 100" : `#${n}`;

export function buildAppStoreRows(records: readonly AppStoreRecord[]): AppStoreRow[] {
  const byTicker = new Map<string, AppStoreRow>();
  const get = (ticker: string, company: string): AppStoreRow => {
    let row = byTicker.get(ticker);
    if (!row) {
      row = { ticker, company, avgRating: null, ratingCount: null };
      byTicker.set(ticker, row);
    }
    return row;
  };
  for (const r of records) {
    if (r.t === "rank") {
      if (r.storefront !== "us") continue; // the page shows the US only; the UK and Canada are saved too
      const row = get(r.ticker, r.company);
      if (r.chart === "top-free") row.usFree = r.rank;
      else row.usGrossing = r.rank;
    } else {
      const row = get(r.ticker, r.company);
      row.avgRating = r.avgRating;
      row.ratingCount = r.ratingCount;
    }
  }
  return [...byTicker.values()].sort((a, b) => {
    const bestA = Math.min(a.usFree ?? Infinity, a.usGrossing ?? Infinity);
    const bestB = Math.min(b.usFree ?? Infinity, b.usGrossing ?? Infinity);
    if (bestA !== bestB) return bestA - bestB;
    return a.ticker.localeCompare(b.ticker);
  });
}

/** Which US chart is missing from the newest read, in words; "" when both are there. */
export function unreadChartLine(rows: readonly AppStoreRow[]): string {
  if (!rows.length) return "";
  const free = rows.some((r) => r.usFree !== undefined);
  const grossing = rows.some((r) => r.usGrossing !== undefined);
  if (free && grossing) return "";
  if (!free && !grossing) return "Apple sent neither of the two US charts at our last read, so both columns say \"not read\".";
  return `Apple did not send the US ${free ? "top grossing" : "top free"} chart at our last read, so that column says "not read".`;
}
