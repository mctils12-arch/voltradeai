// What the scanner says when the server could read only part of the market
// (2026-12-28): a short list must never pass for the day's most traded stocks.
export type ScannerGap = "active" | "movers" | "prices";

export function scannerGapLine(missing: readonly ScannerGap[] | undefined): string | null {
  const has = (g: ScannerGap) => missing?.includes(g) ?? false;
  if (has("active") && has("movers")) return "Today's lists of the most traded stocks and the biggest movers didn't load. These are a few large, well-known stocks.";
  const parts = [
    has("active") ? "The list of the most traded stocks didn't load, so many are missing here." : "",
    has("movers") ? "The list of the biggest movers didn't load, so many are missing here." : "",
    has("prices") ? "Some prices didn't load, so a few stocks are missing here." : "",
  ].filter(Boolean);
  return parts.length ? parts.join(" ") : null;
}

/** The screener's filters. Their limits are fixed, so the page says them. */
export type ScannerFilter = "all" | "gainers" | "losers" | "high_volume";
export const MOVE_PCT = 1;
export const HIGH_VOLUME_SHARES = 2_000_000;

export function passesFilter(filter: ScannerFilter, stock: { change_pct: number | null; volume: number }): boolean {
  if (filter === "gainers") return stock.change_pct !== null && stock.change_pct > MOVE_PCT;
  if (filter === "losers") return stock.change_pct !== null && stock.change_pct < -MOVE_PCT;
  if (filter === "high_volume") return stock.volume > HIGH_VOLUME_SHARES;
  return true;
}

/** What the chosen filter leaves out; null for "All". */
export function filterLine(filter: ScannerFilter): string | null {
  if (filter === "gainers") return `Gainers shows stocks up more than ${MOVE_PCT}%. Smaller moves are left out.`;
  if (filter === "losers") return `Losers shows stocks down more than ${MOVE_PCT}%. Smaller moves are left out.`;
  if (filter === "high_volume") return `High volume shows stocks with more than ${HIGH_VOLUME_SHARES / 1e6} million shares traded.`;
  return null;
}
