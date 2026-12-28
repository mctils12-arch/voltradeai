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
