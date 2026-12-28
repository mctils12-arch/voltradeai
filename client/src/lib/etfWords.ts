// Where the ETF page's figures come from, in words (2026-12-28). The engine's
// own note credited "issuer feeds" for figures it reads from Yahoo, and
// credited NASDAQ for the holdings even when that list had not loaded.
export function etfSourceLine(holdingsSource: string | null | undefined): string {
  const list = holdingsSource === "nasdaq" ? "The holdings list comes from NASDAQ."
    : holdingsSource === "yfinance_top_n" ? "The holdings are the largest ones Yahoo Finance lists, because the full list didn't load."
    : "";
  return [
    "Prices and returns come from Alpaca, adjusted for splits and dividends.",
    list,
    "Fees and sector weights come from Yahoo Finance.",
    "Company details come from Polygon and Finnhub.",
    "Figures can be up to 15 minutes old, and company details up to a day.",
  ].filter(Boolean).join(" ");
}
