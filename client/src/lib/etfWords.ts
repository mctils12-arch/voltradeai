/** How the fund is run, only where the engine knows: anything else is "Not stated". */
export function managementWords(style: string | null | undefined): string {
  const s = (style ?? "").toLowerCase();
  return s.startsWith("passive") ? "Passive" : s.startsWith("active") ? "Active" : "Not stated";
}

// The calculator's slider: a tenfold amount every quarter of the way, so the
// labels under it stand where their amounts are.
export const SLIDER_LABELS = ["$100", "$1K", "$10K", "$100K", "$1M"];

/** Dollars at a slider position of 0 to 100, to two figures. */
export function sliderDollars(position: number): number {
  const dollars = 100 * 10 ** (Math.max(0, Math.min(100, position)) / 25);
  const unit = 10 ** (Math.floor(Math.log10(dollars) + 1e-9) - 1);
  return Math.round(dollars / unit) * unit;
}

/** Where an amount stands on the slider; past either end it stops there. */
export function sliderPosition(dollars: number): number {
  return Math.max(0, Math.min(100, 25 * Math.log10(Math.max(dollars, 100) / 100)));
}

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
