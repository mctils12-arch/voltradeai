// The words Smart money, Structure and Research show for what insights.py and
// alphadesk answer (2026-12-27). The server's sentences stay as they are; the
// page says them in its own words here. Figures are carried across as written.
import { dayWords } from "./dayWords";
import { priceWords } from "./tradePlan";
import { stripPictographs } from "./tradeWords";

/** A server sentence without pictographs, dash asides or arrows used as words. */
export function tidyText(text: string | null | undefined): string {
  return stripPictographs(text).replace(/\s+[—–]\s+/g, ", ").replace(/\s*\u2192\s*/g, ": ");
}

// insights.py joins several sentences into one string, so each is replaced
// where it stands. An empty replacement is a sentence whose figure and word
// already stand in the rows above it.
const INSIGHTS: [RegExp, string][] = [
  [/(\d+)% of shares are held by insiders\/restricted — smaller float means bigger price moves\./g, "$1% of shares are held by insiders or restricted. A smaller float means bigger price moves."],
  [/Short interest is ([\d.]+)% of float — that's a squeeze setup if a catalyst hits\./g, "Short interest is $1% of the float, which can turn into a squeeze if news moves the price."],
  [/Short interest ([\d.]+)% of float \(moderate\)\./g, "Short interest is moderate, at $1% of the float."],
  [/Days to cover: [\d.]+\./g, ""],
  [/OBV shows ACCUMULATION — smart money buying on volume\./g, "On-balance volume is rising, a sign of buying."],
  [/OBV shows DISTRIBUTION — smart money selling on volume\./g, "On-balance volume is falling, a sign of selling."],
  [/MFI (-?\d+) — overbought \(institutional distribution risk\)\./g, "A money flow index of $1 is overbought: large holders may be selling."],
  [/MFI (-?\d+) — oversold \(potential reversal\)\./g, "A money flow index of $1 is oversold: the price may turn."],
  [/MFI -?\d+ — neutral\./g, ""],
  [/Up-day volume is ([\d.]+)x down-day volume — buyers in control\./g, "Volume on up days is $1x volume on down days, so buyers are ahead."],
  [/Down-day volume is ([\d.]+)x up-day volume — sellers in control\./g, "Volume on down days is $1x volume on up days, so sellers are ahead."],
  [/Mixed flow signals\./g, "The signals are mixed."],
  [/Nearest (?:resistance|support): .+? at \$[\d.]+ \([+-][\d.]+%\)\./g, ""],
  [/POC at \$([\d.]+) — price is at fair value \(most-traded zone\)\./g, "The price is within 2% of $$$1, its most traded price."],
  [/Multiple levels — see chart\./g, "The levels are listed above."],
  [/Gamma pin at \$[\d.]+ \([+-][\d.]+% from spot\) — strike with most open interest, market makers pull price toward it on op-ex\./g, ""],
  [/Max pain \$[\d.]+ \([+-][\d.]+%\) — option writers' optimal pin\./g, ""],
  [/Put\/Call ratio [\d.]+ — [A-Za-z ]+\./g, ""],
  [/Standard options activity\./g, "Nothing unusual in the options."],
];

/** The plain_english line of one insights section; "" when the rows already say all of it. */
export function insightWords(text: string | null | undefined): string {
  let s = stripPictographs(text);
  for (const [re, say] of INSIGHTS) s = s.replace(re, say);
  return tidyText(s.replace(/\s{2,}/g, " "));
}

/** Why a section has no figures. The engine says whether the source failed or
 *  simply has none; an outage must never read as a fact about the stock. */
export function missingLine(reason: string | null | undefined, none: string): string {
  return /failed|unavailable/i.test(reason ?? "") ? "This could not be loaded right now. Try again in a few minutes." : none;
}

/** Research: the price with the day of its trade, in New York. Without a trade time, the price alone. */
export function priceLine(price: number | null | undefined, asOf: string | null | undefined): string {
  if (typeof price !== "number" || !Number.isFinite(price)) return "Price not available";
  return asOf ? `${priceWords(price)}, as of ${dayWords(asOf)}` : priceWords(price);
}

/** Research: a last trade more than about a week of trading old. */
export function oldPriceLine(stale: boolean | null | undefined, asOf: string | null | undefined): string | null {
  return stale ? `The last trade we have is from ${dayWords(asOf)}. The price and everything measured against it may be out of date.` : null;
}

/** Research: what an expected move rests on when no option quote gave a volatility. */
export function moveBasis(basis: string | null | undefined): string | undefined {
  return basis === "realized" ? "From the stock's past moves, not from option prices" : undefined;
}

/** The filing summary. Without a language model the engine scans for keywords and tells the developer so. */
export function filingWords(text: string | null | undefined): string {
  return tidyText(text).replace(
    /Heuristic scan of (\d+) filings: (\d+) positive vs (\d+) cautionary signals\. Wire an LLM reader for true narrative analysis\./,
    "A keyword scan of $1 filings found $2 positive and $3 cautionary terms. The filings were not read for meaning.",
  );
}
