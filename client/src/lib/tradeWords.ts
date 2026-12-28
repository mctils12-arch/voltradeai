// The words the Trade page shows for what analyze.py answers.
//
// analyze.py's strings are read by the bot as well as by the page (server/bot.ts
// takes a confidence from the symbol in `signal`, bot_engine.py matches
// "Squeeze Watch"), so they stay exactly as they are and the page says them in
// its own words here. Numbers pass through untouched. tradeWords.test.ts reads
// analyze.py and fails when a sentence there has no entry here.

import { dayWords } from "./dayWords";
import { verdictTone } from "./verdictTone";

/** Pictographs, dingbats and their joiners; not letters, digits, arrows or maths. */
const PICTOGRAPHS = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{23E9}-\u{23FA}\u{231A}\u{231B}\u{FE0F}\u{200D}\u{20E3}]/gu;

export function stripPictographs(s: string | null | undefined): string {
  return (s ?? "").replace(PICTOGRAPHS, "").replace(/\s{2,}/g, " ").trim();
}

/** "BUY CALL SPREAD" → "Buy call spread"; "AVOID — WAIT" → "Avoid, wait". */
export function actionWords(action: string | null | undefined): string {
  const a = stripPictographs(action).replace(/\s+[—–-]\s+/g, ", ").toLowerCase();
  return a ? a[0].toUpperCase() + a.slice(1) : "";
}

const SIGNALS: Record<string, string> = {
  "No Clear Edge": "No clear edge",
  "Squeeze Watch": "Possible short squeeze",
  "Earnings Edge": "Options cheap before earnings",
  "Earnings Risk": "Earnings risk",
  "Sell the Hype": "Expensive options",
  "Danger Zone": "Weak fundamentals, expensive options",
  "Buy the Dip": "Strong fundamentals, weak sentiment",
  "Fade the Fear": "Very weak sentiment, cheap options",
  "Clear Buy": "Strong fundamentals, cheap options",
};

export function signalWords(signal: string | null | undefined): string {
  const s = stripPictographs(signal);
  return SIGNALS[s] ?? s;
}

/** The sentiment panel's own flag: set from sentiment and short interest, not from option prices. */
const FLAGS: Record<string, { title: string; body: string }> = {
  "Squeeze Watch": { title: "Possible short squeeze", body: "Very bullish posts and more than 15% of the float sold short." },
  "Sell the Hype": { title: "Very bullish crowd", body: "Professional traders often sell when retail sentiment is this high." },
  "Buy the Dip": { title: "Weak sentiment, strong fundamentals", body: "Institutions often buy when retail sentiment is this low." },
  "Fade the Fear": { title: "Very weak sentiment", body: "Readings this low are often followed by a rebound." },
};

export function flagWords(flag: string | null | undefined): { title: string; body: string } | null {
  const f = stripPictographs(flag);
  return f ? FLAGS[f] ?? { title: f, body: "" } : null;
}

// Sentences with a figure in them: the figure is carried across as written.
const PATTERNS: [RegExp, (m: RegExpMatchArray) => string][] = [
  [/^Consistent beater \((\d+)%\) \+ options underpriced vs historical move$/, (m) => `It has beaten estimates ${m[1]}% of the time, and options cost less than its past earnings moves.`],
  [/^Retail euphoric, IV elevated \(\+([\d.]+)% over RV\) — sell overpriced options, collect credit$/, (m) => `Retail sentiment is very high and implied volatility is ${m[1]} points above realized. Selling options collects that premium.`],
  [/^IV significantly elevated \(\+([\d.]+)% over RV\) — premium rich, sell straddle or iron condor$/, (m) => `Implied volatility is ${m[1]} points above realized, so premium is expensive. Sell a straddle or an iron condor.`],
  [/^Strong IV Crush setup — IV implying ([\d.]+)% move but history shows ([\d.]+)%\. Sell straddle (\d+)d before earnings\.$/, (m) => `Options price in a ${m[1]}% move; past moves averaged ${m[2]}%. Sell a straddle ${m[3]} days before earnings.`],
  [/^Short float ([\d.]+)%, ([\d.]+) days to cover — shorts are trapped\. Retail FOMO building\.$/, (m) => `${m[1]}% of the float is short, with ${m[2]} days to cover and high retail interest.`],
  [/^Short float ([\d.]+)% with rising sentiment\. Watch for volume catalyst\.$/, (m) => `${m[1]}% of the float is short and sentiment is rising. Watch for a jump in volume.`],
  [/^Or buy ([A-Z.]+) for (?:2x )?leveraged (exposure|upside)$/, (m) => `${m[1]} is a leveraged fund on the same stock or index.`],
  [/^Or buy ([A-Z.]+) for leveraged short$/, (m) => `${m[1]} is a leveraged fund that rises when the stock or index falls.`],
];

const SENTENCES: Record<string, string> = {
  // get_recommendation
  "Mixed signals — no strong directional or volatility edge right now": "The signals are mixed. Neither direction nor volatility gives an edge right now.",
  "Short interest elevated + retail buzz spiking — squeeze setup forming": "Short interest is high and retail interest is rising, which can force short sellers to buy.",
  "Earnings in <7 days, IV inflated — wait for post-earnings IV crush to sell premium": "Earnings are within 7 days and implied volatility is high. Wait until it falls after the report before selling premium.",
  "Weak fundamentals + retail still bullish + high IV — stock vulnerable, buy puts or bear spread": "Fundamentals are weak, retail is still bullish and implied volatility is high. Buy puts or a bear spread.",
  "Retail bearish but fundamentals strong + IV cheap — stock undervalued, buy shares or calls cheap": "Retail is bearish, but fundamentals are strong and options are cheap. Buy shares or calls.",
  "Extreme retail fear + cheap IV — buy calls before the crowd realizes they're wrong": "Retail sentiment is very low and options are cheap. Buy calls.",
  "Strong fundamentals + cheap IV — straightforward long opportunity": "Fundamentals are strong and options are cheap, which favors buying.",
  "Analysis unavailable": "The analysis is not available right now.",
  // compute_vrp
  "Unavailable — no option chain with a usable implied vol": "Not available: no option chain has a usable implied volatility.",
  "Sell vol — implied vol is overpriced vs realized": "Options are expensive: implied volatility is well above realized.",
  "Buy vol — implied vol is underpriced vs realized": "Options are cheap: implied volatility is below realized.",
  "Neutral — implied vol is near fair value": "Options are fairly priced: implied volatility is close to realized.",
  // compute_put_call_ratio
  "Heavy put buying — contrarian BUY signal. Market expects big drop.": "Put positions are very heavy. The market is braced for a drop, which contrarians read as a buy signal.",
  "More puts than calls — cautious/bearish positioning.": "More puts than calls are open: cautious positioning.",
  "Normal put/call balance — no extreme positioning.": "Puts and calls are in normal balance.",
  "More calls than puts — bullish positioning.": "More calls than puts are open: bullish positioning.",
  "Heavy call buying — contrarian SELL signal. Euphoria may be peaking.": "Call positions are very heavy, which contrarians read as a sell signal.",
  "No open interest data": "No open interest figures.",
  "Could not compute": "Could not be worked out.",
  // compute_iv_crush_score
  "No upcoming earnings within 21 days": "No earnings within 21 days.",
  "Insufficient data": "Not enough data.",
  "Moderate IV Crush — sell iron condor or strangle before earnings.": "Options cost somewhat more than its past earnings moves. Sell an iron condor or a strangle before earnings.",
  "IV is CHEAP vs history — consider buying a straddle before earnings.": "Options cost less than past earnings moves. Consider buying a straddle before earnings.",
  "IV fairly priced vs earnings history. No strong crush play.": "Options are priced in line with past earnings moves.",
  // compute_short_squeeze_score
  "High Squeeze Risk": "High squeeze risk",
  "Moderate Squeeze Potential": "Moderate squeeze potential",
  "Low Squeeze Risk": "Low squeeze risk",
  "No Squeeze Risk": "No squeeze risk",
  "Some short interest but not enough for a major squeeze.": "Some short interest, but not enough for a large squeeze.",
  "Low short interest — stock moves on fundamentals.": "Short interest is low.",
  // compute_relative_strength
  "In line with Market": "In line with the market",
  "Outperforming Market": "Ahead of the market",
  "Strong Outperformer": "Well ahead of the market",
  "Underperforming": "Behind the market",
  "Weak — Lagging Market": "Well behind the market",
  "Very Weak": "Very weak",
  // get_earnings_intelligence
  "CAUTION: Binary event": "The price can jump either way on the report.",
  "Buy Call before close, sell at open": "Buy a call before the close and sell it at the open",
  "Sell Straddle — collect IV crush": "Sell a straddle, to gain when volatility falls",
  "Buy Call day before, close at open": "Buy a call the day before and close it at the open",
  "Sell Straddle — IV elevated before earnings": "Sell a straddle: volatility is high before earnings",
  // compute_put_call_ratio / get_sentiment / compute_options_flow labels
  "Extreme Fear": "Extreme fear",
  "Extreme Greed": "Extreme greed",
  "Extremely Bullish": "Very bullish",
  "Extremely Bearish": "Very bearish",
  "Heavy Call Buying": "Heavy call buying",
  "Heavy Put Buying": "Heavy put buying",
  "No reading": "No reading",
};

/** One analyze.py sentence in the page's words; a sentence it does not know, cleaned of symbols. */
export function plainWords(text: string | null | undefined): string {
  const s = stripPictographs(text);
  if (SENTENCES[s] !== undefined) return SENTENCES[s];
  for (const [re, say] of PATTERNS) {
    const m = s.match(re);
    if (m) return say(m);
  }
  return s;
}

/** The earnings call is "<trade> | <caution>": the trade alone, since the caution has its own line. */
export function earningsPlay(rec: string | null | undefined): string {
  const first = stripPictographs(rec).split(" | ")[0];
  return first.startsWith("CAUTION") ? "" : plainWords(first);
}

/** What placing the verdict's trade means, in two sentences. */
export function whatToDo(action: string | null | undefined): string {
  const a = (action ?? "").toUpperCase();
  if (a.includes("AVOID")) return "Stay out until the earnings report has passed.";
  if (a.includes("BUY STOCK")) return "Buy the shares outright. It takes more capital than options and has no expiry. Set a stop-loss below recent support.";
  if (a.includes("SPREAD")) return "Buy one option and sell another further out in the same expiry. The most you can lose is the net premium, and the gain is capped.";
  if (a.includes("BUY CALL")) return "Buy a call: the right to buy at a set price. The most you can lose is the premium, and the gain has no cap.";
  if (a.includes("BUY PUT")) return "Buy a put: the right to sell at a set price. The most you can lose is the premium, and the gain grows as the stock falls.";
  if (a.includes("BUY OPTIONS")) return "Buy a call if you expect a rise or a put if you expect a fall. The most you can lose is the premium.";
  if (a.includes("SELL")) return "Sell a call if you are neutral to bearish, or a put if you are neutral to bullish. You keep the premium if the stock stays inside your strike. If it moves against you, the loss can be larger than the premium.";
  if (a.includes("WAIT") || a.includes("HOLD")) return "Look again when implied volatility changes or there is news.";
  return "Compare the signals and the ranked spreads below before choosing an entry.";
}

/**
 * The ranked spreads are scored without looking at the read (composite_score:
 * volatility edge, quotes, odds, reward), so the top one can lean the other
 * way. Said in words where it does; the scores and the read stay as they are.
 */
export function spreadAgainstRead(action: string | null | undefined, spreadType: string | null | undefined): string | null {
  const t = (spreadType ?? "").toLowerCase();
  const read = verdictTone(action);
  const lean = t.startsWith("bull") ? "up" : t.startsWith("bear") ? "down" : t ? "flat" : null;
  if (!lean || read === "flat" || lean === read) return null;
  const needs = lean === "up" ? "holds up or rises" : lean === "down" ? "stays low or falls" : "stays in a range";
  return `This spread gains if the stock ${needs}, which is not what the read above expects. Spreads are scored on option prices, quotes and odds, not on direction.`;
}

/** A label with the one option expiry its figure comes from. */
export function atExpiry(label: string, expiry: string | null | undefined, year?: number): string {
  return expiry ? `${label}, ${dayWords(expiry, year)} expiry` : label;
}

export const PER_SHARE = "Prices are per share. One contract covers 100 shares, so multiply by 100.";

/** What a spread can lose, per share. The engine sends null for a short straddle, whose loss has no limit. */
export function maxLossWords(maxLoss: number | null | undefined): string {
  return maxLoss === null ? "No limit" : maxLoss === undefined ? "Not available" : `$${maxLoss.toFixed(2)}`;
}

export interface FundOnStock { ticker: string; multiple: number }

/** "AAPU 2x, AAPD 1x inverse": each fund says its own multiple, since not all are leveraged. */
export function fundWords(funds: FundOnStock[] | null | undefined): string {
  return (funds ?? []).map((f) => `${f.ticker} ${Math.abs(f.multiple)}x${f.multiple < 0 ? " inverse" : ""}`).join(", ");
}

export interface EarningsMoves {
  iv_implied_move?: number | null; avg_move_pct?: number | null; options_edge?: number | null;
  gap_and_hold?: boolean | null; max_drop_pct?: number | null; past_reports?: number | null;
}
export interface EarningsRow { label: string; value: string; tone?: "down" | "quiet"; note?: string }

/** The rows on how far the stock moves on a report. Without its past report days those rows say so. */
export function earningsRows(e: EarningsMoves): EarningsRow[] {
  const missing = (label: string, note?: string): EarningsRow => ({ label, value: "Not available", tone: "quiet", note });
  const rows: EarningsRow[] = [
    e.iv_implied_move == null ? missing("Move priced into options") : { label: "Move priced into options", value: `${e.iv_implied_move.toFixed(1)}%` },
  ];
  if (e.avg_move_pct == null) {
    return [...rows, missing("Average past move", "The days of its past reports could not be read."), missing("Holds its gain after a beat"), missing("Largest past drop")];
  }
  rows.push({ label: "Average past move", value: `${e.avg_move_pct.toFixed(1)}%`, note: e.past_reports ? `On the day after each of its last ${e.past_reports} reports, or the same day for one before the close.` : undefined });
  if (e.options_edge != null) {
    rows.push({ label: "Past move minus priced move", value: `${e.options_edge > 0 ? "+" : ""}${e.options_edge.toFixed(1)}%`,
      note: e.options_edge > 0 ? "Options cost less than its past earnings moves, which favors buying them." : "Options cost more than its past earnings moves, which favors selling them." });
  }
  rows.push({ label: "Holds its gain after a beat", value: e.gap_and_hold == null ? "Not enough history" : e.gap_and_hold ? "Often" : "Rarely" });
  if (e.max_drop_pct) rows.push({ label: "Largest past drop", value: `-${e.max_drop_pct.toFixed(1)}%`, tone: "down" });
  return rows;
}

export { dayWords };
