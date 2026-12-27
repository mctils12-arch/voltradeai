import { useState, useRef, useEffect, useCallback } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay, isTransientError } from "@/lib/queryClient";
import { LIVE_ANALYSIS, priceAsOfLabel } from "@/lib/liveRefresh";

// The moving world map behind this page is the Trade world's shared backdrop
// now (components/TradeBackdrop.tsx, mounted once by the app shell for every
// Trade tab, stale-chunk recovery included); this page only reports
// loading / loaded / ticker to it through lib/tradeBackdrop.
import { setTradeBackdrop, resetTradeBackdrop } from "@/lib/tradeBackdrop";
import { getActiveTicker, setActiveTicker } from "@/lib/activeTicker";
import InsightsView from "./InsightsView";
import ETFBuilderView from "./ETFBuilderView";
import { spreadsEmptyMessage } from "@/lib/spreadsEmpty";
import { analystRating, verdictTone } from "@/lib/verdictTone";
import { actionWords, dayWords, earningsPlay, flagWords, plainWords, signalWords, whatToDo } from "@/lib/tradeWords";
import { Direction, Explain, Facts, Figure, Group, Meter, Notice, Range, Row, type Tone } from "@/components/house";
import {
  Search, TrendingUp, TrendingDown, Minus, ChevronUp, ChevronDown,
  Activity, BarChart2, Zap, Moon, Sun, Volume2,
  DollarSign, AlertTriangle, CheckCircle, XCircle, Info, ArrowUp, ArrowDown,
  Building2, Users, Calendar, Layers, PieChart, Percent, Flame, Radio,
  TrendingUp as TrendUp, Cpu, Eye, ShieldAlert, Newspaper, Briefcase, X
} from "lucide-react";

// Props interface for AnalyzePage
// SECTION 2026-05-23: split the original two-way "options" vs "insights"
// sub-tab into four sections to match the new top-nav dropdown:
//   - "options"     → Options & Volatility (original options view)
//   - "smart-money" → Insider, Institutional, Flow, Options Smart Money
//   - "structure"   → Float & Share Structure, Support & Resistance
//   - "etf-builder" → ETF Builder / Analyzer (new)
// Defaults to "options" to preserve the prior single-prop entry point.
export type AnalyzeSection = "options" | "smart-money" | "structure" | "etf-builder";

export interface AnalyzePageProps {
  initialTicker?: string;
  section?: AnalyzeSection;
}

// ────────────────────────────────────────────────────────────────────────────
// Types
// ────────────────────────────────────────────────────────────────────────────

export interface VolSurface { expiry: string; days: number; atm_iv: number; vrp: number; }

export interface Spread {
  type: string; expiry: string; days_to_expiry: number;
  long_strike: number; short_strike: number;
  net_debit: number; max_profit: number | null; max_loss: number | null;
  prob_profit: number; iv: number; delta: number; score: number; description: string;
}

export interface ValuationSignal {
  factor: string; value: number; benchmark: number; verdict: string; detail: string;
}

export interface Valuation {
  verdict: "Undervalued" | "Fairly Valued" | "Overvalued";
  color: "green" | "neutral" | "red";
  score: number;
  sector: string;
  signals: ValuationSignal[];
  factors_count: number;
}

export interface VolMetrics {
  avg_volume_90d?: number; volume_ratio_5d?: number;
  hv10?: number; hv20?: number; hv30?: number; hv60?: number;
  hv_percentile?: number; term_structure_slope?: number;
  vol_of_vol?: number; atr_pct?: number;
  // New edge engine fields
  gex?: number; gex_regime?: string; iv_rank?: number;
  flow_ratio?: number; flow_signal?: string;
  rsi_14?: number; mfi?: number; insider_net?: number;
}

export interface Sentiment {
  score: number;
  signal: string;
  bull_pct: number;
  reddit_buzz: number;
  trend_spike: number;
  contrarian_flag: string | null;
  /** Which sources answered. Missing on an answer from an older server. */
  sources?: { stocktwits: boolean; reddit: boolean; trends: boolean };
}

export interface EarningsIntel {
  timing: string;
  days_to_earnings: number;
  beat_count: number;
  miss_count: number;
  beat_pct: number;
  avg_surprise_pct: number;
  avg_move_pct: number;
  max_drop_pct: number;
  iv_implied_move: number;
  historical_avg_move: number;
  options_edge: number;
  gap_and_hold: boolean | null;
  earnings_recommendation: string;
  caution_flag: string | null;
}

export interface Recommendation {
  action: string;
  signal: string;
  reasoning: string;
  horizon: string;
  alt?: string;
  leveraged_bull?: string;
  leveraged_bear?: string;
}

export interface EdgeFactors {
  put_call_ratio?: number;
  put_call_signal?: string;
  put_call_interp?: string;
  iv_crush_score?: number;
  iv_crush_pct?: number;
  iv_crush_rec?: string;
  squeeze_score?: number;
  squeeze_signal?: string;
  squeeze_desc?: string;
  gamma_pin?: number;
  gamma_pin_oi?: number;
  gamma_pin_dist_pct?: number;
  relative_strength?: number;
  relative_strength_signal?: string;
}

export interface Fundamentals {
  // Live price
  open?: number; day_high?: number; day_low?: number;
  day_volume?: number; avg_vol_10d?: number; avg_vol_3m?: number;
  market_cap?: number; beta?: number;
  // Multiples
  trailing_pe?: number; forward_pe?: number; peg_ratio?: number;
  price_book?: number; price_sales?: number; ev_ebitda?: number;
  trailing_eps?: number; forward_eps?: number;
  // Income
  total_revenue?: number; ebitda?: number; fcf?: number; op_cashflow?: number;
  // Margins
  gross_margin?: number; op_margin?: number; net_margin?: number;
  // Returns / leverage
  roe?: number; roa?: number; debt_equity?: number;
  current_ratio?: number; quick_ratio?: number;
  // Growth
  rev_growth?: number; earn_growth?: number; earn_qtr_growth?: number;
  // Dividend
  div_yield?: number; div_rate?: number;
  // Analyst
  target_mean?: number; target_high?: number; target_low?: number;
  rec_key?: string; num_analysts?: number; upside_pct?: number;
  // Float / short
  shares_out?: number; float_shares?: number;
  short_ratio?: number; short_pct_float?: number;
  // Calendar
  earnings_date?: string;
}

export interface AnalyzeData {
  ticker: string; company_name: string;
  spot: number; price_change: number; price_change_pct: number;
  // 2026-11-11 (analyze.py live price): where `spot` came from and when
  price_asof?: string | null; price_source?: string; price_is_partial_session?: boolean; last_close?: number;
  atm_iv: number | null; rv10: number; rv20: number; rv30: number;
  vrp: number | null; vrp_regime: string; vrp_signal: string;
  high_52: number | null; low_52: number | null;
  vol_surface: VolSurface[]; top_spreads: Spread[]; spread_count: number;
  vol_metrics?: VolMetrics;
  skew?: number | null;
  valuation?: Valuation | null;
  fundamentals?: Fundamentals;
  sentiment?: Sentiment;
  earnings_intel?: EarningsIntel;
  recommendation?: Recommendation;
  edge_factors?: EdgeFactors;
  // Which market-data chain served the report (analyze.py: alpaca | yfinance
  // | unknown). The cockpit shows it as provenance; added to the type
  // 2026-10-29, the payload always carried it.
  data_source?: string;
  error?: string;
}

// ────────────────────────────────────────────────────────────────────────────
// Helpers
// ────────────────────────────────────────────────────────────────────────────

function fmt(n: number) { return n.toLocaleString(); }
function fmtVol(n: number) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}
function fmtBig(n: number): string {
  if (n < 0) return `-${fmtBig(-n)}`;
  if (n >= 1e12) return `$${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9)  return `$${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6)  return `$${(n / 1e6).toFixed(1)}M`;
  return `$${n.toLocaleString()}`;
}
/** Share counts carry no dollar sign (insider activity counts shares). */
export function fmtShares(n: number) {
  const a = Math.abs(n);
  const s = a >= 1e9 ? `${(a / 1e9).toFixed(2)}B` : a >= 1e6 ? `${(a / 1e6).toFixed(1)}M` : Math.round(a).toLocaleString("en-US");
  return `${n < 0 ? "-" : ""}${s} shares`;
}
// ────────────────────────────────────────────────────────────────────────────
// Metric glossary — every term explained for beginners
// ────────────────────────────────────────────────────────────────────────────

interface GlossaryEntry {
  term: string;
  what: string;         // one-sentence plain-English definition
  how: string;          // how to use / interpret it
  good: string;         // what "good" looks like
  bad: string;          // what "bad" looks like
  example?: string;     // optional concrete example
}

const GLOSSARY: Record<string, GlossaryEntry> = {
  "P/E (TTM)": {
    term: "Price-to-Earnings (Trailing)",
    what: "How much investors pay per $1 of profit the company earned over the last 12 months.",
    how: "Divide the stock price by annual earnings per share. Lower = cheaper relative to profits.",
    good: "Below the sector average — stock may be undervalued.",
    bad: "Far above sector average — investors are paying a premium; growth must justify it.",
    example: "P/E of 20 means you pay $20 for every $1 of annual profit.",
  },
  "P/E (Fwd)": {
    term: "Price-to-Earnings (Forward)",
    what: "Same as P/E but uses next year's estimated earnings instead of last year's actual earnings.",
    how: "Lower forward P/E than trailing P/E = analysts expect earnings to grow.",
    good: "Forward P/E below trailing P/E — earnings growth is expected.",
    bad: "Forward P/E higher than trailing — earnings may be declining.",
  },
  "PEG Ratio": {
    term: "Price/Earnings-to-Growth Ratio",
    what: "P/E ratio divided by the annual earnings growth rate. Adjusts valuation for growth speed.",
    how: "A PEG of 1.0 means the stock is fairly valued for its growth rate.",
    good: "Below 1.0 — stock may be undervalued relative to its growth.",
    bad: "Above 2.0 — paying a big premium even after accounting for growth.",
    example: "Stock with P/E 30 growing 30% has PEG = 1.0 (fair). Same P/E with 10% growth = PEG 3.0 (expensive).",
  },
  "P/Book": {
    term: "Price-to-Book Ratio",
    what: "Stock price divided by the company's net asset value (assets minus liabilities) per share.",
    how: "Compares market value to accounting value. Banks and industrials are often valued on this metric.",
    good: "Below 1.0 — trading below book value (rare, may signal deep value).",
    bad: "Very high P/B — market assigns huge value beyond physical assets (common for software companies).",
    example: "P/B of 3 means the market values the company at 3× what its balance sheet says it's worth.",
  },
  "P/Sales": {
    term: "Price-to-Sales Ratio",
    what: "Stock price divided by revenue per share. Useful for companies with no earnings yet.",
    how: "Lower = cheaper relative to revenue. Good for comparing early-stage companies.",
    good: "Below 2–3x for most industries.",
    bad: "Above 10x — very expensive relative to sales; needs massive margin expansion to justify.",
  },
  "EV/EBITDA": {
    term: "Enterprise Value / EBITDA",
    what: "Total company value (including debt) divided by operating profit before interest, taxes, and non-cash items.",
    how: "Compares companies across different capital structures. Lower = potentially cheaper.",
    good: "Below 10x for most industries.",
    bad: "Above 20x — expensive; common in high-growth tech.",
    example: "EBITDA removes accounting differences so you can compare a debt-heavy company fairly with a cash-rich one.",
  },
  "EPS (TTM)": {
    term: "Earnings Per Share (Trailing 12 Months)",
    what: "Total profit divided by number of shares — the actual profit each share earned last year.",
    how: "Higher and growing EPS = company is becoming more profitable per share.",
    good: "Positive and growing year-over-year.",
    bad: "Negative (company losing money) or declining.",
  },
  "EPS (Fwd)": {
    term: "Earnings Per Share (Forward Estimate)",
    what: "Analysts' consensus estimate of profit per share for the next 12 months.",
    how: "Compare to trailing EPS — if higher, earnings growth is expected.",
    good: "Higher than trailing EPS — analysts expect profit growth.",
    bad: "Lower than trailing EPS — analysts expect earnings to shrink.",
  },
  "Revenue (TTM)": {
    term: "Total Revenue (Trailing 12 Months)",
    what: "All money the company brought in from selling products or services over the last year.",
    how: "Growing revenue is the foundation of a healthy business.",
    good: "Consistently growing year-over-year.",
    bad: "Declining or stagnant revenue signals slowing demand.",
  },
  "EBITDA": {
    term: "Earnings Before Interest, Taxes, Depreciation & Amortization",
    what: "A measure of core operating profitability — profit before accounting adjustments and financing costs.",
    how: "Think of it as 'raw operating profit.' Useful for comparing companies across industries.",
    good: "Positive and growing, with healthy EBITDA margins.",
    bad: "Negative or shrinking — operations may not be profitable.",
  },
  "Free Cash Flow": {
    term: "Free Cash Flow (FCF)",
    what: "Cash left over after paying for operations and capital expenditures — the money the company can actually use.",
    how: "FCF funds dividends, buybacks, acquisitions, and debt paydown. It's often considered the truest measure of financial health.",
    good: "Positive and growing — company generates more cash than it spends.",
    bad: "Negative — company is burning cash and may need to raise money.",
    example: "A company with $10B revenue but negative FCF is less healthy than one with $1B revenue and strong positive FCF.",
  },
  "Op. Cash Flow": {
    term: "Operating Cash Flow",
    what: "Cash generated from the company's core business operations before capital expenditures.",
    how: "Should be positive and ideally growing. More reliable than net income since it's harder to manipulate.",
    good: "Positive and growing; tracks or exceeds net income.",
    bad: "Negative, or far below net income (suggests income is not converting to real cash).",
  },
  "Div. Yield": {
    term: "Dividend Yield",
    what: "Annual dividend payment as a percentage of the stock price.",
    how: "Shows the income return from holding the stock, independent of price appreciation.",
    good: "Stable and sustainable yield above the risk-free rate (currently ~5%).",
    bad: "Extremely high yield (>8%) can signal the dividend may be cut; no yield means no income.",
    example: "A $100 stock paying $3/year in dividends has a 3% yield.",
  },
  "Div. Rate": {
    term: "Annual Dividend Rate",
    what: "The total dollar amount paid per share in dividends over the next 12 months.",
    how: "Multiply by shares owned to estimate your annual dividend income.",
    good: "Stable or growing over time.",
    bad: "Declining dividend rate often precedes a cut.",
  },
  "Gross": {
    term: "Gross Margin",
    what: "Revenue minus the direct cost of making the product, as a percentage of revenue.",
    how: "Shows how much profit is left after production costs. Higher = more room for overhead and profit.",
    good: "Above 40% for most businesses; 70%+ for software.",
    bad: "Below 20% — thin margins, leaves little room for error.",
    example: "Software (70–90%), Retail (20–30%), Grocery (2–5%).",
  },
  "Operating": {
    term: "Operating Margin",
    what: "Profit from core operations as a percentage of revenue, after all operating expenses.",
    how: "Shows how efficiently the company runs its core business.",
    good: "Above 20% is strong for most sectors; 30%+ is exceptional.",
    bad: "Below 5% or negative — company struggles to cover its costs.",
  },
  "Net": {
    term: "Net Profit Margin",
    what: "Final profit (after all expenses including taxes and interest) as a percentage of revenue.",
    how: "The bottom line — what the company actually keeps for every dollar earned.",
    good: "Above 10–15% for most sectors.",
    bad: "Negative — company is losing money overall.",
    example: "Net margin of 25% means for every $100 in sales, $25 is profit.",
  },
  "Revenue": {
    term: "Revenue Growth (YoY)",
    what: "How much the company's sales grew compared to the same period last year.",
    how: "Consistent revenue growth is a sign of expanding market share or demand.",
    good: "Above 10–15% for established companies; 30%+ for high-growth.",
    bad: "Negative — company is shrinking.",
  },
  "Earnings": {
    term: "Earnings Growth (YoY)",
    what: "How much the company's profit grew compared to the same period last year.",
    how: "Faster earnings growth than revenue growth = improving efficiency.",
    good: "Consistently above 15%.",
    bad: "Negative or slower than revenue growth — margins compressing.",
  },
  "EPS (Qtr)": {
    term: "Quarterly EPS Growth (YoY)",
    what: "How much earnings per share changed vs. the same quarter last year.",
    how: "Quarterly beats/misses vs. estimates drive short-term stock moves.",
    good: "Positive and accelerating — business momentum is building.",
    bad: "Consecutive misses often precede selloffs.",
  },
  "Return on Equity": {
    term: "Return on Equity (ROE)",
    what: "How much profit the company generates for every dollar of shareholders' equity.",
    how: "Higher ROE = management is efficiently using shareholder capital. Compare within same sector.",
    good: "Above 15% is strong; above 20% is excellent.",
    bad: "Below 10% or negative — capital being used inefficiently.",
    example: "ROE of 30% means for every $1 shareholders own, the company generates $0.30 in annual profit.",
  },
  "Return on Assets": {
    term: "Return on Assets (ROA)",
    what: "Profit generated per dollar of total assets — measures how efficiently assets are deployed.",
    how: "Useful for comparing asset-heavy businesses like banks and manufacturers.",
    good: "Above 5% is solid for most industries; banks aim for ~1%.",
    bad: "Below 1% or negative.",
  },
  "Debt / Equity": {
    term: "Debt-to-Equity Ratio",
    what: "Total debt divided by shareholders' equity — shows how much the company relies on borrowed money.",
    how: "High D/E can amplify gains in good times but is risky during downturns.",
    good: "Below 50% for most sectors; lower is safer.",
    bad: "Above 200% — heavily leveraged, vulnerable to rising interest rates.",
    example: "D/E of 100% means debt equals equity; the company is half-financed by borrowing.",
  },
  "Current Ratio": {
    term: "Current Ratio",
    what: "Current assets divided by current liabilities — can the company pay its bills due within one year?",
    how: "A ratio above 1 means assets exceed near-term liabilities.",
    good: "Above 1.5 — comfortable liquidity cushion.",
    bad: "Below 1.0 — potential short-term cash crunch.",
  },
  "Quick Ratio": {
    term: "Quick Ratio (Acid Test)",
    what: "Like the current ratio but excludes inventory — a stricter measure of short-term liquidity.",
    how: "Inventory may be hard to sell quickly; this ratio shows if the company can survive without it.",
    good: "Above 1.0 — can cover short-term obligations without selling inventory.",
    bad: "Below 0.5 — may struggle with short-term cash needs.",
  },
  "Short % of Float": {
    term: "Short Interest as % of Float",
    what: "The percentage of tradeable shares currently sold short (borrowed and sold, betting price falls).",
    how: "High short interest can be bearish — OR can fuel a 'short squeeze' rally if the stock rises.",
    good: "Below 5% — minimal bearish bets.",
    bad: "Above 20% — significant bearish conviction, or potential squeeze target.",
    example: "GameStop had 140% short float before its famous 2021 squeeze.",
  },
  "Days to Cover": {
    term: "Short Ratio (Days to Cover)",
    what: "How many days of average trading volume it would take for all short sellers to buy back their shares.",
    how: "Higher days-to-cover = shorts are more trapped if the stock rises.",
    good: "Below 5 days — short interest is manageable.",
    bad: "Above 10 days — crowded short that could squeeze violently on good news.",
  },
  "Shares Out": {
    term: "Shares Outstanding",
    what: "Total number of shares that exist (including those held by insiders and institutions).",
    how: "Market cap = share price × shares outstanding. Shrinking share count (buybacks) = bullish.",
    good: "Declining over time — company is buying back shares.",
    bad: "Rapidly increasing — dilution, may hurt earnings per share.",
  },
  "Float": {
    term: "Public Float",
    what: "Shares available for public trading (excludes insider/restricted shares).",
    how: "Lower float = more volatile; a small number of buyers/sellers can move the price significantly.",
    good: "Large float = stable, liquid trading.",
    bad: "Very small float = easily manipulated, wide bid-ask spreads.",
  },
  // Vol / options terms
  "ATM Implied Vol": {
    term: "At-the-Money Implied Volatility",
    what: "The market's expectation of how much the stock will move over the next 30 days, expressed as an annualized %.",
    how: "Derived from options prices. High IV = expensive options. Sell vol when IV is elevated vs. history.",
    good: "Low relative to historical volatility — options are cheap, good to buy.",
    bad: "High relative to history — options are expensive, better to sell.",
    example: "IV of 40% means the market expects ~40% annualized moves ≈ ~2.3% daily.",
  },
  "Realized Vol (20d)": {
    term: "20-Day Realized (Historical) Volatility",
    what: "How much the stock actually moved over the past 20 trading days, annualized.",
    how: "The benchmark for implied vol. If IV >> RV, options are overpriced — consider selling.",
    good: "Lower than implied vol — suggests option sellers have an edge.",
    bad: "Higher than implied vol — stock moved more than options priced in.",
  },
  "Vol Risk Premium": {
    term: "Volatility Risk Premium (VRP)",
    what: "The difference between implied volatility and realized volatility (IV − RV).",
    how: "Core concept from Colin Bennett's book. Positive VRP = options are expensive vs. actual moves.",
    good: "Positive and high (>5%) — strong edge for selling options.",
    bad: "Negative — implied vol is underpricing actual moves; selling is risky.",
    example: "IV = 35%, RV = 20%, so VRP = +15%. Options sellers have historically profited when VRP > 0.",
  },
  "Beta": {
    term: "Beta",
    what: "How much the stock moves relative to the overall market (S&P 500 = 1.0).",
    how: "Beta > 1 = amplified market moves. Beta < 1 = more stable than market. Negative = inverse.",
    good: "Low beta (~0.5) if you want stability; no 'good' beta universally — depends on goals.",
    bad: "Very high beta (>2.0) = very volatile, large swings on market moves.",
    example: "Beta of 1.5: if market drops 10%, stock typically drops 15%.",
  },
  "Market Cap": {
    term: "Market Capitalization",
    what: "Total value of all shares — what the entire company would cost to buy at today's price.",
    how: "Large-cap (>$10B) = more stable. Small-cap (<$2B) = higher growth potential, higher risk.",
    good: "Depends on goal: large-cap for stability, small-cap for growth.",
    bad: "Micro-cap (<$300M) = highly speculative, illiquid.",
    example: "Apple at ~$3.7T is the world's largest company by market cap.",
  },
  "HV Percentile (1yr)": {
    term: "Historical Volatility Percentile",
    what: "Where current 20-day realized vol sits relative to its own 1-year range.",
    how: "100th percentile = vol is at its highest in a year. Used to gauge if vol is cheap or expensive.",
    good: "Low percentile (below 30%) = vol is cheap, good time to buy options.",
    bad: "High percentile (above 70%) = vol is elevated, good time to sell options.",
  },
  "Volume Spike (5d/90d)": {
    term: "Volume Spike Ratio",
    what: "Average daily volume over the past 5 days divided by the 90-day average.",
    how: "A ratio above 2 means volume has doubled — often signals institutional activity or news.",
    good: "Moderate elevation on up days — buyers stepping in.",
    bad: "Extreme spike on down days — distribution or panic selling.",
    example: "Ratio of 3.0 means the stock traded 3× its normal daily volume this week.",
  },
  "Put-Call Skew": {
    term: "Put-Call Volatility Skew",
    what: "The difference between implied vol of out-of-money puts (90% strike) and out-of-money calls (110% strike).",
    how: "Positive skew = puts are more expensive than calls — market fears downside more.",
    good: "Moderate skew (2–5%) is normal. Low skew = market is complacent.",
    bad: "Extreme positive skew (>10%) = panic; crash insurance is very expensive.",
    example: "Skew of 8% means a 90% put costs 8% more IV than a 110% call.",
  },
  "Mean Target": {
    term: "Analyst Mean Price Target",
    what: "The average price target across all Wall Street analysts covering the stock.",
    how: "Compare to current price for implied upside/downside from professional estimates.",
    good: "Target significantly above current price — analysts expect it to rise.",
    bad: "Target below current price — analysts think the stock is overvalued.",
  },
  "Upside / Downside": {
    term: "Analyst Upside / Downside",
    what: "How far the mean analyst price target is above or below the current stock price.",
    how: "Purely based on consensus estimates. Useful as one input — not a guarantee.",
    good: "Positive upside >10% with multiple analysts covering.",
    bad: "Negative or near zero — analysts don't see much appreciation.",
  },
};

// ── Tooltip popover component ────────────────────────────────────────────────
// Uses position:fixed + getBoundingClientRect so the popover escapes every
// overflow:hidden / overflow:scroll parent and is never clipped.

function MetricTooltip({ metricKey }: { metricKey: string }) {
  const [open, setOpen] = useState(false);
  const [pos, setPos]   = useState<{ top: number; left: number } | null>(null);
  const wrapRef    = useRef<HTMLDivElement>(null);
  const btnRef     = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const entry = GLOSSARY[metricKey];
  if (!entry) return null;

  // Compute popover position relative to viewport (fixed positioning)
  const openPopover = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!open && btnRef.current) {
      const r       = btnRef.current.getBoundingClientRect();
      const popW    = 288; // matches CSS width
      const margin  = 8;
      let left      = r.left + r.width / 2 - popW / 2;
      // Clamp horizontally within viewport
      left = Math.max(margin, Math.min(left, window.innerWidth - popW - margin));
      // Default: show above the trigger; fall back to below if not enough room
      const popH    = 260; // estimated height
      const top     = r.top - popH - 8 > margin
        ? r.top - popH - 8
        : r.bottom + 8;
      setPos({ top, left });
    }
    setOpen(o => !o);
  };

  // Recompute position if popover height differs from estimate once rendered
  useEffect(() => {
    if (open && btnRef.current && popoverRef.current) {
      const r      = btnRef.current.getBoundingClientRect();
      const popW   = popoverRef.current.offsetWidth  || 288;
      const popH   = popoverRef.current.offsetHeight || 260;
      const margin = 8;
      let left     = r.left + r.width / 2 - popW / 2;
      left = Math.max(margin, Math.min(left, window.innerWidth - popW - margin));
      const top    = r.top - popH - 8 > margin
        ? r.top - popH - 8
        : r.bottom + 8;
      setPos({ top, left });
    }
  }, [open]);

  // Close on outside click or Escape
  useEffect(() => {
    if (!open) return;
    const handleClick = (e: MouseEvent) => {
      if (
        popoverRef.current && !popoverRef.current.contains(e.target as Node) &&
        wrapRef.current    && !wrapRef.current.contains(e.target as Node)
      ) setOpen(false);
    };
    const handleKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", handleClick);
    document.addEventListener("keydown",   handleKey);
    return () => {
      document.removeEventListener("mousedown", handleClick);
      document.removeEventListener("keydown",   handleKey);
    };
  }, [open]);

  return (
    <div className="metric-tooltip-wrap" ref={wrapRef}>
      <button
        ref={btnRef}
        className="tooltip-trigger"
        onClick={openPopover}
        aria-label={`Explain ${entry.term}`}
        data-testid={`tooltip-btn-${metricKey.replace(/\s/g, '-')}`}
      >
        ?
      </button>
      {open && pos && (
        <div
          ref={popoverRef}
          className="tooltip-popover"
          role="dialog"
          aria-label={entry.term}
          style={{ position: "fixed", top: pos.top, left: pos.left }}
        >
          <button className="tooltip-close" onClick={() => setOpen(false)} aria-label="Close"><X size={14} strokeWidth={1.75} /></button>
          <div className="tooltip-term">{entry.term}</div>
          <p className="tooltip-what">{entry.what}</p>
          <div className="tooltip-rows">
            <div className="tooltip-row">
              <span className="tooltip-row-label">How to use it</span>
              <span className="tooltip-row-body">{entry.how}</span>
            </div>
            <div className="tooltip-row tooltip-good">
              <span className="tooltip-row-label">Good</span>
              <span className="tooltip-row-body">{entry.good}</span>
            </div>
            <div className="tooltip-row tooltip-bad">
              <span className="tooltip-row-label">Watch out</span>
              <span className="tooltip-row-body">{entry.bad}</span>
            </div>
            {entry.example && (
              <div className="tooltip-row tooltip-example">
                <span className="tooltip-row-label">Example</span>
                <span className="tooltip-row-body">{entry.example}</span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Labeled metric row with optional tooltip ─────────────────────────────────

function FundRow({ label, tooltipKey, children }: {
  label: string;
  tooltipKey?: string;
  children: React.ReactNode;
}) {
  return <Row label={<>{label}{tooltipKey && <MetricTooltip metricKey={tooltipKey} />}</>} value={children} />;
}

function MargRow({ label, tooltipKey, val, good = 20 }: {
  label: string; tooltipKey?: string; val: number; good?: number;
}) {
  const tone: Tone = val >= good ? "good" : val >= good * 0.5 ? "warn" : "bad";
  return (
    <div className="vt-h-row">
      <span className="vt-h-k">{label}{tooltipKey && <MetricTooltip metricKey={tooltipKey} />}</span>
      <span className="vt-h-v">{val.toFixed(1)}%</span>
      <Meter pct={val} tone={tone} />
    </div>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Score bar
// ────────────────────────────────────────────────────────────────────────────

export function ScoreBar({ score }: { score: number }) {
  return <Meter pct={score} tone={score >= 70 ? "good" : score >= 45 ? undefined : "bad"} label={`${score.toFixed(0)} out of 100`} />;
}

// ────────────────────────────────────────────────────────────────────────────
// Metric card
// ────────────────────────────────────────────────────────────────────────────

export function MetricCard({ label, value, sub, highlight }: {
  label: string; value: string; sub?: string; highlight?: 'up' | 'down' | 'neutral'
}) {
  return <Facts items={[{ label, value, sub, tone: highlight === 'up' ? "up" : highlight === 'down' ? "down" : undefined }]} />;
}

// ────────────────────────────────────────────────────────────────────────────
// Spread card
// ────────────────────────────────────────────────────────────────────────────

export function SpreadCard({ spread, rank }: { spread: Spread; rank: number }) {
  const isCredit = spread.net_debit < 0;
  return (
    <article className="vt-h-spread" data-testid={`spread-card-${rank}`}>
      <header>
        <b>{rank}. {actionWords(spread.type)}</b>
        <span>{spread.days_to_expiry} {spread.days_to_expiry === 1 ? "day" : "days"} to expiry</span>
      </header>
      <p>{dayWords(spread.description.replace(/ — /g, ", "))}</p>
      <Facts items={[
        { label: "Win chance", value: `${spread.prob_profit.toFixed(1)}%` },
        { label: isCredit ? "Credit" : "Debit", value: `$${Math.abs(spread.net_debit).toFixed(2)}` },
        { label: "Max profit", value: spread.max_profit !== null ? `$${spread.max_profit.toFixed(2)}` : "No cap" },
        { label: "Score", value: <>{spread.score.toFixed(0)}<Figure tone="quiet"> / 100</Figure></> },
      ]} />
    </article>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Vol surface chart
// ────────────────────────────────────────────────────────────────────────────

export function VolSurfaceChart({ data }: { data: VolSurface[] }) {
  if (!data || data.length === 0) return null;
  const maxIv = Math.max(...data.map(d => d.atm_iv)) * 1.15;
  return (
    <Group title="Implied volatility by expiry" meta="at the money">
      <div className="vt-h-bars">
        {data.map((d, i) => (
          <i key={i} style={{ height: `${Math.max(6, (d.atm_iv / maxIv) * 100)}%` }}
            title={`${d.expiry}: implied ${d.atm_iv}%, ${d.vrp > 0 ? "+" : ""}${d.vrp} against realized`} />
        ))}
      </div>
      <div className="vt-h-bars-x">
        {data.map((d, i) => <span key={i}>{d.atm_iv.toFixed(1)}<small>{d.days}d</small></span>)}
      </div>
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Valuation panel
// ────────────────────────────────────────────────────────────────────────────

export function ValuationPanel({ valuation }: { valuation: Valuation }) {
  const tone: Tone | undefined = valuation.color === "green" ? "good" : valuation.color === "red" ? "bad" : undefined;
  return (
    <Group title="Valuation" meta={`${valuation.factors_count} factors, ${valuation.sector}`} data-testid="section-valuation">
      <Row label="Verdict" value={<Figure tone={tone}>{actionWords(valuation.verdict)}</Figure>} />
      <div className="vt-h-row">
        <span className="vt-h-k">Score</span>
        <span className="vt-h-v">{valuation.score.toFixed(0)}<Figure tone="quiet"> / 100</Figure></span>
        <ScoreBar score={valuation.score} />
        <p className="vt-h-note">0 is overvalued, 100 is undervalued.</p>
      </div>
      {valuation.signals.map((sig, i) => {
        const isGood = sig.verdict.includes("cheap") || sig.verdict.includes("underval");
        const isBad  = sig.verdict.includes("expensive") || sig.verdict.includes("overval");
        return <Row key={i} label={sig.factor} value={sig.verdict} tone={isGood ? "good" : isBad ? "bad" : undefined} note={sig.detail} />;
      })}
      <p className="vt-h-note" style={{ marginTop: 10 }}>Based on P/E, PEG, P/B, P/S, analyst targets and earnings yield.</p>
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Volume & Bennett metrics panel
// ────────────────────────────────────────────────────────────────────────────

export function VolMetricsPanel({ metrics, skew, atm_iv, rv20 }: {
  metrics: VolMetrics; skew?: number | null; atm_iv: number | null; rv20: number;
}) {
  const volRatio = metrics.volume_ratio_5d;
  const hvPct = metrics.hv_percentile;
  const tsSlope = metrics.term_structure_slope;
  const tsSlopeLabel = tsSlope === null || tsSlope === undefined ? "—"
    : tsSlope > 0.1 ? "Rising, as usual" : tsSlope < -0.1 ? "Inverted" : "Flat";
  const hv = [
    { label: "10 days", val: metrics.hv10 },
    { label: "20 days", val: metrics.hv20 },
    { label: "30 days", val: metrics.hv30 },
    { label: "60 days", val: metrics.hv60 },
    { label: "Implied", val: atm_iv, isIV: true },
  ].filter(x => x.val !== undefined && x.val !== null);
  const hvMax = Math.max(...hv.map(x => x.val as number), 1);
  const signals = metrics.gex !== undefined || metrics.iv_rank !== undefined || metrics.rsi_14 !== undefined ||
    metrics.mfi !== undefined || metrics.flow_signal || metrics.insider_net !== undefined;
  const band = (v: number, hi: number, lo: number) => (v > hi ? "overbought" : v < lo ? "oversold" : "neutral");
  // analyze.py says Heavy Call Buying / Heavy Put Buying; the page used to look for two names it never sends
  const flowTone: Tone | undefined = metrics.flow_signal === "Heavy Call Buying" ? "up" : metrics.flow_signal === "Heavy Put Buying" ? "down" : undefined;

  return (
    <div data-testid="section-vol-metrics">
      <Group title="Volume and volatility">
        <div className="vt-h-cols">
          <div>
            {metrics.avg_volume_90d !== undefined && <Row label="Average daily volume, 90 days" value={fmtVol(metrics.avg_volume_90d)} />}
            {volRatio !== undefined && <Row label="Volume, last 5 days against 90" value={`${volRatio.toFixed(2)}x`} tone={volRatio > 2 ? "warn" : undefined} />}
            {metrics.atr_pct !== undefined && <Row label="Average true range, 14 days" value={`${metrics.atr_pct.toFixed(2)}%`} />}
          </div>
          <div>
            {hvPct !== undefined && <Row label="Volatility percentile, 1 year" value={hvPct.toFixed(0)} tone={hvPct > 75 ? "warn" : undefined} />}
            {metrics.vol_of_vol !== undefined && <Row label="Volatility of volatility" value={`${metrics.vol_of_vol.toFixed(1)}%`} />}
            {skew !== null && skew !== undefined && <Row label="Put-call skew" value={`${skew > 0 ? "+" : ""}${skew.toFixed(2)}%`} tone={skew > 5 ? "warn" : undefined} />}
            {tsSlope !== null && tsSlope !== undefined && <Row label="Term structure" value={<>{tsSlopeLabel} <Figure tone="quiet">{tsSlope.toFixed(3)}</Figure></>} tone={tsSlope < -0.1 ? "warn" : undefined} />}
          </div>
        </div>
      </Group>

      {hv.length > 0 && (
        <Group title="Realized against implied" meta="annualized">
          {hv.map(({ label, val, isIV }) => (
            <div key={label} className="vt-h-hbar" data-on={isIV ? "true" : undefined}>
              <span>{label}</span>
              <Meter pct={((val as number) / hvMax) * 100} />
              <b>{(val as number).toFixed(1)}%</b>
            </div>
          ))}
        </Group>
      )}

      {signals && (
        <Group title="Signals">
          {metrics.gex !== undefined && (
            <Row label="Dealer gamma" value={<>{metrics.gex_regime === "pinned" ? "Pinned" : "Amplifying"} <Figure tone="quiet">{(metrics.gex > 0 ? "+" : "") + (metrics.gex / 1e6).toFixed(0)}M</Figure></>}
              note={metrics.gex_regime === "pinned"
                ? "Dealer hedging works against price moves: expect a range and low volatility. Favors selling options over buying them."
                : "Dealer hedging adds to price moves: expect high volatility and stronger trends. Favors buying options or directional trades."} />
          )}
          {metrics.iv_rank !== undefined && (
            <Row label="Volatility rank, 1 year" value={<>{Math.round(metrics.iv_rank)}<Figure tone="quiet"> / 100, {metrics.iv_rank > 75 ? "high" : metrics.iv_rank < 30 ? "low" : "middle"}</Figure></>}
              note={metrics.iv_rank > 75
                ? "The stock's swings are near their yearly high. Options usually cost more then."
                : metrics.iv_rank < 30
                ? "The stock's swings are near their yearly low. Options usually cost less then."
                : "Middle of its yearly range, so it says little on its own."} />
          )}
          {metrics.flow_signal && (
            <Row label="Options flow today" value={<>{plainWords(metrics.flow_signal)}{metrics.flow_ratio !== undefined && <Figure tone="quiet"> {metrics.flow_ratio.toFixed(2)}x</Figure>}</>} tone={flowTone}
              note={flowTone === "up" ? "More than two calls traded for every put." : flowTone === "down" ? "More than two puts traded for every call: hedging, or bets on a fall." : "Calls and puts are in balance, so flow gives no direction."} />
          )}
          {metrics.rsi_14 !== undefined && (
            <Row label="RSI, 14 days" value={<>{metrics.rsi_14.toFixed(1)}<Figure tone="quiet"> {band(metrics.rsi_14, 70, 30)}</Figure></>} tone={metrics.rsi_14 > 70 || metrics.rsi_14 < 30 ? "warn" : undefined}
              note={metrics.rsi_14 > 70
                ? "Above 70: it has risen fast and may pull back. Consider selling calls, buying puts or waiting for a better entry."
                : metrics.rsi_14 < 30
                ? "Below 30: it has fallen fast and may bounce. Consider buying calls, selling puts or buying the stock."
                : undefined} />
          )}
          {metrics.mfi !== undefined && (
            <Row label="Money flow index, 14 days" value={<>{metrics.mfi.toFixed(1)}<Figure tone="quiet"> {band(metrics.mfi, 80, 20)}</Figure></>} tone={metrics.mfi > 80 || metrics.mfi < 20 ? "warn" : undefined}
              note={metrics.mfi > 80
                ? "Above 80: heavy buying that may be running out. Read it as a warning."
                : metrics.mfi < 20
                ? "Below 20: heavy selling that may be running out. Read it as a buy signal."
                : undefined} />
          )}
          {metrics.insider_net !== undefined && (
            <Row label="Insiders, last 90 days" value={<>{metrics.insider_net > 0 ? "+" : ""}{fmtShares(metrics.insider_net)}</>} tone={metrics.insider_net > 0 ? "up" : metrics.insider_net < 0 ? "down" : undefined}
              note={metrics.insider_net > 0
                ? "Executives and directors bought more than they sold, which is usually a bullish sign."
                : metrics.insider_net < 0
                ? "Executives and directors sold more than they bought. That can be routine; check whether several are selling."
                : "No notable insider buying or selling."} />
          )}
          <Explain>
            <p><b>Dealer gamma</b> is what market makers must buy or sell to stay hedged as the price moves.</p>
            <p><b>Volatility rank</b> places the stock's own recent swings in their 1-year range. It stands in for the options market's IV rank, which needs a year of option prices.</p>
            <p><b>Options flow</b> is today's call volume divided by put volume.</p>
            <p><b>RSI</b> measures momentum from 0 to 100. <b>Money flow index</b> does the same with volume counted in.</p>
            <p><b>Volatility of volatility</b> is how rough the daily returns are. <b>Put-call skew</b> compares a 90% put with a 110% call: high skew means demand for downside protection.</p>
          </Explain>
        </Group>
      )}
    </div>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Live price bar (open / high / low / volume / mkt cap / beta)
// ────────────────────────────────────────────────────────────────────────────

export function LivePriceBar({ f, spot, high52, low52 }: {
  f: Fundamentals; spot: number; high52: number | null; low52: number | null;
}) {
  const rangePct = (f.day_high && f.day_low && f.day_high > f.day_low)
    ? ((spot - f.day_low) / (f.day_high - f.day_low)) * 100
    : null;
  const range52Pct = (high52 && low52 && high52 > low52)
    ? ((spot - low52) / (high52 - low52)) * 100
    : null;
  const items = [
    f.open !== undefined && { label: "Open", value: `$${f.open.toFixed(2)}` },
    f.day_volume !== undefined && { label: "Volume", value: fmtVol(f.day_volume) },
    f.avg_vol_3m !== undefined && { label: "Avg volume", value: fmtVol(f.avg_vol_3m) },
    f.market_cap !== undefined && { label: "Market cap", value: fmtBig(f.market_cap) },
    f.beta !== undefined && { label: "Beta", value: f.beta.toFixed(2) },
    f.earnings_date && { label: "Next earnings", value: dayWords(f.earnings_date) },
  ].filter(Boolean) as { label: string; value: string }[];

  return (
    <Group data-testid="section-live-price">
      {items.length > 0 && <Facts items={items} />}
      {rangePct !== null && f.day_low !== undefined && f.day_high !== undefined && (
        <Range label="Today" low={`$${f.day_low.toFixed(2)}`} high={`$${f.day_high.toFixed(2)}`} pct={rangePct} />
      )}
      {range52Pct !== null && low52 !== null && high52 !== null && (
        <Range label="52 weeks" low={`$${low52.toFixed(2)}`} high={`$${high52.toFixed(2)}`} pct={range52Pct} />
      )}
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Fundamentals panel (valuation multiples, margins, growth, analyst)
// ────────────────────────────────────────────────────────────────────────────

export function FundamentalsPanel({ f }: { f: Fundamentals }) {
  const hasMultiples = f.trailing_pe || f.forward_pe || f.peg_ratio || f.price_book || f.price_sales || f.ev_ebitda;
  const hasMargins   = f.gross_margin !== undefined || f.op_margin !== undefined || f.net_margin !== undefined;
  const hasGrowth    = f.rev_growth !== undefined || f.earn_growth !== undefined;
  const hasHealth    = f.roe !== undefined || f.debt_equity !== undefined || f.current_ratio !== undefined;
  const hasAnalyst   = f.target_mean !== undefined || f.rec_key;
  const hasIncome    = f.total_revenue !== undefined || f.ebitda !== undefined || f.fcf !== undefined;
  const rating = f.rec_key ? analystRating(f.rec_key) : null;
  const signed = (v: number) => <Figure tone={v > 0 ? "good" : v < 0 ? "bad" : undefined}>{v > 0 ? "+" : ""}{v.toFixed(1)}%</Figure>;
  const targetPct = f.target_low !== undefined && f.target_high !== undefined && f.target_mean !== undefined
    ? (f.target_high > f.target_low ? ((f.target_mean - f.target_low) / (f.target_high - f.target_low)) * 100 : 50) : null;

  return (
    <div className="vt-h-cols" data-testid="section-fundamentals">
      {hasMultiples && (
        <Group title="Valuation">
          {f.trailing_pe  && <FundRow label="P/E, last 12 months" tooltipKey="P/E (TTM)">{f.trailing_pe.toFixed(1)}x</FundRow>}
          {f.forward_pe   && <FundRow label="P/E, next 12 months" tooltipKey="P/E (Fwd)">{f.forward_pe.toFixed(1)}x</FundRow>}
          {f.peg_ratio    && <FundRow label="PEG ratio" tooltipKey="PEG Ratio"><Figure tone={f.peg_ratio < 1 ? "good" : f.peg_ratio < 2 ? undefined : "bad"}>{f.peg_ratio.toFixed(2)}</Figure></FundRow>}
          {f.price_book   && <FundRow label="Price to book" tooltipKey="P/Book">{f.price_book.toFixed(2)}x</FundRow>}
          {f.price_sales  && <FundRow label="Price to sales" tooltipKey="P/Sales">{f.price_sales.toFixed(2)}x</FundRow>}
          {f.ev_ebitda    && <FundRow label="EV/EBITDA" tooltipKey="EV/EBITDA">{f.ev_ebitda.toFixed(1)}x</FundRow>}
          {f.trailing_eps && <FundRow label="EPS, last 12 months" tooltipKey="EPS (TTM)">${f.trailing_eps.toFixed(2)}</FundRow>}
          {f.forward_eps  && <FundRow label="EPS, next 12 months" tooltipKey="EPS (Fwd)">${f.forward_eps.toFixed(2)}</FundRow>}
        </Group>
      )}

      {hasIncome && (
        <Group title="Income and cash flow">
          {f.total_revenue && <FundRow label="Revenue, last 12 months" tooltipKey="Revenue (TTM)">{fmtBig(f.total_revenue)}</FundRow>}
          {f.ebitda        && <FundRow label="EBITDA" tooltipKey="EBITDA">{fmtBig(f.ebitda)}</FundRow>}
          {f.fcf           && <FundRow label="Free cash flow" tooltipKey="Free Cash Flow"><Figure tone={f.fcf > 0 ? undefined : "bad"}>{fmtBig(f.fcf)}</Figure></FundRow>}
          {f.op_cashflow   && <FundRow label="Operating cash flow" tooltipKey="Op. Cash Flow">{fmtBig(f.op_cashflow)}</FundRow>}
          {f.div_yield !== undefined && <FundRow label="Dividend yield" tooltipKey="Div. Yield">{f.div_yield.toFixed(2)}%</FundRow>}
          {f.div_rate      && <FundRow label="Dividend per share" tooltipKey="Div. Rate">${f.div_rate.toFixed(2)}</FundRow>}
        </Group>
      )}

      {hasMargins && (
        <Group title="Margins">
          {f.gross_margin !== undefined && <MargRow label="Gross"     tooltipKey="Gross"     val={f.gross_margin} good={40} />}
          {f.op_margin    !== undefined && <MargRow label="Operating" tooltipKey="Operating" val={f.op_margin}    good={20} />}
          {f.net_margin   !== undefined && <MargRow label="Net"       tooltipKey="Net"       val={f.net_margin}   good={15} />}
        </Group>
      )}

      {hasGrowth && (
        <Group title="Growth" meta="year over year">
          {f.rev_growth      !== undefined && <FundRow label="Revenue" tooltipKey="Revenue">{signed(f.rev_growth)}</FundRow>}
          {f.earn_growth     !== undefined && <FundRow label="Earnings" tooltipKey="Earnings">{signed(f.earn_growth)}</FundRow>}
          {f.earn_qtr_growth !== undefined && <FundRow label="EPS, latest quarter" tooltipKey="EPS (Qtr)">{signed(f.earn_qtr_growth)}</FundRow>}
        </Group>
      )}

      {hasHealth && (
        <Group title="Financial health">
          {f.roe           !== undefined && <FundRow label="Return on equity" tooltipKey="Return on Equity"><Figure tone={f.roe > 15 ? "good" : f.roe > 0 ? undefined : "bad"}>{f.roe.toFixed(1)}%</Figure></FundRow>}
          {f.roa           !== undefined && <FundRow label="Return on assets" tooltipKey="Return on Assets"><Figure tone={f.roa > 5 ? "good" : undefined}>{f.roa.toFixed(1)}%</Figure></FundRow>}
          {f.debt_equity   !== undefined && <FundRow label="Debt to equity" tooltipKey="Debt / Equity"><Figure tone={f.debt_equity > 100 ? "bad" : f.debt_equity > 50 ? "warn" : "good"}>{f.debt_equity.toFixed(1)}%</Figure></FundRow>}
          {f.current_ratio !== undefined && <FundRow label="Current ratio" tooltipKey="Current Ratio"><Figure tone={f.current_ratio >= 1.5 ? "good" : f.current_ratio >= 1 ? "warn" : "bad"}>{f.current_ratio.toFixed(2)}</Figure></FundRow>}
          {f.quick_ratio   !== undefined && <FundRow label="Quick ratio" tooltipKey="Quick Ratio">{f.quick_ratio.toFixed(2)}</FundRow>}
        </Group>
      )}

      {hasAnalyst && (
        <Group title="Analysts" meta={f.num_analysts ? `${f.num_analysts} covering` : undefined}>
          {rating && <Row label="Rating" value={<Direction tone={rating.tone}>{rating.label}</Direction>} />}
          {f.target_mean !== undefined && <FundRow label="Average target" tooltipKey="Mean Target">${f.target_mean.toFixed(2)}</FundRow>}
          {f.target_mean !== undefined && f.upside_pct !== undefined && <FundRow label="Against today's price" tooltipKey="Upside / Downside">{signed(f.upside_pct)}</FundRow>}
          {targetPct !== null
            ? <Range label="Lowest to highest target" low={`$${f.target_low!.toFixed(0)}`} high={`$${f.target_high!.toFixed(0)}`} pct={targetPct} />
            : f.target_mean !== undefined && f.target_high !== undefined && <Row label="Highest target" value={`$${f.target_high.toFixed(0)}`} />}
        </Group>
      )}

      {(f.short_pct_float !== undefined || f.short_ratio !== undefined) && (
        <Group title="Short interest">
          {f.short_pct_float !== undefined && <FundRow label="Share of the float" tooltipKey="Short % of Float"><Figure tone={f.short_pct_float > 20 ? "bad" : f.short_pct_float > 10 ? "warn" : undefined}>{f.short_pct_float.toFixed(1)}%</Figure></FundRow>}
          {f.short_ratio   !== undefined && <FundRow label="Days to cover" tooltipKey="Days to Cover"><Figure tone={f.short_ratio > 10 ? "bad" : undefined}>{f.short_ratio.toFixed(1)}</Figure></FundRow>}
          {f.shares_out    !== undefined && <FundRow label="Shares outstanding" tooltipKey="Shares Out">{fmtVol(f.shares_out)}</FundRow>}
          {f.float_shares  !== undefined && <FundRow label="Float" tooltipKey="Float">{fmtVol(f.float_shares)}</FundRow>}
        </Group>
      )}
    </div>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Recommendation card — the main action card
// ────────────────────────────────────────────────────────────────────────────

export function RecommendationCard({ rec, ticker }: { rec: Recommendation; ticker: string }) {
  const tone = verdictTone(rec.action);
  return (
    <Group data-testid="section-recommendation">
      <div className="vt-h-verdict" data-verdict={tone}><Direction tone={tone} size={22}>{actionWords(rec.action)}</Direction></div>
      <p className="vt-h-note" style={{ marginTop: 4 }}>{signalWords(rec.signal)}. Horizon: {rec.horizon[0]?.toLowerCase()}{rec.horizon.slice(1)}.</p>
      <p className="vt-h-lead">{plainWords(rec.reasoning)}</p>
      <p className="vt-h-body">{whatToDo(rec.action)}</p>
      {(rec.leveraged_bull || rec.leveraged_bear) && (
        <Row label={`Leveraged funds on ${ticker}`} value={<>
          {rec.leveraged_bull && <Figure tone="up">{rec.leveraged_bull}</Figure>}{rec.leveraged_bull && " long"}
          {rec.leveraged_bull && rec.leveraged_bear && ", "}
          {rec.leveraged_bear && <Figure tone="down">{rec.leveraged_bear}</Figure>}{rec.leveraged_bear && " short"}
        </>} note="An alternative to options, with no expiry." />
      )}
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Sentiment panel
// ────────────────────────────────────────────────────────────────────────────

export function SentimentPanel({ sentiment }: { sentiment: Sentiment }) {
  const { score, signal, bull_pct, reddit_buzz, trend_spike, contrarian_flag } = sentiment;
  const got = sentiment.sources ?? { stocktwits: true, reddit: true, trends: true };
  if (!got.stocktwits && !got.reddit && !got.trends) {
    return (
      <Group title="Retail sentiment" data-testid="section-sentiment">
        <p className="vt-h-note">StockTwits, Reddit and Google Trends didn't answer, so there is no sentiment score right now.</p>
      </Group>
    );
  }
  const flag = flagWords(contrarian_flag);
  return (
    <Group title="Retail sentiment" meta="Reddit, StockTwits, Google Trends" data-testid="section-sentiment">
      <div className="vt-h-row">
        <span className="vt-h-k">Score</span>
        <span className="vt-h-v" data-tone={score > 65 ? "up" : score < 35 ? "down" : undefined}>{Number(score ?? 0).toFixed(0)}<Figure tone="quiet"> / 100, {plainWords(signal).toLowerCase()}</Figure></span>
        <Meter pct={score} tone={score > 65 ? "up" : score < 35 ? "down" : undefined} />
      </div>
      <Row label="Bullish posts on StockTwits" value={got.stocktwits ? `${Number(bull_pct ?? 0).toFixed(0)}%` : "n/a"} />
      <Row label="New Reddit posts naming it" value={got.reddit ? `${Math.round(reddit_buzz * 25)} of 25` : "n/a"} tone={got.reddit && reddit_buzz > 0.7 ? "warn" : undefined} />
      <Row label="Google searches against the week before" value={got.trends ? `${Number(trend_spike).toFixed(1)}x` : "n/a"} tone={got.trends && trend_spike > 1.5 ? "warn" : undefined} />
      {flag && <Notice tone="warn" title={flag.title}>{flag.body}</Notice>}
      <Explain label="How to read it">
        <p>When retail sentiment is extreme, professional traders often take the other side. High interest together with high short interest can lead to a short squeeze.</p>
      </Explain>
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Earnings intelligence panel
// ────────────────────────────────────────────────────────────────────────────

export function EarningsIntelPanel({ intel }: { intel: EarningsIntel }) {
  const totalGames = intel.beat_count + intel.miss_count;
  const play = earningsPlay(intel.earnings_recommendation);
  const days = intel.days_to_earnings;
  const when = intel.timing === "AMC" ? "after the close" : intel.timing === "BMO" ? "before the open" : null;
  // options_edge is past move minus implied move (analyze.py): above zero, options cost less than its past earnings moves
  const cheap = intel.options_edge > 0;

  return (
    <Group title="Earnings" data-testid="section-earnings-intel"
      meta={days != null && days >= 0 && days <= 60 ? <Figure tone="warn">in {days} {days === 1 ? "day" : "days"}{when ? `, ${when}` : ""}</Figure>
        : days != null && days < 0 ? `last report ${Math.abs(days)} days ago` : when ?? undefined}>
      {totalGames > 0 && (
        <div className="vt-h-row">
          <span className="vt-h-k">Beat estimates, last {totalGames} quarters</span>
          <span className="vt-h-v">{Number(intel.beat_pct ?? 0).toFixed(0)}%<Figure tone="quiet"> {intel.beat_count} of {totalGames}</Figure></span>
          <Meter pct={(intel.beat_count / totalGames) * 100} tone={intel.beat_pct >= 60 ? "good" : intel.beat_pct >= 40 ? undefined : "bad"} />
        </div>
      )}
      {totalGames > 0 && intel.avg_surprise_pct != null && intel.avg_surprise_pct !== 0 && (
        <Row label="Average surprise" value={`${intel.avg_surprise_pct > 0 ? "+" : ""}${Number(intel.avg_surprise_pct).toFixed(1)}%`} tone={intel.avg_surprise_pct > 0 ? "good" : "bad"} />
      )}
      {intel.iv_implied_move != null && intel.historical_avg_move != null && (
        <>
          <Row label="Move priced into options" value={`${intel.iv_implied_move.toFixed(1)}%`} />
          <Row label="Average past move" value={`${intel.historical_avg_move.toFixed(1)}%`} />
          {intel.options_edge != null && (
            <Row label="Past move minus priced move" value={`${intel.options_edge > 0 ? "+" : ""}${intel.options_edge.toFixed(1)}%`}
              note={cheap ? "Options cost less than its past earnings moves, which favors buying them." : "Options cost more than its past earnings moves, which favors selling them."} />
          )}
        </>
      )}
      <Row label="Holds its gain after a beat" value={intel.gap_and_hold == null ? "Not enough history" : intel.gap_and_hold ? "Often" : "Rarely"} />
      {intel.max_drop_pct > 0 && <Row label="Largest past drop" value={`-${Number(intel.max_drop_pct ?? 0).toFixed(1)}%`} tone="down" />}
      {play && <Row label="Earnings trade" value={<span style={{ fontFamily: "var(--font-body)" }}>{play}</span>} />}
      {intel.caution_flag && <Notice tone="warn">{plainWords(intel.caution_flag)}</Notice>}
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Edge Factors Panel
// ────────────────────────────────────────────────────────────────────────────

export function EdgeFactorsPanel({ ef, spot }: { ef: EdgeFactors; spot: number }) {
  const rs = ef.relative_strength;
  return (
    <Group title="Positioning" data-testid="section-edge-factors">
      {ef.put_call_ratio != null && (
        <Row label="Put/call ratio, open interest" value={<>{Number(ef.put_call_ratio).toFixed(2)}<Figure tone="quiet"> {plainWords(ef.put_call_signal).toLowerCase()}</Figure></>} note={plainWords(ef.put_call_interp)} />
      )}
      {ef.squeeze_score != null && (
        <Row label="Short squeeze score" value={<>{ef.squeeze_score}<Figure tone="quiet"> / 100</Figure></>} tone={ef.squeeze_score >= 50 ? "warn" : undefined}
          note={<>{plainWords(ef.squeeze_signal)}. {plainWords(ef.squeeze_desc)}</>} />
      )}
      {ef.iv_crush_score != null && (
        <Row label="Volatility drop after earnings" value={<>{ef.iv_crush_score}<Figure tone="quiet"> / 100{ef.iv_crush_pct != null ? `, ${Number(ef.iv_crush_pct).toFixed(1)}% expected` : ""}</Figure></>} note={plainWords(ef.iv_crush_rec)} />
      )}
      {ef.gamma_pin != null && (
        <Row label="Strike with the most open interest" value={<>${Number(ef.gamma_pin).toFixed(2)}{ef.gamma_pin_dist_pct != null && <Figure tone="quiet"> {ef.gamma_pin_dist_pct > 0 ? "+" : ""}{Number(ef.gamma_pin_dist_pct).toFixed(1)}%</Figure>}</>}
          note={ef.gamma_pin_oi != null ? `${(ef.gamma_pin_oi / 1000).toFixed(0)}K contracts open. Prices are often drawn to it near expiry.` : undefined} />
      )}
      {rs != null && (
        <Row label="Return against SPY, 20 days" value={`${rs > 0 ? "+" : ""}${Number(rs).toFixed(1)}%`} tone={rs > 3 ? "up" : rs < -3 ? "down" : undefined} note={`${plainWords(ef.relative_strength_signal)}.`} />
      )}
      <Explain>
        <p><b>Put/call ratio</b>: open puts divided by open calls. Very high readings show fear and very low ones greed; contrarians trade against both.</p>
        <p><b>Short squeeze score</b>: how likely short sellers are to be forced to buy, from short interest, days to cover and sentiment.</p>
        <p><b>Volatility drop after earnings</b>: how far options overprice the coming report. A high score favors selling them.</p>
        <p><b>Strike with the most open interest</b>: market makers' hedging often holds the price near it as expiry approaches.</p>
      </Explain>
    </Group>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Loading skeleton
// ────────────────────────────────────────────────────────────────────────────

function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse bg-white/5 rounded ${className}`} />;
}

function LoadingSkeleton() {
  return (
    <div className="space-y-4 mt-8">
      <div className="flex gap-2 items-center">
        <Skeleton className="h-6 w-40" />
        <Skeleton className="h-4 w-24" />
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {[...Array(4)].map((_, i) => <Skeleton key={i} className="h-20" />)}
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {[...Array(4)].map((_, i) => <Skeleton key={i} className="h-40" />)}
      </div>
    </div>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Section chrome
// ────────────────────────────────────────────────────────────────────────────

// SECTION CHROME 2026-05-23: pulled out of the data-loaded results block
// so the section switcher and badge are ALWAYS visible — the canonical
// way to navigate sections on mobile (where the desktop hover dropdown
// doesn't work) and a useful "you are here" anchor on desktop too.
// Color/label config matches home.tsx ANALYZE_SECTIONS so the dropdown
// and in-page switcher stay in sync. 2026-10-29: module-level and exported
// so the cockpit draws the same badges from the same table.
export interface AnalyzeSectionMeta { badge: string; button: string; accent: string; icon: React.ReactNode }

export const SECTION_META: Record<AnalyzeSection, AnalyzeSectionMeta> = {
  "options":     { badge: "OPTIONS & VOLATILITY", button: "Options & Volatility", accent: "#4d9fff", icon: <BarChart2 size={14} /> },
  "smart-money": { badge: "SMART MONEY",          button: "Smart Money",          accent: "#fbb24c", icon: <Eye size={14} /> },
  "structure":   { badge: "STRUCTURE",            button: "Structure",            accent: "#c084fc", icon: <Layers size={14} /> },
  "etf-builder": { badge: "ETF BUILDER",          button: "ETF Builder",          accent: "#4ade80", icon: <Briefcase size={14} /> },
};

// ────────────────────────────────────────────────────────────────────────────
// Data hook — the one /api/analyze call, shared by this page and any host
// (the cockpit) that places the panels above inside its own layout.
// ────────────────────────────────────────────────────────────────────────────

// 2026-10-29: `enabled` lets the page keep skipping the call on the ETF
// Builder section (that view fetches /api/etf itself) without changing the
// queryKey, so a report already in cache stays visible to the backdrop.
export function useAnalyze(ticker: string | null, { enabled = true }: { enabled?: boolean } = {}) {
  return useQuery<AnalyzeData>({
    queryKey: ["/api/analyze", ticker],
    queryFn: async () => {
      const res = await apiRequest("GET", `/api/analyze/${ticker}`);
      return res.json();
    },
    enabled: !!ticker && enabled,
    retry: retryTransient, // deploy/restart blips retry; real errors don't
    retryDelay: transientRetryDelay,
    staleTime: 30000,
    ...LIVE_ANALYSIS, // 2026-11-11: a mounted panel re-reads its price every 5 min while visible
  });
}

// ────────────────────────────────────────────────────────────────────────────
// Empty state — the hero card shown before a symbol is entered
// ────────────────────────────────────────────────────────────────────────────

// 2026-10-29: a component so the cockpit can show it in its Options &
// Volatility panel; the copy the page always had. The page renders it only
// outside the ETF Builder section (ETFBuilderView draws its own empty state).
export function AnalyzeEmptyState() {
  return (
    <div className="vt-h-group" data-testid="analyze-empty">
      <h3 className="vt-h-title">Options on any US stock</h3>
      <p className="vt-h-body">Type a symbol in the look-up box to see:</p>
      <ul className="vt-h-list">
        <li>A verdict: buy the stock, buy or sell options, or wait</li>
        <li>Implied against realized volatility</li>
        <li>Ranked spreads, each with its win chance</li>
        <li>Dealer gamma, momentum, options flow and insider trades</li>
        <li>Earnings history and retail sentiment</li>
      </ul>
    </div>
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Main page
// ────────────────────────────────────────────────────────────────────────────

export default function AnalyzePage({ initialTicker, section }: AnalyzePageProps = {}) {
  // Seed from the Trade world's active symbol (lib/activeTicker) so coming
  // back from Research / Planner / News reopens the same name without a
  // second search. An explicit initialTicker still wins.
  const [input, setInput] = useState(initialTicker ?? getActiveTicker() ?? "");
  const [ticker, setTicker] = useState<string | null>(initialTicker ?? getActiveTicker());
  // SECTION 2026-05-23: was a two-way switcher ("options" vs "insights").
  // Now driven primarily by the `section` prop set by the top-nav dropdown.
  // Local state still allows in-page sub-tab switching on mobile (where the
  // hover dropdown doesn't work).
  const [subTab, setSubTab] = useState<AnalyzeSection>(section ?? "options");
  const inputRef = useRef<HTMLInputElement>(null);
  const resultsRef = useRef<HTMLDivElement>(null);

  // Sync the in-page sub-tab when the parent prop changes (desktop dropdown
  // click) so navigation from the header drives the active section.
  useEffect(() => {
    if (section && section !== subTab) setSubTab(section);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [section]);

  // SECTION 2026-05-23: don't hit /api/analyze when the user is on the
  // ETF Builder section — that section uses /api/etf, not /api/analyze,
  // and the result view is rendered inside ETFBuilderView.
  const { data, isLoading, isError, error } = useAnalyze(ticker, { enabled: subTab !== "etf-builder" });

  // Update when initialTicker changes
  useEffect(() => {
    if (initialTicker && initialTicker !== ticker) {
      setInput(initialTicker);
      setTicker(initialTicker);
    }
  }, [initialTicker, ticker]);

  // Scroll to results when loaded
  useEffect(() => {
    if (data && !data.error && resultsRef.current) {
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 100);
    }
  }, [data]);

  // Drive the shared moving-map backdrop (TradeBackdrop, mounted by the
  // shell): loading burst while fetching, the ticker beacon once loaded,
  // idle particles again when this page unmounts. The body-transparent
  // effect that used to live here moved into TradeBackdrop.
  useEffect(() => {
    setTradeBackdrop({ isLoading, hasData: !!data && !data.error, ticker: ticker || null });
  }, [isLoading, data, ticker]);
  useEffect(() => () => { resetTradeBackdrop(); }, []);

  // One symbol across the Trade world (lib/activeTicker): remember what the
  // user is looking at so Research, Planner, News and the Dossier open on it.
  useEffect(() => { if (ticker) setActiveTicker(ticker); }, [ticker]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = input.trim().toUpperCase();
    if (!t || !/^[A-Z.]{1,10}$/.test(t)) return;
    setTicker(t);
  };

  const selectTicker = (t: string) => {
    setInput(t);
    setTicker(t);
  };

  const vrpColor = data?.vrp_regime === "high" ? "text-emerald-400"
    : data?.vrp_regime === "low" ? "text-rose-400" : "text-amber-400";

  const priceUp = data && data.price_change >= 0;

  const currentMeta = SECTION_META[subTab];

  // Reusable section switcher — rendered above the search/content. Always
  // visible. 4 buttons: Options · Smart Money · Structure · ETF Builder.
  // CSS handles narrow-phone sizing (see .analyze-section-switcher in
  // index.css) — horizontal scroll on <480px so all 4 stay on one row.
  const sectionSwitcher = (
    <div className="analyze-section-switcher" data-testid="section-switcher">
      {(Object.keys(SECTION_META) as AnalyzeSection[]).map(sec => {
        const meta = SECTION_META[sec];
        const isActive = subTab === sec;
        return (
          <button
            key={sec}
            onClick={() => setSubTab(sec)}
            className={`analyze-section-btn ${isActive ? "active" : ""}`}
            style={{
              ["--section-accent" as any]: meta.accent,
            }}
            data-testid={`section-${sec}`}
          >
            {meta.icon}
            <span>{meta.button}</span>
          </button>
        );
      })}
    </div>
  );

  return (
    <div style={{ position: "relative", minHeight: "100vh" }}>
      {/* The moving world map behind this page is mounted by the app shell
          (TradeBackdrop) for every Trade tab; the effect above drives it. */}
      <div style={{ position: "relative", zIndex: 1 }}>

        {/* Page heading badge — changes color/text per section */}
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "1rem" }}>
          <span style={{
            fontSize: 12, color: "var(--text-secondary)",
          }}>
            {currentMeta.badge}
          </span>
        </div>

        {/* Always-visible section switcher — the canonical mobile nav and a
            handy "you are here" anchor on desktop. */}
        {sectionSwitcher}

        {/* SEARCH + CHIPS — unified across all sections 2026-05-23: same
            search bar, same world-map chrome, same chip-row whether you're
            in Options, Smart Money, Structure, or ETF Builder. Only the
            chip suggestions change per section, and the submit handler
            still just sets the shared `ticker` state. ETF Builder is now a
            result view downstream — see further below. */}
        <form onSubmit={handleSubmit} className="search-form" data-testid="form-ticker">
          <div className="search-wrapper">
            <Search className="search-icon" size={18} />
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={e => setInput(e.target.value.toUpperCase())}
              placeholder={subTab === "etf-builder"
                ? "Enter an ETF ticker — SPY, QQQ, VOO, ARKK…"
                : "Enter a ticker — AAPL, SPY, TSLA…"}
              className="search-input"
              maxLength={10}
              autoComplete="off"
              autoCapitalize="characters"
              spellCheck={false}
              data-testid="input-ticker"
            />
          </div>
          <button type="submit" className="analyze-btn" disabled={!input.trim()} data-testid="button-analyze">
            <Zap size={16} />
            Analyze
          </button>
        </form>

        {/* Quick tickers — chip suggestions vary by section. ETF Builder
            gets ETF-only suggestions; others get the original mix. */}
        <div className="chip-row">
          {(subTab === "etf-builder"
            ? ["SPY","QQQ","VOO","VTI","IWM","DIA","ARKK","XLK","XLF","JEPI"]
            : ["SPY","QQQ","AAPL","TSLA","NVDA","AMZN","MSFT","AMD"]
          ).map(t => (
            <button key={t} className="chip" onClick={() => selectTicker(t)}>{t}</button>
          ))}
        </div>

        {/* ETF BUILDER VIEW — driven by the shared `ticker` state, same
            search bar, no separate searcher. Its own data-fetching lives
            inside the component. */}
        {subTab === "etf-builder" && <ETFBuilderView ticker={ticker} />}

        {/* Regular stock-ticker flow for Options / Smart Money / Structure */}
        {subTab !== "etf-builder" && (
        <>
        {/* Loading */}
        {isLoading && <LoadingSkeleton />}

        {/* Error */}
        {(isError || data?.error) && !isLoading && (
          <div className="error-card" data-testid="text-error">
            <span className="text-rose-400 font-semibold">
              {data?.error || (isTransientError(error)
                ? "The server is restarting or unreachable — retried for about 45 seconds. Please try again in a minute."
                : "Something went wrong. Please try again.")}
            </span>
            {(data as any)?.no_options && (
              <div className="mt-3">
                <p className="text-xs text-slate-400 mb-2">These always work — click to analyze:</p>
                <div className="chip-row">
                  {["SPY","QQQ","AAPL","TSLA","NVDA","MSFT","AMZN","META","AMD","COIN","GME"].map(t => (
                    <button key={t} className="chip" onClick={() => selectTicker(t)} data-testid={`chip-${t}`}>{t}</button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Results */}
        {data && !data.error && !isLoading && (
          <div className="results" ref={resultsRef} data-testid="section-results">

            {/* Company header */}
            <div className="company-header">
              <div className="flex items-center gap-3 flex-wrap">
                <div>
                  <h1 className="company-name" data-testid="text-company">{data.company_name}</h1>
                  <span className="ticker-tag" data-testid="text-ticker">{data.ticker}</span>
                </div>
                {/* Valuation verdict badge */}
                {data.valuation && (
                  <span className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${
                    data.valuation.color === "green"
                      ? "text-emerald-400 bg-emerald-400/10 border-emerald-400/30"
                      : data.valuation.color === "red"
                      ? "text-rose-400 bg-rose-400/10 border-rose-400/30"
                      : "text-amber-400 bg-amber-400/10 border-amber-400/30"
                  }`}>
                    {data.valuation.color === "green" ? <CheckCircle size={12} />
                      : data.valuation.color === "red" ? <XCircle size={12} />
                      : <Info size={12} />}
                    {data.valuation.verdict}
                  </span>
                )}
              </div>
              <div className="price-group">
                <span className="spot-price" data-testid="text-spot">${data.spot.toFixed(2)}</span>
                <span className={`price-change ${priceUp ? "text-emerald-400" : "text-rose-400"}`} data-testid="text-price-change">
                  {priceUp ? <ChevronUp size={14} className="inline" /> : <ChevronDown size={14} className="inline" />}
                  {Math.abs(data.price_change).toFixed(2)} ({Math.abs(data.price_change_pct).toFixed(2)}%)
                </span>
                {priceAsOfLabel(data) ? (
                  <span className="text-[11px] text-slate-400 ml-2" data-testid="text-price-asof" title={data.price_source || undefined}>
                    {priceAsOfLabel(data)}
                  </span>
                ) : null}
              </div>
            </div>

            {/* SECTION CHROME MOVED 2026-05-23: the section switcher used to
                live here, inside the data-loaded results block. It's now at
                the top of the page (always visible) so it works as canonical
                navigation on mobile and as a "you are here" anchor on
                desktop. The conditional render below is unchanged. */}

            {/* Sub-tab content: Smart Money (insider + institutional + flow + options) */}
            {subTab === "smart-money" && <InsightsView ticker={ticker} filter="smart-money" />}

            {/* Sub-tab content: Structure (float, share structure, support/resistance) */}
            {subTab === "structure" && <InsightsView ticker={ticker} filter="structure" />}

            {/* Sub-tab content: Options view (everything below was the
                original analyze view, now conditional on subTab) */}
            {subTab === "options" && <>

            {/* Live price bar */}
            {data.fundamentals && (
              <LivePriceBar
                f={data.fundamentals}
                spot={data.spot}
                high52={data.high_52}
                low52={data.low_52}
              />
            )}

            {/* Key metrics */}
            <div className="metrics-grid">
              <MetricCard label="ATM Implied Vol" value={data.atm_iv != null ? `${data.atm_iv.toFixed(1)}%` : "—"} sub={data.atm_iv != null ? "30-day options IV" : "No usable option chain"} />
              <MetricCard label="Realized Vol (20d)" value={`${data.rv20.toFixed(1)}%`} sub="Historical volatility" />
              <MetricCard
                label="Vol Risk Premium"
                value={data.vrp != null ? `${data.vrp > 0 ? "+" : ""}${data.vrp.toFixed(1)}%` : "—"}
                sub={data.vrp_regime === "high" ? "Sell options, volatility is expensive" : data.vrp_regime === "low" ? "Buy options, volatility is cheap" : "Neutral"}
                highlight={data.vrp_regime === "high" ? "up" : data.vrp_regime === "low" ? "down" : "neutral"}
              />
              <MetricCard
                label="52-Week Range"
                value={data.low_52 && data.high_52 ? `$${data.low_52}` : "—"}
                sub={data.high_52 ? `High: $${data.high_52}` : undefined}
              />
            </div>

            {/* VRP signal banner */}
            <div className={`vrp-banner ${data.vrp_regime}`} data-testid="text-vrp-signal">
              <Activity size={14} className="flex-shrink-0 mt-0.5" />
              <div style={{ flex: 1 }}>
                <span className="font-semibold">Volatility Signal: </span>
                {plainWords(data.vrp_signal)}
                <span className="text-xs ml-2 opacity-60">
                  {data.vrp != null && <>— IV vs RV spread: {data.vrp > 0 ? "+" : ""}{data.vrp.toFixed(1)}%</>}
                  {data.skew !== null && data.skew !== undefined && (
                    <> · Skew: {data.skew > 0 ? '+' : ''}{data.skew.toFixed(1)}%</>
                  )}
                </span>
                <div className="text-xs mt-1 opacity-70">
                  {data.vrp != null && data.vrp_regime === "high" && (
                    <span>
                      <strong>Sell options</strong> — IV is inflated {data.vrp.toFixed(1)}% above realized moves.
                      Historical win rate for selling when VRP is this high: <strong style={{color:'#30d158'}}>~65-75%</strong>.
                      <br/>
                      • <strong>Sell a Call</strong> (bearish/neutral) — ~68% profit probability at 30 delta
                      <br/>
                      • <strong>Sell a Put</strong> (bullish/neutral) — ~70% profit probability at 30 delta
                      <br/>
                      • <strong>Iron Condor</strong> (neutral) — ~60% profit probability, capped risk both sides
                      <br/>
                      • <strong>Covered Call</strong> (own shares) — ~75% probability of keeping premium
                    </span>
                  )}
                  {data.vrp != null && data.vrp_regime === "low" && (
                    <span>
                      <strong>Buy options</strong> — IV is {Math.abs(data.vrp).toFixed(1)}% below realized moves. Options are underpriced.
                      Historical win rate for buying when VRP is negative: <strong style={{color:'#30d158'}}>~55-65%</strong> (with proper timing).
                      <br/>
                      • <strong>Buy a Call</strong> (bullish) — ~40-50% win rate but 2-3x reward when right
                      <br/>
                      • <strong>Buy a Put</strong> (bearish) — ~40-50% win rate, hedge against drops
                      <br/>
                      • <strong>Debit Spread</strong> — ~50-55% win rate, lower cost, defined risk
                      <br/>
                      Key: cheap IV means you pay less for big upside potential.
                    </span>
                  )}
                  {data.vrp != null && data.vrp_regime === "neutral" && (
                    <span>
                      Options are fairly priced — no strong vol edge (VRP ~0%).
                      Win rate is close to 50/50 for both buying and selling.
                      <br/>
                      • <strong>Buy a Call</strong> if you think stock goes up — ~45% win rate
                      <br/>
                      • <strong>Buy a Put</strong> if you think stock goes down — ~45% win rate
                      <br/>
                      Focus on direction and use the Recommendation card below for the best specific trade.
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* 🌟 RECOMMENDATION CARD — main action at top of results */}
            {data.recommendation && (
              <RecommendationCard rec={data.recommendation} ticker={data.ticker} />
            )}

            {/* Three-column section: Vol Cone | Best Opportunity | Valuation */}
            <div className="three-col">
              {/* Vol Cone */}
              <div className="panel">
                <div className="panel-title">
                  <BarChart2 size={14} />
                  Volatility Cone
                </div>
                <div className="vol-cone-grid">
                  {[
                    { label: "10-day RV", val: data.rv10 },
                    { label: "20-day RV", val: data.rv20 },
                    { label: "30-day RV", val: data.rv30 },
                    { label: "ATM IV",    val: data.atm_iv },
                  ].filter(x => x.val != null).map(({ label, val }) => {
                    const maxVal = Math.max(data.rv10, data.rv20, data.rv30, data.atm_iv ?? 0, 1);
                    const pct = ((val as number) / maxVal) * 100;
                    const isIV = label === "ATM IV";
                    return (
                      <div key={label} className="cone-row">
                        <span className="cone-label">{label}</span>
                        <div className="cone-bar-track">
                          <div className={`cone-bar ${isIV ? "cone-bar-iv" : "cone-bar-rv"}`} style={{ width: `${pct}%` }} />
                        </div>
                        <span className="cone-value">{(val as number).toFixed(1)}%</span>
                      </div>
                    );
                  })}
                </div>
                {data.vol_surface && data.vol_surface.length > 0 && (
                  <VolSurfaceChart data={data.vol_surface} />
                )}
                {/* Acronym legend */}
                <div style={{ marginTop: '12px', padding: '8px 10px', background: 'rgba(0, 20, 40, 0.5)', borderRadius: '8px', fontSize: '10px', color: 'var(--text-tertiary)', lineHeight: 1.7 }}>
                  <strong style={{ color: 'var(--text-secondary)', display: 'block', marginBottom: '2px' }}>What these mean:</strong>
                  <b>RV</b> = Realized Volatility — how much the stock <em>actually moved</em> over the last N days (annualized %)<br/>
                  <b>IV</b> = Implied Volatility — how much the <em>options market expects</em> the stock to move (annualized %)<br/>
                  <b>ATM IV</b> = At-the-Money Implied Vol — IV of the option closest to the current stock price<br/>
                  <b>VRP</b> = Volatility Risk Premium — IV minus RV. Positive = options are overpriced vs real moves<br/>
                  <b>Term Structure</b> = IV across different expiry dates. Rising = normal (calm market). Flat/inverted = stress<br/>
                  <b>Bars color:</b> <span style={{color:'#10b981'}}>Green</span> = high VRP (sell options edge) · <span style={{color:'#f43f5e'}}>Red</span> = negative VRP (buy options edge) · <span style={{color:'#fbb24c'}}>Amber</span> = neutral
                </div>
              </div>

              {/* Best opportunity */}
              {data.top_spreads && data.top_spreads.length > 0 && (
                <div className="panel">
                  <div className="panel-title">
                    <TrendingUp size={14} />
                    Best Opportunity
                  </div>
                  <div className="best-spread">
                    <div className="flex items-center gap-2 mb-2">
                      <span className="rank-badge">#1</span>
                      <span className="text-white font-semibold text-sm">{data.top_spreads[0].type}</span>
                    </div>
                    <p className="text-xs text-slate-300 mb-3 leading-relaxed">{data.top_spreads[0].description}</p>
                    <div className="best-stats">
                      <div className="best-stat">
                        <div className="mini-label">Probability of Profit</div>
                        <div className={`best-stat-val ${data.top_spreads[0].prob_profit >= 55 ? 'text-emerald-400' : 'text-amber-400'}`}>
                          {data.top_spreads[0].prob_profit.toFixed(1)}%
                        </div>
                      </div>
                      <div className="best-stat">
                        <div className="mini-label">Max Profit</div>
                        <div className="best-stat-val text-emerald-400">
                          {data.top_spreads[0].max_profit !== null ? `$${data.top_spreads[0].max_profit.toFixed(2)}` : "Unlimited"}
                        </div>
                      </div>
                      <div className="best-stat">
                        <div className="mini-label">Cost / Risk</div>
                        <div className="best-stat-val">${Math.abs(data.top_spreads[0].net_debit).toFixed(2)}</div>
                      </div>
                      <div className="best-stat">
                        <div className="mini-label">Algorithm Score</div>
                        <div className="best-stat-val">{data.top_spreads[0].score.toFixed(0)}/100</div>
                      </div>
                    </div>
                    <ScoreBar score={data.top_spreads[0].score} />
                    <p className="text-xs text-slate-500 mt-3 leading-relaxed">
                      Score = 40% IV edge + 25% bid-ask quality + 25% prob profit + 10% R/R. Bennett VRP framework.
                    </p>
                  </div>
                </div>
              )}

              {/* Valuation panel (if data available) */}
              {data.valuation && (
                <ValuationPanel valuation={data.valuation} />
              )}
            </div>

            {/* Sentiment + Earnings Intel side by side */}
            {(data.sentiment || data.earnings_intel) && (
              <div className="two-col">
                {data.sentiment && <SentimentPanel sentiment={data.sentiment} />}
                {data.earnings_intel && <EarningsIntelPanel intel={data.earnings_intel} />}
              </div>
            )}

            {/* Edge Factors Panel */}
            {data.edge_factors && Object.keys(data.edge_factors).length > 0 && (
              <EdgeFactorsPanel ef={data.edge_factors} spot={data.spot} />
            )}

            {/* Volume & Bennett metrics */}
            {data.vol_metrics && Object.keys(data.vol_metrics).length > 0 && (
              <VolMetricsPanel
                metrics={data.vol_metrics}
                skew={data.skew}
                atm_iv={data.atm_iv}
                rv20={data.rv20}
              />
            )}

            {/* Fundamentals panel */}
            {data.fundamentals && <FundamentalsPanel f={data.fundamentals} />}

            {/* All ranked spreads */}
            {data.top_spreads && data.top_spreads.length > 0 && (
              <div>
                <div className="section-heading">
                  <TrendingUp size={15} />
                  Top Ranked Spreads
                  <span className="section-count">{data.top_spreads.length} of {data.spread_count} scanned</span>
                </div>
                <div className="spreads-grid">
                  {data.top_spreads.map((spread, i) => (
                    <SpreadCard key={i} spread={spread} rank={i + 1} />
                  ))}
                </div>
              </div>
            )}
            {/* Empty result: say why instead of silently dropping the section */}
            {(!data.top_spreads || data.top_spreads.length === 0) && (() => {
              const m = spreadsEmptyMessage(data.ticker, !!(data.vol_surface && data.vol_surface.length > 0));
              return (
                <div data-testid="spreads-empty">
                  <div className="section-heading">
                    <TrendingUp size={15} />
                    Top Ranked Spreads
                    <span className="section-count">0 of {data.spread_count ?? 0} scanned</span>
                  </div>
                  <div className="panel">
                    <p className="text-sm text-white font-semibold mb-1">{m.title}</p>
                    <p className="text-xs text-slate-300 leading-relaxed">{m.body}</p>
                  </div>
                </div>
              );
            })()}

            {/* Footer */}
            <p className="disclaimer">
              For educational purposes only. Not financial advice. Options trading involves substantial risk of loss. Always consult a licensed financial professional before trading.
            </p>

            </>}{/* end subTab === "options" */}
          </div>
        )}

        {/* Empty state */}
        {!ticker && !isLoading && <AnalyzeEmptyState />}
        </>
        )}{/* end subTab !== "etf-builder" (stock-ticker flow) */}
      </div>
    </div>
  );
}
