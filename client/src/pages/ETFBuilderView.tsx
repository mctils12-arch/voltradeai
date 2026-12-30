import { useState, useMemo, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay } from "@/lib/queryClient";
import { ON_FOCUS } from "@/lib/liveRefresh";
import { setActiveTicker } from "@/lib/activeTicker";
import { staleLine } from "@/lib/refreshWords";
import { extractErrorMessage } from "@/lib/errorText";
import { signedBps, topAndDrags } from "@/lib/panelFigures";
import { stripPictographs } from "@/lib/tradeWords";
import { SLIDER_LABELS, etfSourceLine, managementWords, sliderDollars, sliderPosition } from "@/lib/etfWords";
import { Button, Explain, Facts, Figure, Group, Meter, Notice, Range, Row, Segmented, type Tone } from "@/components/house";
import { ChevronDown, ChevronUp, ExternalLink } from "lucide-react";
import "@/house.etf.css";
import { dayWords } from "@/lib/dayWords";

// Types: mirror etf_analyzer.py output

type Period = "1mo" | "3mo" | "6mo" | "ytd" | "1y" | "5y";
const PERIODS: { key: Period; label: string }[] = [
  { key: "1mo", label: "1M" },
  { key: "3mo", label: "3M" },
  { key: "6mo", label: "6M" },
  { key: "ytd", label: "YTD" },
  { key: "1y", label: "1Y" },
  { key: "5y", label: "5Y" },
];

interface Holding {
  symbol: string;
  weight: number;
  name?: string | null;
  price?: number | null;
  currency?: string | null;
  exchange?: string | null;
  country?: string | null;
  industry?: string | null;
  market_cap?: number | null;
  shares_outstanding?: number | null;
  first_trade_date?: string | null;
  listing_age_years?: number | null;
  is_spac_heuristic?: boolean;
  trailing_pe?: number | null;
  forward_pe?: number | null;
  dividend_yield?: number | null;
  beta?: number | null;
  "52w_high"?: number | null;
  "52w_low"?: number | null;
  "52w_pos_pct"?: number | null;
  employees?: number | null;
  headquarters?: string | null;
  website?: string | null;
  long_business_summary?: string | null;
  performance?: Partial<Record<Period, number | null>>;
  contribution?: Partial<Record<Period, number | null>>;
  is_drag?: Partial<Record<Period, boolean | null>>;
  fetch_error?: string | null;
  /** "full" = rich metadata (top-N by weight); "slim" = just weight/price/perf */
  data_level?: "full" | "slim";
}

interface ETFInfo {
  ticker: string;
  long_name?: string | null;
  family?: string | null;
  category?: string | null;
  legal_type?: string | null;
  exchange?: string | null;
  currency?: string | null;
  total_assets?: number | null;
  nav_price?: number | null;
  current_price?: number | null;
  expense_ratio?: number | null;
  yield?: number | null;
  ytd_return?: number | null;
  three_year_avg_return?: number | null;
  five_year_avg_return?: number | null;
  inception_date?: string | null;
  management_style: string;
  tracks_index: string;
  rebalance_schedule: string;
  long_business_summary?: string | null;
}

interface ETFResult {
  ticker?: string;
  info?: ETFInfo;
  sector_weights?: Record<string, number>;
  holdings?: Holding[];
  holdings_coverage?: number;
  holdings_returned?: number;
  holdings_truncated?: boolean;
  holdings_source?: string;
  etf_performance?: Partial<Record<Period, number | null>>;
  as_of?: string;
  data_source_notes?: string;
  from_cache?: boolean;
  error?: string;
  /** Set when error indicates the ticker isn't an ETF — e.g. "stock", "reit",
   *  "mreit", "mutual_fund", "index", "crypto", "currency", "unknown" */
  error_classification?: string;
  /** Optional ETF ticker to suggest as an alternative (e.g. "VNQ" when a REIT was entered) */
  suggested_ticker?: string;
  queried_ticker?: string;
}

// Formatting helpers

const NA = "n/a";

const fmtPct = (v?: number | null, digits = 2): string =>
  v == null ? NA : `${(v * 100).toFixed(digits)}%`;

/** A return carries its sign, so it never rests on colour alone. */
const fmtReturn = (v?: number | null): string =>
  v != null && v > 0 ? `+${fmtPct(v)}` : fmtPct(v);

const fmtMoney = (v?: number | null, digits = 2): string =>
  v == null ? NA : `$${v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;

const fmtBigMoney = (v?: number | null): string => {
  if (v == null) return NA;
  if (v >= 1e12) return `$${(v / 1e12).toFixed(2)}T`;
  if (v >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  return `$${v.toLocaleString()}`;
};

const fmtNum = (v?: number | null, digits = 2): string =>
  v == null ? NA : v.toFixed(digits);

const signTone = (v?: number | null): Tone | undefined =>
  v == null ? "quiet" : v > 0 ? "up" : v < 0 ? "down" : undefined;

/** Server text without pictographs or dashes used as punctuation. */
const tidy = (s?: string | null): string => stripPictographs(s).replace(/\s+—\s+/g, ", ");

/** A row whose value may be missing or long. */
function DetailRow({ label, value }: { label: string; value: ReactNode }) {
  const missing = value == null || value === "" || value === NA;
  return <Row label={label} value={missing ? NA : value} tone={missing ? "quiet" : undefined} />;
}

// Investment calculator (slider + numeric input)

function InvestmentCalculator({
  holdings, etfPrice, etfTicker,
}: {
  holdings: Holding[];
  etfPrice?: number | null;
  etfTicker: string;
}) {
  const [amount, setAmount] = useState<number>(10000);
  const [allowFractional, setAllowFractional] = useState<boolean>(true);

  const etfShares = etfPrice && etfPrice > 0
    ? (allowFractional ? amount / etfPrice : Math.floor(amount / etfPrice))
    : 0;
  const etfActualCost = etfPrice ? etfShares * etfPrice : 0;

  const rows = holdings
    .filter(h => h.weight && h.price && h.price > 0)
    .map(h => {
      const dollars = (h.weight as number) * amount;
      const shares = allowFractional ? dollars / (h.price as number) : Math.floor(dollars / (h.price as number));
      const actualCost = shares * (h.price as number);
      return { ...h, dollars, shares, actualCost };
    });

  const replicatedTotal = rows.reduce((s, r) => s + r.actualCost, 0);
  const uninvested = amount - replicatedTotal;
  // only what the calculator can buy: a holding with no price is in no row
  const coverageWeight = rows.reduce((s, r) => s + (r.weight || 0), 0);

  return (
    <Group title="Replication calculator" meta={`Shares of each holding to buy instead of ${etfTicker}`}>
      <div className="vt-h-form">
        <label className="vt-h-field">
          <span>Amount in dollars</span>
          <input
            type="number"
            className="vt-h-input"
            value={amount}
            min={0}
            onChange={(e) => setAmount(Math.max(0, parseInt(e.target.value) || 0))}
            aria-label="Investment amount input"
          />
        </label>
        <div>
          <input
            type="range"
            className="vt-h-etf-slider"
            min={0}
            max={100}
            step={1}
            value={sliderPosition(amount)}
            onChange={(e) => setAmount(sliderDollars(parseFloat(e.target.value)))}
            aria-label="Investment amount slider"
            aria-valuetext={`$${amount.toLocaleString("en-US")}`}
          />
          <div className="vt-h-etf-scale">
            {SLIDER_LABELS.map((l) => <span key={l}>{l}</span>)}
          </div>
        </div>
      </div>

      <label className="vt-h-etf-check">
        <input type="checkbox" checked={allowFractional} onChange={(e) => setAllowFractional(e.target.checked)} />
        <span>Allow fractional shares (most brokerages support this)</span>
      </label>

      <div className="vt-h-cols">
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Buy {etfTicker}, one fund</h4>
          {etfPrice ? (
            <>
              <Row label="Shares" value={allowFractional ? etfShares.toFixed(4) : etfShares} />
              <Row label="Invested" value={`${fmtMoney(etfActualCost)} of $${amount.toLocaleString()}`} />
            </>
          ) : <DetailRow label="Shares" value={NA} />}
          {!etfPrice && <p className="vt-h-note">The fund's own price didn't load, so its shares can't be worked out.</p>}
          {!allowFractional && etfPrice ? <Row label="Left over" value={`$${(amount - etfActualCost).toFixed(2)}`} /> : null}
        </div>
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Buy the holdings, {rows.length} positions</h4>
          <Row label="Invested" value={fmtMoney(replicatedTotal)} />
          <Row label="Fund weight covered" value={`${(coverageWeight * 100).toFixed(1)}%`} />
          {uninvested >= 0
            ? <Row label="Not invested" value={fmtMoney(uninvested)} />
            : <Row label="Over by" value={fmtMoney(-uninvested)} />}
        </div>
      </div>

      <div className="vt-h-scroll" style={{ marginTop: 12 }}>
        <table className="vt-h-table vt-h-tight">
          <thead>
            <tr>
              <th scope="col">Symbol</th>
              <th scope="col" className="vt-h-roomy">Weight</th>
              <th scope="col">Allocation</th>
              <th scope="col">Price</th>
              <th scope="col">Shares</th>
              <th scope="col">Actual cost</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.symbol}>
                <td className="sym">{r.symbol}</td>
                <td className="vt-h-roomy">{(r.weight * 100).toFixed(2)}%</td>
                <td>{fmtMoney(r.dollars)}</td>
                <td>{fmtMoney(r.price)}</td>
                <td>{allowFractional ? r.shares.toFixed(4) : r.shares}</td>
                <td>{fmtMoney(r.actualCost)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <Notice tone="warn">
        This counts only the holdings that the data source listed with a price. The remaining{" "}
        {(((1 - coverageWeight)) * 100).toFixed(1)}% of the fund isn't represented.
        An exact copy needs the issuer's full holdings list.
      </Notice>
    </Group>
  );
}

// Performance and contribution table

type SortKey = "weight" | "perf" | "contrib";
const SORTS: { id: SortKey; label: string }[] = [
  { id: "weight", label: "Weight" },
  { id: "perf", label: "Return" },
  { id: "contrib", label: "Contribution" },
];
const PERIOD_ITEMS = PERIODS.map((p) => ({ id: p.key, label: p.label }));

function PerformanceTable({
  holdings, etfPerf, ticker,
}: {
  holdings: Holding[];
  etfPerf?: Partial<Record<Period, number | null>>;
  ticker: string;
}) {
  const [period, setPeriod] = useState<Period>("1y");
  const [sort, setSort] = useState<SortKey>("contrib");

  const etfReturn = etfPerf?.[period];

  const enriched = holdings.map(h => {
    const p = h.performance?.[period];
    const c = h.contribution?.[period];
    const d = etfReturn != null && p != null ? (p - etfReturn) : null;
    return { ...h, perf: p, contrib: c, vsEtf: d };
  });

  const sorted = [...enriched].sort((a, b) => {
    if (sort === "weight") return (b.weight || 0) - (a.weight || 0);
    if (sort === "perf") return (b.perf ?? -Infinity) - (a.perf ?? -Infinity);
    return (b.contrib ?? -Infinity) - (a.contrib ?? -Infinity);
  });

  // Best/worst contributors
  const { top, drags } = topAndDrags(enriched);
  const hasContrib = enriched.some(h => h.contrib != null);
  const sortedBy = (k: SortKey) => (sort === k ? "descending" as const : undefined);

  return (
    <Group title="Performance and contribution" meta={`What raised and lowered ${ticker}, estimated`}>
      <div className="vt-h-bar">
        <Segmented value={period} onChange={setPeriod} items={PERIOD_ITEMS} label="Period" />
      </div>

      <Row label={`${ticker} return, ${PERIODS.find(p => p.key === period)?.label}`} value={fmtReturn(etfReturn)} tone={signTone(etfReturn)} />

      <div className="vt-h-cols">
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Top contributors</h4>
          {top.length === 0 && <p className="vt-h-note">{hasContrib ? "No holding raised the return in this period." : "No data for this period."}</p>}
          {top.map(h => <Row key={h.symbol} label={h.symbol} value={signedBps(h.contrib)} tone="up" />)}
        </div>
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Biggest drags</h4>
          {drags.length === 0 && <p className="vt-h-note">{hasContrib ? "No holding lowered the return in this period." : "No data for this period."}</p>}
          {drags.map(h => <Row key={h.symbol} label={h.symbol} value={signedBps(h.contrib)} tone="down" />)}
        </div>
      </div>

      <Explain label="What contribution and drag mean">
        <p><b>Contribution</b> is the holding's weight at the start of the period times its return, which is how much it moved the fund. 100 bps is 1%.</p>
        <p>Only today's weights are published, so the weight at the start is an estimate. It is worked back from today's, as if the fund had not bought or sold the holding in between.</p>
        <p><b>A drag</b> is a holding that lowered the fund's return in this period.</p>
      </Explain>

      <div className="vt-h-bar" style={{ marginTop: 16 }}>
        <span className="vt-h-meta">Sort by</span>
        <Segmented value={sort} onChange={setSort} items={SORTS} label="Sort by" />
      </div>

      <div className="vt-h-scroll">
        <table className="vt-h-table vt-h-tight">
          <thead>
            <tr>
              <th scope="col">Symbol</th>
              <th scope="col" className="vt-h-etf-name vt-h-roomy">Name</th>
              <th scope="col" aria-sort={sortedBy("weight")}>Weight</th>
              <th scope="col" aria-sort={sortedBy("perf")}>Return</th>
              <th scope="col">vs ETF</th>
              <th scope="col" aria-sort={sortedBy("contrib")}>Contribution</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((h) => (
              <tr key={h.symbol}>
                <td className="sym">{h.symbol}</td>
                <td className="vt-h-etf-name vt-h-roomy" title={h.name || undefined}>{h.name || NA}</td>
                <td>{(h.weight * 100).toFixed(2)}%</td>
                <td><Figure tone={signTone(h.perf)}>{fmtReturn(h.perf)}</Figure></td>
                <td><Figure tone={signTone(h.vsEtf)}>{fmtReturn(h.vsEtf)}</Figure></td>
                <td><Figure tone={signTone(h.contrib)}>{signedBps(h.contrib)}</Figure></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Group>
  );
}

// Holdings detail (expandable rows with full per-company metadata)

function HoldingDetail({ h }: { h: Holding }) {
  // A holding beyond the top-N detail bucket has slim data only: weight,
  // price and multi-period returns. The industry and valuation rows
  // mean something only when that data was fetched.
  if (h.data_level === "slim") {
    const returns = ([["1y", "1Y return"], ["3mo", "3M return"], ["5y", "5Y return"]] as const)
      .filter(([p]) => h.performance?.[p] != null)
      .map(([p, label]) => ({ label, value: fmtReturn(h.performance?.[p]), tone: signTone(h.performance?.[p]) }));
    return (
      <div className="vt-h-etf-detail">
        <Facts items={[
          { label: "Weight in fund", value: `${(h.weight * 100).toFixed(3)}%` },
          { label: "Last price", value: fmtMoney(h.price) },
          ...returns,
        ]} />
        <p className="vt-h-note" style={{ marginTop: 10 }}>
          Smaller holding, so only basic figures are shown. The top holdings by weight get the full
          company detail: industry, valuation and business summary. For more on this one, look up {h.symbol} on its own.
        </p>
      </div>
    );
  }

  const pos = h["52w_pos_pct"];
  return (
    <div className="vt-h-etf-detail">
      <div className="vt-h-cols">
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Company</h4>
          <DetailRow label="Industry" value={h.industry} />
          <DetailRow label="Country" value={h.country} />
          <DetailRow label="Exchange" value={h.exchange} />
          <DetailRow label="Currency" value={h.currency} />
        </div>
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Listing</h4>
          <DetailRow label="First trade date" value={dayWords(h.first_trade_date)} />
          <DetailRow label="Years listed" value={h.listing_age_years != null ? `${h.listing_age_years} yrs` : null} />
          <Row label="SPAC check" value={h.is_spac_heuristic ? "Flagged by name pattern" : "No match"} tone={h.is_spac_heuristic ? "warn" : "quiet"} />
          <DetailRow label="Headquarters" value={h.headquarters} />
          <DetailRow label="Employees" value={h.employees != null ? h.employees.toLocaleString() : null} />
        </div>
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">Valuation and size</h4>
          <DetailRow label="Market cap" value={fmtBigMoney(h.market_cap)} />
          <DetailRow label="Shares outstanding" value={h.shares_outstanding != null ? fmtBigMoney(h.shares_outstanding).replace("$", "") : null} />
          <DetailRow label="Trailing P/E" value={fmtNum(h.trailing_pe)} />
          {h.forward_pe != null && <DetailRow label="Forward P/E" value={fmtNum(h.forward_pe)} />}
          <DetailRow label="Beta" value={fmtNum(h.beta)} />
          <DetailRow label="Dividend yield" value={h.dividend_yield != null ? fmtPct(h.dividend_yield) : null} />
        </div>
        <div className="vt-h-etf-rows">
          <h4 className="vt-h-etf-sub">52-week range</h4>
          {pos != null
            ? <Range label="Low to high" low={fmtMoney(h["52w_low"])} high={fmtMoney(h["52w_high"])} pct={pos * 100} />
            : (
              <>
                <DetailRow label="High" value={fmtMoney(h["52w_high"])} />
                <DetailRow label="Low" value={fmtMoney(h["52w_low"])} />
              </>
            )}
          <DetailRow label="Position" value={pos != null ? `${(pos * 100).toFixed(0)}% of range` : null} />
        </div>
      </div>

      {h.long_business_summary && (
        <>
          <h4 className="vt-h-etf-sub">About</h4>
          <p className="vt-h-body">{h.long_business_summary}</p>
          {h.website && (
            <a className="vt-h-link" href={h.website} target="_blank" rel="noopener noreferrer">
              {h.website}<ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" style={{ flex: "0 0 auto" }} />
            </a>
          )}
        </>
      )}

      {h.fetch_error && <Notice tone="warn" title="Partial data">{tidy(h.fetch_error)}</Notice>}
    </div>
  );
}

function HoldingsExplorer({ holdings }: { holdings: Holding[] }) {
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const toggle = (sym: string) => {
    setExpanded(prev => {
      const next = new Set(prev);
      if (next.has(sym)) next.delete(sym);
      else next.add(sym);
      return next;
    });
  };

  return (
    <Group title="Holdings" meta="Open one for its company detail">
      {holdings.map((h) => {
        const isOpen = expanded.has(h.symbol);
        const Chevron = isOpen ? ChevronUp : ChevronDown;
        return (
          <div key={h.symbol} className="vt-h-etf-item">
            <button type="button" aria-expanded={isOpen} onClick={() => toggle(h.symbol)}>
              <Chevron size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>
                <b>{h.symbol}</b>
                {h.is_spac_heuristic && <span title="The name matches a SPAC pattern. This is a guess from the name only."><Figure tone="warn">Possible SPAC</Figure></span>}
                <small>{h.name || NA}</small>
              </span>
              <span>{(h.weight * 100).toFixed(2)}%<small>weight</small></span>
              <span>{fmtMoney(h.price)}<small>last price</small></span>
            </button>
            {isOpen && <HoldingDetail h={h} />}
          </div>
        );
      })}
    </Group>
  );
}

// Sector breakdown

function SectorBreakdown({ sectors }: { sectors: Record<string, number> }) {
  const entries = Object.entries(sectors).sort((a, b) => b[1] - a[1]);
  if (entries.length === 0) return null;

  return (
    <Group title="Sector breakdown" meta="Sectors as Yahoo Finance groups them">
      {entries.map(([sector, weight]) => (
        <div key={sector} className="vt-h-row">
          <span className="vt-h-k">{sector}</span>
          <span className="vt-h-v">{(weight * 100).toFixed(2)}%</span>
          <Meter pct={weight * 100} />
        </div>
      ))}
    </Group>
  );
}

// The fund itself

function ETFHeader({ info, holdingsCount }: { info: ETFInfo; holdingsCount: number }) {
  const lowCost = info.expense_ratio != null && info.expense_ratio < 0.001;
  return (
    <Group>
      <div className="vt-h-etf-top">
        <h2 className="vt-h-verdict">{info.ticker}</h2>
        <span className="vt-h-verdict">{fmtMoney(info.current_price)}</span>
      </div>
      <div className="vt-h-etf-top">
        <p className="vt-h-note">{info.long_name || NA}</p>
        <p className="vt-h-note">Last price{info.nav_price != null ? `, NAV ${fmtMoney(info.nav_price)}` : ""}</p>
      </div>

      <div className="vt-h-cols" style={{ marginTop: 12 }}>
        <div className="vt-h-etf-rows">
          <Row
            label="Expense ratio"
            value={info.expense_ratio != null
              ? <>{fmtPct(info.expense_ratio, 3)}<Figure tone="quiet">, {(info.expense_ratio * 10000).toFixed(0)} bps{lowCost ? ", low" : ""}</Figure></>
              : NA}
            tone={info.expense_ratio == null ? "quiet" : lowCost ? "good" : undefined}
          />
          <Row label="Yield, last 12 months" value={fmtPct(info.yield)} tone={info.yield == null ? "quiet" : undefined} />
          <DetailRow label="Assets in the fund" value={fmtBigMoney(info.total_assets)} />
          <Row label="Holdings shown" value={holdingsCount} />
          <DetailRow label="Inception" value={dayWords(info.inception_date)} />
        </div>
        <div className="vt-h-etf-rows">
          <Row label="Management" value={managementWords(info.management_style)} />
          <DetailRow label="Tracks" value={tidy(info.tracks_index)} />
          <Row label="Rebalance schedule" value={tidy(info.rebalance_schedule)} />
          {info.category && <Row label="Category" value={info.category} />}
          {info.family && <Row label="Issuer" value={info.family} />}
          {info.legal_type && <Row label="Legal type" value={info.legal_type} />}
        </div>
      </div>

      {info.long_business_summary && (
        <Explain label={`About ${info.ticker}`}><p>{info.long_business_summary}</p></Explain>
      )}
    </Group>
  );
}

// Error panel: says what the symbol is when it is not an ETF

const CLASSIFICATION_LABEL: Record<string, string> = {
  stock: "individual stock",
  reit: "REIT",
  mreit: "mortgage REIT (mREIT)",
  mutual_fund: "mutual fund",
  index: "market index",
  crypto: "cryptocurrency",
  currency: "currency",
  unknown: "not an ETF",
};

function ETFErrorPanel({
  message, classification, suggestedTicker, queriedTicker,
}: {
  message: string;
  classification?: string;
  suggestedTicker?: string;
  queriedTicker?: string;
}) {
  const kind = classification ? CLASSIFICATION_LABEL[classification] : undefined;

  // The Trade page follows the one active symbol (lib/activeTicker), so setting
  // it loads the suggestion here. The old search form this used to fill in is
  // not on that page.
  const trySuggested = () => setActiveTicker(suggestedTicker);

  return (
    <Notice
      tone={kind ? "quiet" : "bad"}
      title={[queriedTicker, kind].filter(Boolean).join(": ") || undefined}
      action={suggestedTicker ? <Button onClick={trySuggested}>Try {suggestedTicker} instead</Button> : undefined}
    >
      {tidy(message)}
    </Notice>
  );
}

// Main

export interface ETFBuilderViewProps {
  /** The shared ticker from the parent analyze page. ETF Builder is now a
   *  result view driven by the parent's search bar — no separate searcher. */
  ticker?: string | null;
}

export default function ETFBuilderView({ ticker }: ETFBuilderViewProps = {}) {
  const { data, isLoading, isError, error, dataUpdatedAt } = useQuery<ETFResult>({
    queryKey: ["/api/etf", ticker],
    queryFn: async () => {
      const r = await apiRequest("GET", `/api/etf/${ticker}`);
      return r.json();
    },
    enabled: !!ticker,
    retry: retryTransient, // deploy/restart blips retry; real errors don't
    retryDelay: transientRetryDelay,
    staleTime: 5 * 60 * 1000, // 5 min — backend already caches 15 min
    ...ON_FOCUS, // 2026-11-11: re-read on returning to the tab (the Trade page keeps this panel mounted)
  });

  const holdings = data?.holdings || [];
  const sortedHoldings = useMemo(
    () => [...holdings].sort((a, b) => (b.weight || 0) - (a.weight || 0)),
    [holdings]
  );

  return (
    <div className="vt-h-etf" data-testid="section-etf-builder">
      {/* Empty state: no ticker entered yet. The parent analyze page hosts
          the search bar and chip-row, so this only says what the panel does. */}
      {!ticker && (
        <Notice title="ETF builder">
          <p>
            Enter an ETF symbol above, such as SPY, QQQ, VOO or ARKK. You get its holdings, weights,
            sector mix and expense ratio, each holding's return over 6 periods, the biggest contributors
            and drags, and a calculator for how many shares of each holding match the ETF for a given dollar amount.
          </p>
          <p style={{ marginTop: 6 }}>
            ETFs only, not individual stocks or REITs. For ETFs that hold stocks you also get company detail
            on the holdings: industry, listing date, market cap, valuation and business summary.
          </p>
        </Notice>
      )}

      {isLoading && (
        <Notice title="Loading holdings, returns and position detail">
          The first load can take 10 to 30 seconds for a large fund.
        </Notice>
      )}

      {/* When the ticker isn't an ETF, the backend says what it is (REIT,
          stock, index and so on) and may suggest an ETF. */}
      {((isError && !data) || data?.error) && !isLoading && (
        <ETFErrorPanel
          message={data?.error || extractErrorMessage(error, "The ETF could not be loaded. Check that the symbol is an ETF, such as SPY, and try again.")}
          classification={data?.error_classification}
          suggestedTicker={data?.suggested_ticker}
          queriedTicker={data?.queried_ticker || ticker || undefined}
        />
      )}

      {data && !data.error && data.info && (
        <>
          {isError && <Notice tone="warn">{staleLine(dataUpdatedAt)}</Notice>}
          <ETFHeader info={data.info} holdingsCount={data.holdings_returned || 0} />

          {/* Shown only for a really partial list (under 90% coverage). With
              NASDAQ holdings working the full fund is usual, so this is rare. */}
          {sortedHoldings.length === 0 && (
            <Notice tone="warn" title="The holdings didn't load">
              We have no holdings list for this fund right now, so its returns table and the calculator are left out. Try again later.
            </Notice>
          )}
          {sortedHoldings.length > 0 && data.holdings_truncated && (data.holdings_coverage || 0) < 0.9 && (
            <Notice tone="warn" title="Partial coverage">
              Showing {data.holdings_returned} positions ({((data.holdings_coverage || 0) * 100).toFixed(1)}% of fund weight).
              The full holdings list wasn't available for this fund. For complete data, check{" "}
              {data.info.family ? `${data.info.family}'s` : "the issuer's"} site.
            </Notice>
          )}

          {sortedHoldings.length > 0 && <PerformanceTable
            holdings={sortedHoldings}
            etfPerf={data.etf_performance}
            ticker={data.info.ticker}
          />}

          {sortedHoldings.length > 0 && <InvestmentCalculator
            holdings={sortedHoldings}
            etfPrice={data.info.current_price}
            etfTicker={data.info.ticker}
          />}

          {data.sector_weights && Object.keys(data.sector_weights).length > 0 && (
            <SectorBreakdown sectors={data.sector_weights} />
          )}

          {sortedHoldings.length > 0 && <HoldingsExplorer holdings={sortedHoldings} />}

          <Group title="Sources" meta={data.as_of ? `Generated ${new Date(data.as_of).toLocaleString()}` : undefined}>
            <p className="vt-h-note">{etfSourceLine(data.holdings_source)}</p>
          </Group>

          <p className="vt-h-legal">
            For educational purposes only. Not financial advice. Always read the prospectus before investing.
          </p>
        </>
      )}
    </div>
  );
}
