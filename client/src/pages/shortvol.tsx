// Short-sale volume (#/data/short-volume): FINRA's daily files. The newest day
// and the market-wide record load on their own, each with its own failure line,
// and one ticker's history on request. Volume marked short, not short interest.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { ArrowLeft, ExternalLink, TrendingUp, Search } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { historyCount, noHistoryLine } from "@/lib/shortVolumeWords";
import { dayWords } from "@/lib/dayWords";
import { pressRow } from "@/lib/pressRow";
import { asLookup, readKept, writeKept } from "@/lib/keptInSession";

/** the ticker looked up here, kept for this browser tab */
const KEPT = "vt-lookup-short-volume";

interface TopRatioRow { symbol: string; short_ratio: number; total_vol: number; market: string; }
interface Summary {
  date: string; symbols: number; agg_short_ratio: number | null;
  top_ratio: TopRatioRow[]; floor_total_vol: number; top_cap: number;
}
interface TrendPoint { date: string; symbols: number; agg_short_ratio: number | null; }
interface SymbolPoint { date: string; short_vol: number; total_vol: number; short_ratio: number | null; market: string; }

const pct = (r: number | null) => (r == null ? "—" : `${(r * 100).toFixed(1)}%`);

/** A small trend line. Days without a figure are skipped, not drawn as zero. */
function Sparkline({ points, width = 240, height = 40 }: { points: Array<number | null>; width?: number; height?: number }) {
  const vals = points.map((v, i) => (v == null ? null : { i, v })).filter((p): p is { i: number; v: number } => p != null);
  if (vals.length < 2) return <div className="vt-shortvol-spark-empty">Two days are needed to draw a line.</div>;
  const lo = Math.min(...vals.map((p) => p.v));
  const hi = Math.max(...vals.map((p) => p.v));
  const span = hi - lo || 1;
  const x = (i: number) => (i / (points.length - 1)) * (width - 4) + 2;
  const y = (v: number) => height - 2 - ((v - lo) / span) * (height - 4);
  const d = vals.map((p, k) => `${k === 0 ? "M" : "L"}${x(p.i).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
  return (
    <svg className="vt-shortvol-spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label={`trend from ${pct(vals[0].v)} to ${pct(vals[vals.length - 1].v)}`}>
      <path d={d} fill="none" stroke="var(--accent-bright)" strokeWidth={1.6} />
    </svg>
  );
}

export default function ShortVolView({ onBack }: { onBack: () => void }) {
  const dayFeed = useFeed<{ warming_up?: boolean; summary?: Summary }>("/api/data/short-volume");
  const trendFeed = useFeed<{ trend?: TrendPoint[] }>("/api/data/short-volume/history?days=60");
  const today = dayFeed.data?.summary ?? null;
  const trend = trendFeed.data?.trend ?? [];
  const [symbol, setSymbol] = useState<string | null>(() => readKept(KEPT, asLookup));
  const [query, setQuery] = useState(symbol ?? "");
  const historyFeed = useFeed<{ series?: SymbolPoint[]; days_on_file?: number }>(
    symbol ? `/api/data/short-volume/history?symbol=${encodeURIComponent(symbol)}&days=90` : null,
  );
  const series = historyFeed.data?.series ?? [];

  // The history opens above the list, a screen or more from the row that was
  // pressed, so it is brought into view when it is asked for.
  // One that was there when the page opened stays where it is.
  const historyRef = useRef<HTMLDivElement>(null);
  const pressed = useRef(false);
  const openHistory = (raw: string) => {
    const sym = raw.trim().toUpperCase();
    if (!sym) return;
    pressed.current = true;
    writeKept(KEPT, sym);
    if (sym === symbol) { historyFeed.retry(); scrollToDetails(historyRef.current); }
    setSymbol(sym);
    setQuery(sym);
  };
  useEffect(() => { if (symbol && pressed.current) scrollToDetails(historyRef.current); }, [symbol]);
  const lookupSymbol = (e: FormEvent) => { e.preventDefault(); openHistory(query); };

  const trendVals = useMemo(() => trend.map((t) => t.agg_short_ratio), [trend]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Short-sale volume (FINRA Reg SHO)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingUp size={16} />
        <div>
          <h1 className="vt-filings-title">Short-sale volume (FINRA)</h1>
          <div className="vt-filings-sub">
            The share of each day's volume that was sold short. This is not short interest.{" "}
            {today ? `${today.symbols.toLocaleString()} stocks and funds on ${dayWords(today.date)}. ` : ""}
            <a href="https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files" target="_blank" rel="noreferrer">FINRA Reg SHO <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            These are trades reported to FINRA, not all trades on the exchanges. Market makers sell short as part of their
            daily work, so half or more is common. Short interest, the number of shares still owed, is a different figure.
            This shows the reported numbers. It is not a forecast. We tested whether a high short share predicts returns.
            The result did not hold up (August 2026).
          </div>
          <div className="vt-shortvol-snapshot">
            <div className="vt-shortvol-statblock">
              <div className="vt-shortvol-statlabel">{today ? `all trades reported to FINRA, ${dayWords(today.date)}` : "all trades reported to FINRA, newest day"}</div>
              <div className="vt-shortvol-statval">{today ? pct(today.agg_short_ratio) : "—"}</div>
            </div>
            <div className="vt-shortvol-trendblock">
              <FeedBody feed={trendFeed}>
                <div className="vt-shortvol-statlabel">all trades reported to FINRA, {trend.length} day{trend.length === 1 ? "" : "s"} on record</div>
                <Sparkline points={trendVals} />
                <div className="vt-shortvol-trendnote">
                  {trend.length > 0 ? `From ${dayWords(trend[0].date)} to ${dayWords(trend[trend.length - 1].date)}. One point is added each trading day.` : "The record starts with the next trading day."}
                </div>
              </FeedBody>
            </div>
          </div>

          <form className="vt-filings-filters" onSubmit={lookupSymbol}>
            <input
              type="search"
              className="vt-earnings-search"
              placeholder="Look up a ticker"
              aria-label="Look up a ticker's short-volume history"
              value={query}
              onChange={(e) => { setQuery(e.target.value); if (!e.target.value) writeKept(KEPT, null); }}
            />
            <button type="submit" className="vt-filings-filter" disabled={(historyFeed.loading && !!symbol) || !query.trim()}>
              <Search size={13} /> {historyFeed.loading && symbol ? "Searching…" : "Search"}
            </button>
            {symbol && historyFeed.data && (
              <span className="vt-filings-count">
                {historyCount(series.length, symbol)}
              </span>
            )}
            <p className="sr-only" role="status">{symbol && historyFeed.data ? historyCount(series.length, symbol) : ""}</p>
          </form>

          {symbol && (
            <div className="vt-shortvol-symwrap" ref={historyRef} data-vt-shortvol-history={symbol}>
              <FeedBody feed={historyFeed}>
              {series.length === 0 ? (
                <div className="vt-filings-state">{noHistoryLine(symbol, historyFeed.data?.days_on_file)}</div>
              ) : (
                <>
                  <Sparkline points={series.map((p) => p.short_ratio)} width={320} height={48} />
                  <div className="vt-filings-tablewrap">
                    <table className="vt-filings-table">
                      <thead>
                        <tr><th>Date</th><th className="num">Sold short</th><th className="num">Total volume</th><th>Reported to</th></tr>
                      </thead>
                      <tbody>
                        {[...series].reverse().map((p) => (
                          <tr key={p.date}>
                            <td data-l="Date">{dayWords(p.date)}</td>
                            <td data-l="Sold short" className="num">{pct(p.short_ratio)}</td>
                            <td data-l="Total volume" className="num">{p.total_vol.toLocaleString()}</td>
                            <td data-l="Reported to">{p.market || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
              </FeedBody>
            </div>
          )}

          <FeedBody feed={dayFeed}>
          {today && (
            <div className="vt-filings-sub vt-shortvol-topheader">
              The highest short shares on {dayWords(today.date)}, among stocks and funds with at least {today.floor_total_vol.toLocaleString()} shares
              reported. Up to {today.top_cap} are listed. Choose a row to see its history.
            </div>
          )}
          {!today && <div className="vt-filings-state">No day is on file yet.</div>}
          {today && today.top_ratio.length === 0 && <div className="vt-filings-state">No stock reached the minimum volume on {dayWords(today.date)}.</div>}
          {today && today.top_ratio.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr><th>Ticker</th><th className="num">Sold short</th><th className="num">Total volume</th><th>Reported to</th></tr>
                </thead>
                <tbody>
                  {today.top_ratio.map((r) => (
                    <tr key={r.symbol} {...pressRow(() => openHistory(r.symbol))} style={{ cursor: "pointer" }} aria-selected={r.symbol === symbol}>
                      <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
                      <td data-l="Sold short" className="num">{pct(r.short_ratio)}</td>
                      <td data-l="Total volume" className="num">{r.total_vol.toLocaleString()}</td>
                      <td data-l="Reported to">{r.market}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          </FeedBody>
          <div className="vt-filings-sub vt-streams-foot">Source: FINRA Reg SHO daily short sale volume. The letters under "Reported to" are FINRA's codes: B and Q for Nasdaq, N for the NYSE.</div>
      </div>
    </div>
  );
}
