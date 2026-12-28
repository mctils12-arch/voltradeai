// AttentionView — the full Wikipedia pageviews attention view
// (#/data/attention). Same shape as ShortVolView (shortvol.tsx): market-
// wide trend + per-ticker archive lookup + today's ranked table. Reuses
// the same generic .vt-filings-*/.vt-shortvol-* CSS — no new styles needed.
//
// Data: /api/data/attention (today's live ranked seed panel, computed at
// poll time) + /api/data/attention/history (market-wide seed-total trend,
// and on demand a single ticker's view series from the day archive). RAW
// view counts only: the interpreted reading (spikes, and what followed them)
// is #/data/wiki-attention-signal. What the page says about testing follows
// datacore/signal_ladder.json's wikimedia_pageviews_attention entry: the
// volume finding passed its test (gate 2), both trading rules built on it
// failed theirs (gate 3).
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, Eye, Search } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { completeDayTotal, throughCompleteDay } from "@/lib/dataPageWords";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { dayWords } from "@/lib/dayWords";
import { asLookup, readKept, writeKept } from "@/lib/keptInSession";

/** the ticker looked up here, kept for this browser tab */
const KEPT = "vt-lookup-attention";

interface TickerRow { ticker: string; article: string; views: number; }
interface Today { date: string; symbols?: number; count?: number; seed_size?: number; tickers?: TickerRow[]; warming_up?: boolean; }
interface TrendPoint { date: string; tickers: number; total_views: number; }
interface TickerPoint { date: string; views: number; }

const fmt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString());

/** Minimal inline sparkline — mirrors shortvol.tsx's, no charting dependency. */
function Sparkline({ points, width = 240, height = 40 }: { points: Array<number | null>; width?: number; height?: number }) {
  const vals = points.map((v, i) => (v == null ? null : { i, v })).filter((p): p is { i: number; v: number } => p != null);
  if (vals.length < 2) return <div className="vt-shortvol-spark-empty">Not enough history yet</div>;
  const lo = Math.min(...vals.map((p) => p.v));
  const hi = Math.max(...vals.map((p) => p.v));
  const span = hi - lo || 1;
  const x = (i: number) => (i / (points.length - 1)) * (width - 4) + 2;
  const y = (v: number) => height - 2 - ((v - lo) / span) * (height - 4);
  const d = vals.map((p, k) => `${k === 0 ? "M" : "L"}${x(p.i).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
  return (
    <svg className="vt-shortvol-spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label={`trend from ${fmt(vals[0].v)} to ${fmt(vals[vals.length - 1].v)}`}>
      <path d={d} fill="none" stroke="var(--accent-bright)" strokeWidth={1.6} />
    </svg>
  );
}

export default function AttentionView({ onBack }: { onBack: () => void }) {
  const live = useFeed<Today>("/api/data/attention");
  const hist = useFeed<{ today?: Today | null; trend?: TrendPoint[] }>("/api/data/attention/history?days=60");
  const today = live.warming ? null : live.data;
  // the newest day in the archive is still filling up; the server names the last whole one
  const completeDay = today?.date ?? hist.data?.today?.date ?? null;
  const trend = useMemo(() => throughCompleteDay(hist.data?.trend ?? [], completeDay), [hist.data, completeDay]);
  const [asked, setAsked] = useState<string | null>(() => readKept(KEPT, asLookup));
  const [query, setQuery] = useState(asked ?? "");
  const pressed = useRef(false);
  const lookup = useFeed<{ article?: string | null; series?: TickerPoint[] }>(
    asked ? `/api/data/attention/history?ticker=${encodeURIComponent(asked)}&days=90` : null,
  );
  const series = lookup.data?.series ?? [];
  const article = lookup.data?.article ?? null;
  const resultRef = useRef<HTMLDivElement>(null);

  const lookupTicker = (e?: React.FormEvent) => {
    e?.preventDefault();
    const t = query.trim().toUpperCase();
    if (!t) return;
    pressed.current = true;
    writeKept(KEPT, t);
    if (t === asked) lookup.retry(); else setAsked(t);
  };

  // the answer opens under the search box, below the fold on a phone; one that was there when the page opened stays put
  useEffect(() => { if (pressed.current && asked && lookup.data) scrollToDetails(resultRef.current, "nearest"); }, [asked, lookup.data]);

  const trendVals = useMemo(() => trend.map((t) => t.total_views), [trend]);
  const ranked = useMemo(() => [...(today?.tickers ?? [])].sort((a, b) => b.views - a.views), [today]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Attention proxy (Wikipedia pageviews)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Eye size={16} />
        <div>
          <h1 className="vt-filings-title">Company attention on Wikipedia</h1>
          <div className="vt-filings-sub">
            How many people read each company's Wikipedia article each day.
            {today ? ` ${today.count ?? ranked.length} of ${today.seed_size ?? ranked.length} companies reported on ${dayWords(today.date)}.` : ""}{" "}
            <a href="https://pageviews.wmcloud.org/" target="_blank" rel="noreferrer">Source: Wikimedia page views <ExternalLink size={11} /></a>
          </div>
        </div>
      </div>

        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            These are plain view counts. In our test, a jump in views for small and mid-size companies was followed by
            higher trading volume over the next one to five days, even after we left out days with company filings. It said
            nothing about where the price went, and both trading rules we tried on it failed. See{" "}
            <a href="#/data/wiki-attention-signal">which companies are jumping now and the test results</a>.
          </div>
          <div className="vt-shortvol-snapshot">
            <div className="vt-shortvol-statblock">
              <div className="vt-shortvol-statlabel">Views of all tracked companies, latest complete day{completeDay ? ` (${dayWords(completeDay)})` : ""}</div>
              <div className="vt-shortvol-statval">{fmt(completeDayTotal(trend, completeDay))}</div>
            </div>
            <div className="vt-shortvol-trendblock">
              <div className="vt-shortvol-statlabel">Daily total{trend.length ? `, last ${trend.length} days` : ""}</div>
              <FeedBody feed={hist}>
                <Sparkline points={trendVals} />
                <div className="vt-shortvol-trendnote">
                  {trend.length ? "One point for each day we have saved." : "We have only just started saving this. Check back in a few days."}
                </div>
              </FeedBody>
            </div>
          </div>

          <form className="vt-filings-filters" onSubmit={lookupTicker}>
            <input
              type="search"
              className="vt-earnings-search"
              placeholder="Look up a ticker, for example GME"
              aria-label="Look up a ticker's pageview history"
              value={query}
              onChange={(e) => { setQuery(e.target.value); if (!e.target.value) writeKept(KEPT, null); }}
            />
            <button type="submit" className="vt-filings-filter" disabled={lookup.loading || !query.trim()}>
              <Search size={13} /> {lookup.loading ? "Searching…" : "Search"}
            </button>
            {asked && lookup.data && (
              <span className="vt-filings-count">
                {series.length} day{series.length === 1 ? "" : "s"} for {asked}
                {article ? ` (${article})` : ""}
              </span>
            )}
            <p className="sr-only" role="status">{asked && lookup.data ? `${series.length} day${series.length === 1 ? "" : "s"} for ${asked}` : ""}</p>
          </form>

          {asked && (
            <div className="vt-shortvol-symwrap" ref={resultRef}>
              <FeedBody feed={lookup}>
              {series.length === 0 ? (
                <div className="vt-filings-state">
                  {article
                    ? `We have no view counts saved for ${asked} yet.`
                    : `We don't track ${asked}. The companies we follow are in the list below.`}
                </div>
              ) : (
                <>
                  <Sparkline points={series.map((p) => p.views)} width={320} height={48} />
                  <div className="vt-filings-tablewrap">
                    <table className="vt-filings-table">
                      <thead>
                        <tr><th>Date</th><th className="num">Views</th></tr>
                      </thead>
                      <tbody>
                        {[...series].reverse().map((p) => (
                          <tr key={p.date}>
                            <td data-l="Date">{dayWords(p.date)}</td>
                            <td data-l="Views" className="num">{fmt(p.views)}</td>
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

          <div className="vt-filings-sub vt-shortvol-topheader">
            Most read first{today ? `, ${dayWords(today.date)}` : ""}. This is a short list we chose, not the whole market.
          </div>
          <FeedBody feed={live}>
          {today && ranked.length === 0 && <div className="vt-filings-state">No view counts have come in for this day yet.</div>}
          {today && ranked.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr><th>Ticker</th><th>Article</th><th className="num">Views</th></tr>
                </thead>
                <tbody>
                  {ranked.map((r) => (
                    <tr key={r.ticker}>
                      <td data-l="Ticker"><span className="vt-filings-ticker">{r.ticker}</span></td>
                      <td data-l="Article">{r.article}</td>
                      <td data-l="Views" className="num">{fmt(r.views)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          </FeedBody>
        </div>
    </div>
  );
}
