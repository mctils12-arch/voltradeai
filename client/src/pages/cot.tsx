// CotView — the full CFTC Commitments of Traders (disaggregated) view
// (#/data/cot). Same shape as AttentionView/ShortVolView: market-wide
// trend + a market search (no curated ticker seed here, so search-then-
// pick replaces the exact ticker lookup) + today's ranked table. Reuses
// the same generic .vt-filings-*/.vt-shortvol-* CSS — no new styles.
//
// Data: /api/data/cot (latest cached week's full market list) +
// /api/data/cot/history (market-wide trend, market search, or one
// market's multi-week series). Weekly positions as the
// CFTC reports them; the page claims nothing from them.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, Scale, Search } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { marketMatchesLine } from "@/lib/dataPageWords";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { dayWords } from "@/lib/dayWords";
import { asLookup, readKept, writeKept } from "@/lib/keptInSession";

/** the search made here and the market opened from it, kept for this browser tab */
const KEPT = "vt-lookup-cot";
interface Picked { code: string; market: string }
function asSearch(v: unknown): { asked: string; picked: Picked | null } | null {
  const o = (v ?? {}) as { asked?: unknown; picked?: { code?: unknown; market?: unknown } | null };
  const asked = asLookup(o.asked);
  if (!asked) return null;
  const code = asLookup(o.picked?.code), market = asLookup(o.picked?.market);
  return { asked, picked: code && market ? { code, market } : null };
}

interface MarketRow {
  code: string;
  market: string;
  commodity: string | null;
  open_interest: number | null;
  m_money_long: number | null;
  m_money_short: number | null;
}
interface Today { report_date: string; count: number; markets?: MarketRow[]; warming_up?: boolean; }
interface TrendPoint { report_date: string; markets: number; total_open_interest: number; }
interface MarketMatch { code: string; market: string; commodity: string | null; report_date: string; open_interest: number | null; }
interface MarketPoint { report_date: string; open_interest: number | null; m_money_long: number | null; m_money_short: number | null; m_money_net: number | null; m_money_net_pct_oi: number | null; }

const fmt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString());
const pct = (n: number | null | undefined) => (n == null ? "—" : `${(n * 100).toFixed(1)}%`);

/** Minimal inline sparkline — mirrors attention.tsx's, no charting dependency. */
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

/** Floor open interest before ranking by |managed-money net % of OI| —
 *  same reasoning as shortvol's FLOOR_TOTAL_VOL: a tiny illiquid market
 *  can show a huge ratio on noise alone. */
const OI_FLOOR = 1000;
const TOP_CAP = 30;

export default function CotView({ onBack }: { onBack: () => void }) {
  const live = useFeed<Today>("/api/data/cot");
  const hist = useFeed<{ trend?: TrendPoint[] }>("/api/data/cot/history?weeks=52");
  const today = live.warming ? null : live.data;
  const trend = useMemo(() => hist.data?.trend ?? [], [hist.data]);
  const [kept] = useState(() => readKept(KEPT, asSearch));
  const [query, setQuery] = useState(kept?.asked ?? "");
  const [asked, setAsked] = useState<string | null>(kept?.asked ?? null);
  const found = useFeed<{ matches?: MarketMatch[] }>(asked ? `/api/data/cot/history?q=${encodeURIComponent(asked)}` : null);
  const matches = asked && found.data ? found.data.matches ?? [] : null;
  const [picked, setPicked] = useState<Picked | null>(kept?.picked ?? null);
  useEffect(() => { writeKept(KEPT, asked ? { asked, picked } : null); }, [asked, picked]);
  const pressed = useRef(false);
  const detail = useFeed<{ series?: MarketPoint[] }>(picked ? `/api/data/cot/history?code=${encodeURIComponent(picked.code)}&weeks=104` : null);
  const series = detail.data?.series ?? [];
  const detailRef = useRef<HTMLDivElement>(null);

  const search = (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = query.trim();
    if (!q) return;
    setPicked(null);
    if (q === asked) found.retry(); else setAsked(q);
  };

  // a picked market opens under the search box: bring it into view, again once its rows are in
  useEffect(() => { if (picked && pressed.current) scrollToDetails(detailRef.current, "start"); }, [picked, detail.data]);

  const trendVals = useMemo(() => trend.map((t) => t.total_open_interest), [trend]);
  const ranked = useMemo(() => {
    return (today?.markets ?? [])
      .map((m) => {
        const net = (m.m_money_long != null && m.m_money_short != null) ? m.m_money_long - m.m_money_short : null;
        const netPctOi = (net != null && m.open_interest) ? net / m.open_interest : null;
        return { ...m, net, netPctOi };
      })
      .filter((m) => (m.open_interest ?? 0) >= OI_FLOOR && m.netPctOi != null)
      .sort((a, b) => Math.abs(b.netPctOi!) - Math.abs(a.netPctOi!))
      .slice(0, TOP_CAP);
  }, [today]);

  return (
    <div className="vt-filings-page" role="region" aria-label="CFTC Commitments of Traders (disaggregated)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Scale size={16} />
        <div>
          <h1 className="vt-filings-title">Futures positions by trader type (CFTC)</h1>
          <div className="vt-filings-sub">
            Who holds futures contracts, from the CFTC's weekly Commitments of Traders report.
            {today ? ` ${today.count} markets, positions as of ${dayWords(today.report_date)}.` : ""}{" "}
            <a href="https://publicreporting.cftc.gov/" target="_blank" rel="noreferrer">Source: CFTC Public Reporting <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            The CFTC counts positions each Tuesday and usually publishes them that Friday, so the figures are at least
            three days old. This report covers physical commodities only, such as grain, oil and metals. Futures on stock
            indexes, interest rates and currencies are in <a href="#/data/tff">another CFTC report</a>. The figures cover
            futures only, not options. Managed money means hedge funds and similar traders. This
            shows the reported positions. It is not a forecast.
          </div>
          <div className="vt-shortvol-snapshot">
            <div className="vt-shortvol-statblock">
              <div className="vt-shortvol-statlabel">Contracts open in all physical commodity markets, latest week we have saved</div>
              <div className="vt-shortvol-statval">{fmt(trend[trend.length - 1]?.total_open_interest ?? null)}</div>
            </div>
            <div className="vt-shortvol-trendblock">
              <div className="vt-shortvol-statlabel">Weekly total{trend.length ? `, last ${trend.length} reports` : ""}</div>
              <FeedBody feed={hist}>
                <Sparkline points={trendVals} />
                <div className="vt-shortvol-trendnote">
                  {trend.length ? "One point for each weekly report we have saved." : "We have only just started saving this. Check back in a few weeks."}
                </div>
              </FeedBody>
            </div>
          </div>

          <form className="vt-filings-filters" onSubmit={search}>
            <input
              type="search"
              className="vt-earnings-search"
              placeholder="Search a market, for example crude oil or gold"
              aria-label="Search CFTC markets by name or contract code"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button type="submit" className="vt-filings-filter" disabled={found.loading || !query.trim()}>
              <Search size={13} /> {found.loading ? "Searching…" : "Search"}
            </button>
            {matches && (
              <span className="vt-filings-count">
                {marketMatchesLine(matches.length)}
              </span>
            )}
            <p className="sr-only" role="status">
              {picked && detail.data ? `${picked.market}: ${series.length} saved week${series.length === 1 ? "" : "s"}` : matches ? marketMatchesLine(matches.length) : ""}
            </p>
          </form>

          {asked && !found.data && <FeedBody feed={found}>{null}</FeedBody>}
          {matches && matches.length === 0 && (
            <div className="vt-filings-state">No market matched. The CFTC's names are short, for example "WTI-PHYSICAL", so try a shorter word.</div>
          )}

          {matches && matches.length > 0 && !picked && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr><th>Market</th><th>Commodity</th><th className="num">Open contracts</th><th aria-label="Select" /></tr>
                </thead>
                <tbody>
                  {matches.map((m) => (
                    <tr key={m.code}>
                      <td data-l="Market">{m.market}</td>
                      <td data-l="Commodity">{m.commodity || "—"}</td>
                      <td data-l="Open contracts" className="num">{fmt(m.open_interest)}</td>
                      <td><button className="vt-filings-filter" onClick={() => { pressed.current = true; setPicked({ code: m.code, market: m.market }); }}>View →</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {picked && (
            <div className="vt-shortvol-symwrap" ref={detailRef}>
              <div className="vt-filings-sub">{picked.market}: managed money's net position as a share of all open contracts</div>
              <FeedBody feed={detail}>
              {series.length === 0 ? (
                <div className="vt-filings-state">We have no saved weeks for this market yet.</div>
              ) : (
                <>
                  <Sparkline points={series.map((p) => p.m_money_net_pct_oi)} width={320} height={48} />
                  <div className="vt-filings-tablewrap">
                    <table className="vt-filings-table">
                      <thead>
                        <tr><th>Report date</th><th className="num">Open contracts</th><th className="num">Bets on a rise</th><th className="num">Bets on a fall</th><th className="num">Net position</th><th className="num">Net share</th></tr>
                      </thead>
                      <tbody>
                        {[...series].reverse().map((p) => (
                          <tr key={p.report_date}>
                            <td data-l="Report date">{dayWords(p.report_date)}</td>
                            <td data-l="Open contracts" className="num">{fmt(p.open_interest)}</td>
                            <td data-l="Bets on a rise" className="num">{fmt(p.m_money_long)}</td>
                            <td data-l="Bets on a fall" className="num">{fmt(p.m_money_short)}</td>
                            <td data-l="Net position" className="num">{fmt(p.m_money_net)}</td>
                            <td data-l="Net share" className="num">{pct(p.m_money_net_pct_oi)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
              </FeedBody>
              <button className="vt-filings-filter" onClick={() => { setPicked(null); setAsked(null); setQuery(""); }}>← New search</button>
            </div>
          )}

          <div className="vt-filings-sub vt-shortvol-topheader">
            Markets where managed money leans most to one side{today ? `, ${dayWords(today.report_date)}` : ""}. Net share is their bets
            on a rise minus their bets on a fall, as a share of all open contracts. Markets with fewer than{" "}
            {OI_FLOOR.toLocaleString()} open contracts are left out.
          </div>
          <FeedBody feed={live}>
          {today && ranked.length === 0 && <div className="vt-filings-state">No market had enough open contracts this week.</div>}
          {today && ranked.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr><th>Market</th><th>Commodity</th><th className="num">Open contracts</th><th className="num">Net position</th><th className="num">Net share</th></tr>
                </thead>
                <tbody>
                  {ranked.map((r) => (
                    <tr key={r.code}>
                      <td data-l="Market"><span className="vt-filings-ticker">{r.market}</span></td>
                      <td data-l="Commodity">{r.commodity || "—"}</td>
                      <td data-l="Open contracts" className="num">{fmt(r.open_interest)}</td>
                      <td data-l="Net position" className="num">{fmt(r.net)}</td>
                      <td data-l="Net share" className="num">{pct(r.netPctOi)}</td>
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
