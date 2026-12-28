// AppStoreRankingsView — Apple App Store rank + review-velocity watchlist
// (#/data/appstore-rankings). server/appStoreRankings.ts (GATE 1 DATA
// shipped v1.0.568) has archived this daily since 2026-08-01 with zero
// client view until now — this closes that gap, matching the
// crop-conditions/attention precedent (RAW display, .vt-filings-* shell,
// no new CSS). SOBER PRIOR from the module's own header: this is the most
// arbitraged alt-data category on the street — the point of showing it is
// the archive itself, not a claimed edge. GATE 1 (DATA) only, no signal.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Smartphone } from "lucide-react";
import { SAVED_ROWS_LINE } from "@/lib/dataPageWords";
import HistoryChart, { HistorySection, useTrend } from "@/components/HistoryChart";
import { rankedShareSeries, ratingCountSeries, type AppStoreTrendDay } from "@/lib/historySeries";
import { FeedBody, useFeed } from "@/lib/feed";
import { buildAppStoreRows, fmtRank, unreadChartLine, type AppStoreRecord } from "@/lib/appStoreRows";

interface Payload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  /** the source did not answer after a restart: these are saved rows, and the time is not a reading */
  from_saved?: boolean;
  count: number;
  note?: string;
  records: AppStoreRecord[];
}

const fmtCount = (n: number | null) => (n == null ? "—" : n.toLocaleString());
const fmtRating = (n: number | null) => (n == null ? "—" : n.toFixed(1));

// Compact count for the chart labels (161.0M); the table keeps full figures.
const fmtCompact = (n: number): string => {
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toFixed(0);
};

export default function AppStoreRankingsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<Payload>("/api/data/appstore-rankings");
  const data = feed.data;

  const rows = useMemo(() => buildAppStoreRows(data?.records ?? []), [data]);
  // The archive's daily history (2026-11-20, UI coverage batch C).
  const hist = useTrend<AppStoreTrendDay>("/api/data/appstore-rankings/history");
  const lastDay = hist.trend?.length ? hist.trend[hist.trend.length - 1] : null;

  return (
    <div className="vt-filings-page" role="region" aria-label="App Store rank + review watchlist">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Smartphone size={16} />
        <div>
          <h1 className="vt-filings-title">App Store rankings for well-known consumer apps</h1>
          <div className="vt-filings-sub">
            Daily US chart position and star rating for the apps of 16 listed companies.
            {data?.from_saved ? ` ${SAVED_ROWS_LINE}` : data?.time ? ` Updated ${new Date(data.time).toLocaleString()}.` : ""}{" "}
            <a href="https://rss.marketingtools.apple.com" target="_blank" rel="noreferrer">Source: Apple <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">This shows the reported positions and ratings. It is not a forecast.</div>
          {rows.length === 0 && <div className="vt-filings-state">Today's charts haven't arrived yet.</div>}
          <HistorySection heading="All tracked apps, day by day (up to 30 days we have saved)" state={hist.state} retry={hist.retry} reason={hist.reason}>
            <HistoryChart unit="day" title="Chart slots with a watchlist app ranked"
              points={rankedShareSeries(hist.trend ?? [])}
              format={(v) => `${v.toFixed(0)}%`}
              footnote={lastDay && lastDay.total_slots
                ? `On the newest day, ${lastDay.ranked_slots} of ${lastDay.total_slots} slots had one of our apps in the top 100. A slot is one app on one chart in one country (US, UK or Canada). The share uses only the slots read that day.`
                : "A slot is one app on one chart in one country (US, UK or Canada). The share uses only the slots read that day."} />
            <HistoryChart unit="day" title="Total US rating count, all watchlist apps"
              points={ratingCountSeries(hist.trend ?? [])}
              format={fmtCompact}
              footnote="A running total that Apple reports, so it mostly rises. A day with any app's count missing is left as a gap." />
          </HistorySection>
          {rows.length > 0 && (<>
          <div className="vt-filings-sub vt-shortvol-topheader">
            Sorted by each app's best US position, on either the free or the top grossing chart.
            "Outside top 100" means the app was not on that day's chart. {unreadChartLine(rows)} Android apps are not included.
          </div>
          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>App</th>
                  <th className="num">Top Free (US)</th>
                  <th className="num">Top Grossing (US)</th>
                  <th className="num">Rating</th>
                  <th className="num">Ratings</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.ticker}>
                    <td data-l="Ticker"><span className="vt-filings-ticker">{row.ticker}</span></td>
                    <td data-l="App">{row.company}</td>
                    <td data-l="Top Free (US)" className="num">{fmtRank(row.usFree)}</td>
                    <td data-l="Top Grossing (US)" className="num">{fmtRank(row.usGrossing)}</td>
                    <td data-l="Rating" className="num">{fmtRating(row.avgRating)}</td>
                    <td data-l="Ratings" className="num">{fmtCount(row.ratingCount)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          </>)}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
