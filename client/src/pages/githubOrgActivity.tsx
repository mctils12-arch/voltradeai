// GithubOrgActivityView — GitHub org engineering-momentum watchlist
// (#/data/github-activity). server/githubOrgActivity.ts (GATE 1 DATA
// shipped v1.0.??? — see the module header) has archived this weekly
// since 2026-08-02 with zero client view until now — this closes that
// gap, the near-mechanical repeat of the App Store rankings precedent
// (#697, 2026-08-05) queued at the end of that session's own log.
// RAW display only (kind:"raw" per datacore/README.md), no signal
// claim — GATE 2 (velocity deltas vs forward returns) is unstarted per
// the module's own header and datacore/signal_ladder.json.
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, GitBranch } from "lucide-react";
import HistoryChart, { HistorySection, useTrend } from "@/components/HistoryChart";
import { githubSeries, weeksWithDifferentCoverage, type GithubTrendWeek } from "@/lib/historySeries";
import { FeedBody, useFeed } from "@/lib/feed";

interface GithubActivityRecord {
  t: "org_week";
  key: string;
  ticker: string;
  org: string;
  weekStart: string;
  weekEnd: string;
  mergedPRs: number | null;
  commits: number | null;
  uniqueActorsSample: number | null;
  actorSampleCapped: boolean;
  rt: string;
}

interface Payload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  count: number;
  note?: string;
  records: GithubActivityRecord[];
}

const fmtCount = (n: number | null) => (n == null ? "—" : n.toLocaleString());

// One row per ticker: the most recently archived week only — the cache
// holds a rolling ~8-week window per org (see githubOrgActivity.ts's
// refreshGithubActivityCache), but this first view shows the latest
// snapshot rather than a trend, matching the App Store rankings
// precedent's current-snapshot-only scoping (a `/history` follow-up is
// the same queued next step named for that view).
function latestRowsByTicker(records: GithubActivityRecord[]): GithubActivityRecord[] {
  const byTicker = new Map<string, GithubActivityRecord>();
  for (const r of records) {
    const prior = byTicker.get(r.ticker);
    if (!prior || r.weekStart > prior.weekStart) byTicker.set(r.ticker, r);
  }
  return Array.from(byTicker.values()).sort((a, b) => {
    const bm = (b.mergedPRs ?? -1) - (a.mergedPRs ?? -1);
    if (bm !== 0) return bm;
    return a.ticker.localeCompare(b.ticker);
  });
}

export default function GithubOrgActivityView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<Payload>("/api/data/github-activity");
  const data = feed.data;

  const rows = useMemo(() => latestRowsByTicker(data?.records ?? []), [data]);
  // The archive's weekly history (2026-11-20, UI coverage batch C).
  const hist = useTrend<GithubTrendWeek>("/api/data/github-activity/history");
  const uneven = weeksWithDifferentCoverage(hist.trend ?? []);
  const lastWeek = hist.trend?.length ? hist.trend[hist.trend.length - 1] : null;
  const coverage = lastWeek
    ? `Added up over the companies that reported each week (${lastWeek.orgs_reporting} in the newest)` +
      (uneven > 0 ? `; ${uneven} week${uneven === 1 ? "" : "s"} in this window had a different count, so those totals do not compare exactly.` : "; every week in this window had the same count.")
    : undefined;

  return (
    <div className="vt-filings-page" role="region" aria-label="GitHub org engineering-momentum watchlist">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <GitBranch size={16} />
        <div>
          <div className="vt-filings-title">GitHub activity of software companies</div>
          <div className="vt-filings-sub">
            Code changes published each week by 15 listed software companies.
            {data?.time ? ` Updated ${new Date(data.time).toLocaleString()}.` : ""}{" "}
            <a href="https://docs.github.com/en/rest/search" target="_blank" rel="noreferrer">Source: GitHub REST Search API <ExternalLink size={11} /></a>
          </div>
        </div>
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Only public code is counted. Many companies do most of their work in private, so a low figure does not mean little
            work. This shows the reported counts. It is not a forecast.
          </div>
          {rows.length === 0 && <div className="vt-filings-state">No finished week has been saved yet.</div>}
          <HistorySection heading="All 15 companies, week by week (up to 26 weeks we have saved)" state={hist.state} retry={hist.retry} reason={hist.reason}>
            <HistoryChart unit="week" title="Merged pull requests"
              points={githubSeries(hist.trend ?? [], "total_merged_prs")}
              format={(v) => v.toLocaleString("en-US")} footnote={coverage} />
            <HistoryChart unit="week" title="Commits"
              points={githubSeries(hist.trend ?? [], "total_commits")}
              format={(v) => v.toLocaleString("en-US")} footnote={coverage} />
          </HistorySection>
          {rows.length > 0 && (<>
          <div className="vt-filings-sub vt-shortvol-topheader">
            The newest finished week for each company. A merged pull request is a finished code change that was accepted. We
            leave out changes made by the common update bots, but commits include them.
          </div>
          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>GitHub account</th>
                  <th>Week starting</th>
                  <th className="num">Merged pull requests</th>
                  <th className="num">Commits</th>
                  <th className="num">People seen (sample)</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.ticker}>
                    <td data-l="Ticker"><span className="vt-filings-ticker">{row.ticker}</span></td>
                    <td data-l="GitHub account">{row.org}</td>
                    <td data-l="Week starting">{row.weekStart}</td>
                    <td data-l="Merged pull requests" className="num">{fmtCount(row.mergedPRs)}</td>
                    <td data-l="Commits" className="num">{fmtCount(row.commits)}</td>
                    <td data-l="People seen (sample)" className="num">
                      {row.actorSampleCapped && row.uniqueActorsSample != null ? "at least " : ""}{fmtCount(row.uniqueActorsSample)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "GitHub, Inc."}</div>
          </>)}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
