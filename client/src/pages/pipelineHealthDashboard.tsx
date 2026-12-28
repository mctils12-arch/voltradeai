// Service status (#/data/pipeline-health): the server's own health checks over
// a day and a week, its scheduled jobs (lib/jobsView.ts) and the SEC filing
// readers (lib/edgarPollView.ts), all from one answer.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, Activity, RefreshCw } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { ago, jobRows, jobsSummary, type JobTone, type PublicJobsView } from "@/lib/jobsView";
import { edgarPollRows, edgarPollSummary, type PublicEdgarPollView } from "@/lib/edgarPollView";

interface HealthSnapshot {
  t: number;
  status: "ok" | "degraded";
  database_ok: boolean;
  alpaca_ok: boolean;
  python_ok: boolean;
  scanner_ok: boolean;
  scanner_consecutive_failures: number;
  licensing_ok: boolean;
  bot_status: string;
  bot_liveness_dark: boolean;
}
interface HealthSummary {
  window_hours: number;
  sample_count: number;
  uptime_pct: number | null;
  current: HealthSnapshot | null;
  degraded_counts: {
    database: number; alpaca: number; python: number;
    scanner: number; licensing: number; bot_liveness_dark: number;
  };
  timeline: Array<{ t: number; status: "ok" | "degraded" }>;
}
interface PipelineHealthPayload {
  generated_at: string;
  warming_up: boolean;
  window_24h: HealthSummary;
  window_7d: HealthSummary;
  /** every scheduled job against its own schedule; null = the server could not read it; absent = an older server */
  jobs?: PublicJobsView | null;
  /** the three SEC filing pollers' latest poll; null = the server could not read it; absent = an older server */
  edgar?: PublicEdgarPollView | null;
}

const JOB_COLOR: Record<JobTone, string> = {
  bad: "var(--accent-red, #e5484d)", ok: "var(--accent-green)", idle: "var(--text-tertiary)",
};

const CHECK_LABEL: Record<keyof HealthSummary["degraded_counts"], string> = {
  database: "Database", alpaca: "Broker and market data", python: "Calculation engine",
  scanner: "Market scanner", licensing: "Data license check",
  bot_liveness_dark: "Trading bot activity",
};

function timeAgo(iso: number): string {
  const s = Math.max(0, Math.round(Date.now() / 1000 - iso));
  if (s < 90) return `${s}s ago`;
  const m = Math.round(s / 60);
  if (m < 90) return `${m}m ago`;
  const h = Math.round(m / 60);
  return `${h}h ago`;
}

export default function PipelineHealthDashboardView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<PipelineHealthPayload>("/api/data/pipeline-health-dashboard");
  const data = feed.data;

  const worstChecks = useMemo(() => {
    if (!data) return [];
    const c = data.window_24h.degraded_counts;
    return (Object.keys(CHECK_LABEL) as Array<keyof typeof CHECK_LABEL>)
      .map((k) => ({ key: k, label: CHECK_LABEL[k], count: c[k] }))
      .filter((r) => r.count > 0)
      .sort((a, b) => b.count - a.count);
  }, [data]);

  // Scheduled jobs: the words are built once per payload, against the time it was loaded.
  const jobs = useMemo(() => {
    if (!data || data.jobs === undefined) return null;
    const now = Date.now();
    return { rows: jobRows(data.jobs, now), summary: jobsSummary(data.jobs), read: ago(data.jobs?.evaluated_at, now), failed: data.jobs === null };
  }, [data]);

  // SEC filing pollers: same rule, words built once per payload.
  const edgar = useMemo(() => {
    if (!data || data.edgar === undefined) return null;
    const now = Date.now();
    return { rows: edgarPollRows(data.edgar, now), summary: edgarPollSummary(data.edgar, now), read: ago(data.edgar?.read_at, now), failed: data.edgar === null };
  }, [data]);

  const uptimeColor = (pct: number | null) => {
    if (pct == null) return "var(--text-tertiary)";
    if (pct >= 99.5) return "var(--accent-green)";
    if (pct >= 97) return "var(--accent-orange)";
    return "var(--accent-red, #e5484d)";
  };

  return (
    <div className="vt-filings-page" role="region" aria-label="Pipeline health dashboard">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Activity size={16} />
        <div>
          <h1 className="vt-filings-title">Service status</h1>
          <div className="vt-filings-sub">
            How well our server, its data feeds and its scheduled jobs have been running.
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh dashboard" onClick={feed.retry}
                style={{ marginLeft: "auto" }} disabled={feed.loading}>
          <RefreshCw size={15} className={feed.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        {/* an answer without a history yet still carries the jobs and the filing readers, so only a missing answer waits here */}
        <FeedBody feed={{ ...feed, warming: false }}>
        {feed.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
        {data && data.warming_up && (
          <div className="vt-filings-state">
            No check has been recorded yet. The history fills in over the next few hours.
          </div>
        )}

        {data && !data.warming_up && (
          <>
            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>Uptime</h2>
                <span className="vt-quality-section-sub">
                  share of checks that found everything working
                </span>
              </div>
              <div className="vt-quality-grid">
                {([["last 24 hours", data.window_24h], ["last 7 days", data.window_7d]] as const).map(([label, w]) => (
                  <div key={label} className="vt-quality-tile">
                    <div className="vt-quality-tile-value" style={{ color: uptimeColor(w.uptime_pct) }}>
                      {w.uptime_pct == null ? "—" : `${w.uptime_pct}%`}
                    </div>
                    <div className="vt-quality-tile-label">{label}</div>
                    <div className="vt-filings-sub" style={{ marginTop: 2 }}>
                      {w.sample_count.toLocaleString()} checks
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>The last 24 hours</h2>
                <span className="vt-quality-section-sub">
                  each bar is one check, oldest first; red means that something was not working
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "row", gap: 1, alignItems: "flex-end", height: 28 }}>
                {data.window_24h.timeline.length === 0 && (
                  <div className="vt-filings-state">No check in the last 24 hours.</div>
                )}
                {data.window_24h.timeline.map((pt, i) => (
                  <div key={i} title={new Date(pt.t * 1000).toLocaleString()}
                       style={{
                         flex: "1 1 0", minWidth: 2, height: "100%",
                         background: pt.status === "ok" ? "var(--accent-green)" : "var(--accent-red, #e5484d)",
                         borderRadius: 1,
                       }} />
                ))}
              </div>
              {data.window_24h.current && (
                <div className="vt-filings-sub vt-streams-foot">
                  Newest check: <strong style={{ color: data.window_24h.current.status === "ok" ? "var(--accent-green)" : "var(--accent-red, #e5484d)" }}>
                    {data.window_24h.current.status === "ok" ? "everything working" : "something not working"}
                  </strong>{" "}
                  ({timeAgo(data.window_24h.current.t)}) · trading bot {data.window_24h.current.bot_status}
                  {data.window_24h.current.scanner_consecutive_failures > 0 &&
                    ` · the market scanner failed ${data.window_24h.current.scanner_consecutive_failures} times in a row`}
                </div>
              )}
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>What wasn't working</h2>
                <span className="vt-quality-section-sub">
                  {data.window_24h.sample_count === 0 ? "no check ran in the last 24 hours" : worstChecks.length === 0 ? "nothing in the last 24 hours" : "failed checks in the last 24 hours"}
                </span>
              </div>
              {worstChecks.length > 0 && (
                <div className="vt-quality-kinds">
                  {worstChecks.map((r) => {
                    const maxCount = worstChecks[0].count || 1;
                    return (
                      <div key={r.key} className="vt-quality-kind-row">
                        <span className="vt-quality-kind-name">{r.label}</span>
                        <span className="vt-quality-kind-bar-track">
                          <span className="vt-quality-kind-bar-fill"
                                style={{ width: `${Math.max(2, (r.count / maxCount) * 100)}%`, background: "var(--accent-orange)" }} />
                        </span>
                        <span className="vt-quality-kind-bytes">{r.count}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>
          </>
        )}

        {jobs && (
          <section className="vt-quality-section" data-vt-jobs={jobs.failed ? "unread" : jobs.rows.length}>
            <div className="vt-quality-section-head">
              <h2>Scheduled jobs</h2>
              <span className="vt-quality-section-sub">
                {jobs.failed ? "not read" : `${jobs.summary}${jobs.read ? ` · read ${jobs.read}` : ""}`}
              </span>
            </div>
            {jobs.failed ? (
              <div className="vt-filings-state">
                The server could not read its job schedule this time.
              </div>
            ) : (
              <>
                <div className="vt-filings-sub">
                  Every job the server runs on a timer, judged against its own schedule: the trading bot's
                  rounds, the data recordings and their checks, and the weekly tests.
                </div>
                <div className="vt-jobs-list">
                  {jobs.rows.map((r) => (
                    <div key={r.id} className="vt-job" data-tone={r.tone}>
                      <div className="vt-job-head">
                        <span className="vt-job-name">{r.label}</span>
                        <span className="vt-streams-chip" style={{ color: JOB_COLOR[r.tone], borderColor: JOB_COLOR[r.tone] }}>{r.state}</span>
                      </div>
                      {r.cause && <div className="vt-job-cause">{r.cause}</div>}
                      <div className="vt-job-meta">{r.last} Schedule: {r.schedule}.</div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </section>
        )}

        {edgar && (
          <section className="vt-quality-section" data-vt-edgar={edgar.failed ? "unread" : edgar.rows.length}>
            <div className="vt-quality-section-head">
              <h2>SEC filings</h2>
              <span className="vt-quality-section-sub">
                {edgar.failed ? "not read" : `${edgar.summary}${edgar.read ? ` · read ${edgar.read}` : ""}`}
              </span>
            </div>
            {edgar.failed ? (
              <div className="vt-filings-state">
                The server could not read the state of its filing readers this time.
              </div>
            ) : (
              <>
                <div className="vt-filings-sub">
                  We read three kinds of filings from the SEC as they come in. This is what each reader could
                  and could not read last time. Missed insider trades (Form 4) and fund holdings (13F) are
                  fetched again at night.
                </div>
                <div className="vt-jobs-list">
                  {edgar.rows.map((r) => (
                    <div key={r.id} className="vt-job" data-tone={r.tone}>
                      <div className="vt-job-head">
                        <span className="vt-job-name">{r.label}</span>
                        <span className="vt-streams-chip" style={{ color: JOB_COLOR[r.tone], borderColor: JOB_COLOR[r.tone] }}>{r.state}</span>
                      </div>
                      {r.cause && <div className="vt-job-cause">{r.cause}</div>}
                      <div className="vt-job-meta">{r.meta}</div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </section>
        )}
        </FeedBody>
      </div>
    </div>
  );
}
