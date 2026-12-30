// Signal strength (#/data/signals): the test record of every data source and
// idea, failures included. The record is kept by hand in
// datacore/signal_ladder.json and served by server/signalLadder.ts; what a
// visitor reads is worded in lib/signalLadderWords.ts (tested), one entry each.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, RefreshCw, TrendingUp } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { STAGES, categoryWords, entryWords, ladderSummaryLine, lastUpdated, statusWords } from "@/lib/signalLadderWords";
import { dayWords } from "@/lib/dayWords";

interface LadderRoot {
  id: string;
  name: string;
  category: string;
  status: string;
  current_gate: number;
  last_update_date: string;
  detail_route?: string;
}
interface LadderSummary {
  total: number;
  by_status: Record<string, number>;
  by_category: Record<string, number>;
  gate_counts: { gate: number; count: number }[];
  killed_count: number;
  raw_only_count: number;
  furthest_gate_reached: number;
}
interface LadderPayload {
  generated_at: string;
  compiled: string;
  sources: string[];
  roots: LadderRoot[];
  summary: LadderSummary;
}

export default function SignalLadderView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<LadderPayload>("/api/data/signal-ladder");
  const data = feed.data;
  const [activeCategory, setActiveCategory] = useState<string | null>(null);

  const maxGateCount = useMemo(() => {
    if (!data) return 1;
    return Math.max(1, ...data.summary.gate_counts.map((g) => g.count));
  }, [data]);

  const categories = useMemo(() => {
    if (!data) return [];
    return Object.entries(data.summary.by_category)
      .sort((a, b) => b[1] - a[1])
      .map(([cat, count]) => ({ cat, count, label: categoryWords(cat) }));
  }, [data]);

  const visibleRoots = useMemo(() => {
    if (!data) return [];
    const roots = activeCategory ? data.roots.filter((r) => r.category === activeCategory) : data.roots;
    return [...roots].sort((a, b) => b.current_gate - a.current_gate || entryWords(a).name.localeCompare(entryWords(b).name));
  }, [data, activeCategory]);
  const updated = data ? lastUpdated(data.roots, data.compiled) : null;

  return (
    <div className="vt-filings-page" role="region" aria-label="Signal strength dashboard">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingUp size={16} />
        <div>
          <h1 className="vt-filings-title">Signal strength</h1>
          <div className="vt-filings-sub">
            What we tested, how it came out, and what failed.
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh dashboard" onClick={feed.retry}
                style={{ marginLeft: "auto" }} disabled={feed.loading}>
          <RefreshCw size={15} className={feed.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        <FeedBody feed={feed}>
        {data && (
          <>
            {feed.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
            <div className="vt-filings-sub" style={{ padding: "0 0 4px" }}>
              {ladderSummaryLine(data.roots)} {updated ? `Last updated ${updated}. ` : ""}We update this list by hand after each
              test, and a failed test stays on it. A pattern that held up in the past can still stop working. Nothing here is a
              recommendation to buy or sell.
            </div>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>How far each one got</h2>
                <span className="vt-quality-section-sub">
                  counting the stage where each one is now, or where it failed
                </span>
              </div>
              <div className="vt-ladder-funnel">
                {data.summary.gate_counts.map((g) => (
                  <div key={g.gate} className="vt-ladder-funnel-row">
                    <span className="vt-ladder-funnel-label">{STAGES[g.gate]?.name ?? `Stage ${g.gate}`}</span>
                    <span className="vt-quality-kind-bar-track" style={{ flex: 1 }}>
                      <span className="vt-quality-kind-bar-fill" style={{ width: `${Math.max(2, (g.count / maxGateCount) * 100)}%` }} />
                    </span>
                    <span className="vt-ladder-funnel-count">{g.count}</span>
                  </div>
                ))}
              </div>
              <div className="vt-sigprod-gates">
                {STAGES.map((g) => (
                  <div key={g.gate} className="vt-sigprod-gate">
                    <span className={`vt-sigprod-gate-num${g.gate > 0 && g.gate <= data.summary.furthest_gate_reached ? " vt-sigprod-gate-num-on" : ""}`}>{g.gate}</span>
                    <span><b>{g.name}.</b> {g.means}</span>
                  </div>
                ))}
              </div>
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>By subject</h2>
                <span className="vt-quality-section-sub">choose one to narrow the list below</span>
              </div>
              <div className="vt-ladder-cat-chips">
                <button type="button" aria-pressed={activeCategory === null} className={`vt-ladder-cat-chip${activeCategory === null ? " vt-ladder-cat-chip-on" : ""}`}
                        onClick={() => setActiveCategory(null)}>
                  All ({data.summary.total})
                </button>
                {categories.map((c) => (
                  <button key={c.cat} type="button" aria-pressed={activeCategory === c.cat}
                          className={`vt-ladder-cat-chip${activeCategory === c.cat ? " vt-ladder-cat-chip-on" : ""}`}
                          onClick={() => setActiveCategory(c.cat === activeCategory ? null : c.cat)}>
                    {c.label} ({c.count})
                  </button>
                ))}
              </div>
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>The list</h2>
                <span className="vt-quality-section-sub">{visibleRoots.length} shown, furthest stage first</span>
              </div>
              <div className="vt-ladder-list">
                {visibleRoots.map((r) => {
                  const meta = statusWords(r.status);
                  const words = entryWords(r);
                  return (
                    <div key={r.id} className="vt-ladder-row" data-vt-ladder-root={r.id}>
                      <div className="vt-ladder-row-top">
                        <span className="vt-ladder-row-name">{words.name}</span>
                        <span className={`vt-ladder-badge vt-ladder-badge-${meta.cls}`}>{meta.label}</span>
                      </div>
                      <div className="vt-ladder-row-note">{words.result}</div>
                      <div className="vt-ladder-row-foot">
                        <span>{categoryWords(r.category)}</span>
                        <span>·</span>
                        <span>updated {dayWords(r.last_update_date)}</span>
                        {r.detail_route && (
                          <>
                            <span>·</span>
                            <a href={r.detail_route} className="vt-graph-example">See the data →</a>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}
                {visibleRoots.length === 0 && (
                  <div className="vt-filings-state">Nothing on this subject.</div>
                )}
              </div>
            </section>
          </>
        )}
        </FeedBody>
      </div>
    </div>
  );
}
