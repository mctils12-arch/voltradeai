// Wikipedia attention and trading volume (#/data/wiki-attention-signal): which
// of the chosen companies are being read about far more than usual, and what
// past data says follows (server/wikiAttentionSignal.ts). A pattern in volume,
// not in price, and not a trading signal.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, TrendingUp } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { relativeAge } from "@/lib/signalProducts";
import { MIN_DAYS_DEFAULT, attentionHeadline, attentionStatus, scoreText } from "@/lib/wikiAttentionWords";
import { dayWords } from "@/lib/dayWords";

interface TickerRow {
  ticker: string; article: string; cap_tier: "small_mid" | "mega";
  latest_date: string | null; current_views: number | null; baseline_mean: number | null;
  baseline_days: number; baseline_complete: boolean; z_score: number | null; spike: boolean;
}
interface EffectRow { horizon_days: number; mean_ratio: number; baseline_ratio: number; p_value: number; }

interface SignalPayload {
  kind: "signal";
  generated_at?: string;
  z_threshold?: number;
  trailing_window_days?: number;
  min_baseline_days?: number;
  tickers?: TickerRow[];
  spike_count?: number;
  validated_effect?: { study_date: string; bonferroni_alpha: number; small_mid: EffectRow[]; mega: EffectRow[] };
}

const fmt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString());
// the extra volume over normal days, in percentage points of the same ratio
const excessPp = (mean: number, baseline: number) => `+${((mean - baseline) * 100).toFixed(1)}pp`;
const pval = (p: number) => (p < 1e-4 ? "<0.0001" : p.toFixed(4));

export default function WikiAttentionSignalView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<SignalPayload>("/api/data/wiki-attention-signal");
  const data = feed.data;

  const tickers = data?.tickers ?? [];
  const minDays = data?.min_baseline_days ?? MIN_DAYS_DEFAULT;
  const anyViews = tickers.some((t) => t.latest_date);

  return (
    <div className="vt-filings-page" role="region" aria-label="Wikipedia attention spike-to-volume signal">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingUp size={16} />
        <div>
          <h1 className="vt-filings-title">Wikipedia attention and trading volume</h1>
          <div className="vt-filings-sub">
            {data
              ? attentionHeadline(tickers, minDays)
              : "Companies that suddenly many more people read about on Wikipedia."}
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-streams-body om-sb">
          <section className="vt-quality-section">
            <div className="vt-quality-section-head">
              <h2>Newest day</h2>
              <span className="vt-quality-section-sub">
                the score says how far a company's page views are above its own normal; {data.z_threshold ?? 2} or more is unusual
              </span>
            </div>
            {anyViews && <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Ticker</th><th>Company size</th><th>Latest day</th>
                    <th className="num">Views</th><th className="num">Normal</th>
                    <th className="num">Score</th><th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {tickers.map((t) => {
                    const status = attentionStatus(t, minDays);
                    return (
                    <tr key={t.ticker}>
                      <td data-l="Ticker"><span className="vt-filings-ticker">{t.ticker}</span></td>
                      <td data-l="Company size">{t.cap_tier === "mega" ? "very large" : "small or mid-size"}</td>
                      <td data-l="Latest day">{dayWords(t.latest_date) || "—"}</td>
                      <td data-l="Views" className="num">{fmt(t.current_views)}</td>
                      <td data-l="Normal" className="num">
                        {fmt(t.baseline_mean)}
                        {t.baseline_days > 0 && !t.baseline_complete && (
                          <span className="vt-filings-sub" style={{ marginLeft: 4 }}>({t.baseline_days} days)</span>
                        )}
                      </td>
                      <td data-l="Score" className="num">{scoreText(t, minDays)}</td>
                      <td data-l="Status">
                        <span className={`vt-ladder-badge vt-ladder-badge-${status === "unusual" ? "pass" : status === "normal" ? "raw" : "pending"}`}>
                          {status}
                        </span>
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>}
            {!anyViews && <div className="vt-filings-state">No page views are on file yet.</div>}
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head">
              <h2>What happened after such days in the past</h2>
              <span className="vt-quality-section-sub">
                {data.validated_effect?.study_date ? `study of ${dayWords(data.validated_effect.study_date)}, ` : ""}leaving out days with company news
              </span>
            </div>
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr><th>Group</th><th className="num">After</th><th className="num">Volume after such a day</th><th className="num">Volume after other days</th><th className="num">Extra</th><th className="num">Odds of chance (p)</th></tr>
                </thead>
                <tbody>
                  {(data.validated_effect?.small_mid || []).map((r) => (
                    <tr key={`sm-${r.horizon_days}`}>
                      <td data-l="Group">small and mid-size</td>
                      <td data-l="After" className="num">{r.horizon_days} day{r.horizon_days === 1 ? "" : "s"}</td>
                      <td data-l="Volume after such a day" className="num">{r.mean_ratio.toFixed(3)}x</td>
                      <td data-l="Volume after other days" className="num">{r.baseline_ratio.toFixed(3)}x</td>
                      <td data-l="Extra" className="num">{excessPp(r.mean_ratio, r.baseline_ratio)}</td>
                      <td data-l="Odds of chance (p)" className="num">
                        <span className={`vt-ladder-badge vt-ladder-badge-${r.p_value < (data.validated_effect?.bonferroni_alpha ?? 0.005) ? "pass" : "fail"}`}>
                          {pval(r.p_value)}
                        </span>
                      </td>
                    </tr>
                  ))}
                  {(data.validated_effect?.mega || []).map((r) => (
                    <tr key={`mega-${r.horizon_days}`}>
                      <td data-l="Group">very large, for comparison</td>
                      <td data-l="After" className="num">{r.horizon_days} day{r.horizon_days === 1 ? "" : "s"}</td>
                      <td data-l="Volume after such a day" className="num">{r.mean_ratio.toFixed(3)}x</td>
                      <td data-l="Volume after other days" className="num">{r.baseline_ratio.toFixed(3)}x</td>
                      <td data-l="Extra" className="num">{excessPp(r.mean_ratio, r.baseline_ratio)}</td>
                      <td data-l="Odds of chance (p)" className="num">
                        <span className={`vt-ladder-badge vt-ladder-badge-${r.p_value < (data.validated_effect?.bonferroni_alpha ?? 0.005) ? "pass" : "fail"}`}>
                          {pval(r.p_value)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head"><h2>What to keep in mind</h2></div>
            <div className="vt-filings-sub">
              Volumes are compared with each stock's own normal, so 1.2x means a fifth more than usual. A result counts only when
              the odds of chance are below {data.validated_effect?.bonferroni_alpha ?? 0.005}, a strict bar because we tested several groups at once. The
              score compares the newest day with up to {data.trailing_window_days ?? 90} earlier days and needs at least {minDays}.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              This is about how much a stock trades, not about its price. We found no effect on how far prices swing.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              It holds for the group of small and mid-size companies together. It does not hold for every company in it.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              We don't check whether today's unusual companies are in the news. The study left such days out, this list does not.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              This is not a trading signal. We tried twice to turn it into a trading rule, and both attempts failed.
            </div>
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head"><h2>Sources</h2></div>
            <div className="vt-filings-sub">
              Page views: Wikimedia pageviews API (CC0/CC-BY), English Wikipedia, readers only. Company news in the study: SEC
              EDGAR, public domain. Worked out {relativeAge(data.generated_at)}.
            </div>
          </section>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
