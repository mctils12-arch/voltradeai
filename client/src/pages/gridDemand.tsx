// Electric grid demand (#/data/grid-demand): hourly demand for the lower 48,
// the large grid operators and three regions, from EIA-930. Reported numbers
// only. Forecast strain follows the server's withhold rule, the same one the
// grid stress page uses (lib/gridWords.ts).
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Zap } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { fmtDateTime } from "@/lib/timeDisplay";
import { dayWords } from "@/lib/dayWords";
import { STRAIN_WITHHELD_WORDS, hourLabel, strainPct, strainWithheld, unreadLine, reportedDemand } from "@/lib/gridWords";

interface RespondentStat {
  respondent: string;
  latest_period: string;
  latest_mwh: number | null;
  latest_forecast_mwh: number | null;
  hours_in_window: number;
}
interface GridDemandResponse {
  kind?: string;
  enabled?: boolean;
  reason?: string;
  source?: string;
  attribution?: string;
  time?: number;
  count?: number;
  /** why forecast strain is withheld; null once it is shown again */
  strain_withheld?: string | null;
  respondents?: RespondentStat[];
  warming_up?: boolean;
  error?: string;
  /** the server's last read; first_failed lists the operator codes it could not get */
  poll?: { first_failed?: string[] } | null;
}

const RESPONDENT_LABELS: Record<string, string> = {
  US48: "Lower 48 (total)", CISO: "California ISO", ERCO: "ERCOT (Texas)",
  MISO: "Midcontinent ISO", PJM: "PJM Interconnection", NYIS: "New York ISO",
  ISNE: "ISO New England", SWPP: "Southwest Power Pool", FPL: "Florida Power & Light",
  SE: "Southeast region", NW: "Northwest region", SW: "Southwest region",
};

const num = (n: number | null) => (n == null ? "—" : Math.round(n).toLocaleString());

export default function GridDemandView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<GridDemandResponse>("/api/data/grid-demand");
  const data = feed.data;

  const respondents = data?.respondents ?? [];
  const withheld = strainWithheld(data?.strain_withheld);
  const unread = unreadLine(data?.poll?.first_failed, respondents.map((r) => r.respondent), (c) => RESPONDENT_LABELS[c] ?? c);
  // largest demand first, unknowns last
  const ranked = [...respondents].sort((a, b) => (b.latest_mwh ?? -1) - (a.latest_mwh ?? -1));

  return (
    <div className="vt-filings-page" role="region" aria-label="EIA-930 hourly electric grid demand">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Zap size={16} />
        <div>
          <h1 className="vt-filings-title">Electric grid demand (EIA)</h1>
          <div className="vt-filings-sub">
            Hourly electricity demand by grid operator, published by the EIA one to two hours later.{" "}
            {data?.time ? <>Read {dayWords(fmtDateTime(data.time))}. </> : null}
            <a href="https://www.eia.gov/electricity/gridmonitor/" target="_blank" rel="noreferrer">EIA-930 Grid Monitor <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && data.enabled === false && (
        <div className="vt-filings-state">This feed isn't switched on yet.</div>
      )}

      {data && data.enabled !== false && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            {data.count != null ? `${num(data.count)} rows: the lower 48 as a whole, the large grid operators and some regions. The regions overlap the total, so don't add them up.` : ""}
          </div>
          {unread && <div className="vt-filings-sub" role="note">{unread}</div>}
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not our own forecast. The day-ahead forecast column is the EIA's own,
            for the same hour as the demand. Until an operator's own
            figure is in, the EIA fills the demand with the forecast. We show a dash for demand then. For the lower 48 it fills in as operators report, so it can be too low for the newest hours.
          </div>
          <div className="vt-filings-sub">
            Forecast strain is how far demand ran above or below that forecast.{" "}
            {withheld ? <>It is withheld for now. {STRAIN_WITHHELD_WORDS}</> : null}
          </div>
          <div className="vt-filings-sub">
            We tested whether unusual demand, adjusted for weather, predicts how industrial stocks do over the next 20 and
            60 days. It did not (August 2026).
          </div>

          {ranked.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Grid operator</th><th className="num">Latest hour (UTC)</th>
                    <th className="num">Demand (MWh)</th><th className="num">Day-ahead forecast (MWh)</th>
                    <th className="num">Forecast strain</th><th className="num">Hours of data</th>
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((r) => {
                    const strain = strainPct(r.latest_mwh, r.latest_forecast_mwh, data.strain_withheld);
                    return (
                      <tr key={r.respondent}>
                        <td data-l="Grid operator">
                          <span className="vt-filings-ticker">{r.respondent}</span>
                          {RESPONDENT_LABELS[r.respondent] && <span> ({RESPONDENT_LABELS[r.respondent]})</span>}
                        </td>
                        <td data-l="Latest hour (UTC)" className="num">{hourLabel(r.latest_period)}</td>
                        <td data-l="Demand (MWh)" className="num">{num(reportedDemand(r.latest_mwh, r.latest_forecast_mwh))}</td>
                        <td data-l="Day-ahead forecast (MWh)" className="num">{num(r.latest_forecast_mwh)}</td>
                        <td data-l="Forecast strain" className="num">{withheld ? "Withheld" : strain == null ? "—" : `${strain > 0 ? "+" : ""}${strain.toFixed(1)}%`}</td>
                        <td data-l="Hours of data" className="num">{num(r.hours_in_window)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="vt-filings-state">The newest answer holds no grid operators.</div>
          )}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
