// Electric grid generation by fuel (#/data/grid-generation): hourly net
// generation from EIA-930. Reported numbers only. Fuel names and the share
// rule are in lib/gridWords.ts.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Zap } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { fmtDateTime } from "@/lib/timeDisplay";
import { dayWords } from "@/lib/dayWords";
import { fuelPart, hourLabel, newestHoursLine, unreadLine } from "@/lib/gridWords";

interface FuelMixEntry { fueltype: string; latest_mwh: number | null }
interface RespondentGenerationStat {
  respondent: string;
  latest_period: string;
  total_mwh: number | null;
  fuel_mix: FuelMixEntry[];
  hours_in_window: number;
}
interface GridGenerationResponse {
  kind?: string;
  enabled?: boolean;
  reason?: string;
  source?: string;
  attribution?: string;
  time?: number;
  count?: number;
  respondents?: RespondentGenerationStat[];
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

/** The four largest sources of a row, and how many more there are. */
function fuelMixSummary(r: RespondentGenerationStat): string {
  if (!r.fuel_mix.length) return "—";
  const more = r.fuel_mix.length - 4;
  return r.fuel_mix.slice(0, 4).map((f) => fuelPart(f.fueltype, f.latest_mwh, r.total_mwh)).join(" · ")
    + (more > 0 ? ` · ${more} more` : "");
}

export default function GridGenerationView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<GridGenerationResponse>("/api/data/grid-generation");
  const data = feed.data;

  const respondents = data?.respondents ?? [];
  const unread = unreadLine(data?.poll?.first_failed, respondents.map((r) => r.respondent), (c) => RESPONDENT_LABELS[c] ?? c);
  // largest generation first, unknowns last
  const ranked = [...respondents].sort((a, b) => (b.total_mwh ?? -1) - (a.total_mwh ?? -1));

  return (
    <div className="vt-filings-page" role="region" aria-label="EIA-930 hourly electric grid generation by fuel type">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Zap size={16} />
        <div>
          <h1 className="vt-filings-title">Electric grid generation by fuel (EIA)</h1>
          <div className="vt-filings-sub">
            Hourly electricity generated from each fuel, as the EIA publishes it. {newestHoursLine(respondents.map((r) => r.latest_period))}{" "}
            {data?.time ? <>We last checked for newer hours at {dayWords(fmtDateTime(data.time))}. </> : null}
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
            This shows the reported numbers. It is not a forecast. Generation is net, so storage shows a negative number
            while it charges. Each row is the newest hour in which all of its fuels have reported, and shares are of its total for
            that hour. A dash means that no recent hour has them all yet.
          </div>

          {ranked.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Grid operator</th><th className="num">Latest hour (UTC)</th>
                    <th className="num">Total generation (MWh)</th><th>Fuel mix (top sources, share of total)</th>
                    <th className="num">Hours of data</th>
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((r) => (
                    <tr key={r.respondent}>
                      <td data-l="Grid operator">
                        <span className="vt-filings-ticker">{r.respondent}</span>
                        {RESPONDENT_LABELS[r.respondent] && <span> ({RESPONDENT_LABELS[r.respondent]})</span>}
                      </td>
                      <td data-l="Latest hour (UTC)" className="num">{hourLabel(r.latest_period)}</td>
                      <td data-l="Total generation (MWh)" className="num">{num(r.total_mwh)}</td>
                      <td data-l="Fuel mix (top sources, share of total)">{fuelMixSummary(r)}</td>
                      <td data-l="Hours of data" className="num">{num(r.hours_in_window)}</td>
                    </tr>
                  ))}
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
