// DtccSwapsView — DTCC SBSDR equity total-return-swap dissemination
// (#/data/dtcc-swaps). server/dtccSwaps.ts (GATE 1 DATA passed 2026-08-22,
// datacore/signal_ladder.json id "dtcc_sbsdr_equity_swaps") shipped a
// status/count-only surface with no client view until now — same "next
// PRODUCT session" sequencing as the JODI/VIX precedents this page reuses
// the shell from. RAW display only (kind:"raw"): these are individual
// swap-dissemination events DTCC itself published (SEC Reg SBSR real-time
// reporting), not a derived reading — no predictive claim is made, and the
// route's own gate-2-locked note is restated verbatim rather than implied.
// top_rows is explicitly the largest-notional events from the source
// file's most recently published day, not a running archive-wide
// ranking (see server/dtccSwaps.ts's topNotionalRows doc comment) — the
// UI says so rather than reading like a full-archive browser. The list
// ranks dollars only (2026-11-27): lib/dtccNotional.ts prints a capped
// value as the source wrote it and says what the list leaves out.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Repeat } from "lucide-react";
import { Explain } from "@/components/house";
import { FeedBody, useFeed } from "@/lib/feed";
import { underlierLabel } from "@/lib/pageFigures";
import { dtccSourceDaysLine, dtccEdgeLine, type DtccSourceDaysSummary } from "@/lib/dtccSourceDays";
import { dtccEmptyLine, dtccNotionalText, dtccRankingLine, dtccCapMarksLine, type DtccNotionalMix, type DtccCapMarksSummary } from "@/lib/dtccNotional";
import { dayWords } from "@/lib/dayWords";

interface DtccRow {
  dissemination_id: string;
  action_type: string;
  event_timestamp: string;
  effective_date: string;
  notional_amount: number | null;
  notional_capped?: boolean;
  notional_currency: string;
  underlier_id: string;
  underlier_id_source: string;
  underlier_name: string;
}
interface DtccPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  file_date?: string;
  source_date?: string;
  us_underlier_rows_today?: number;
  new_rows_archived?: number;
  total_archived?: number;
  source_days?: DtccSourceDaysSummary;
  cap_marks?: DtccCapMarksSummary;
  notional_cap_usd?: number;
  notional_mix?: DtccNotionalMix;
  top_rows: DtccRow[];
  note?: string;
}

/** The report types DTCC writes as four-letter codes. */
const ACTION_WORDS: Record<string, string> = {
  NEWT: "New", MODI: "Changed", CORR: "Corrected", TERM: "Ended", EROR: "Reported in error", REVI: "Reinstated",
};

export default function DtccSwapsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<DtccPayload>("/api/data/dtcc-swaps");
  const data = feed.data;

  const rows = data?.top_rows ?? [];
  const sourceDays = dtccSourceDaysLine(data?.source_days);
  const edgeDays = dtccEdgeLine(data?.source_days);
  const ranking = dtccRankingLine(data?.notional_mix, data?.notional_cap_usd);
  const capMarks = dtccCapMarksLine(data?.cap_marks);

  return (
    <div className="vt-filings-page" role="region" aria-label="DTCC SBSDR equity swap dissemination">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Repeat size={16} />
        <div>
          <h1 className="vt-filings-title">Equity swap reports (DTCC)</h1>
          <div className="vt-filings-sub">
            Privately traded swaps on US stocks and funds, as reported to regulators. Largest dollar amounts first.{" "}
            <a href="https://pddata.dtcc.com/gtr/sbsdr" target="_blank" rel="noreferrer">Source: DTCC SBSDR <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && rows.length === 0 && (
        <div className="vt-filings-state">{dtccEmptyLine(data.us_underlier_rows_today)}</div>
      )}

      {data && rows.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            The newest file covers {dayWords(data.source_date) || "the latest day"} and holds {(data.us_underlier_rows_today ?? 0).toLocaleString()} reports
            on US stocks and funds. The table shows the largest {rows.length.toLocaleString()} from that day only. We have saved{" "}
            {(data.total_archived ?? 0).toLocaleString()} reports in all.
          </div>
          <div className="vt-filings-sub">
            Each line is one report, not one new deal. A swap that is changed, corrected or ended is reported again. This shows
            the reported amounts. It is not a forecast.
          </div>
          {ranking && <div className="vt-filings-sub" data-testid="dtcc-ranking">{ranking}</div>}
          {sourceDays && <div className="vt-filings-sub" data-testid="dtcc-source-days">{sourceDays}</div>}
          {(edgeDays || capMarks) && (
            <Explain label="More about older saved files">
              {edgeDays && <p data-testid="dtcc-edge-days">{edgeDays}</p>}
              {capMarks && <p data-testid="dtcc-cap-marks">{capMarks}</p>}
            </Explain>
          )}

          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Stock or fund</th>
                  <th>ID</th>
                  <th>Report type</th>
                  <th>Event time (UTC)</th>
                  <th className="num">Amount covered</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.dissemination_id}>
                    <td data-l="Stock or fund">{underlierLabel(row.underlier_name, row.underlier_id)}</td>
                    <td data-l="ID">{row.underlier_id} <span className="vt-filings-sub">({row.underlier_id_source})</span></td>
                    <td data-l="Report type">{ACTION_WORDS[row.action_type] ?? row.action_type}</td>
                    <td data-l="Event time (UTC)">{row.event_timestamp.replace("T", " ").replace(/Z$/, "")}</td>
                    <td data-l="Amount covered" className="num">{dtccNotionalText(row.notional_amount, row.notional_currency, row.notional_capped)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-sub vt-streams-foot">
            Source: {data.attribution}. Some swaps cover a basket of stocks. Those are left out, because the file doesn't
            say which part is American.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
