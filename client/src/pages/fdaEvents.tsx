// FdaEventsView — FDA binary events: openFDA approvals (backward-looking
// confirmations) + Federal Register advisory-committee meeting notices
// (forward-looking catalysts), #/data/fda-events.
// server/fdaEvents.ts (DATA STREAM EXPANSION stream #5, 2026-07-05) shipped
// the API-only route (/api/data/fda-events, keyless openFDA + Federal
// Register) with no client view — same "shipped-data-no-UI" gap class as
// treasuryDts.tsx/treasuryAuctions.tsx/tff.tsx. RAW display only; the
// module's own hypothesis (binary-event timing for biotech options — IV
// ramps into scheduled FDA catalysts, a theta-side input, not directional)
// stays gate-locked at gate 2 (not attempted). Reuses the generic
// .vt-filings-*/.vt-ladder-badge-* CSS — no new styles.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Pill } from "lucide-react";
import { fdaToday, splitMeetings } from "@/lib/fdaMeetings";
import { FeedBody, useFeed } from "@/lib/feed";

interface FdaEvent {
  t: "approval" | "adcom";
  key: string;
  appl: string | null;
  date: string | null;
  sponsor: string | null;
  brand: string | null;
  committee: string | null;
  title: string | null;
  url: string | null;
  pub: string | null;
  dateConf: "parsed" | "unparsed" | null;
  rt: string;
}
interface FdaResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  count?: number;
  note?: string;
  warming_up?: boolean;
  /** the FDA had more approvals than the one page we read */
  more_approvals?: boolean;
  events?: FdaEvent[];
}

const fmtDate = (d: string | null) => d || "—";

function MeetingTable({ rows }: { rows: FdaEvent[] }) {
  return (
    <div className="vt-filings-tablewrap vt-tablewrap-flow">
      <table className="vt-filings-table">
        <thead>
          <tr><th>Meeting date</th><th>Committee</th><th>Company</th><th>Notice</th></tr>
        </thead>
        <tbody>
          {rows.map((e) => (
            <tr key={e.key}>
              <td data-l="Meeting date">{e.date ?? "Not found in the notice"}</td>
              <td data-l="Committee">{e.committee || e.title || "—"}</td>
              <td data-l="Company">{e.sponsor || "—"}</td>
              <td data-l="Notice">
                {e.url ? (
                  <a href={e.url} target="_blank" rel="noreferrer">Read <ExternalLink size={11} /></a>
                ) : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function FdaEventsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FdaResponse>("/api/data/fda-events");
  const data = feed.data;

  const today = fdaToday(Date.now());
  const { approvals, upcoming, undated, past } = useMemo(() => {
    const events = data?.events || [];
    const approved = events.filter((e) => e.t === "approval").slice()
      .sort((a, b) => (b.date || "").localeCompare(a.date || ""));
    return { approvals: approved, ...splitMeetings(events, today) };
  }, [data, today]);

  return (
    <div className="vt-filings-page" role="region" aria-label="FDA meetings and drug approvals">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Pill size={16} />
        <div>
          <h1 className="vt-filings-title">FDA meetings and drug approvals</h1>
          <div className="vt-filings-sub">
            Upcoming meetings where outside experts advise the FDA on a drug or device, and approvals from the last 30
            days. Sources:{" "}
            <a href="https://open.fda.gov/apis/drug/drugsfda/" target="_blank" rel="noreferrer">openFDA <ExternalLink size={11} /></a>
            {" and "}
            <a href="https://www.federalregister.gov/" target="_blank" rel="noreferrer">Federal Register <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            We read each meeting's date from the text of the official notice, so check the notice before you rely on it.
            Meetings can be moved or cancelled.
          </div>
          <div className="vt-filings-sub">
            The FDA's own deadlines for deciding on a drug are not shown, because the FDA may not confirm which applications
            are pending. A drug missing here can still have a decision coming. This shows reported events. It is not a forecast.
          </div>

            <>
              <div className="vt-filings-sub vt-shortvol-topheader">Upcoming meetings ({upcoming.length})</div>
              {upcoming.length === 0
                ? <div className="vt-filings-state">No upcoming meeting has been announced in the newest notices.</div>
                : <MeetingTable rows={upcoming} />}

              {undated.length > 0 && (
                <>
                  <div className="vt-filings-sub vt-shortvol-topheader">Meetings with no date we could read ({undated.length})</div>
                  <MeetingTable rows={undated} />
                </>
              )}

              <div className="vt-filings-sub vt-shortvol-topheader">
                Drug approvals in the last 30 days ({data.more_approvals ? "at least " : ""}{approvals.length})
              </div>
              <div className="vt-filings-sub">
                These include changes to drugs already on sale, such as a new label, and not only new drugs.{data.more_approvals ? " The FDA had more than we read, so some are missing here." : ""}
              </div>
              {approvals.length === 0 && <div className="vt-filings-state">No approvals in the last 30 days.</div>}
              {approvals.length > 0 && (
                <div className="vt-filings-tablewrap vt-tablewrap-flow">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>Date</th><th>Application</th><th>Company</th><th>Brand</th></tr>
                    </thead>
                    <tbody>
                      {approvals.map((e) => (
                        <tr key={e.key}>
                          <td data-l="Date">{fmtDate(e.date)}</td>
                          <td data-l="Application"><span className="vt-filings-ticker">{e.appl || "—"}</span></td>
                          <td data-l="Company">{e.sponsor || "—"}</td>
                          <td data-l="Brand">{e.brand || "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {past.length > 0 && (
                <>
                  <div className="vt-filings-sub vt-shortvol-topheader">Past meetings ({past.length})</div>
                  <MeetingTable rows={past} />
                </>
              )}
            </>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
