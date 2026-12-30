// ClinicalTrialsView — ClinicalTrials.gov catalyst-drift archive,
// #/data/clinical-trials. server/clinicalTrials.ts (v1.0.1102) records CHANGES
// in industry Phase 2/3 primary completion dates / statuses by diffing daily
// snapshots; v1.0.1112 added the identity-only sponsor->ticker annotation.
// The API shipped with no client view — same "shipped-data-no-UI" gap class
// as fdaEvents.tsx. RAW display only: the module's hypothesis (a PCD slip of
// >= 90 days leads operational trouble for small-cap sponsors) is gate-locked
// at gate 2 (needs >= 52 weeks of accumulation) and nothing here applies it.
// A ticker shown is a current-day name+SIC-lock identity match, never a call.
// Reuses the generic .vt-filings-*/.vt-ladder-badge-* CSS — no new styles.
import { CopyLink } from "@/components/CopyLink";
import { SAVED_ROWS_LINE } from "@/lib/dataPageWords";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, FlaskConical } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";
import { leftSearchLabel, trialDateText } from "@/lib/figureWords";

interface TrialEvent {
  t: "bootstrap" | "new" | "entered_window" | "pcd_shift" | "status" | "left_window";
  key: string;
  nct: string | null;
  sponsor: string | null;
  phase: string | null;
  status: string | null;
  prevStatus: string | null;
  pcd: string | null;
  prevPcd: string | null;
  shiftDays: number | null;
  coarse: boolean;
  title: string | null;
  cond: string | null;
  enroll: number | null;
  rt: string;
  ticker?: string | null;
  cik?: string | null;
}
interface TrialsResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: number;
  /** the source did not answer after a restart: these are saved rows, and the time is not a reading */
  from_saved?: boolean;
  tracked?: number;
  count?: number;
  note?: string;
  warming_up?: boolean;
  events?: TrialEvent[];
}

const KIND_LABEL: Record<TrialEvent["t"], string> = {
  bootstrap: "baseline",
  new: "new trial",
  entered_window: "now tracked",
  pcd_shift: "date moved",
  status: "status change",
  left_window: "no longer in our search",
};

const fmt = (d: string | null) => dayWords(d) || "—";
const humanStatus = (s: string | null) => (s ? s.replace(/_/g, " ").toLowerCase() : "—");
const shiftLabel = (n: number | null) => (n == null ? "—" : `${Math.abs(n)} ${Math.abs(n) === 1 ? "day" : "days"} ${n > 0 ? "later" : "earlier"}`);

function ageLabel(ms: number | undefined, now: number): string {
  if (!ms) return "";
  const h = Math.max(0, Math.round((now - ms) / 3_600_000));
  return h < 1 ? "Updated less than an hour ago." : h < 48 ? `Updated ${h} ${h === 1 ? "hour" : "hours"} ago.` : `Updated ${Math.round(h / 24)} days ago.`;
}

export default function ClinicalTrialsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<TrialsResponse>("/api/data/clinical-trials");
  const data = feed.data;

  const { shifts, other, tickered } = useMemo(() => {
    const events = (data?.events || []).filter((e) => e.t !== "bootstrap");
    // Date moves are what the page is about:
    // largest absolute shift first. Everything else newest-seen first.
    const sh = events.filter((e) => e.t === "pcd_shift").slice()
      .sort((a, b) => Math.abs(b.shiftDays ?? 0) - Math.abs(a.shiftDays ?? 0));
    const ot = events.filter((e) => e.t !== "pcd_shift").slice()
      .sort((a, b) => (b.rt || "").localeCompare(a.rt || ""));
    return { shifts: sh, other: ot, tickered: events.filter((e) => e.ticker).length };
  }, [data]);

  const loaded = !!data && !data.warming_up;
  const now = Date.now();

  const trialCells = (e: TrialEvent) => (
    <>
      <td data-l="Sponsor">
        {e.sponsor || "—"}{" "}
        {e.ticker && <span className="vt-filings-ticker" title="The sponsor's name matches this listed company">{e.ticker}</span>}
      </td>
      <td data-l="Trial">
        {e.nct ? (
          <a href={`https://clinicaltrials.gov/study/${e.nct}`} target="_blank" rel="noreferrer">
            {e.nct} <ExternalLink size={11} />
          </a>
        ) : "—"}
      </td>
    </>
  );

  return (
    <div className="vt-filings-page" role="region" aria-label="ClinicalTrials.gov catalyst drift">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <FlaskConical size={16} />
        <div>
          <h1 className="vt-filings-title">Clinical trial date changes</h1>
          <div className="vt-filings-sub">
            Company drug trials whose expected finish date or status changed in the last 14 days.
            {loaded ? ` ${(data?.tracked ?? 0).toLocaleString()} trials tracked. ${data?.from_saved ? SAVED_ROWS_LINE : ageLabel(data?.time, now)}` : ""}{" "}
            <a href="https://clinicaltrials.gov/" target="_blank" rel="noreferrer">Source: ClinicalTrials.gov <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            We compare the registry with our own copy every day, because it shows only the latest date and not the earlier
            ones. The dates are the sponsor's own and stay estimates until the trial finishes. "~" marks a date given only as
            a month. We cover phase 2 and phase 3 trials run by companies, from 60 days after the expected finish to a year
            before it. A trial leaves our search when its finish date passes out of that range, or when its phase or sponsor
            changes, so it can still be running. This shows reported changes. It is not a forecast.
          </div>
          <div className="vt-filings-sub">
            A ticker appears only where the sponsor's exact name matches a listed drug company
            ({tickered} of {shifts.length + other.length} here).
          </div>

            <>
              <div className="vt-filings-sub vt-shortvol-topheader">
                Expected finish date moved ({shifts.length})
              </div>
              {shifts.length === 0 && <div className="vt-filings-state">No finish dates moved in the last 14 days.</div>}
              {shifts.length > 0 && (
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>First seen</th><th>Sponsor</th><th>Trial</th><th>Previous</th><th>Now</th><th>Shift</th></tr>
                    </thead>
                    <tbody>
                      {shifts.map((e) => (
                        <tr key={e.key}>
                          <td data-l="First seen">{fmt(e.rt)}</td>
                          {trialCells(e)}
                          <td data-l="Previous">{trialDateText(e.prevPcd, e.coarse)}</td>
                          <td data-l="Now">{trialDateText(e.pcd, e.coarse)}</td>
                          <td data-l="Shift">
                            <span className={`vt-ladder-badge vt-ladder-badge-${(e.shiftDays ?? 0) > 0 ? "pending" : "pass"}`}>
                              {shiftLabel(e.shiftDays)}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="vt-filings-sub vt-shortvol-topheader">
                Other changes ({other.length})
              </div>
              {other.length === 0 && <div className="vt-filings-state">No other changes in the last 14 days.</div>}
              {other.length > 0 && (
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>First seen</th><th>Sponsor</th><th>Trial</th><th>Change</th><th>Status</th><th>Expected finish</th></tr>
                    </thead>
                    <tbody>
                      {other.map((e) => (
                        <tr key={e.key}>
                          <td data-l="First seen">{fmt(e.rt)}</td>
                          {trialCells(e)}
                          <td data-l="Change">{e.t === "left_window" ? leftSearchLabel(e.prevPcd, e.rt) : KIND_LABEL[e.t]}</td>
                          <td data-l="Status">
                            {e.t === "status" && e.prevStatus
                              ? `${humanStatus(e.prevStatus)} → ${humanStatus(e.status)}`
                              : humanStatus(e.status)}
                          </td>
                          <td data-l="Expected finish">{trialDateText(e.pcd ?? (e.t === "left_window" ? e.prevPcd : null), e.coarse)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
