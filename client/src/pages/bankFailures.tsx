// BankFailuresView — FDIC bank failures event stream, #/data/bank-failures.
// server/fdicBanks.ts (BUILD ORDER 6 #3 v1, 2026-07-06) shipped the
// API-only route (/api/data/bank-failures, keyless FDIC Bank Data API)
// with a server-side event poll but no client view and no
// datacore/layers.json entry at all — the same "double zero" gap class
// vehicleComplaints.tsx (2026-08-18) closed for /api/data/vehicle-
// complaints, the last other zero-wiring candidate the 2026-08-16 TFF
// sweep found. v1 SCOPE — FAILURES ONLY (event-driven; the quarterly
// financials snapshot is a documented, separate follow-up in
// fdicBanks.ts, not this route). RAW display only; the module's own
// hypothesis (deposit flight + failures at SMALL regional banks lead
// KRE and listed small-cap banks — EDGE DOCTRINE #2 whales-can't-fish
// territory) was tested 2026-09-04 and
// did not hold (gate 2 failed; datacore/signal_ladder.json), so the page
// makes no claim from it. Gate 1
// (DATA — QBFASSET/QBFDEP cross-checked against the bank's own FDIC
// Call Reports) ran 2026-08-18: PASS with a documented caveat — see
// research/open_questions.md's FDIC BANK DATA entry and
// datacore/signal_ladder.json's fdic_bank_failures entry.
// Reuses the generic .vt-filings-*/.vt-shortvol-* CSS — no new styles.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Building2 } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { SAVED_ROWS_LINE, readAtLine } from "@/lib/dataPageWords";
import { dayWords } from "@/lib/dayWords";

interface BankFailure {
  cert: number | null;
  name: string;
  fail_date: string;
  city_state: string | null;
  state: string | null;
  charter_class: string | null;
  restype: string | null;
  assets_k: number | null;
  deposits_k: number | null;
  cost_k: number | null;
  fund: string | null;
  rt: string;
}
interface FailuresResponse {
  kind: string;
  source?: string;
  attribution?: string;
  /** when our server last read the FDIC's list (epoch ms) */
  time?: number;
  /** the source did not answer after a restart: these are saved rows, and the time is not a reading */
  from_saved?: boolean;
  count?: number;
  note?: string;
  warming_up?: boolean;
  failures?: BankFailure[];
}

// Amounts arrive in $ thousands, as published (assets_k/deposits_k/cost_k) —
// same "state the published unit" convention as treasuryDts.tsx's $M lines.
const fmtK = (n: number | null | undefined) =>
  n == null ? "—" : `$${n.toLocaleString(undefined, { maximumFractionDigits: 0 })}K`;

/** FDIC's two event types, in words. */
const TYPE_WORDS: Record<string, string> = { FAILURE: "Failed", ASSISTANCE: "Received FDIC help" };

export default function BankFailuresView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FailuresResponse>("/api/data/bank-failures");
  const data = feed.data;

  // Newest failure first — a Friday-evening event feed, most-recent-first
  // is the natural read order (same convention as fdaEvents.tsx's approvals).
  const failures = useMemo(() => {
    return (data?.failures || []).slice().sort((a, b) => b.fail_date.localeCompare(a.fail_date));
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="FDIC bank failures">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Building2 size={16} />
        <div>
          <h1 className="vt-filings-title">US bank failures</h1>
          <div className="vt-filings-sub">
            {feed.warming || !data ? "The most recent US banks" : `The ${failures.length} most recent US banks`} to fail or need FDIC help, newest first.{" "}
            {data?.from_saved ? SAVED_ROWS_LINE : readAtLine("List last read", data?.time)}{" "}
            <a href="https://banks.data.fdic.gov/docs/" target="_blank" rel="noreferrer">Source: FDIC Bank Data API <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Most of these were small local banks with no traded stock. Assets and deposits are the figures the FDIC
            reports for each bank, in thousands of dollars. "Estimated cost" is what the FDIC expects its insurance fund to
            lose. It stays blank until the FDIC publishes an estimate, so a blank does not mean zero.
          </div>
          <div className="vt-filings-sub">
            For a very recent failure, the assets and deposits can be newer than the bank's last published quarterly report.
            This shows the reported events. It is not a forecast.
          </div>

          {failures.length === 0 && <div className="vt-filings-state">The FDIC's list came back empty.</div>}

          {failures.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Date failed</th><th>Bank</th><th>State</th><th>Type</th>
                    <th className="num">Assets</th><th className="num">Deposits</th><th className="num">Estimated cost</th>
                  </tr>
                </thead>
                <tbody>
                  {failures.map((f) => (
                    <tr key={`${f.cert ?? f.name}-${f.fail_date}`}>
                      <td data-l="Date failed">{dayWords(f.fail_date)}</td>
                      <td data-l="Bank">{f.name}</td>
                      <td data-l="State">{f.state || "—"}</td>
                      <td data-l="Type">{TYPE_WORDS[f.restype ?? ""] ?? f.restype ?? "—"}</td>
                      <td data-l="Assets" className="num">{fmtK(f.assets_k)}</td>
                      <td data-l="Deposits" className="num">{fmtK(f.deposits_k)}</td>
                      <td data-l="Estimated cost" className="num">{fmtK(f.cost_k)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
