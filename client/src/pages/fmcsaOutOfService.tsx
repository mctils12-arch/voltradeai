// FmcsaOosView — FMCSA Out-of-Service (OOS) orders, #/data/fmcsa-oos.
// server/fmcsaOutOfService.ts (EDGE DOCTRINE #1, built + archived
// 2026-09-28, RAW per CLAUDE.md's RAW OVERLAYS vs SIGNALS rule — an
// enforcement-action log, no predictive claim) shipped API + archive only,
// deferring the client view to "not this session" (its own filed NEXT(3),
// research/open_questions.md) — this is that session. Reuses the generic
// .vt-filings-*/.vt-shortvol-* CSS every other RAW table view already uses.
//
// Not a spatial layer: this dataset carries no lat/lon (dot_number,
// legal_name, dates, reason, status only — no carrier address field in the
// upstream Socrata dataset), so it launches as a page-wide dashboard from
// the streams panel top, same as dtcc-swaps/un-comtrade, not a map layer.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, ExternalLink, Truck } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { SAVED_ROWS_LINE, readAtLine } from "@/lib/dataPageWords";
import { dayWords } from "@/lib/dayWords";

interface OosRow {
  dot_number: string;
  legal_name: string;
  oos_date: string;
  oos_reason: string | null;
  status: string | null;
  rescind_date: string | null;
}
interface OosPayload {
  kind?: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  /** the source did not answer after a restart: these are saved rows, and the time is not a reading */
  from_saved?: boolean;
  count?: number;
  note?: string;
  orders?: OosRow[];
}

/** The FMCSA's own statuses, in sentence case. */
const STATUS_WORDS: Record<string, string> = { ACTIVE: "Active", INACTIVE: "Inactive", PENDING: "Pending" };

type StatusFilter = "ACTIVE" | "ALL";
const DEFAULT_LIMIT = 50;

export default function FmcsaOosView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<OosPayload>("/api/data/fmcsa-oos");
  const data = feed.data;
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("ACTIVE");
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);

  const orders = data?.orders ?? [];
  const activeCount = useMemo(() => orders.filter((o) => o.status === "ACTIVE").length, [orders]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return orders
      .filter((o) => statusFilter === "ALL" || o.status === "ACTIVE")
      .filter((o) => !q || o.legal_name.toLowerCase().includes(q) || o.dot_number.includes(q))
      // most-recent first; the API returns oos_date ASC for its own
      // window-cutoff logic, not for display order.
      .slice().sort((a, b) => (a.oos_date < b.oos_date ? 1 : a.oos_date > b.oos_date ? -1 : 0));
  }, [orders, statusFilter, query]);

  const visible = showAll ? filtered : filtered.slice(0, DEFAULT_LIMIT);

  return (
    <div className="vt-filings-page" role="region" aria-label="FMCSA out-of-service orders">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Truck size={16} />
        <div>
          <h1 className="vt-filings-title">Truck and bus companies ordered off the road (FMCSA)</h1>
          <div className="vt-filings-sub">
            Out-of-service orders issued in the last 45 days. Such an order bars a company from operating.{" "}
            {data?.from_saved ? SAVED_ROWS_LINE : readAtLine("List last read", data?.time)}{" "}
            <a href="https://ai.fmcsa.dot.gov/SMS/" target="_blank" rel="noreferrer">Source: FMCSA <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && orders.length === 0 && (
        <div className="vt-filings-state">No orders were issued in the last 45 days.</div>
      )}

      {data && orders.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            {orders.length.toLocaleString()} orders. The FMCSA lists {activeCount.toLocaleString()} of them as active. One
            company can have more than one order, and most of these companies are small.
          </div>

          <div className="vt-filings-sub" style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <select
              aria-label="Status filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
              style={{ background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 5, color: "var(--text-primary)", padding: "3px 6px" }}
            >
              <option value="ACTIVE">Active only</option>
              <option value="ALL">All statuses</option>
            </select>
            <input
              type="text"
              aria-label="Search company name or DOT number" placeholder="Search company name or DOT number"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 5, color: "var(--text-primary)", padding: "3px 6px", flex: "1 1 200px" }}
            />
          </div>

          {filtered.length === 0 && <div className="vt-filings-state">No order matches your search.</div>}
          {filtered.length > 0 && (
          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Company</th>
                  <th>DOT number</th>
                  <th>Status</th>
                  <th>Reason</th>
                  <th>Order date</th>
                  <th>Lifted</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((row) => (
                  <tr key={`${row.dot_number}-${row.oos_date}`}>
                    <td data-l="Company">{row.legal_name || "—"}</td>
                    <td data-l="DOT number">{row.dot_number}</td>
                    <td data-l="Status">{STATUS_WORDS[row.status ?? ""] ?? row.status ?? "—"}</td>
                    <td data-l="Reason">{row.oos_reason ?? "—"}</td>
                    <td data-l="Order date">{dayWords(row.oos_date)}</td>
                    <td data-l="Lifted">{dayWords(row.rescind_date) || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          )}

          {!showAll && filtered.length > DEFAULT_LIMIT && (
            <button type="button" className="vt-icon-btn" style={{ width: "auto", padding: "4px 10px" }} onClick={() => setShowAll(true)}>
              Show all {filtered.length.toLocaleString()} matching orders
            </button>
          )}

          <div className="vt-filings-sub vt-streams-foot">
            Source: {data.attribution ?? "FMCSA Out-of-Service Orders"}. We check for new orders every six hours. If an order is
            lifted more than 45 days after it was issued, that change does not reach this page. This shows the reported
            orders. It is not a forecast.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
