// Federal contract awards (#/data/contracts): the largest contract actions of
// the last few days from USAspending.gov (server/usaSpending.ts). The server
// sends the 500 largest of what it holds and the 500 largest by listed companies; the counts are worded in
// lib/contractsView.ts (tested). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, ExternalLink, Handshake, Search } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { PAGE_ROWS, contractsHeldLine, contractsLine, contractsLoadedLine, noAwardsLine, shownLine } from "@/lib/contractsView";

interface ContractTxn {
  aid: string;
  piid: string | null;
  ad: string | null;
  amt: number;
  r: string | null;
  pn: string | null;
  tkr: string | null;
  ag: string | null;
  sub: string | null;
  desc: string | null;
  rt: string;
}
interface ContractsResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  count?: number;
  /** how many of all held match a listed company, and how many of those are in this answer */
  listed_count?: number;
  listed_sent?: number;
  warming_up?: boolean;
  contracts?: ContractTxn[];
}

const fmtUsd = (n: number | null | undefined) => {
  if (n == null || Number.isNaN(n)) return "—";
  const sign = n < 0 ? "-" : "";
  const abs = Math.abs(n);
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(0)}K`;
  return `${sign}$${abs.toFixed(0)}`;
};

export default function UsaspendingContractsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<ContractsResponse>("/api/data/contracts");
  const data = feed.data;
  const [query, setQuery] = useState("");
  const [matchedOnly, setMatchedOnly] = useState(true);


  // every award that fits the search, and then those of listed companies only
  const found = useMemo(() => {
    const q = query.trim().toUpperCase();
    return (data?.contracts || [])
      .filter((c) => {
        if (!q) return true;
        return (c.tkr || "").toUpperCase().includes(q)
          || (c.r || "").toUpperCase().includes(q)
          || (c.pn || "").toUpperCase().includes(q)
          || (c.ag || "").toUpperCase().includes(q);
      })
      .slice()
      .sort((a, b) => Math.abs(b.amt) - Math.abs(a.amt));
  }, [data, query]);
  const matching = useMemo(() => (matchedOnly ? found.filter((c) => !!c.tkr) : found), [found, matchedOnly]);
  const rows = matching.slice(0, PAGE_ROWS);

  const matchedCount = useMemo(
    () => (data?.contracts || []).filter((c) => !!c.tkr).length,
    [data],
  );

  const total = data?.count ?? data?.contracts?.length ?? 0;
  const loadedLine = data?.contracts && data.listed_count != null
    ? contractsLoadedLine({ total, sent: data.contracts.length, listedTotal: data.listed_count, listedSent: data.listed_sent ?? matchedCount }, matchedOnly)
    : "";

  return (
    <div className="vt-filings-page" role="region" aria-label="USAspending federal contract awards">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Handshake size={16} />
        <div>
          <h1 className="vt-filings-title">Federal contract awards</h1>
          <div className="vt-filings-sub">
            Contracts and changes to contracts of $25,000 or more.{" "}
            {data?.contracts && !feed.warming ? `${data.listed_count != null ? contractsHeldLine(total, data.listed_count) : contractsLine(total, data.contracts.length, matchedCount)} ` : ""}
            <a href="https://www.usaspending.gov/" target="_blank" rel="noreferrer">USAspending.gov <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. We tested whether small companies do better after winning a
            contract that is large for their size. They did not (August 2026).
          </div>
          <div className="vt-filings-sub">
            A ticker is shown only when the name of the winner, or of its parent, matches a listed company exactly. The date
            is the day we first saw the award. The Defense Department publishes about 90 days after signing, so a new row can
            be an older deal. The amount is for this action only, not for the whole contract, and a negative amount means that
            money was taken back.
          </div>

          <form className="vt-filings-filters" onSubmit={(e) => e.preventDefault()}>
            <input
              type="search"
              className="vt-earnings-search"
              placeholder="Search ticker, recipient, or agency…"
              aria-label="Search contracts by ticker, recipient, or agency"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <label className="vt-filings-filter" style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input type="checkbox" checked={matchedOnly} onChange={(e) => setMatchedOnly(e.target.checked)} />
              Listed companies only
            </label>
            <span className="vt-filings-count">
              {shownLine(rows.length, matching.length)}
            </span>
          </form>

          {loadedLine && <div className="vt-filings-sub">{loadedLine}</div>}

          {rows.length === 0 && (
            <div className="vt-filings-state">
              {noAwardsLine(data.contracts?.length ?? 0, matchedOnly, !!query.trim(), found.length)}
            </div>
          )}

          {rows.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>First seen</th><th>Recipient</th><th>Ticker</th><th>Agency</th>
                    <th className="num">Amount</th><th>Description</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((c) => (
                    <tr key={c.aid + c.rt}>
                      <td data-l="First seen">{c.rt}</td>
                      <td data-l="Recipient">{c.pn || c.r || "—"}</td>
                      <td data-l="Ticker">{c.tkr ? <span className="vt-filings-ticker">{c.tkr}</span> : "—"}</td>
                      <td data-l="Agency">{c.ag || "—"}</td>
                      <td data-l="Amount" className="num">{fmtUsd(c.amt)}</td>
                      <td data-l="Description">{c.desc ? (c.desc.length > 80 ? `${c.desc.slice(0, 80)}…` : c.desc) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="vt-filings-sub vt-streams-foot">{data.attribution ?? "Source: USAspending.gov, U.S. Department of the Treasury"}.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
