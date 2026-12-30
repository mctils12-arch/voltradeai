// EarningsView — the full 8-K earnings-language view (#/data/earnings).
// DESIGN.md-governed: readable at 390/768/1440, designed empty/loading/error
// states, theme tokens only. Data: /api/data/earnings-language/history
// (accumulated archive, began 2026-07-04) merged with the live poll cache.
// RAW as-filed display — every card links to the actual SEC filing + exhibit.
// The header states the UTC archive days actually loaded (the route pages by
// whole days under a 500-release cap: in an earnings week 30 days asked for
// is about a week loaded) and the footer walks to the older days.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, FileText } from "lucide-react";
import { coverageWords, loadOlderLabel, type FilingHistoryMeta } from "@/lib/filingCoverage";
import { FeedBody } from "@/lib/feed";
import { filingFeed, useWarmRetry, withFilingRetry } from "@/lib/filingFeed";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { useFilingHistory } from "@/lib/useFilingHistory";
import { dayWords } from "@/lib/dayWords";

interface EarningsRow {
  accession: string;
  cik: string;
  companyName: string;
  filedAt: string | null;
  itemCodes: string[];
  indexUrl: string;
  exhibitUrl: string;
  text: string;
  textLength: number;
  truncated: boolean;
}

interface HistoryPayload extends FilingHistoryMeta {
  kind?: string;
  source?: string;
  filings?: EarningsRow[];
}

const EXCERPT_LEN = 480;
/** cards rendered at once; the company filter reaches the rest of what is loaded */
const VISIBLE_CAP = 200;

function EarningsView({ onBack, retry }: { onBack: () => void; retry: () => void }) {
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const { first, filings, coverage, error, loadingOlder, olderError, loadOlder } =
    useFilingHistory<EarningsRow, HistoryPayload>("/api/data/earnings-language/history", "?days=30");
  const feed = filingFeed(first, error, retry);
  useWarmRetry(feed.warming, retry);
  const rows = feed.data && !feed.warming ? filings : null;
  const cards = useRef(new Map<string, HTMLLIElement>());
  const toggle = (id: string, isOpen: boolean) => {
    setExpanded((s) => ({ ...s, [id]: !isOpen }));
    // closing a long release would leave the reader far below its card
    if (isOpen) requestAnimationFrame(() => scrollToDetails(cards.current.get(id), "nearest"));
  };
  const covered = coverageWords(coverage);
  const olderLabel = loadOlderLabel(coverage, loadingOlder);

  const visible = useMemo(() => {
    if (!rows) return [];
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) => (r.companyName || "").toLowerCase().includes(q));
  }, [rows, query]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Earnings language (SEC 8-K)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <FileText size={16} />
        <div>
          <h1 className="vt-filings-title">Company earnings releases (SEC 8-K, Item 2.02)</h1>
          <div className="vt-filings-sub">
            {rows === null ? null : <>{filings.length.toLocaleString()} {filings.length === 1 ? "release" : "releases"}, shown as filed.{" "}</>}
            {covered ? <><span data-vt-coverage>{covered}</span> (counted by the day we saved them, UTC).{" "}</> : null}
            Our records start on {dayWords(first?.archive_start || "2026-07-04")}. These are the written statements only, because
            companies almost never file the question and answer part.{" "}
            <a href="https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K" target="_blank" rel="noreferrer">Source: SEC EDGAR</a>
          </div>
        </div>
        <CopyLink />
      </div>
      <div className="vt-filings-filters">
        <input
          type="search"
          className="vt-earnings-search"
          placeholder="Filter by company name…"
          aria-label="Filter by company name"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {rows !== null && <span className="vt-filings-count">{visible.length.toLocaleString()} {visible.length === 1 ? "release" : "releases"}</span>}
      </div>
      {rows === null && <FeedBody feed={feed}>{null}</FeedBody>}
      {rows !== null && visible.length === 0 && (
        <div className="vt-filings-state">
          {query
            ? "No company with that name filed a release in the days loaded."
            : "No earnings releases were filed in these days. We check for new ones about every 15 minutes."}
        </div>
      )}
      {visible.length > 0 && (
        <div className="vt-earnings-listwrap">
          <ul className="vt-earnings-list">
            {visible.slice(0, VISIBLE_CAP).map((r) => {
              const isOpen = !!expanded[r.accession];
              const showFull = isOpen || r.text.length <= EXCERPT_LEN;
              const body = showFull ? r.text : r.text.slice(0, EXCERPT_LEN).trimEnd() + "…";
              return (
                <li key={r.accession} className="vt-earnings-card" ref={(el) => { if (el) cards.current.set(r.accession, el); else cards.current.delete(r.accession); }}>
                  <div className="vt-earnings-card-head">
                    <span className="vt-earnings-company">{r.companyName}</span>
                    <span className="vt-earnings-date">{dayWords(r.filedAt) || "—"}</span>
                  </div>
                  <div className="vt-earnings-tags">
                    {r.itemCodes.map((c) => <span key={c} className="vt-earnings-itemtag">Item {c}</span>)}
                    {r.truncated && <span className="vt-earnings-itemtag vt-earnings-trunctag">Long release, shortened here</span>}
                  </div>
                  <p className="vt-earnings-text">{body}</p>
                  <div className="vt-earnings-actions">
                    {r.text.length > EXCERPT_LEN && (
                      <button className="vt-earnings-expandbtn"
                              onClick={() => toggle(r.accession, isOpen)}>
                        {isOpen ? "Show less" : r.truncated ? "Read more" : "Read full release"}
                      </button>
                    )}
                    <a href={r.exhibitUrl} target="_blank" rel="noreferrer" className="vt-earnings-linkbtn" aria-label="Open exhibit on SEC.gov">
                      Exhibit <ExternalLink size={13} />
                    </a>
                    <a href={r.indexUrl} target="_blank" rel="noreferrer" className="vt-earnings-linkbtn" aria-label="Open filing index on SEC.gov">
                      Filing <ExternalLink size={13} />
                    </a>
                  </div>
                </li>
              );
            })}
          </ul>
          {visible.length > VISIBLE_CAP && (
            <div className="vt-filings-state">
              Showing the first {VISIBLE_CAP} of {visible.length.toLocaleString()} releases. Filter by company name to find the rest.
            </div>
          )}
        </div>
      )}
      {rows !== null && olderLabel && (
        <div className="vt-filings-older">
          <button className="vt-filings-filter" onClick={loadOlder} disabled={loadingOlder} data-vt-load-older>
            {olderLabel}
          </button>
          {olderError && <span role="status">The older days didn't load. What you see is unchanged. Please try again.</span>}
        </div>
      )}
    </div>
  );
}

export default withFilingRetry<{ onBack: () => void }>(EarningsView);
