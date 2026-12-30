// Company accounts as filed (#/data/xbrl-fundamentals): numbers companies
// reported to the SEC, read every night (server/xbrlFrames.ts). The figures and
// the line on the last read come from lib/fundamentalsView.ts (tested).
// Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { ArrowLeft, ExternalLink, Building2 } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import {
  amountPair, changedNumbers, changeLine, companyTitle, conceptLabel, conceptRows, countText, factRows, fmtPct, lookupProblem,
  LOOKUP_WORDS, missingCountsLine, periodLabel, periodWithEnd, revisionPct, runLine,
  type CompanyPayload, type FundamentalsPayload, type LookupProblem,
} from "../lib/fundamentalsView";
import { dayWords } from "@/lib/dayWords";
import { asLookup, readKept, writeKept } from "@/lib/keptInSession";

/** the company looked up here, kept for this browser tab */
const KEPT = "vt-lookup-fundamentals";

const FIELD_STYLE = { background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 5, color: "var(--text-primary)", padding: "5px 8px" } as const;
const REVISIONS_SHOWN = 25;

export default function XbrlFundamentalsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FundamentalsPayload>("/api/data/xbrl-fundamentals");
  const data = feed.data;
  const [query, setQuery] = useState(() => readKept(KEPT, asLookup) ?? "");
  const [company, setCompany] = useState<CompanyPayload | null>(null);
  const [lookup, setLookup] = useState<"idle" | "loading" | LookupProblem>("idle");
  const [allRevisions, setAllRevisions] = useState(false);


  const concepts = data?.concepts ?? [];
  const rows = useMemo(() => (data ? conceptRows(data) : []), [data]);
  const missing = missingCountsLine(rows, !!data?.last_run);
  const { changed: revisions, sameNumber } = useMemo(() => changedNumbers(data?.revisions ?? []), [data]);
  const shownRevisions = allRevisions ? revisions : revisions.slice(0, REVISIONS_SHOWN);
  const facts = useMemo(() => (company ? factRows(company, concepts) : []), [company, concepts]);

  const onLookup = (e: FormEvent) => { e.preventDefault(); void search(query); };
  const search = async (typed: string) => {
    const q = typed.trim();
    if (!q) return;
    writeKept(KEPT, q);
    setLookup("loading");
    setCompany(null);
    try {
      const r = await fetch(`/api/data/xbrl-fundamentals/company?q=${encodeURIComponent(q)}`);
      if (!r.ok) {
        const body: unknown = await r.json().catch(() => null); // an outage page is not JSON
        setLookup(lookupProblem(r.status, body));
        return;
      }
      setCompany(await r.json());
      setLookup("idle");
    } catch {
      setLookup("error");
    }
  };
  // a refresh of the page opens the same company again
  useEffect(() => { if (query) void search(query); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="vt-filings-page" role="region" aria-label="Company fundamentals as filed with the SEC">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Building2 size={16} />
        <div>
          <h1 className="vt-filings-title">Company fundamentals, as filed with the SEC</h1>
          <div className="vt-filings-sub">
            What companies reported in their own quarterly and annual filings. We read them every night.{" "}
            <a href="https://www.sec.gov/search-filings/edgar-application-programming-interfaces" target="_blank" rel="noreferrer">SEC EDGAR <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      {/* before the first night's read the page has its own words for an empty record */}
      <FeedBody feed={{ ...feed, warming: false }}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub" data-vt-fundamentals-run>{runLine(data, Date.now())}</div>
          {changeLine(data) && <div className="vt-filings-sub">{changeLine(data)}</div>}

          <h2 className="vt-filings-title" style={{ fontSize: 14 }}>Look up a company</h2>
          <form className="vt-filings-sub" onSubmit={onLookup} style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="text" aria-label="Ticker or CIK" placeholder="Ticker or SEC number (CIK)" value={query}
              onChange={(e) => { setQuery(e.target.value); if (!e.target.value) writeKept(KEPT, null); }} style={{ ...FIELD_STYLE, flex: "1 1 200px", minWidth: 0 }}
            />
            <button type="submit" className="vt-icon-btn" style={{ width: "auto", padding: "5px 12px" }} disabled={lookup === "loading" || data.warming_up}>
              {lookup === "loading" ? "Looking…" : "Show numbers"}
            </button>
            <span className="sr-only" role="status">
              {lookup === "loading" ? "Looking" : lookup === "none" ? LOOKUP_WORDS.none : company ? `${companyTitle(company)}: ${facts.length === 0 ? "nothing on file" : `${facts.length} figures`}` : ""}
            </span>
          </form>
          {data.warming_up && <div className="vt-filings-state">Nothing is recorded yet, so there is nothing to look up.</div>}
          {lookup === "none" && <div className="vt-filings-state">{LOOKUP_WORDS.none}</div>}
          {(lookup === "tickers" || lookup === "error") && (
            <div className="vt-filings-state" role="alert">
              {LOOKUP_WORDS[lookup]}{" "}
              <button type="button" className="vt-feed-retry" onClick={() => void search(query)}>Try again</button>
            </div>
          )}
          {company && facts.length === 0 && (
            <div className="vt-filings-state">{companyTitle(company)}: none of the {concepts.length} items that we record is on file for this company.</div>
          )}
          {company && facts.length > 0 && (
            <>
              <h2 className="vt-filings-title" data-vt-fundamentals-company style={{ fontSize: 14 }}>{companyTitle(company)}</h2>
              <div className="vt-filings-sub">The number is the one the SEC held when we last read it. The link opens the filing that it comes from.</div>
              <div className="vt-filings-tablewrap vt-tablewrap-flow">
                <table className="vt-filings-table">
                  <thead><tr><th>Item</th><th>Period</th><th>Period end</th><th className="num">Reported</th><th>Filing</th></tr></thead>
                  <tbody>
                    {facts.map((f) => (
                      <tr key={f.key}>
                        <td data-l="Item">{f.label}</td>
                        <td data-l="Period">{f.period}</td>
                        <td data-l="Period end">{f.end}</td>
                        <td data-l="Reported" className="num">{f.amount}</td>
                        <td data-l="Filing"><a href={f.filing} target="_blank" rel="noreferrer">open <ExternalLink size={11} /></a></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          <h2 className="vt-filings-title" style={{ fontSize: 14 }}>Numbers that changed after we recorded them</h2>
          {revisions.length === 0 && (
            <div className="vt-filings-state">
              None yet. A change appears here when a later filing reports a different number for a period already on record.
            </div>
          )}
          {revisions.length > 0 && (
            <div className="vt-filings-tablewrap vt-tablewrap-flow">
              <table className="vt-filings-table">
                <thead><tr><th>Seen</th><th>Company</th><th>Item</th><th>Period</th><th className="num">Was</th><th className="num">Now</th><th className="num">Change</th><th>Filings</th></tr></thead>
                <tbody>
                  {shownRevisions.map((r) => {
                    const [was, now] = amountPair(r.prev_val, r.val, r.unit);
                    return (
                    <tr key={`${r.seen}-${r.cik}-${r.tag}-${r.period}`}>
                      <td data-l="Seen">{dayWords(r.seen.slice(0, 10))}</td>
                      <td data-l="Company">{r.name ?? `CIK ${r.cik}`}{r.ticker ? ` (${r.ticker})` : ""}</td>
                      <td data-l="Item">{conceptLabel(r.tag, concepts)}</td>
                      <td data-l="Period">{periodWithEnd(r.period, r.end)}</td>
                      <td data-l="Was" className="num">{was}</td>
                      <td data-l="Now" className="num">{now}</td>
                      <td data-l="Change" className="num">{fmtPct(revisionPct(r.prev_val, r.val))}</td>
                      <td data-l="Filings">
                        <span>
                          {r.prev_filing && <><a href={r.prev_filing} target="_blank" rel="noreferrer">before</a>{" · "}</>}
                          <a href={r.filing} target="_blank" rel="noreferrer">after</a>
                        </span>
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {!allRevisions && revisions.length > REVISIONS_SHOWN && (
            <button type="button" className="vt-icon-btn" style={{ width: "auto", padding: "4px 10px" }} onClick={() => setAllRevisions(true)}>
              Show all {revisions.length} recorded changes
            </button>
          )}

          {sameNumber > 0 && (
            <div className="vt-filings-sub">
              {sameNumber === 1 ? "One more entry is" : `${sameNumber.toLocaleString("en-US")} more entries are`} left out, because only the period's end date changed and the number stayed the same.
            </div>
          )}

          <h2 className="vt-filings-title" style={{ fontSize: 14 }}>What is recorded</h2>
          <div className="vt-filings-sub">
            Many companies' quarters don't end with the calendar quarter. The SEC puts each one in the calendar quarter it is
            nearest to, so figures can appear under a quarter that has not ended yet.
          </div>
          {missing && <div className="vt-filings-sub">{missing}</div>}
          <div className="vt-filings-tablewrap vt-tablewrap-flow">
            <table className="vt-filings-table">
              <thead><tr><th>Item</th><th>Newest quarter</th><th className="num">Companies</th><th className="num">New last read</th><th className="num">Changed last read</th></tr></thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={c.tag}>
                    <td data-l="Item">{c.label}</td>
                    <td data-l="Newest quarter">{c.newestPeriod ? periodLabel(c.newestPeriod) : "—"}</td>
                    <td data-l="Companies" className="num">{countText(c.companies)}</td>
                    <td data-l="New last read" className="num">{countText(c.added)}</td>
                    <td data-l="Changed last read" className="num">{countText(c.revised)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-sub vt-streams-foot">
            These are the companies' own figures, taken from their quarterly and annual filings (10-Q and 10-K). "Seen" is the
            night we first read a value, not the day it was filed. A change means that a later filing reports a different number
            for the same period. This shows the reported numbers. It is not a forecast.
            {data.nights ? ` We have read them on ${data.nights} night${data.nights === 1 ? "" : "s"}.` : ""} Source: {data.attribution ?? "SEC EDGAR"}, public domain.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
