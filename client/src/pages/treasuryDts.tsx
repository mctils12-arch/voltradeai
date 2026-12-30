// Treasury daily statement (#/data/treasury-dts): what went in and out of the
// government's cash account that day (server/treasuryDts.ts). Reported numbers
// only, in the statement's own order.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Banknote } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dtsCategoryLabel } from "@/lib/dtsLabel";
import { dayWords } from "@/lib/dayWords";

interface DtsLine {
  record_date: string;
  account_type: string;
  transaction_type: string;
  category: string;
  today_amt: number | null;
  mtd_amt: number | null;
  fytd_amt: number | null;
  src_line: number | null;
  rt: string;
}
interface DtsResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  record_date?: string;
  count?: number;
  warming_up?: boolean;
  lines?: DtsLine[];
}

const fmtM = (n: number | null | undefined) =>
  n == null ? "—" : `$${n.toLocaleString(undefined, { maximumFractionDigits: 0 })}M`;

/** Highlighted in the table: the taxes employers withhold from pay. */
const isWithheldTax = (category: string) => /withheld/i.test(category);

export default function TreasuryDtsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<DtsResponse>("/api/data/dts");
  const data = feed.data;

  const { deposits, withdrawals } = useMemo(() => {
    const lines = data?.lines || [];
    const bySrc = (a: DtsLine, b: DtsLine) => (a.src_line ?? 0) - (b.src_line ?? 0);
    return {
      deposits: lines.filter((l) => l.transaction_type === "Deposits").slice().sort(bySrc),
      withdrawals: lines.filter((l) => l.transaction_type === "Withdrawals").slice().sort(bySrc),
    };
  }, [data]);

  const renderTable = (label: string, rows: DtsLine[]) => (
    <>
      <div className="vt-filings-sub vt-shortvol-topheader">{label}, {rows.length} {rows.length === 1 ? "line" : "lines"} in the statement's own order</div>
      {rows.length === 0 && <div className="vt-filings-state">This statement has no {label.toLowerCase()} lines.</div>}
      {rows.length > 0 && (
        <div className="vt-filings-tablewrap">
          <table className="vt-filings-table">
            <thead>
              <tr>
                <th>Category</th><th>Account</th>
                <th className="num">That day</th><th className="num">Month so far</th><th className="num">Fiscal year so far</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((l) => (
                <tr key={`${l.transaction_type}-${l.src_line}-${l.category}`}
                    style={isWithheldTax(l.category) ? { background: "var(--bg-card-hover)" } : undefined}>
                  <td data-l="Category"><span className="vt-filings-ticker">{dtsCategoryLabel(l.category)}</span></td>
                  <td data-l="Account">{l.account_type}</td>
                  <td data-l="That day" className="num">{fmtM(l.today_amt)}</td>
                  <td data-l="Month so far" className="num">{fmtM(l.mtd_amt)}</td>
                  <td data-l="Fiscal year so far" className="num">{fmtM(l.fytd_amt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );

  return (
    <div className="vt-filings-page" role="region" aria-label="Treasury Daily Statement">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Banknote size={16} />
        <div>
          <h1 className="vt-filings-title">Treasury daily statement</h1>
          <div className="vt-filings-sub">
            Money in and out of the US government's cash account.{" "}
            {data?.record_date ? `Statement of ${dayWords(data.record_date)}, ${data.count ?? 0} lines. ` : ""}
            <a href="https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/deposits-and-withdrawals-of-operating-cash" target="_blank" rel="noreferrer">Treasury Fiscal Data <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Amounts are in millions of dollars, one to two business days after the fact. The statement lists its own totals as
            lines too, so don't add the column up. The highlighted line is income and payroll tax withheld by employers.
          </div>
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. We tested whether growth in withheld taxes tracks growth in
            payrolls. Over the 31 months we had, it did not clearly do so (September 2026).
          </div>
          {renderTable("Deposits", deposits)}
          {renderTable("Withdrawals", withdrawals)}
          <div className="vt-filings-sub vt-streams-foot">Source: U.S. Treasury Fiscal Data, Daily Treasury Statement, Table II, public domain.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
