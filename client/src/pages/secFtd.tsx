// Fails to deliver (#/data/ftd): the SEC's half-month files of shares sold but
// not delivered (server/secFtd.ts). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, TrendingDown } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { halfMonthLabel } from "@/lib/filePeriod";
import { dayWords } from "@/lib/dayWords";

interface FtdTopRow {
  symbol: string;
  name: string;
  qty: number;
  price: number | null;
}
interface FtdSummary {
  period: string;
  settlement_dates: number;
  newest_date: string;
  rows: number;
  top_fails: FtdTopRow[];
  qty_floor: number;
  top_cap: number;
}
interface FtdResponse {
  kind: string;
  source?: string;
  attribution?: string;
  warming_up?: boolean;
  summary?: FtdSummary;
}

const num = (n: number) => n.toLocaleString();
const price2 = (n: number | null) => (n == null ? "—" : `$${n.toFixed(2)}`);

export default function SecFtdView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FtdResponse>("/api/data/ftd");
  const data = feed.data;

  const s = data?.summary;

  return (
    <div className="vt-filings-page" role="region" aria-label="Fails-to-deliver (SEC CNS)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingDown size={16} />
        <div>
          <h1 className="vt-filings-title">Fails to deliver (SEC)</h1>
          <div className="vt-filings-sub">
            Shares that were sold but not delivered on time.{" "}
            {s ? `File for the ${halfMonthLabel(s.period)}, newest day ${dayWords(s.newest_date)}. ` : ""}
            <a href="https://www.sec.gov/data/foiadocsfailsdatahtm" target="_blank" rel="noreferrer">SEC fails-to-deliver data <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed} warming="The server is reading the SEC's newest file. It is large, so this can take a few minutes.">
      {data && (
        <div className="vt-shortvol-body">
          {s && (
            <div className="vt-filings-sub">
              {`This half month covers ${num(s.settlement_dates)} settlement days and ${num(s.rows)} rows.`}
            </div>
          )}
          <div className="vt-filings-sub">
            The figure is the balance still undelivered on that day, not new fails that day. The SEC publishes it two and a
            half to four and a half weeks later. This shows the reported numbers. It is not a forecast. Many traders already
            watch this list, and a large balance does not mean that a squeeze is coming.
          </div>

          {s && s.top_fails.length > 0 ? (
            <>
              <div className="vt-filings-sub">
                {`The largest balances on ${dayWords(s.newest_date)}, counting only those of at least ${num(s.qty_floor)} shares.`}
              </div>
              <div className="vt-filings-tablewrap">
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      <th>Ticker</th><th>Name</th><th className="num">Undelivered shares</th><th className="num">Price</th>
                    </tr>
                  </thead>
                  <tbody>
                    {s.top_fails.map((r) => (
                      <tr key={r.symbol}>
                        <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
                        <td data-l="Name">{r.name}</td>
                        <td data-l="Undelivered shares" className="num">{num(r.qty)}</td>
                        <td data-l="Price" className="num">{price2(r.price)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="vt-filings-state">No balance reached the minimum size on the newest day.</div>
          )}
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "U.S. Securities and Exchange Commission (CNS fails-to-deliver)"}, public domain.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
