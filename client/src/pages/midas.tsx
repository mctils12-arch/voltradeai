// Market structure by stock (#/data/midas): SEC MIDAS ranks and ratios as the
// SEC publishes them (server/secMidas.ts). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Radar } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { quarterFileLabel } from "@/lib/filePeriod";
import { dayWords } from "@/lib/dayWords";

interface MidasWatchRow {
  ticker: string;
  mcapRank: number;
  cancelToTrade: number | null;
  hiddenRatePct: number | null;
  oddLotRatePct: number | null;
}
interface MidasSummary {
  period: string;
  kind_counts: { stock: number; etf: number };
  newest_date: string;
  rows: number;
  smallcap_watch: MidasWatchRow[];
  smallcap_max_rank: number;
  min_trades_for_hidden: number;
  top_cap: number;
}
interface MidasResponse {
  kind: string;
  source?: string;
  attribution?: string;
  warming_up?: boolean;
  summary?: MidasSummary;
}

const num = (n: number) => n.toLocaleString();
const ratio2 = (n: number | null) => (n == null ? "—" : n.toFixed(2));
const pct1 = (n: number | null) => (n == null ? "—" : `${n.toFixed(1)}%`);

export default function MidasView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<MidasResponse>("/api/data/microstructure");
  const data = feed.data;

  const s = data?.summary;

  return (
    <div className="vt-filings-page" role="region" aria-label="Market microstructure (SEC MIDAS)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Radar size={16} />
        <div>
          <h1 className="vt-filings-title">How small stocks trade (SEC MIDAS)</h1>
          <div className="vt-filings-sub">
            Cancelled, hidden and odd-lot trading by stock. The SEC releases one file a quarter, several months late.{" "}
            {s ? `Now showing ${quarterFileLabel(s.period)}, newest day ${dayWords(s.newest_date)}. ` : ""}
            <a href="https://www.sec.gov/data-research/sec-markets-data/market-structure-data-security-exchange" target="_blank" rel="noreferrer">SEC market structure data (MIDAS) <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed} warming="The server is reading the SEC's quarterly files. They are large, so this can take a few minutes.">
      {data && (
        <div className="vt-shortvol-body">
          {s && (
            <div className="vt-filings-sub">
              {`The file holds ${num(s.kind_counts.stock)} rows for stocks and ${num(s.kind_counts.etf)} rows for funds, one for each stock or fund on each trading day of the quarter.`}
            </div>
          )}
          <div className="vt-filings-sub">
            This shows the SEC's own numbers. It is not a forecast. We tested whether high readings predict weaker returns
            in small companies. They did not (August 2026).
          </div>

          {s && s.smallcap_watch.length > 0 ? (
            <>
              <div className="vt-filings-sub">
                {`The list holds the smallest companies, size groups 1 to ${s.smallcap_max_rank} of 10, with at least ${num(s.min_trades_for_hidden)} trades on ${dayWords(s.newest_date)}. The stocks with the most cancelled orders per trade come first.`}
              </div>
              <div className="vt-filings-tablewrap">
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      <th>Ticker</th><th className="num">Size group (1 smallest)</th><th className="num">Orders cancelled per trade</th>
                      <th className="num">Hidden trades</th><th className="num">Odd-lot trades</th>
                    </tr>
                  </thead>
                  <tbody>
                    {s.smallcap_watch.map((r) => (
                      <tr key={r.ticker}>
                        <td data-l="Ticker"><span className="vt-filings-ticker">{r.ticker}</span></td>
                        <td data-l="Size group (1 smallest)" className="num">{r.mcapRank}/10</td>
                        <td data-l="Orders cancelled per trade" className="num">{ratio2(r.cancelToTrade)}</td>
                        <td data-l="Hidden trades" className="num">{pct1(r.hiddenRatePct)}</td>
                        <td data-l="Odd-lot trades" className="num">{pct1(r.oddLotRatePct)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="vt-filings-state">No small company in the newest file had enough trades to list.</div>
          )}
          <div className="vt-filings-sub vt-streams-foot">
            Hidden trades run against orders that were not displayed. Odd-lot trades are for fewer than 100 shares.
            Source: {data.attribution ?? "U.S. Securities and Exchange Commission (MIDAS)"}, public domain.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
