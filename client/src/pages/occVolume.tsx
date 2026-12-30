// Options volume (#/data/occ-volume): OCC's daily cleared contracts for the
// busiest names, by who traded. What each column counts is in lib/occBasis.ts
// (tested against server/occVolume.ts). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, TrendingDown } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { OCC_BASIS, customerCallShare } from "@/lib/occBasis";
import { dayWords } from "@/lib/dayWords";

interface UnderlyingStat {
  underlying: string;
  cust_put: number;
  cust_call: number;
  mm_put: number;
  mm_call: number;
  total_cleared: number;
}
interface OccVolumeResponse {
  kind?: string;
  source?: string;
  attribution?: string;
  time?: number;
  report_date?: string;
  underlyings?: number;
  count?: number;
  top?: UnderlyingStat[];
  warming_up?: boolean;
}

const num = (n: number) => Math.round(n).toLocaleString();

export default function OccVolumeView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<OccVolumeResponse>("/api/data/occ-volume");
  const data = feed.data;

  const top = data?.top ?? [];

  return (
    <div className="vt-filings-page" role="region" aria-label="OCC daily options cleared volume">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingDown size={16} />
        <div>
          <h1 className="vt-filings-title">Options volume by who traded (OCC)</h1>
          <div className="vt-filings-sub">
            Contracts cleared in one trading day, published the night after.{" "}
            {data?.report_date ? `Report of ${dayWords(data.report_date)}. ` : ""}
            <a href="https://www.theocc.com/market-data/market-data-reports/volume-and-open-interest/volume-query" target="_blank" rel="noreferrer">OCC volume query <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            {data.underlyings != null ? `Options on ${num(data.underlyings)} stocks, funds and indexes traded that day. This list shows the ${top.length} busiest.` : ""}
          </div>
          <div className="vt-filings-sub" data-vt-occ-basis>{OCC_BASIS}</div>
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. We tested whether names with mostly customer calls do
            better afterwards. Over 5 and 20 days they did worse than names with mostly puts, on 16 weekly samples from early
            2026. That is too little to rely on in either direction, so we don't use it.
          </div>

          {top.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Name</th><th className="num">Total contracts</th>
                    <th className="num">Customer calls</th><th className="num">Customer puts</th>
                    <th className="num">Calls, share of customers</th>
                    <th className="num">Market maker calls</th><th className="num">Market maker puts</th>
                  </tr>
                </thead>
                <tbody>
                  {top.map((r) => (
                    <tr key={r.underlying}>
                      <td data-l="Name"><span className="vt-filings-ticker">{r.underlying}</span></td>
                      <td data-l="Total contracts" className="num">{num(r.total_cleared)}</td>
                      <td data-l="Customer calls" className="num">{num(r.cust_call)}</td>
                      <td data-l="Customer puts" className="num">{num(r.cust_put)}</td>
                      <td data-l="Calls, share of customers" className="num">{customerCallShare(r.cust_call, r.cust_put)}</td>
                      <td data-l="Market maker calls" className="num">{num(r.mm_call)}</td>
                      <td data-l="Market maker puts" className="num">{num(r.mm_put)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="vt-filings-state">The newest report holds no trades.</div>
          )}
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "The Options Clearing Corporation (OCC) daily volume"}.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
