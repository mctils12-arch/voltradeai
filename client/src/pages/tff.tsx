// Futures positions by trader type (#/data/tff): the CFTC's weekly Traders in
// Financial Futures report (server/cftcTff.ts). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Scale } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";

interface TffMarket {
  report_date: string;
  market: string;
  code: string;
  commodity: string | null;
  open_interest: number | null;
  dealer_long: number | null;
  dealer_short: number | null;
  asset_mgr_long: number | null;
  asset_mgr_short: number | null;
  lev_money_long: number | null;
  lev_money_short: number | null;
  other_rept_long: number | null;
  other_rept_short: number | null;
}
interface TffResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  report_date?: string;
  count?: number;
  warming_up?: boolean;
  markets?: TffMarket[];
}

const fmt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString());
const pct = (n: number | null | undefined) => (n == null ? "—" : `${(n * 100).toFixed(1)}%`);

/** A tiny market can show a huge ratio on a few contracts, so the list has a floor. */
const OI_FLOOR = 1000;
const TOP_CAP = 30;

export default function TffView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<TffResponse>("/api/data/tff");
  const data = feed.data;

  const ranked = useMemo(() => {
    return (data?.markets || [])
      .map((m) => {
        const levNet = (m.lev_money_long != null && m.lev_money_short != null) ? m.lev_money_long - m.lev_money_short : null;
        const levNetPctOi = (levNet != null && m.open_interest) ? levNet / m.open_interest : null;
        const dealerNet = (m.dealer_long != null && m.dealer_short != null) ? m.dealer_long - m.dealer_short : null;
        return { ...m, levNet, levNetPctOi, dealerNet };
      })
      .filter((m) => (m.open_interest ?? 0) >= OI_FLOOR && m.levNetPctOi != null)
      .sort((a, b) => Math.abs(b.levNetPctOi!) - Math.abs(a.levNetPctOi!))
      .slice(0, TOP_CAP);
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="CFTC Traders in Financial Futures">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Scale size={16} />
        <div>
          <h1 className="vt-filings-title">Financial futures: who holds what (CFTC)</h1>
          <div className="vt-filings-sub">
            Positions of dealers and leveraged funds in stock index, interest rate and currency futures.{" "}
            {data?.report_date ? `${data.count ?? 0} markets as of ${dayWords(data.report_date)}. ` : ""}
            <a href="https://publicreporting.cftc.gov/" target="_blank" rel="noreferrer">CFTC Public Reporting <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Positions are usually as of Tuesday and come out on Friday. Around a holiday both can be a day off. Futures only, options are not included. Leveraged funds are
            mostly hedge funds. A negative number means that the group holds more short contracts than long ones.
          </div>
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. We tested whether extreme positions by leveraged funds
            tend to reverse, on seven funds that follow these markets. As a general rule they did not (August 2026).
          </div>

          <div className="vt-filings-sub vt-shortvol-topheader">
            The {ranked.length || TOP_CAP} markets where leveraged funds lean furthest one way, counting only markets with at least {OI_FLOOR.toLocaleString()} open contracts.
          </div>
          {ranked.length === 0 && <div className="vt-filings-state">No market was large enough to list this week.</div>}
          {ranked.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Market</th><th>Commodity</th><th className="num">Open interest</th>
                    <th className="num">Leveraged funds, net</th><th className="num">Net, share of open interest</th><th className="num">Dealers, net</th>
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((r) => (
                    <tr key={r.code}>
                      <td data-l="Market"><span className="vt-filings-ticker">{r.market}</span></td>
                      <td data-l="Commodity">{r.commodity || "—"}</td>
                      <td data-l="Open interest" className="num">{fmt(r.open_interest)}</td>
                      <td data-l="Leveraged funds, net" className="num">{fmt(r.levNet)}</td>
                      <td data-l="Net, share of open interest" className="num">{pct(r.levNetPctOi)}</td>
                      <td data-l="Dealers, net" className="num">{fmt(r.dealerNet)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "CFTC Traders in Financial Futures"}, public domain.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
