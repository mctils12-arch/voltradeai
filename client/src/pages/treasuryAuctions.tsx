// US Treasury auctions (#/data/treasury-auctions): results of the last 30 days
// from TreasuryDirect (server/treasuryAuctions.ts). Reported numbers, plus the
// buyers' shares worked out from them.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Tag } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { auctionLabel, auctionRateText, isInflationProtected } from "@/lib/pageFigures";
import { dayWords } from "@/lib/dayWords";

interface AuctionRec {
  cusip: string;
  auction_date: string;
  issue_date: string | null;
  maturity_date: string | null;
  type: string;
  inflation_indexed?: boolean | null;
  floating_rate?: boolean | null;
  term: string | null;
  reopening: boolean | null;
  bid_to_cover: number | null;
  high_yield: number | null;
  high_discount_rate: number | null;
  high_discount_margin?: number | null;
  total_accepted: number | null;
  competitive_accepted: number | null;
  primary_dealer_accepted: number | null;
  direct_accepted: number | null;
  indirect_accepted: number | null;
  dealer_take: number | null;
}
interface AuctionsResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  count?: number;
  warming_up?: boolean;
  auctions?: AuctionRec[];
}

const fmtRatio = (n: number | null | undefined) => (n == null ? "—" : n.toFixed(2));
const pct = (n: number | null | undefined) => (n == null ? "—" : `${(n * 100).toFixed(1)}%`);
/** A buyer group's share of what was accepted in the competitive bidding. */
const shareOf = (part: number | null, whole: number | null): number | null =>
  part != null && whole != null && whole > 0 ? part / whole : null;

const ROW_CAP = 60;

export default function TreasuryAuctionsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<AuctionsResponse>("/api/data/treasury-auctions");
  const data = feed.data;

  const rows = useMemo(() => {
    return (data?.auctions || [])
      .slice()
      .sort((a, b) => b.auction_date.localeCompare(a.auction_date))
      .slice(0, ROW_CAP)
      .map((a) => ({
        ...a,
        direct_take: shareOf(a.direct_accepted, a.competitive_accepted),
        indirect_take: shareOf(a.indirect_accepted, a.competitive_accepted),
      }));
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="US Treasury auction results">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Tag size={16} />
        <div>
          <h1 className="vt-filings-title">US Treasury auctions</h1>
          <div className="vt-filings-sub">
            How much demand each sale of government debt drew, and who bought it.{" "}
            {data?.count != null && !feed.warming ? `${data.count} auctions in the last 30 days. ` : ""}
            <a href="https://www.treasurydirect.gov/auctions/auction-query/" target="_blank" rel="noreferrer">TreasuryDirect <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Bid-to-cover is the amount bid for each dollar sold. A higher number means more demand. Dealers are the banks that
            must bid, direct bidders buy for themselves, and indirect bidders buy through a dealer, foreign central banks
            among them. We work out the three shares from the accepted amounts.
          </div>
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. We don't show the "tail", the gap to the yield expected just
            before the sale, because that yield is paid data.
          </div>

          {rows.some(isInflationProtected) && (
            <div className="vt-filings-sub">
              Inflation-protected securities (TIPS) are sold at a real yield, which is the return on top of inflation. It is
              lower than the other yields for that reason, and the two should not be compared.
            </div>
          )}

          <div className="vt-filings-sub vt-shortvol-topheader">
            {(data.count ?? 0) > rows.length ? `The newest ${rows.length} of ${data.count} results.` : "Newest first."}
          </div>
          {rows.length === 0 && <div className="vt-filings-state">No auction has finished in the last 30 days.</div>}
          {rows.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Date</th><th>Security</th><th className="num">Bid-to-cover</th>
                    <th className="num">High rate</th><th className="num">Dealers' share</th>
                    <th className="num">Direct share</th><th className="num">Indirect share</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.cusip + r.auction_date}>
                      <td data-l="Date"><span className="vt-filings-ticker">{dayWords(r.auction_date)}</span></td>
                      <td data-l="Security">{auctionLabel(r)}</td>
                      <td data-l="Bid-to-cover" className="num">{fmtRatio(r.bid_to_cover)}</td>
                      <td data-l="High rate" className="num">{auctionRateText(r)}</td>
                      <td data-l="Dealers' share" className="num">{pct(r.dealer_take)}</td>
                      <td data-l="Direct share" className="num">{pct(r.direct_take)}</td>
                      <td data-l="Indirect share" className="num">{pct(r.indirect_take)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "U.S. Department of the Treasury (TreasuryDirect)"}, public domain.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
