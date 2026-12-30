// Volatility by time frame (#/data/vix-term-structure): Cboe's volatility
// indexes at the close, and two ratios of them (server/cboeVix.ts). Reported
// numbers only.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Waves } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";

interface VixDay {
  date: string;
  vix1d: number | null;
  vix9d: number | null;
  vix: number | null;
  vix3m: number | null;
  vix6m: number | null;
  vvix: number | null;
  vix_vix3m_ratio: number | null;
  vix9d_vix_ratio: number | null;
}
interface VixPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  latest: VixDay | null;
  recent: VixDay[];
}

const lvl = (n: number | null) => (n == null ? "—" : n.toFixed(2));
const ratio = (n: number | null) => (n == null ? "—" : n.toFixed(3));

const TENOR_TILES: Array<{ key: keyof VixDay; label: string; sub: string }> = [
  { key: "vix1d", label: "VIX1D", sub: "1-day" },
  { key: "vix9d", label: "VIX9D", sub: "9-day" },
  { key: "vix", label: "VIX", sub: "30-day" },
  { key: "vix3m", label: "VIX3M", sub: "3-month" },
  { key: "vix6m", label: "VIX6M", sub: "6-month" },
  { key: "vvix", label: "VVIX", sub: "swings in the VIX itself" },
];

export default function VixTermStructureView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<VixPayload>("/api/data/vix-term-structure");
  const data = feed.data;

  const latest = data?.latest ?? null;
  const history = (data?.recent ?? []).slice().reverse().slice(0, 20);
  const r3m = latest?.vix_vix3m_ratio ?? null;
  const shape = r3m == null ? "no figure for this day"
    : r3m < 1 ? "the near term is calmer, the usual state"
    : "the near term is more nervous, a sign of stress";

  return (
    <div className="vt-filings-page" role="region" aria-label="Cboe volatility term structure">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Waves size={16} />
        <div>
          <h1 className="vt-filings-title">Expected volatility by time frame (Cboe)</h1>
          <div className="vt-filings-sub">
            How large a swing options prices expect in the S&amp;P 500, from one day to six months ahead.{" "}
            {latest ? `Closing values of ${dayWords(latest.date)}. ` : ""}
            <a href="https://www.cboe.com/tradable_products/vix/" target="_blank" rel="noreferrer">Cboe Global Markets <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && !latest && (
        <div className="vt-filings-state">No closing values are on file yet.</div>
      )}

      {latest && (
        <div className="vt-shortvol-body">
          <div className="vt-gridstress-grid">
            {TENOR_TILES.map((t) => (
              <div className="vt-gridstress-tile" key={t.key}>
                <div className="vt-gridstress-tile-label">{t.label}</div>
                <div className="vt-gridstress-tile-value">{lvl(latest[t.key] as number | null)}</div>
                <div className="vt-gridstress-tile-sub">{t.sub}</div>
              </div>
            ))}
          </div>

          <div className="vt-gridstress-composite">
            <span className="vt-gridstress-composite-label">
              VIX divided by VIX3M: {shape}
            </span>
            <span className="vt-gridstress-composite-value">{ratio(latest.vix_vix3m_ratio)}</span>
          </div>
          <div className="vt-gridstress-composite">
            <span className="vt-gridstress-composite-label">
              VIX9D divided by VIX: the next nine days against the next 30
            </span>
            <span className="vt-gridstress-composite-value">{ratio(latest.vix9d_vix_ratio)}</span>
          </div>

          <div className="vt-filings-sub">
            Below 1, the shorter period is expected to be calmer than the longer one. These are Cboe's own closing values and
            simple division. They are not a forecast of the market.
          </div>

          {history.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Date</th>
                    <th className="num">VIX1D</th>
                    <th className="num">VIX9D</th>
                    <th className="num">VIX</th>
                    <th className="num">VIX3M</th>
                    <th className="num">VIX6M</th>
                    <th className="num">VVIX</th>
                    <th className="num">VIX/VIX3M</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((row) => (
                    <tr key={row.date}>
                      <td data-l="Date">{dayWords(row.date)}</td>
                      <td data-l="VIX1D" className="num">{lvl(row.vix1d)}</td>
                      <td data-l="VIX9D" className="num">{lvl(row.vix9d)}</td>
                      <td data-l="VIX" className="num">{lvl(row.vix)}</td>
                      <td data-l="VIX3M" className="num">{lvl(row.vix3m)}</td>
                      <td data-l="VIX6M" className="num">{lvl(row.vix6m)}</td>
                      <td data-l="VVIX" className="num">{lvl(row.vvix)}</td>
                      <td data-l="VIX/VIX3M" className="num">{ratio(row.vix_vix3m_ratio)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="vt-filings-sub vt-streams-foot">Source: {data?.attribution ?? "Cboe Global Markets volatility indices"}.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
