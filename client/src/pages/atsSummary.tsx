// AtsSummaryView — FINRA ATS/OTC venue volume leaderboards (#/data/ats-summary).
// DATACORE MAXIMUS census build #4 part 2 shipped the API-only route
// (/api/data/ats-summary, server/finraQuery.ts, v1.0.208, 2026-07-08) with
// no client view — this is that follow-up, named directly in wishlist.md's
// DATACORE MAXIMUS resume block since that date. RAW display of FINRA's own
// precomputed leaderboards (weekly ATS-vs-OTC per-symbol volume, monthly OTC
// per-symbol volume, monthly per-venue block-trading ranks) — no predictive
// claim; the settlement-stress composite hypothesis these feed is a
// separately gated [RESEARCH] item. Reuses the generic .vt-filings-*/
// .vt-shortvol-* CSS (methaneHotspots.tsx precedent) — no new styles needed.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, ExternalLink, Landmark } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";
import { blockRowsLine } from "@/lib/figureWords";

interface SymbolRow { symbol: string; name: string; shares: number; trades: number; notional: number; }
interface AtsSymbolSummary {
  week_start?: string;
  month_start?: string;
  tiers_covered: string[];
  records: number;
  composition: Record<string, number>;
  top_ats_by_symbol?: SymbolRow[];
  top_otc_by_symbol: SymbolRow[];
}
interface BlockVenueRow {
  mpid: string; name: string; size_band?: string; block_quantity: number; block_count: number;
  average_block_size: number; ats_share_percent: number; ats_block_share_rank: number;
}
interface AtsBlocksSummary { month_start: string; records: number; venues?: number; top_venues_by_block_volume: BlockVenueRow[]; }
interface AtsResponse {
  kind: string; source?: string; attribution?: string; time?: string; note?: string;
  warming_up?: boolean;
  weekly: AtsSymbolSummary | null;
  monthly: AtsSymbolSummary | null;
  blocks: AtsBlocksSummary | null;
}

type TabKey = "weekly_ats" | "weekly_otc" | "monthly_otc" | "blocks";

const num = (n: number) => n.toLocaleString();
const pct1 = (n: number) => `${n.toFixed(1)}%`;

/** FINRA publishes the stock groups at different speeds; say which are in. */
const TIER_WORDS: Record<string, string> = { T1: "large companies and big funds", T2: "other exchange-listed stocks", OTCE: "stocks not listed on an exchange", OTC: "stocks not listed on an exchange", NMS: "exchange-listed stocks" };
const tierWords = (tiers: string[]): string =>
  tiers.some((t) => TIER_WORDS[t]) ? `Covers ${Array.from(new Set(tiers.map((t) => TIER_WORDS[t]).filter(Boolean))).join(", ")}.` : "FINRA hasn't published any stock group for it yet.";

function SymbolTable({ rows }: { rows: SymbolRow[] }) {
  if (rows.length === 0) return <div className="vt-filings-state">No stocks in this list yet.</div>;
  return (
    <div className="vt-filings-tablewrap">
      <table className="vt-filings-table">
        <thead>
          <tr><th>Ticker</th><th>Name</th><th className="num">Shares</th><th className="num">Trades</th><th className="num">Dollar value</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.symbol}>
              <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
              <td data-l="Name">{r.name || "—"}</td>
              <td data-l="Shares" className="num">{num(r.shares)}</td>
              <td data-l="Trades" className="num">{num(r.trades)}</td>
              <td data-l="Dollar value" className="num">${num(r.notional)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function AtsSummaryView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<AtsResponse>("/api/data/ats-summary");
  const data = feed.data;
  const [tab, setTab] = useState<TabKey>("weekly_ats");

  const tabs = useMemo(() => {
    const t: Array<{ key: TabKey; label: string; enabled: boolean }> = [
      { key: "weekly_ats", label: "Weekly dark pools (ATS)", enabled: !!data?.weekly?.top_ats_by_symbol?.length },
      { key: "weekly_otc", label: "Weekly off-exchange (OTC)", enabled: !!data?.weekly?.top_otc_by_symbol?.length },
      { key: "monthly_otc", label: "Monthly off-exchange (OTC)", enabled: !!data?.monthly?.top_otc_by_symbol?.length },
      { key: "blocks", label: "Large trades by venue", enabled: !!data?.blocks?.top_venues_by_block_volume?.length },
    ];
    return t;
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="ATS and OTC venue volume (FINRA)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Landmark size={16} />
        <div>
          <h1 className="vt-filings-title">Off-exchange trading volume (FINRA)</h1>
          <div className="vt-filings-sub">
            Which stocks traded most away from the exchanges, and which venues handled the most large trades.
            {data?.weekly?.week_start ? ` Newest week starts ${dayWords(data.weekly.week_start)}.` : ""}{" "}
            <a href="https://otctransparency.finra.org" target="_blank" rel="noreferrer">Source: FINRA OTC Transparency <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            An alternative trading system (ATS) is a private venue, often called a dark pool. OTC here means trades a
            broker filled itself, away from any exchange. FINRA publishes the figures weeks after the trades, so this is
            not current trading. It shows the reported volumes and is not a forecast.
          </div>
          <div className="vt-filings-sub">
            Only the weekly figures separate dark pools from other off-exchange trades for each stock. FINRA's monthly
            figures do not.
          </div>

          <div className="vt-filings-filters" role="group" aria-label="Leaderboard">
            {tabs.map((t) => (
              <button
                key={t.key}
                type="button"
                className="vt-filings-filter"
                aria-pressed={tab === t.key}
                disabled={!t.enabled}
                data-on={tab === t.key ? "true" : undefined}
                onClick={() => setTab(t.key)}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "weekly_ats" && (
            data.weekly ? (
              <>
                <div className="vt-filings-sub">
                  Week starting {dayWords(data.weekly.week_start)}. {tierWords(data.weekly.tiers_covered)}
                </div>
                <SymbolTable rows={data.weekly.top_ats_by_symbol || []} />
              </>
            ) : <div className="vt-filings-state">No weekly figures have been saved yet.</div>
          )}

          {tab === "weekly_otc" && (
            data.weekly ? (
              <>
                <div className="vt-filings-sub">
                  Week starting {dayWords(data.weekly.week_start)}. {tierWords(data.weekly.tiers_covered)}
                </div>
                <SymbolTable rows={data.weekly.top_otc_by_symbol} />
              </>
            ) : <div className="vt-filings-state">No weekly figures have been saved yet.</div>
          )}

          {tab === "monthly_otc" && (
            data.monthly ? (
              <>
                <div className="vt-filings-sub">
                  Month starting {dayWords(data.monthly.month_start)}. {tierWords(data.monthly.tiers_covered)}
                </div>
                <SymbolTable rows={data.monthly.top_otc_by_symbol} />
              </>
            ) : <div className="vt-filings-state">No monthly figures have been saved yet.</div>
          )}

          {tab === "blocks" && (
            data.blocks && data.blocks.top_venues_by_block_volume.length > 0 ? (
              <>
                <div className="vt-filings-sub">
                  Month starting {dayWords(data.blocks.month_start)}. {blockRowsLine(data.blocks.records, data.blocks.venues)}{" "}
                  The ranks are FINRA's own.
                </div>
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr>
                        <th>Rank</th><th>Venue (FINRA code)</th><th>Trade size</th><th className="num">Shares in large trades</th>
                        <th className="num">Large trades</th><th className="num">Average size</th><th className="num">ATS share</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.blocks.top_venues_by_block_volume.map((v, i) => (
                        <tr key={`${v.mpid}|${i}`}>
                          <td data-l="Rank">#{v.ats_block_share_rank || "—"}</td>
                          <td data-l="Venue"><span className="vt-filings-ticker">{v.mpid}</span>{v.name ? ` ${v.name}` : ""}</td>
                          <td data-l="Trade size">{v.size_band || "—"}</td>
                          <td data-l="Shares" className="num">{num(v.block_quantity)}</td>
                          <td data-l="Large trades" className="num">{num(v.block_count)}</td>
                          <td data-l="Average size" className="num">{num(Math.round(v.average_block_size))}</td>
                          <td data-l="ATS share" className="num">{pct1(v.ats_share_percent)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <div className="vt-filings-state">No large trade figures have been saved yet.</div>
          )}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
