// FinraShortInterestView — FINRA consolidated short interest + Reg SHO
// threshold list (#/data/short-interest). server/finraQuery.ts shipped the
// API-only route (/api/data/short-interest, DATACORE MAXIMUS census build
// #4 part 1, v1.0.207, 2026-07-07) with no client view until now — the last
// FINRA Query API cluster root still missing one (weeklySummary/
// monthlySummary/blocksSummary got atsSummary.tsx the same census build;
// consolidatedShortInterest did not). RAW display of FINRA's own
// semi-monthly settlement POSITIONS (days-to-cover, change vs. prior
// settlement) — distinct from the daily EXECUTION-volume flow proxy at
// /data/short-volume (shortvol.tsx); the two are never conflated here.
// No predictive claim; the settlement-stress composite hypothesis this
// feeds (short interest x FTD x threshold persistence) is a separately
// gated [RESEARCH] item. Reuses the generic .vt-filings-*/.vt-shortvol-*
// CSS (atsSummary.tsx/jodiOilStocks.tsx precedent) — no new styles needed.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, ExternalLink, TrendingDown } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { DAYS_TO_COVER_CAP, daysToCoverText } from "@/lib/pageFigures";
import { dayWords } from "@/lib/dayWords";

interface DaysToCoverRow { symbol: string; name: string; days_to_cover: number; short_qty: number; adv: number; }
interface ChangePctRow { symbol: string; name: string; change_pct: number; short_qty: number; }
interface ShortInterestSummary {
  settlement_date: string;
  records: number;
  top_days_to_cover: DaysToCoverRow[];
  top_change_pct: ChangePctRow[];
  adv_floor: number;
  position_floor: number;
  top_cap: number;
}
interface ThresholdRow { symbol: string; name: string; market: string; }
interface ThresholdSummary { trade_date: string; count: number; symbols: ThresholdRow[]; }
interface ShortInterestResponse {
  kind: string; source?: string; attribution?: string; time?: string; note?: string;
  warming_up?: boolean;
  settlement_date?: string | null;
  si_records?: number;
  si: ShortInterestSummary | null;
  threshold: ThresholdSummary | null;
}

type TabKey = "days_to_cover" | "change_pct" | "threshold";

const num = (n: number) => n.toLocaleString();
const pct1 = (n: number) => `${n > 0 ? "+" : ""}${n.toFixed(1)}%`;

export default function FinraShortInterestView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<ShortInterestResponse>("/api/data/short-interest");
  const data = feed.data;
  const [tab, setTab] = useState<TabKey>("days_to_cover");

  const tabs = useMemo(() => {
    const t: Array<{ key: TabKey; label: string; enabled: boolean }> = [
      { key: "days_to_cover", label: "Longest to buy back", enabled: !!data?.si?.top_days_to_cover?.length },
      { key: "change_pct", label: "Biggest change", enabled: !!data?.si?.top_change_pct?.length },
      { key: "threshold", label: "Late deliveries (threshold list)", enabled: !!data?.threshold?.symbols?.length },
    ];
    return t;
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Consolidated short interest and threshold list (FINRA)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrendingDown size={16} />
        <div>
          <h1 className="vt-filings-title">Short interest and late deliveries (FINRA)</h1>
          <div className="vt-filings-sub">
            How many shares of each stock are sold short, counted twice a month, and stocks whose sales keep failing to
            settle.
            {data?.si ? ` Newest count is for ${dayWords(data.si.settlement_date)}.` : ""}{" "}
            <a href="https://www.finra.org/finra-data/browse-catalog/equity-short-interest" target="_blank" rel="noreferrer">Source: FINRA short interest <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Short interest is the number of shares sold short and not yet bought back on one day. FINRA publishes it about
            nine days later. It is not the same as short volume, which counts each day's short sales and has its own page, so
            a high figure here does not mean heavy selling today. This shows the reported figures. It is not a forecast.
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

          {tab === "days_to_cover" && (
            data.si && data.si.top_days_to_cover.length > 0 ? (
              <>
                <div className="vt-filings-sub">
                  Counted on {dayWords(data.si.settlement_date)} for {data.si.records.toLocaleString()} stocks. Days to cover is how many
                  days of normal trading it would take to buy back every share sold short. Stocks that trade fewer than{" "}
                  {num(data.si.adv_floor)} shares a day are left out. FINRA writes nothing above {num(DAYS_TO_COVER_CAP)} days.
                </div>
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>Ticker</th><th>Name</th><th className="num">Days to cover</th><th className="num">Shares short</th><th className="num">Average daily volume</th></tr>
                    </thead>
                    <tbody>
                      {data.si.top_days_to_cover.map((r) => (
                        <tr key={r.symbol}>
                          <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
                          <td data-l="Name">{r.name || "—"}</td>
                          <td data-l="Days to cover" className="num">{daysToCoverText(r.days_to_cover)}</td>
                          <td data-l="Shares short" className="num">{num(r.short_qty)}</td>
                          <td data-l="Average daily volume" className="num">{num(r.adv)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <div className="vt-filings-state">No short interest figures have been saved yet.</div>
          )}

          {tab === "change_pct" && (
            data.si && data.si.top_change_pct.length > 0 ? (
              <>
                <div className="vt-filings-sub">
                  Change since the count before {dayWords(data.si.settlement_date)}. Only stocks with at least{" "}
                  {num(data.si.position_floor)} shares sold short in both counts are ranked, by the size of the change, up or down. A fall can't pass 100%
                  and a rise can, so rises often come first.
                </div>
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>Ticker</th><th>Name</th><th className="num">Change</th><th className="num">Shares short</th></tr>
                    </thead>
                    <tbody>
                      {data.si.top_change_pct.map((r) => (
                        <tr key={r.symbol}>
                          <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
                          <td data-l="Name">{r.name || "—"}</td>
                          <td data-l="Change" className="num">{pct1(r.change_pct)}</td>
                          <td data-l="Shares short" className="num">{num(r.short_qty)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <div className="vt-filings-state">No changes have been saved yet.</div>
          )}

          {tab === "threshold" && (
            data.threshold && data.threshold.symbols.length > 0 ? (
              <>
                <div className="vt-filings-sub">
                  {data.threshold.count.toLocaleString()} stocks on FINRA's threshold list for {dayWords(data.threshold.trade_date)}. A stock
                  joins it when many sales have failed to deliver shares for several days running. FINRA's list covers stocks
                  that are not on an exchange. The exchanges publish their own.
                </div>
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>Ticker</th><th>Name</th><th>Market</th></tr>
                    </thead>
                    <tbody>
                      {data.threshold.symbols.map((r) => (
                        <tr key={r.symbol}>
                          <td data-l="Ticker"><span className="vt-filings-ticker">{r.symbol}</span></td>
                          <td data-l="Name">{r.name || "—"}</td>
                          <td data-l="Market">{r.market || "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <div className="vt-filings-state">No threshold list has been saved yet.</div>
          )}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
