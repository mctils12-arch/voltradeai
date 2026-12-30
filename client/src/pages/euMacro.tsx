// EuMacroView — European macro regime cluster (#/data/eu-macro).
// server/euMacro.ts (GATE 1 DATA passed 2026-07-07, /api/data/eu-macro,
// DATACORE MAXIMUS census build #7) has archived EUR/USD, €STR, the
// Eurosystem balance sheet, EA20 industrial production, and the 10Y Bund
// yield since its build with no client view until now — this closes that
// gap, the same shape as the FRED-style precedents (VIX term structure,
// crop conditions). RAW display only (kind:"raw"): every value is the
// source's own published level; this is a REGIME INPUT feed, never a
// standalone traded signal (per the module's own docstring, restated here
// rather than implied). Tile grid is the VIX term-structure precedent;
// the per-series history picker is the ATS/OTC leaderboard tab precedent
// (vt-filings-filters). Reuses vt-filings-*/vt-gridstress-tile* CSS only —
// no new styles needed.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState } from "react";
import { ArrowLeft, ExternalLink, Euro } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";

interface EuObsPoint { d: string; v: number }
interface EuSeriesSnapshot {
  key: string;
  source: "ecb" | "eurostat" | "bbk";
  label: string;
  cadence: "daily" | "weekly" | "monthly";
  unit: string;
  attribution: string;
  latest: EuObsPoint | null;
  prev: EuObsPoint | null;
  history: EuObsPoint[];
}
interface EuMacroPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  note?: string;
  series: EuSeriesSnapshot[];
}

function fmtVal(v: number, unit: string): string {
  if (unit === "EUR millions") return `€${(v / 1000).toLocaleString(undefined, { maximumFractionDigits: 0 })}bn`;
  if (unit === "%") return `${v.toFixed(2)}%`;
  if (unit === "USD") return v.toFixed(4);
  if (unit === "index") return v.toFixed(1);
  return v.toLocaleString();
}

function fmtDelta(latest: EuObsPoint | null, prev: EuObsPoint | null, unit: string): string {
  if (!latest || !prev) return "—";
  const d = latest.v - prev.v;
  const sign = d >= 0 ? "+" : "";
  if (unit === "EUR millions") return `${sign}${(d / 1000).toFixed(0)}bn`;
  if (unit === "%") return `${sign}${d.toFixed(2)} points`;
  if (unit === "USD") return `${sign}${d.toFixed(4)}`;
  if (unit === "index") return `${sign}${d.toFixed(1)}`;
  return `${sign}${d.toLocaleString()}`;
}

/** Plain names; anything new falls back to the feed's own label. */
const LABEL: Record<string, string> = {
  ECB_EURUSD: "Euro in US dollars",
  ECB_ESTR: "Euro overnight interest rate (€STR)",
  ECB_BS_TOTAL: "Euro area central banks, total assets",
  EU_INDPROD: "Euro area factory output (2021 = 100)",
  DE_BUND10Y: "German 10-year government bond yield",
};
const seriesLabel = (s: { key: string; label: string }) => LABEL[s.key] ?? s.label;

const SOURCE_LABEL: Record<EuSeriesSnapshot["source"], string> = {
  ecb: "ECB",
  eurostat: "Eurostat",
  bbk: "Bundesbank",
};

export default function EuMacroView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<EuMacroPayload>("/api/data/eu-macro");
  const data = feed.data;
  const [selected, setSelected] = useState<string | null>(null);

  const series = data?.series ?? [];
  const active = useMemo(
    () => series.find((s) => s.key === selected) ?? series.find((s) => s.latest) ?? series[0] ?? null,
    [series, selected],
  );
  const history = (active?.history ?? []).slice().reverse().slice(0, 30);

  return (
    <div className="vt-filings-page" role="region" aria-label="European macro regime cluster">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Euro size={16} />
        <div>
          <h1 className="vt-filings-title">European economy: key figures</h1>
          <div className="vt-filings-sub">
            The euro against the dollar, the overnight interest rate, the central bank's balance sheet, factory output and
            the German 10-year bond yield.{" "}
            <a href="https://data.ecb.europa.eu" target="_blank" rel="noreferrer">Main source: ECB Data Portal <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && series.length === 0 && (
        <div className="vt-filings-state">No figures have been saved yet.</div>
      )}

      {series.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-gridstress-grid">
            {series.map((s) => (
              <div className="vt-gridstress-tile" key={s.key}>
                <div className="vt-gridstress-tile-label">{seriesLabel(s)}</div>
                <div className="vt-gridstress-tile-value">{s.latest ? fmtVal(s.latest.v, s.unit) : "—"}</div>
                <div className="vt-gridstress-tile-sub">
                  {SOURCE_LABEL[s.source]}, {s.cadence}. {s.latest ? `${dayWords(s.latest.d)}.` : ""}{" "}
                  {s.latest && s.prev ? `Change from the figure before: ${fmtDelta(s.latest, s.prev, s.unit)}.` : ""}
                </div>
              </div>
            ))}
          </div>

          <div className="vt-filings-sub">
            Each figure is the newest one published, with its own date. Sources sometimes revise older figures, and we show the
            revised ones. Daily figures arrive about a day late and factory output about six weeks late. These are background
            figures for the economy. They are not a forecast.
          </div>

          <div className="vt-filings-filters" role="group" aria-label="Series history">
            {series.map((s) => (
              <button
                key={s.key}
                type="button"
                className="vt-filings-filter"
                aria-pressed={active?.key === s.key}
                disabled={!s.history.length}
                data-on={active?.key === s.key ? "true" : undefined}
                onClick={() => setSelected(s.key)}
              >
                {seriesLabel(s)}
              </button>
            ))}
          </div>

          {active && history.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Date</th>
                    <th className="num">{seriesLabel(active)}</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((row) => (
                    <tr key={row.d}>
                      <td data-l="Date">{row.d}</td>
                      <td data-l={seriesLabel(active)} className="num">{fmtVal(row.v, active.unit)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {active && history.length === 0 && (
            <div className="vt-filings-state">We have no earlier figures for {seriesLabel(active)} yet.</div>
          )}

          <div className="vt-filings-sub vt-streams-foot">
            {active ? `${active.attribution}${active.attribution.endsWith(".") ? "" : "."} ` : ""}Each figure needs its own source credit if you reuse it.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
