// US goods trade with its largest partners (#/data/un-comtrade): monthly totals
// from the UN Comtrade database (server/unComtrade.ts). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, ArrowLeftRight } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";

interface UnComtradeRow {
  partnerCode: number;
  partnerName: string;
  period: string;
  importsCifUsd: number | null;
  exportsFobUsd: number | null;
  tradeBalanceUsd: number | null;
  priorPeriod: string | null;
  priorImportsCifUsd: number | null;
  importsDeltaPct: number | null;
}
interface UnComtradePayload {
  kind: string;
  source?: string;
  attribution?: string;
  license?: string;
  reporter?: string;
  archiveLatestPeriod?: string | null;
  partnerCount?: number;
  rows: UnComtradeRow[];
}

const usd = (n: number | null) => {
  if (n == null) return "—";
  const abs = Math.abs(n);
  const sign = n < 0 ? "-" : "";
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(1)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  return `${sign}$${abs.toLocaleString()}`;
};
const pct1 = (n: number | null) => (n == null ? "—" : `${n > 0 ? "+" : ""}${n.toFixed(1)}%`);
const fmtPeriod = (p: string) => (p.length === 6 ? `${p.slice(0, 4)}-${p.slice(4)}` : p);

export default function UnComtradeView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<UnComtradePayload>("/api/data/un-comtrade");
  const data = feed.data;

  const rows = data?.rows ?? [];
  const maxAbsBalance = Math.max(1, ...rows.map((r) => Math.abs(r.tradeBalanceUsd ?? 0)));

  return (
    <div className="vt-filings-page" role="region" aria-label="USA bilateral goods trade — UN Comtrade">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <ArrowLeftRight size={16} />
        <div>
          <h1 className="vt-filings-title">US goods trade by partner (UN Comtrade)</h1>
          <div className="vt-filings-sub">
            Monthly imports and exports with {data?.partnerCount ? `${data.partnerCount} ` : ""}major partners.{" "}
            {data?.archiveLatestPeriod ? `The newest month is ${fmtPeriod(data.archiveLatestPeriod)}. ` : ""}
            <a href="https://comtrade.un.org/en/trade-statistics" target="_blank" rel="noreferrer">UN Comtrade Database <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && rows.length === 0 && <div className="vt-filings-state">No partner is on file yet.</div>}

      {data && rows.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. Imports include freight and insurance (CIF) and exports do
            not (FOB), so every deficit looks somewhat larger than it is. We checked the imports against Census Bureau
            figures: they run a steady few percent higher, as freight and insurance would explain.
          </div>

          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Partner</th>
                  <th>Month</th>
                  <th className="num">Imports (CIF)</th>
                  <th className="num">Change from the month before</th>
                  <th className="num">Exports (FOB)</th>
                  <th className="num">Trade balance</th>
                  <th>Balance</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const bal = row.tradeBalanceUsd;
                  const barPct = bal == null ? 0 : Math.round((Math.abs(bal) / maxAbsBalance) * 100);
                  const deficit = bal != null && bal < 0;
                  return (
                    <tr key={row.partnerCode}>
                      <td data-l="Partner">{row.partnerName}</td>
                      <td data-l="Month">{fmtPeriod(row.period)}</td>
                      <td data-l="Imports (CIF)" className="num">{usd(row.importsCifUsd)}</td>
                      <td data-l="Change from the month before" className="num">{pct1(row.importsDeltaPct)}</td>
                      <td data-l="Exports (FOB)" className="num">{usd(row.exportsFobUsd)}</td>
                      <td data-l="Trade balance" className="num" style={{ color: bal == null ? undefined : deficit ? "var(--accent-red, #e5484d)" : "var(--accent-green, #30a46c)" }}>
                        {bal == null ? "—" : bal >= 0 ? `+${usd(bal)}` : usd(bal)}
                      </td>
                      <td data-l="Balance">
                        <div style={{ display: "flex", alignItems: "center", height: 14, background: "rgba(128,128,128,0.15)", borderRadius: 3, overflow: "hidden", minWidth: 60 }}>
                          <div style={{
                            width: `${barPct}%`,
                            height: "100%",
                            background: bal == null ? "transparent" : deficit ? "var(--accent-red, #e5484d)" : "var(--accent-green, #30a46c)",
                          }} />
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-sub vt-streams-foot">
            Source: {data.attribution}. {data.license ? `License: ${data.license.split(";")[0]}. ` : ""}
            These are
            totals for all goods together. Each row shows that partner's own latest month, so months can differ.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
