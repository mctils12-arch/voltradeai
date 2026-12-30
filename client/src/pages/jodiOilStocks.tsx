// World oil stocks (#/data/jodi-oil-stocks): month-end stocks each country
// reports to JODI (server/jodiOil.ts). Reported numbers only. Every row carries
// its own month, because some countries stop reporting for years.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Droplet } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { OIL_STOCKS_CURRENT_MONTHS, splitByMonthAge } from "@/lib/pageFigures";
import { monthWords } from "@/lib/dayWords";

interface JodiRow {
  area: string;
  name: string;
  period: string;
  levelKbbl: number;
  assessmentCode: string;
  priorPeriod: string | null;
  priorLevelKbbl: number | null;
  deltaKbbl: number | null;
  deltaPct: number | null;
}
interface JodiPayload {
  kind: string;
  source?: string;
  attribution?: string;
  license?: string;
  product?: string;
  archiveLatestPeriod?: string;
  rows: JodiRow[];
}

const level = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 0 });
const delta = (n: number | null) => {
  if (n == null) return "—";
  const s = n > 0 ? "+" : "";
  return `${s}${n.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
};
const deltaPct = (n: number | null) => (n == null ? "—" : `${n > 0 ? "+" : ""}${n.toFixed(1)}%`);

function StocksTable({ rows }: { rows: JodiRow[] }) {
  return (
    <div className="vt-filings-tablewrap vt-tablewrap-flow">
      <table className="vt-filings-table">
        <thead>
          <tr>
            <th>Country</th>
            <th>Month</th>
            <th className="num">Stocks (thousand barrels)</th>
            <th>Compared with</th>
            <th className="num">Change (thousand barrels)</th>
            <th className="num">Change %</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.area}>
              <td data-l="Country">{row.name}</td>
              <td data-l="Month">{monthWords(row.period)}</td>
              <td data-l="Stocks (thousand barrels)" className="num">{level(row.levelKbbl)}</td>
              <td data-l="Compared with">{row.priorPeriod ?? "—"}</td>
              <td data-l="Change (thousand barrels)" className="num">{delta(row.deltaKbbl)}</td>
              <td data-l="Change %" className="num">{deltaPct(row.deltaPct)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function JodiOilStocksView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<JodiPayload>("/api/data/jodi-oil-stocks");
  const data = feed.data;

  const rows = data?.rows ?? [];
  const { current, older } = splitByMonthAge(rows, data?.archiveLatestPeriod);

  return (
    <div className="vt-filings-page" role="region" aria-label="JODI world oil closing-stock levels">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Droplet size={16} />
        <div>
          <h1 className="vt-filings-title">World oil stocks by country (JODI)</h1>
          <div className="vt-filings-sub">
            Oil in storage at the end of the month, in thousand barrels, as countries report it.{" "}
            {data?.archiveLatestPeriod ? `The newest month is ${data.archiveLatestPeriod}. ` : ""}
            {current.length > 0 ? `${current.length} countries are ranked, the largest stocks first. ` : ""}
            <a href="https://www.jodidata.org/oil/" target="_blank" rel="noreferrer">JODI Oil World Database <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && rows.length === 0 && <div className="vt-filings-state">No country's stocks are on file yet.</div>}

      {data && rows.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            This shows the reported numbers. It is not a forecast. Stocks here are crude oil, natural gas liquids and
            other crude together. Countries report their own figures about two months later. Over the whole record the
            United States figures come within 1.2% of the EIA's on average, but a single month can differ by 8%. A total that
            JODI shows as 0 because a country's parts are not in yet is left out. We tested whether rising stocks in oil-exporting countries predict oil fund prices.
            They did not (August 2026).
          </div>

          <StocksTable rows={current} />
          {older.length > 0 && (
            <>
              <div className="vt-filings-sub">
                {older.length === 1 ? "This country" : `These ${older.length} countries`} last reported more than {OIL_STOCKS_CURRENT_MONTHS} months before the newest month,
                so {older.length === 1 ? "it is" : "they are"} not ranked above. The month in each row is the last one reported.
              </div>
              <StocksTable rows={older} />
            </>
          )}

          <div className="vt-filings-sub vt-streams-foot">
            Source: {data.attribution}. {data.license ? `License: ${data.license}. ` : ""}
            Each row shows that country's own latest month.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
