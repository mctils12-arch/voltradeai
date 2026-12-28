// Rail carloads (#/data/rail-traffic): weekly counts the large railroads report
// to the Surface Transportation Board (server/railTraffic.ts). Reported numbers
// only. The change column has no colour: more carloads is not good or bad.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, TrainFront } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { railWeekEnd, signedPct, weeksBehind } from "@/lib/dataPanelsView";
import { dayWords } from "@/lib/dayWords";

interface Commodity {
  variable: string;
  latestWeekCarloads: number | null;
  priorWeekCarloads: number | null;
  weekOverWeekDeltaPct: number | null;
  isIntermodal?: boolean;
}
interface Railroad { railroad: string; latestWeekCarloads: number | null; }
interface Payload {
  kind?: string;
  latestWeek?: string | null;
  priorWeek?: string | null;
  weeksArchived?: number;
  railroadsReporting?: number;
  archiveBuiltAt?: string | null;
  systemLatestWeekCarloads?: number | null;
  systemIntermodalLatestWeekCarloads?: number | null;
  systemNonIntermodalLatestWeekCarloads?: number | null;
  commodities?: Commodity[];
  railroads?: Railroad[];
  attribution?: string;
}

const count = (n: number | null | undefined) => (typeof n === "number" ? n.toLocaleString("en-US") : "—");

export default function RailTrafficView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<Payload>("/api/data/rail-traffic");
  const data = feed.data;

  const commodities = data?.commodities ?? [];
  const railroads = data?.railroads ?? [];
  const weekEnd = data?.latestWeek ? railWeekEnd(data.latestWeek) : null;
  const behind = weeksBehind(weekEnd, Date.now());
  const built = data?.archiveBuiltAt ? dayWords(data.archiveBuiltAt.slice(0, 10)) : null;

  return (
    <div className="vt-filings-page" role="region" aria-label="Class I railroad weekly carloads">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <TrainFront size={16} />
        <div>
          <h1 className="vt-filings-title">Rail carloads by week, large US railroads</h1>
          <div className="vt-filings-sub">
            Carloads as the railroads report them to their regulator.{" "}
            <span data-vt-rail-week>{weekEnd ? `The newest week ended ${dayWords(weekEnd)}. ` : ""}</span>
            <a href="https://www.stb.gov/reports-data/rail-service-data/" target="_blank" rel="noreferrer">Surface Transportation Board EP 724 <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && !data.latestWeek && <div className="vt-filings-state">No week is on file yet.</div>}

      {data?.latestWeek && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub" data-vt-rail-age>
            The newest week we hold ended on {dayWords(railWeekEnd(data.latestWeek))}
            {behind != null ? ` (${behind === 0 ? "this week" : `${behind} week${behind === 1 ? "" : "s"} ago`})` : ""}.
            {built ? ` Our copy was last updated on ${built}.` : ""}
            {typeof data.weeksArchived === "number" ? ` It holds ${data.weeksArchived.toLocaleString("en-US")} weeks.` : ""}
            {typeof data.railroadsReporting === "number" ? ` ${data.railroadsReporting} railroads reported for it.` : ""}
            {" "}A week runs from Sunday to Saturday, and the regulator publishes a new file once a week.
          </div>

          <div className="vt-rail-tiles">
            <div className="vt-rail-tile"><div className="vt-rail-tile-l">All carloads, latest week</div><div className="vt-rail-tile-v" data-vt-rail-total>{count(data.systemLatestWeekCarloads)}</div></div>
            <div className="vt-rail-tile"><div className="vt-rail-tile-l">Intermodal (containers, trailers)</div><div className="vt-rail-tile-v">{count(data.systemIntermodalLatestWeekCarloads)}</div></div>
            <div className="vt-rail-tile"><div className="vt-rail-tile-l">All other freight</div><div className="vt-rail-tile-v">{count(data.systemNonIntermodalLatestWeekCarloads)}</div></div>
          </div>

          <div className="vt-filings-tablewrap vt-tablewrap-flow">
            <table className="vt-filings-table" data-vt-rail-commodities>
              <thead>
                <tr>
                  <th>Commodity group</th>
                  <th className="num">Week to {dayWords(railWeekEnd(data.latestWeek))}</th>
                  <th className="num">{data.priorWeek ? `Week to ${dayWords(railWeekEnd(data.priorWeek))}` : "Prior week"}</th>
                  <th className="num">Change</th>
                </tr>
              </thead>
              <tbody>
                {commodities.map((c) => (
                  <tr key={c.variable}>
                    <td data-l="Commodity group">{c.variable}{c.isIntermodal ? " (intermodal)" : ""}</td>
                    <td data-l="Latest week" className="num">{count(c.latestWeekCarloads)}</td>
                    <td data-l="Prior week" className="num">{count(c.priorWeekCarloads)}</td>
                    <td data-l="Change" className="num">{signedPct(c.weekOverWeekDeltaPct)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {railroads.length > 0 && (
            <div className="vt-filings-tablewrap vt-tablewrap-flow">
              <table className="vt-filings-table" data-vt-rail-railroads>
                <thead><tr><th>Railroad</th><th className="num">Carloads, week to {dayWords(railWeekEnd(data.latestWeek))}</th></tr></thead>
                <tbody>
                  {railroads.map((r) => (
                    <tr key={r.railroad}>
                      <td data-l="Railroad">{r.railroad}</td>
                      <td data-l="Carloads" className="num">{count(r.latestWeekCarloads)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="vt-filings-sub vt-streams-foot">
            This shows the reported numbers. It is not a forecast. We tested whether unusual growth in intermodal freight
            predicts transport stocks over the next five days. It did not (September 2026). A shipment that travels over two
            railroads can be counted by both, so the sum here is higher than the national rail figures. Source:{" "}
            {data.attribution ?? "Surface Transportation Board (EP 724 rail service data)"}, public domain.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
