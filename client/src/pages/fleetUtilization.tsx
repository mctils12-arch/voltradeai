// FleetUtilizationView — corporate/LLC aircraft fleet utilization
// (aircraft position archive x FAA entity spine join), #/data/fleet-utilization.
// server/fleetUtilization.ts shipped the API-only route (/api/data/
// fleet-utilization, BUILD ORDER 3 #1, v1.0.578) with no client view — this
// is that follow-up, same wiring recipe as midas.tsx/secFtd.tsx. RAW display
// of a weekly session count (GATE 1 join accuracy PASSED 20/20, GATE 2
// utilization-x-earnings NOT attempted — nothing here is a signal, per the
// server module's own docstring). Reuses the generic .vt-filings-* CSS
// (atsSummary.tsx precedent) — no new styles.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, Plane } from "lucide-react";
import { FeedBody, keptAtOf, WARMUP_RETRY_MS, type Feed } from "@/lib/feed";
import { classifyFleetAnswer, fleetWarmingLine } from "@/lib/fleetWarming";
import { breakLine, hoursSince, type FleetCoveragePayload } from "@/lib/fleetCoverage";
import { dayWords } from "@/lib/dayWords";

interface OwnerRow {
  owner: string;
  group: string;
  resolution: { callsign: number; registrant: number };
  trustee_airframes: number;
  registrant_type: string;
  n_airframes: number;
  weekly: Record<string, { f: number; h: number }>;
}
interface FleetResponse {
  kind?: string;
  source?: string;
  attribution?: string;
  as_of?: string;
  owners_total?: number;
  count?: number;
  note?: string;
  owners?: OwnerRow[];
  /** archive-wide coverage index and its breaks (server/fleetCoverage.ts, fl1) */
  coverage?: FleetCoveragePayload;
  error?: string;
  /** 503 while the server's first archive pass after a restart runs */
  warming_up?: boolean;
  first_pass_due_at?: string | null;
}

const num = (n: number) => n.toLocaleString();

/** Sum an owner's weekly {f,h} buckets into totals, honestly counting only
 *  the weeks the archive actually covers (weeks without coverage are
 *  absent, not zero — same contract the server route documents). */
function totals(o: OwnerRow): { weeks: number; flights: number; hours: number } {
  const weeks = Object.values(o.weekly);
  return {
    weeks: weeks.length,
    flights: weeks.reduce((s, w) => s + w.f, 0),
    hours: +weeks.reduce((s, w) => s + w.h, 0).toFixed(1),
  };
}

const basisLabel = (o: OwnerRow) => {
  if (o.registrant_type === "historical-archive-only") return "Earlier weeks only";
  const { callsign, registrant } = o.resolution;
  if (callsign && registrant) return `${callsign} by call sign, ${registrant} by registration`;
  if (callsign) return "Call sign";
  return "FAA registration";
};

export default function FleetUtilizationView({ onBack }: { onBack: () => void }) {
  const [data, setData] = useState<FleetResponse | null>(null);
  const dataRef = useRef<FleetResponse | null>(null);
  const [error, setError] = useState(false);
  const [warming, setWarming] = useState<{ retryS: number; dueAt: string | null; askedAt: number } | null>(null);
  const [ask, setAsk] = useState(0);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let stop = false;
    let again: ReturnType<typeof setTimeout> | null = null;
    setLoading(true);
    // a saved answer on screen promises to update by itself, so one failed ask doesn't end the asking
    const askAgainForKept = () => { if (keptAtOf(dataRef.current)) again = setTimeout(() => setAsk((n) => n + 1), WARMUP_RETRY_MS); };
    (async () => {
      try {
        const r = await fetch("/api/data/fleet-utilization");
        const d: FleetResponse = await r.json();
        if (stop) return;
        // while the server builds the series it answers 503 + Retry-After:
        // said in words (lib/fleetWarming.ts), asked again after that long
        const a = classifyFleetAnswer(r.status, r.headers.get("Retry-After"), d);
        if (a.kind === "warming") {
          setError(false);
          setWarming({ retryS: a.retryS, dueAt: a.dueAt, askedAt: Date.now() });
          again = setTimeout(() => setAsk((n) => n + 1), a.retryS * 1000);
          return;
        }
        if (a.kind === "error") { setError(true); askAgainForKept(); return; }
        setWarming(null);
        setError(false);
        dataRef.current = d;
        setData(d);
        // the last saved answer, sent while the series is built: asked again until it is new
        if (keptAtOf(d)) again = setTimeout(() => setAsk((n) => n + 1), WARMUP_RETRY_MS);
      } catch {
        if (!stop) { setError(true); askAgainForKept(); }
      } finally {
        if (!stop) setLoading(false);
      }
    })();
    return () => { stop = true; if (again) clearTimeout(again); };
  }, [ask]);

  // the warming answer is a 503 with its own line and wait, so it stays outside FeedBody
  const feed = useMemo<Feed<FleetResponse>>(
    () => ({ data, error, loading, warming: false, keptAt: keptAtOf(data), retry: () => setAsk((n) => n + 1) }), [data, error, loading]);

  const owners = data?.owners ?? [];
  // Rank by total airborne hours (the utilization the page is about), not
  // by n_airframes (fleet size) — the server's own sort order is by
  // airframe count, so this page re-sorts client-side for its own purpose.
  const ranked = [...owners]
    .map((o) => ({ o, t: totals(o) }))
    .sort((a, b) => b.t.hours - a.t.hours);
  // weeks either side of an archive coverage break do not compare (fl1):
  // said above the table; the "since" column holds only comparable weeks
  const since = data?.coverage?.comparable_from ?? null;
  const cov = data ? breakLine(data.coverage) : null;

  return (
    <div className="vt-filings-page" role="region" aria-label="Corporate/LLC aircraft fleet utilization">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Plane size={16} />
        <div>
          <h1 className="vt-filings-title">How much company aircraft fly</h1>
          <div className="vt-filings-sub">
            Flights and hours in the air for company fleets, from our own saved aircraft positions and the FAA registry.
            {data?.as_of ? ` Updated ${dayWords(data.as_of.slice(0, 10))}.` : ""}{" "}
            <a href="https://registry.faa.gov/aircraftinquiry/" target="_blank" rel="noreferrer">Owners: FAA Aircraft Registry <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      {!error && !data && warming && (
        <div className="vt-filings-state" role="status" data-fleet-warming>
          {fleetWarmingLine(warming, warming.askedAt)}
        </div>
      )}
      {(error || data || !warming) && (
      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            {data.owners_total != null ? `We have seen aircraft from ${num(data.owners_total)} companies. The table shows the ${num(data.count ?? ranked.length)} largest fleets (two or more aircraft seen in the last week or so), the one with the most hours first.` : ""}
          </div>
          {cov && (
            <div className={`vt-filings-sub vt-fleet-cov${cov.kind === "none" ? "" : " vt-fleet-cov-warn"}`} role="note" data-fleet-coverage={cov.kind}>
              {cov.text}
            </div>
          )}
          <div className="vt-filings-sub">
            The hours are a minimum, because we do not see every position of every flight, and one long flight can count as
            two. Weeks in which we saw no flight are left out, not counted as zero. The name is the operator from the call
            sign, or else the registered owner, which can be a leasing company or trustee and not the company that flies the
            aircraft. This shows what we recorded. It is not a forecast.
          </div>

          {ranked.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Operator or owner</th><th>Named by</th><th className="num">Aircraft seen</th>
                    <th className="num">Weeks with flights</th><th className="num">Flights</th><th className="num">Hours in the air (at least)</th>
                    {since && <th className="num">Hours since {dayWords(since)}</th>}
                  </tr>
                </thead>
                <tbody>
                  {ranked.map(({ o, t }) => (
                    <tr key={o.owner}>
                      <td data-l="Operator or owner">
                        {/* one piece: on a phone the cell is a row, and loose pieces squeeze each other */}
                        <span><span className="vt-filings-ticker">{o.owner}</span>
                        {o.group !== o.owner && <span> ({o.group})</span>}
                        {o.trustee_airframes > 0 && <span title="At least one aircraft is registered to a trustee or leasing company"> · held by a trustee</span>}</span>
                      </td>
                      <td data-l="Named by">{basisLabel(o)}</td>
                      <td data-l="Aircraft seen" className="num">{num(o.n_airframes)}</td>
                      <td data-l="Weeks with flights" className="num">{num(t.weeks)}</td>
                      <td data-l="Flights" className="num">{num(t.flights)}</td>
                      <td data-l="Hours in the air (at least)" className="num">{num(t.hours)}</td>
                      {since && <td data-l={`Hours since ${dayWords(since)}`} className="num" data-fleet-since>{num(hoursSince(o.weekly, since) ?? 0)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="vt-filings-state">We have not seen a company fly two or more aircraft in the last week or so.</div>
          )}
        </div>
      )}
      </FeedBody>
      )}
    </div>
  );
}
