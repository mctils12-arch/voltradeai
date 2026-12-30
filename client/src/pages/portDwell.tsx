// Port calls and stays (#/data/port-dwell): ships in port, visits and how long
// they stay, worked out from ship radio positions (server/portDwell.ts). Sort
// and filter are in lib/portDwellView.ts (tested). Not a forecast.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, Anchor } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { scrollToDetails } from "@/lib/scrollToDetails";
import {
  LONG_STAY_MIN_VISITS, type PortDwellFilter, type PortDwellPortRow,
  sortPortsByActivity, filterPorts, totalAnomalies, inPortText, portCountNote,
  longStayText, longStaysLine, longestShownLine, noLongStaysLine, noPortsLine, workedOutLine,
} from "../lib/portDwellView";
import { pressRow } from "@/lib/pressRow";

interface DwellPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  window_hours?: number;
  vessels_seen?: number;
  visits_completed?: number;
  in_port_now?: number;
  anomaly_count?: number;
  generated_at?: string;
  ports: PortDwellPortRow[];
}

const FILTERS: PortDwellFilter[] = ["all", "active", "anomaly"];
const FILTER_LABEL: Record<PortDwellFilter, string> = {
  all: "All", active: "In port now", anomaly: "Long stays",
};

function fmtHours(v: number | null | undefined): string {
  return v == null ? "—" : `${v.toFixed(1)}h`;
}

export default function PortDwellView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<DwellPayload>("/api/data/portdwell");
  const data = feed.data;
  const [filter, setFilter] = useState<PortDwellFilter>("all");
  const [selected, setSelected] = useState<string | null>(null);


  const ports = data?.ports ?? [];
  const sorted = useMemo(() => sortPortsByActivity(ports), [ports]);
  const visible = useMemo(() => filterPorts(sorted, filter), [sorted, filter]);
  const anomalyTotal = useMemo(() => totalAnomalies(ports), [ports]);
  const countNote = useMemo(() => portCountNote(ports), [ports]);
  // the ship list opens below the whole table, so it is brought into view
  const shipsRef = useRef<HTMLDivElement>(null);
  useEffect(() => { if (selected) scrollToDetails(shipsRef.current); }, [selected]);
  const active = useMemo(() => visible.find((p) => p.id === selected) ?? null, [visible, selected]);

  return (
    <div className="vt-filings-page" role="region" aria-label="AIS port dwell and transit activity">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Anchor size={16} />
        <div>
          <h1 className="vt-filings-title">Port calls and how long ships stay</h1>
          <div className="vt-filings-sub">
            From the position signals that ships send.{" "}
            {data?.generated_at ? `${workedOutLine(data.generated_at)} ` : ""}
            {data?.window_hours ? `Covers the last ${data.window_hours} hours. ` : ""}
            {countNote ? `${countNote} ` : ""}
            <a href="https://www.navcen.uscg.gov/ais-information" target="_blank" rel="noreferrer">
              About ship position signals (AIS) <ExternalLink size={11} />
            </a>
          </div>
        </div>
        <CopyLink />
      </div>

      <div className="vt-filings-filters" role="group" aria-label="Filter by activity">
        {FILTERS.map((f) => (
          <button key={f} type="button" aria-pressed={filter === f}
                  className={`vt-filings-filter${filter === f ? " active" : ""}`}
                  onClick={() => setFilter(f)}>
            {FILTER_LABEL[f]}
            {ports.length > 0 && f === "anomaly" && <span style={{ marginLeft: 4 }}>({anomalyTotal})</span>}
          </button>
        ))}
        {ports.length > 0 && <span className="vt-filings-count">{visible.length.toLocaleString()} ports</span>}
      </div>

      <FeedBody feed={feed} warming="The server is reading its ship positions. This can take a few minutes.">
      {data && ports.length === 0 && (
        <div className="vt-filings-state">No ship has been seen in these ports yet. The list is worked out again every 10 minutes.</div>
      )}
      {ports.length > 0 && visible.length === 0 && (
        <div className="vt-filings-state">{noPortsLine(filter, ports, countNote)}</div>
      )}

      {visible.length > 0 && (
        <>
          <div className="vt-filings-tablewrap om-sb">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Port</th>
                  <th className="num">In port now</th>
                  <th className="num">Visits</th>
                  <th className="num">Different ships</th>
                  <th className="num">Typical stay</th>
                  <th className="num">Longest tenth stay over</th>
                  <th className="num">Long stays</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((p) => (
                  <tr key={p.id} {...pressRow(() => setSelected(p.id === selected ? null : p.id))}
                      style={{ cursor: "pointer" }} aria-selected={p.id === selected}>
                    <td data-l="Port"><span className="vt-filings-ticker">{p.name}</span></td>
                    <td data-l="In port now" className="num">{inPortText(p)}</td>
                    <td data-l="Visits" className="num">{p.visits_completed}</td>
                    <td data-l="Different ships" className="num">{p.unique_vessels}</td>
                    <td data-l="Typical stay" className="num">{fmtHours(p.dwell_median_h)}</td>
                    <td data-l="Longest tenth stay over" className="num">{fmtHours(p.dwell_p90_h)}</td>
                    <td data-l="Long stays" className="num">
                      {p.anomaly_count > 0
                        ? <span className="vt-filings-kindtag" style={{ color: "var(--vt-danger, #e05252)" }}>{p.anomaly_count}</span>
                        : longStayText(p)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-older">
            <div className="vt-filings-sub" ref={shipsRef}>
              {active
                ? `${longStaysLine(active)} ${longestShownLine(active.anomaly_examples.length, active.anomaly_count)}`.trim()
                : "Choose a port above to see the long stays there, if any."}
            </div>
          </div>

          {active && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead><tr><th>Ship</th><th className="num">Stay</th><th className="num">Typical for the port</th></tr></thead>
                <tbody>
                  {active.anomaly_examples.length === 0
                    ? <tr><td colSpan={3} className="vt-filings-state">{noLongStaysLine(active)}</td></tr>
                    : active.anomaly_examples.map((a, i) => (
                      <tr key={`${a.mmsi}-${i}`}>
                        <td data-l="Ship">{a.name || a.mmsi}</td>
                        <td data-l="Stay" className="num">{fmtHours(a.dwell_h)}</td>
                        <td data-l="Typical for the port" className="num">{fmtHours(a.median_h)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="vt-filings-older">
            <div className="vt-filings-sub vt-streams-foot">
              Typical stay is the median. Our receivers hear ships near the coast only, and a gap in reception can split one
              visit into two, so real stays can be longer. Long stays are marked only at ports with {LONG_STAY_MIN_VISITS} or more
              finished visits. A dash means there are too few to tell. This describes what we saw. It is not a forecast, and we have not tested whether long stays predict anything.
            </div>
          </div>
        </>
      )}
      </FeedBody>
    </div>
  );
}
