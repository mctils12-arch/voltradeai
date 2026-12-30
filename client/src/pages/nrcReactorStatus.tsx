// Nuclear reactor status (#/data/nrc-reactor-status): the NRC's own daily
// report, per plant and per unit. The table to the map layer of the same data.
// Sort and counts are in lib/nrcReactorStatus.ts (tested). Reported numbers only.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ExternalLink, Zap } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { nrcReactorStatusColor } from "../lib/mapIcons";
import {
  type PlantPowerStatus, type PlantReactorStatus,
  STATUS_LABEL, UNIT_OUT_PCT, plantGroup, plantStatusText, sortPlantsByStatus, statusCounts,
} from "../lib/nrcReactorStatus";
import { pressRow } from "@/lib/pressRow";
import { dayWords } from "@/lib/dayWords";

interface StatusPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: string;
  date?: string;
  count: number;
  plantCount?: number;
  plants: PlantReactorStatus[];
}

type Filter = "all" | PlantPowerStatus;
const FILTERS: Filter[] = ["all", "outage", "reduced", "unknown", "full"];

function fmtPower(v: number | null): string {
  return v == null ? "—" : `${v.toFixed(1)}%`;
}

export default function NrcReactorStatusView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<StatusPayload>("/api/data/nrc-reactor-status");
  const data = feed.data;
  const [filter, setFilter] = useState<Filter>("all");
  const [selected, setSelected] = useState<number | null>(null);


  const plants = data?.plants ?? [];
  const sorted = useMemo(() => sortPlantsByStatus(plants), [plants]);
  const counts = useMemo(() => statusCounts(plants), [plants]);
  const visible = filter === "all" ? sorted : sorted.filter((p) => plantGroup(p) === filter);
  // the unit table opens below the whole list, so it is brought into view
  const unitsRef = useRef<HTMLDivElement>(null);
  useEffect(() => { if (selected != null) scrollToDetails(unitsRef.current); }, [selected]);
  const active = useMemo(() => sorted.find((p) => p.idx === selected) ?? null, [sorted, selected]);

  return (
    <div className="vt-filings-page" role="region" aria-label="NRC daily reactor status">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Zap size={16} />
        <div>
          <h1 className="vt-filings-title">Nuclear reactor status (NRC daily report)</h1>
          <div className="vt-filings-sub">
            How close to full power each US nuclear plant is running.{" "}
            {data?.date ? `Report of ${dayWords(data.date)}. ` : ""}
            <a href="https://www.nrc.gov/reading-rm/doc-collections/event-status/reactor-status/"
               target="_blank" rel="noreferrer">NRC Power Reactor Status Reports <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <div className="vt-filings-filters" role="group" aria-label="Filter by status">
        {FILTERS.map((f) => (
          <button key={f} type="button" aria-pressed={filter === f}
                  className={`vt-filings-filter${filter === f ? " active" : ""}`}
                  onClick={() => setFilter(f)}>
            {f === "all" ? "All" : STATUS_LABEL[f]}
            {plants.length > 0 && f !== "all" && <span style={{ marginLeft: 4, color: nrcReactorStatusColor(f) }}>({counts[f]})</span>}
          </button>
        ))}
        {plants.length > 0 && <span className="vt-filings-count">{visible.length.toLocaleString()} plants</span>}
      </div>

      <FeedBody feed={feed}>
      {data && plants.length === 0 && (
        <div className="vt-filings-state">
          No plants in the newest report yet. The NRC collects it between 4 and 8 am Eastern each day, and we check about every six hours.
        </div>
      )}
      {plants.length > 0 && visible.length === 0 && (
        <div className="vt-filings-state">No plants match this filter in the newest report.</div>
      )}

      {visible.length > 0 && (
        <>
          <div className="vt-filings-tablewrap om-sb">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Plant</th><th>Owner</th>
                  <th className="num">Capacity (MW)</th><th>Status</th>
                  <th className="num">Avg power</th><th className="num">Units</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((p) => (
                  <tr key={p.idx} {...pressRow(() => setSelected(p.idx === selected ? null : p.idx))}
                      style={{ cursor: "pointer" }} aria-selected={p.idx === selected}>
                    <td data-l="Plant"><span className="vt-filings-ticker">{p.name}</span></td>
                    <td data-l="Owner">{p.owner || "—"}</td>
                    <td data-l="Capacity (MW)" className="num">{p.mw ? Math.round(p.mw).toLocaleString() : "—"}</td>
                    <td data-l="Status">
                      <span className="vt-filings-kindtag" style={{ color: nrcReactorStatusColor(plantGroup(p)) }}>
                        {plantStatusText(p)}
                      </span>
                    </td>
                    <td data-l="Avg power" className="num">{fmtPower(p.avgPower)}</td>
                    <td data-l="Units" className="num">{p.units.length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-older">
            <div className="vt-filings-sub" ref={unitsRef}>
              {active
                ? `Units at ${active.name}`
                : "Choose a plant above to see the power of each of its units."}
            </div>
          </div>

          {active && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead><tr><th>Unit</th><th className="num">Power</th></tr></thead>
                <tbody>
                  {active.units.map((u, i) => (
                    <tr key={`${u.unit}-${i}`}>
                      <td data-l="Unit">{u.unit}</td>
                      <td data-l="Power" className="num">{fmtPower(u.power)}{u.power != null && u.power <= UNIT_OUT_PCT ? " (out)" : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="vt-filings-older">
            <div className="vt-filings-sub vt-streams-foot">
              Power is a percentage of the unit's rated thermal power, once a day, as the operator reports it to the NRC. A
              plant's figure is the average of its units. A unit at {UNIT_OUT_PCT}% or less counts as out, and its plant is listed
              under Outage even when its other units run. This shows the reported numbers. It is not a forecast, and we have not
              tested whether outages move stock prices. Source: U.S. Nuclear Regulatory Commission (NRC), public domain.
            </div>
          </div>
        </>
      )}
      </FeedBody>
    </div>
  );
}
