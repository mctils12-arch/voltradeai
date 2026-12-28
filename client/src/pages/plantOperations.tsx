// Power plant output (#/data/plant-operations): one quarter of EPA's plant
// monitoring data, added up per plant (server/epaCamd.ts aggregateByFacility).
// The daily gross load the EPA serves is megawatt-hours (epaCamd.unit.test.ts
// checks that against the fuel burned), so the sum over a quarter is MWh too.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Gauge } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { quarterPartLine, type QuarterCoverage } from "@/lib/figureWords";

interface FacilityRow {
  facilityId: number;
  facilityName: string | null;
  unitCount: number;
  sumOpTime: number | null;
  sumGrossLoad: number | null;
  primaryFuelInfo: string | null;
  primaryFuelShare?: number;
  lat: number | null;
  lon: number | null;
  ownerOperator: string | null;
}
interface PlantOpsPayload {
  kind: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  state?: string;
  time?: number;
  year?: number;
  quarter?: number;
  unit_days?: number;
  coverage?: QuarterCoverage;
  facilities: FacilityRow[];
}

const fmtNum = (n: number | null, digits = 0) =>
  n == null ? "—" : n.toLocaleString(undefined, { maximumFractionDigits: digits });

export default function PlantOperationsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<PlantOpsPayload>("/api/data/plant-operations");
  const data = feed.data;

  const facilities = data?.facilities ?? [];

  return (
    <div className="vt-filings-page" role="region" aria-label="EPA CAMD power-plant utilization">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Gauge size={16} />
        <div>
          <h1 className="vt-filings-title">Power plant output, Texas (EPA)</h1>
          <div className="vt-filings-sub">
            Electricity each plant generated in one quarter, as its owner reports it to the EPA.{" "}
            {data?.year && data?.quarter ? `Quarter ${data.quarter} of ${data.year}. ` : ""}
            <a href="https://campd.epa.gov/"
               target="_blank" rel="noreferrer">EPA Clean Air Markets Division <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed} warming="The server is reading the EPA's newest quarter. This can take a few minutes.">
      {data && facilities.length === 0 && (
        <div className="vt-filings-state">The newest quarter holds no plants yet.</div>
      )}

      {data && facilities.length > 0 && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            {facilities.length.toLocaleString()} plants, largest output first. The EPA releases a quarter only after it has
            ended, so this is never current output.{quarterPartLine(data.coverage)}
          </div>

          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead>
                <tr>
                  <th>Plant</th>
                  <th>Owner / operator</th>
                  <th>Primary fuel</th>
                  <th className="num">Units</th>
                  <th className="num">Gross output (MWh)</th>
                  <th className="num">Operating hours, all units</th>
                </tr>
              </thead>
              <tbody>
                {facilities.map((f) => (
                  <tr key={f.facilityId}>
                    <td data-l="Plant">{f.facilityName || `Plant ${f.facilityId}`}</td>
                    <td data-l="Owner / operator">{f.ownerOperator || "—"}</td>
                    <td data-l="Primary fuel">{f.primaryFuelInfo || "—"}{f.primaryFuelShare != null && f.primaryFuelShare < 0.995 ? ` (${Math.floor(f.primaryFuelShare * 100)}% of the output)` : ""}</td>
                    <td data-l="Units" className="num">{f.unitCount}</td>
                    <td data-l="Gross output (MWh)" className="num">{fmtNum(f.sumGrossLoad)}</td>
                    <td data-l="Operating hours, all units" className="num">{fmtNum(f.sumOpTime)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="vt-filings-sub vt-streams-foot">
            Gross output is before the plant's own use, in megawatt-hours, added up over the quarter. Operating hours add up
            the hours of every unit, so a plant with several units can pass the hours in a quarter. Only units the EPA
            monitors for emissions are included, and only Texas for now. A dash means that no unit of the plant reported that figure. This shows the reported numbers. It is not a forecast.
            Source: {data.attribution ?? "U.S. EPA Clean Air Markets Division (CAMD)"}, public domain.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
