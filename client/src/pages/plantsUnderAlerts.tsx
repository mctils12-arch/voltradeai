// Power plants under weather warnings (#/data/plants-under-alerts): the plants
// inside an active National Weather Service warning area
// (server/plantsUnderAlerts.ts). Figures and ages come from
// lib/dataPanelsView.ts (tested). Not a forecast.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useState } from "react";
import { ArrowLeft, ExternalLink, Zap } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { mwLabel, fuelLine, endsLabel, ageLabel, refreshTurn } from "@/lib/dataPanelsView";

interface PlantHit { name: string; fuel: string; capacity_mw: number; operator?: string | null; }
interface AlertHit {
  id: string;
  event: string;
  severity?: string | null;
  area?: string | null;
  ends?: string | null;
  plants: PlantHit[];
  plant_count: number;
  total_capacity_mw: number;
  capacity_by_fuel: Record<string, number>;
}
interface Payload {
  kind?: string;
  warming_up?: boolean;
  as_of?: number;
  alerts_checked?: number;
  zone_only_excluded?: number;
  plants_checked?: number;
  alerts_with_plants?: number;
  alerts?: AlertHit[];
}

// A hurricane warning can cover hundreds of plants; the list opens on the
// largest and says how many more there are.
const FIRST = 8;

function AlertBlock({ a, now }: { a: AlertHit; now: number }) {
  const [all, setAll] = useState(false);
  const shown = all ? a.plants : a.plants.slice(0, FIRST);
  const rest = a.plants.length - shown.length;
  return (
    <div className="vt-pua-alert" data-vt-pua-alert>
      <div className="vt-pua-alert-head">
        <span className="vt-pua-alert-name">{a.event}{a.area ? `: ${a.area}` : ""}</span>
        <span className="vt-pua-alert-meta">
          {a.severity ? `${a.severity} · ` : ""}{endsLabel(a.ends, now)}
        </span>
      </div>
      <div className="vt-filings-sub" data-vt-pua-sum>
        {a.plant_count} plant{a.plant_count === 1 ? "" : "s"} inside the warning area · {mwLabel(a.total_capacity_mw)} at full output · {fuelLine(a.capacity_by_fuel)}
      </div>
      <div className="vt-filings-tablewrap vt-tablewrap-flow">
        <table className="vt-filings-table">
          <thead>
            <tr><th>Plant</th><th>Fuel</th><th>Operator</th><th className="num">Full output</th></tr>
          </thead>
          <tbody>
            {shown.map((p, i) => (
              <tr key={`${p.name}-${i}`}>
                <td data-l="Plant">{p.name}</td>
                <td data-l="Fuel">{p.fuel || "—"}</td>
                <td data-l="Operator">{p.operator || "—"}</td>
                <td data-l="Full output" className="num">{mwLabel(p.capacity_mw)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(rest > 0 || all) && a.plants.length > FIRST && (
        <button type="button" className="vt-pua-more" data-vt-pua-more aria-expanded={all} onClick={() => setAll((v) => !v)}>
          {all ? `Show the largest ${FIRST} only` : `Show the other ${rest} plant${rest === 1 ? "" : "s"} (smaller)`}
        </button>
      )}
    </div>
  );
}

export default function PlantsUnderAlertsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<Payload>("/api/data/plants-under-alerts");
  const { data, retry } = feed;
  const [now, setNow] = useState(() => Date.now());

  // Warnings change by the minute, so the page asks again every two minutes.
  useEffect(() => {
    const t = window.setInterval(refreshTurn(retry, setNow), 120000);
    return () => window.clearInterval(t);
  }, [retry]);
  useEffect(() => { setNow(Date.now()); }, [data]);

  const alerts = data?.alerts ?? [];
  const ready = !!data && !data.warming_up;

  return (
    <div className="vt-filings-page" role="region" aria-label="Power plants under active weather warnings">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Zap size={16} />
        <div>
          <h1 className="vt-filings-title">Power plants under weather warnings</h1>
          <div className="vt-filings-sub">
            US power plants inside an active warning area of the National Weather Service.{" "}
            {ready && <><span data-vt-pua-age>{`Warnings read ${ageLabel(data!.as_of, now)}.`}</span>{" "}</>}
            <a href="https://www.weather.gov/documentation/services-web-api" target="_blank" rel="noreferrer">National Weather Service <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed} warming="The server is reading the weather warnings after a restart.">
      {ready && (
        <div className="vt-shortvol-body">
          {feed.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
          <div className="vt-filings-sub" data-vt-pua-scope>
            We checked {(data!.alerts_checked ?? 0).toLocaleString("en-US")} warning{data!.alerts_checked === 1 ? "" : "s"} with a mapped area against{" "}
            {(data!.plants_checked ?? 0).toLocaleString("en-US")} US plants. {alerts.length} cover{alerts.length === 1 ? "s" : ""} at least one plant.
            {typeof data!.zone_only_excluded === "number" && data!.zone_only_excluded > 0
              ? ` ${data!.zone_only_excluded.toLocaleString("en-US")} more name only a forecast zone, without a mapped area, so we could not check them.`
              : ""}
          </div>
          {alerts.length === 0 ? (
            <div className="vt-filings-state">No active warning covers a plant on our list right now.</div>
          ) : (
            alerts.map((a) => <AlertBlock key={a.id} a={a} now={now} />)
          )}
          <div className="vt-filings-sub vt-streams-foot">
            A plant inside a warning area is not necessarily affected or offline. This shows where warnings and plants
            overlap. It is not a forecast. Plant locations and sizes come from the WRI Global Power Plant Database (2021
            edition, CC BY 4.0), so newer plants are missing. Warnings come from the National Weather Service, public domain.
            Not for safety-of-life use.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
