// Vehicle complaints (#/data/vehicle-complaints): complaints drivers filed with
// NHTSA for a chosen list of models (server/nhtsaComplaints.ts). Reported
// numbers only.
import { CopyLink } from "@/components/CopyLink";
import { useMemo } from "react";
import { ArrowLeft, ExternalLink, Car } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";

interface VehicleStat {
  ticker: string;
  make: string;
  model: string;
  model_year: number;
  total_complaints: number;
  crash_count: number;
  fire_count: number;
  newest_filed: string | null;
}
interface ComplaintsResponse {
  kind: string;
  source?: string;
  attribution?: string;
  time?: string;
  count?: number;
  warming_up?: boolean;
  vehicles?: VehicleStat[];
}

const fmt = (n: number | null | undefined) => (n == null ? "—" : n.toLocaleString());

export default function VehicleComplaintsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<ComplaintsResponse>("/api/data/vehicle-complaints");
  const data = feed.data;

  // one block per company, most crash and fire reports first
  const groups = useMemo(() => {
    const byTicker = new Map<string, VehicleStat[]>();
    for (const v of data?.vehicles || []) {
      const list = byTicker.get(v.ticker) || [];
      list.push(v);
      byTicker.set(v.ticker, list);
    }
    return Array.from(byTicker.entries())
      .map(([ticker, vehicles]) => {
        const models = vehicles.slice().sort((a, b) => b.total_complaints - a.total_complaints);
        const totalComplaints = models.reduce((s, m) => s + m.total_complaints, 0);
        const totalCrash = models.reduce((s, m) => s + m.crash_count, 0);
        const totalFire = models.reduce((s, m) => s + m.fire_count, 0);
        return { ticker, models, totalComplaints, totalCrash, totalFire };
      })
      .sort((a, b) => (b.totalCrash + b.totalFire) - (a.totalCrash + a.totalFire));
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="NHTSA vehicle complaints">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Car size={16} />
        <div>
          <h1 className="vt-filings-title">Vehicle complaints</h1>
          <div className="vt-filings-sub">
            Safety complaints that drivers filed with the US regulator, NHTSA.{" "}
            {data && !data.warming_up ? `${data.count ?? 0} vehicles from ${groups.length} carmakers. ` : ""}
            <a href="https://www.nhtsa.gov/nhtsa-datasets-and-apis" target="_blank" rel="noreferrer">NHTSA data <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            This is a chosen list of popular models from listed carmakers, not every vehicle. A model that is missing here was
            not checked, which does not mean that it has no complaints. Companies with the most crash and fire reports come first.
          </div>
          <div className="vt-filings-sub">
            Counts are all complaints ever filed for that model and year, and a model that sells more gets more of them.
            Complaints are what drivers report and are not confirmed defects. This shows the reported numbers. It is not a
            forecast. We tested whether a jump in complaints predicts the carmaker's stock. It did not (September 2026).
          </div>

          {groups.length === 0 && <div className="vt-filings-state">No complaints are on file yet.</div>}

          {groups.map((g) => (
            <div key={g.ticker}>
              <div className="vt-filings-sub vt-shortvol-topheader">
                <span className="vt-filings-ticker">{g.ticker}</span> · {fmt(g.totalComplaints)} complaints ·{" "}
                {fmt(g.totalCrash)} with a crash · {fmt(g.totalFire)} with a fire
              </div>
              <div className="vt-filings-tablewrap">
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      <th>Model</th><th className="num">Total complaints</th>
                      <th className="num">Crash</th><th className="num">Fire</th><th>Newest filed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {g.models.map((m) => (
                      <tr key={`${m.make}-${m.model}-${m.model_year}`}>
                        <td data-l="Model">{m.make} {m.model} ({m.model_year})</td>
                        <td data-l="Total complaints" className="num">{fmt(m.total_complaints)}</td>
                        <td data-l="Crash" className="num">{fmt(m.crash_count)}</td>
                        <td data-l="Fire" className="num">{fmt(m.fire_count)}</td>
                        <td data-l="Newest filed">{m.newest_filed || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
          <div className="vt-filings-sub vt-streams-foot">Source: {data.attribution ?? "NHTSA Office of Defects Investigation"}, US government data.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
