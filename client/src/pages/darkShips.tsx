// DarkShipsView: counts of ships that stop reporting, change identity or loiter (#/data/dark-ships), from our own
// ship-position archive (server/shadowFleet.ts, GET /api/data/shadowstats). Until 2026-12-29 these figures stood
// only in a note under the layer's row in the Layers list; the row drew nothing on the map and left it.
//
// Counts only. The answer also names a few ships as examples; a gap can be a hole in the coverage, so no ship is
// named here until the reading is proven (datacore/signal_ladder.json). Uses the .vt-filings-* page as it stands.
import { useEffect, useState } from "react";
import { ArrowLeft, Ship } from "lucide-react";
import { relativeAge } from "@/lib/signalProducts";
import { darkShipCounts, zoneRows, type DarkShipStats } from "@/lib/darkShips";

export default function DarkShipsView({ onBack }: { onBack: () => void }) {
  const [data, setData] = useState<DarkShipStats | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let stop = false;
    (async () => {
      try {
        const r = await fetch("/api/data/shadowstats");
        if (!r.ok) throw new Error(String(r.status));
        const d = await r.json();
        if (!stop) setData(d);
      } catch {
        if (!stop) setError(true);
      }
    })();
    return () => { stop = true; };
  }, []);

  const ready = !!data && !data.warming_up;
  const counts = ready ? darkShipCounts(data) : [];
  const zones = ready ? zoneRows(data) : [];

  return (
    <div className="vt-filings-page" role="region" aria-label="Dark ships">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Ship size={16} />
        <div>
          <div className="vt-filings-title">Dark ships</div>
          <div className="vt-filings-sub">
            ships that go silent, change identity or loiter ·{" "}
            {ready ? `last ${data.window_hours} hours${data.generated_at ? `, counted ${relativeAge(data.generated_at)}` : ""}` : error ? "not loaded" : "loading…"}
          </div>
        </div>
      </div>

      {error && <div className="vt-filings-state">The counts didn't load. Go back and open the page again to retry.</div>}
      {!error && !data && <div className="vt-filings-state">Loading the counts…</div>}
      {!error && data?.warming_up && <div className="vt-filings-state">The first count is still running. It takes a few minutes after a restart.</div>}

      {ready && (
        <div className="vt-shortvol-body vt-dark-ships">
          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead><tr><th>What was seen</th><th className="num">Count</th></tr></thead>
              <tbody>
                {counts.map((c) => (
                  <tr key={c.label}>
                    <td data-l=""><span>{c.label}<span className="vt-dark-note">{c.note}</span></span></td>
                    <td data-l="Count" className="num">{c.value.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="vt-filings-tablewrap">
            <table className="vt-filings-table">
              <thead><tr><th>Where ships loiter</th><th className="num">Ships</th></tr></thead>
              <tbody>
                {zones.map((z) => (
                  <tr key={z.id}>
                    <td data-l="">{z.name}</td>
                    <td data-l="Ships" className="num">{z.ships.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="vt-filings-sub">
            From our own archive of ship positions, which comes from receivers on land. A silent ship may only have sailed
            out of their reach, so these are counts, not a claim about any ship, and we make no forecast from them.
          </div>
        </div>
      )}
    </div>
  );
}
