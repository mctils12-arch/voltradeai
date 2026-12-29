// FiresNearFacilitiesView — strategic assets with active NASA FIRMS fire
// detections nearby (#/data/fires-near-facilities). server/routes.ts shipped
// the API-only route (server/firesFacilities.ts, worldview-globe Pillar 6
// backend-inference cross-tie) with no client view — same "shipped-data-
// no-UI" gap class as drought/midas/atsSummary before it (this is the next
// of the 4 named in the 2026-08-20 drought session's own NEXT note). RAW
// cross-tie (gate-0 observation), NOT a validated signal — the fires-near-
// assets -> insurer/utility/operator-returns hypothesis is filed in
// open_questions.md and stays gated. Not a spatial map layer (it's a
// derived join over the existing fires feed + strategic-sites archive, not
// its own registry entry), so it launches from the panel-top "Streams
// inventory" list like drought/crop-conditions. Reuses the generic
// .vt-filings-* table CSS (midas.tsx precedent) — no new styles.
import { useSyncExternalStore } from "react";
import { fmtKm, getUnits, subscribeUnits } from "@/lib/units";
import { categoryWords } from "@/lib/signalLadderWords";
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Flame } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { SAVED_ROWS_LINE, readAtLine } from "@/lib/dataPageWords";
import { firesEmptyNote, type FirePoll } from "@/lib/fireSource";

interface FacilityFireHit {
  id: string;
  name: string;
  lat: number;
  lon: number;
  category?: string;
  operator?: string;
  fires_within: number;
  nearest_km: number;
  max_frp: number | null;
}
interface FiresNearFacilitiesPayload {
  enabled?: boolean;
  awaiting_key?: boolean;
  warming_up?: boolean;
  no_detections?: boolean;
  poll?: FirePoll | null;
  kind?: string;
  as_of?: number;
  /** the source did not answer after a restart: these are saved rows, and the time is not a reading */
  from_saved?: boolean;
  radius_km?: number;
  fires_checked?: number;
  facilities_with_fires?: number;
  facilities?: FacilityFireHit[];
  note?: string;
  source?: string;
}

const frp = (n: number | null) => (n == null ? "—" : `${n.toFixed(1)} MW`);

export default function FiresNearFacilitiesView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FiresNearFacilitiesPayload>("/api/data/fires-near-facilities");
  const data = feed.data;
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  const km = (n: number, digits = 1) => fmtKm(n, digits, units);

  const facilities = data?.facilities ?? [];

  return (
    <div className="vt-filings-page" role="region" aria-label="Strategic facilities near active fires">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Flame size={16} />
        <div>
          <h1 className="vt-filings-title">Facilities near active fires (NASA FIRMS)</h1>
          <div className="vt-filings-sub">
            Which of the sites we track have a fire seen by satellite nearby.
            {data?.radius_km != null ? ` We look within ${km(data.radius_km)}.` : ""}{" "}
            <a href="https://firms.modaps.eosdis.nasa.gov" target="_blank" rel="noreferrer">Source: NASA FIRMS <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data?.awaiting_key && <div className="vt-filings-state">This feed isn't switched on yet.</div>}

      {data?.no_detections && (
        <div className="vt-filings-state" data-vt-fnf-nodata>
          {firesEmptyNote(data, Date.now())}. With no detections there is nothing to check against the facilities; this is not a reading of "no fires nearby".
        </div>
      )}

      {data?.enabled && !data.no_detections && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            Satellites spot heat, so a flare or a furnace can look like a fire. Detections reach us about three hours after the
            satellite passes. Do not use this page for safety decisions. It shows what was seen and is not a forecast.
          </div>
          <div className="vt-filings-sub">
            {data.from_saved ? SAVED_ROWS_LINE : readAtLine("Detections as of", data.as_of)}{" "}
            {data.fires_checked != null ? `We checked ${data.fires_checked.toLocaleString()} fire detections.` : ""}
            {data.facilities_with_fires != null ? ` ${data.facilities_with_fires} of our sites ${data.facilities_with_fires === 1 ? "has" : "have"} one within ${km(data.radius_km ?? 0)}.` : ""}
          </div>

          {facilities.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Site</th><th>Type</th><th>Operator</th>
                    <th className="num">Detections within {km(data.radius_km ?? 0)}</th>
                    <th className="num">Nearest</th><th className="num">Strongest fire (heat output)</th>
                  </tr>
                </thead>
                <tbody>
                  {facilities.map((f) => (
                    <tr key={f.id}>
                      <td data-l="Site">{f.name}</td>
                      <td data-l="Type">{f.category ? categoryWords(f.category) : "—"}</td>
                      <td data-l="Operator">{f.operator ?? "—"}</td>
                      <td data-l="Detections nearby" className="num">{f.fires_within}</td>
                      <td data-l="Nearest" className="num">{km(f.nearest_km)}</td>
                      <td data-l="Strongest fire" className="num">{frp(f.max_frp)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="vt-filings-state">None of these detections is within {km(data.radius_km ?? 0)} of one of our sites.</div>
          )}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
