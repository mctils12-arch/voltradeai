/**
 * Caltrans CWWP2 CCTV — California DOT's own published traffic-camera feed
 * (Commercial Wholesale Web Portal 2), keyless JSON per district:
 *   https://cwwp2.dot.ca.gov/data/d{N}/cctv/cctvStatusD{NN}.json
 * CWWP2 exists to give "real-time travel information to commercial, media
 * Information Service Providers (ISPs), agencies, and the public"
 * (dot.ca.gov/programs/traffic-operations/traveler-information/cwwp) — the
 * owner deliberately publishes these stills for public display.
 * Field meanings: cwwp2.dot.ca.gov/documentation/cctv/cctv-field-description.htm
 *
 * HEADING HONESTY: Caltrans `location.direction` is "The direction of
 * travel the CCTV is located on" (North/South/East/West/Median) — the ROAD's
 * travel direction, not where the camera points (CCTV domes pan). It is
 * kept as `road.travel_direction`; `heading_deg` stays null, so every
 * Caltrans camera draws un-rotated with no arrow. Caltrans publishes no
 * sensor link per camera (RWIS stations are a separate feed with no camera
 * id), so `sensors` stays empty rather than guessed by proximity.
 *
 * Stills refresh upstream every `currentImageUpdateFrequency` minutes
 * (5 on all D4 cameras, probed 2026-12-16); the image carries a real
 * Last-Modified header, which becomes the viewer's image age.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";

export const CALTRANS_DISTRICTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

const s = (v: unknown): string => (v == null ? "" : String(v)).trim();
const reported = (v: unknown): string | null => {
  const t = s(v);
  return t === "" || /^not reported$/i.test(t) ? null : t;
};

/** One district file -> cameras. Rows without finite coordinates are
 *  dropped (counted by the caller via length difference). Pure. */
export function parseCaltransDistrict(json: unknown, district: number): IngestedCamera[] {
  const rows = (json as { data?: unknown[] } | null)?.data;
  if (!Array.isArray(rows)) return [];
  const out: IngestedCamera[] = [];
  for (const row of rows) {
    const c = (row as { cctv?: Record<string, any> })?.cctv;
    if (!c) continue;
    const loc = c.location || {};
    const lat = Number(loc.latitude), lon = Number(loc.longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0)) continue;
    const img = c.imageData || {};
    const still = reported(img.static?.currentImageURL);
    const freqMin = Number(reported(img.static?.currentImageUpdateFrequency));
    const stream = reported(img.streamingVideoURL);
    const idx = s(c.index);
    // the still's file stem is Caltrans' stable camera key; index is a row number
    const stem = still ? (still.split("/").pop() || "").replace(/\.[a-z]+$/i, "") : "";
    const source_id = `d${district}-${stem || idx}`;
    const rt = c.recordTimestamp || {};
    const recordAt = rt.recordEpoch && Number.isFinite(Number(rt.recordEpoch)) ? new Date(Number(rt.recordEpoch) * 1000).toISOString() : null;
    out.push({
      id: `caltrans:${source_id}`,
      source: "caltrans",
      source_id,
      name: s(loc.locationName) || `Caltrans D${district} camera ${idx}`,
      src_lat: lat, src_lon: lon, lat, lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null,
      heading_field: null,
      road: {
        ref: reported(loc.route),
        travel_direction: reported(loc.direction),
        locality: reported(loc.nearbyPlace),
      },
      stream_url: stream && /^https:\/\//.test(stream) ? stream : null,
      in_service: s(c.inService).toLowerCase() === "true",
      still_update_s: Number.isFinite(freqMin) && freqMin > 0 ? freqMin * 60 : null,
      sensors: [],
      record_at: recordAt,
      still_url: still && /^https:\/\/cwwp2\.dot\.ca\.gov\//.test(still) ? still : null,
    });
  }
  return out;
}

export const caltransAdapter: CameraAdapter = {
  id: "caltrans",
  label: "Caltrans (California DOT)",
  credit: "Caltrans CWWP2 — California Department of Transportation",
  commercial_ok: true,
  terms_url: "https://dot.ca.gov/programs/traffic-operations/traveler-information/cwwp",
  catalogTtlMs: 60 * 60_000,
  minStillIntervalMs: 60_000,
  stillRatePerSec: 4,
  stillBurst: 8,
  async fetchCatalog(fetchImpl) {
    const all: IngestedCamera[] = [];
    let failed = 0;
    // sequential: 12 static files, once an hour per server — gentle on CWWP2
    for (const d of CALTRANS_DISTRICTS) {
      const url = `https://cwwp2.dot.ca.gov/data/d${d}/cctv/cctvStatusD${String(d).padStart(2, "0")}.json`;
      try {
        const r = await fetchImpl(url, { signal: AbortSignal.timeout(30_000) });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        all.push(...parseCaltransDistrict(await r.json(), d));
      } catch (e) {
        failed++;
        console.warn(`[cameras] caltrans D${d} failed: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    if (failed === CALTRANS_DISTRICTS.length) throw new Error("every Caltrans district failed");
    return all;
  },
};
