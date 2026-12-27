/**
 * USGS Ashcam — the USGS Volcano Hazards Program's public webcam API
 * (Alaska Volcano Observatory host volcview.wr.usgs.gov), which serves the
 * observatories' volcano webcams (AVO, HVO Kilauea/Mauna Loa, CVO Cascades,
 * YVO Yellowstone) plus the FAA aviation weather cameras USGS re-serves for
 * ash monitoring. Keyless JSON, one call:
 *   https://volcview.wr.usgs.gov/ashcam-api/webcamApi/webcams
 * Docs: https://avo-volcview.wr.usgs.gov/ashcam-api/webcamApi
 * Terms: USGS-authored information is U.S. public domain
 * (https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits);
 * FAA imagery is also a U.S. federal work.
 *
 * OWNER FILTER (hard limit): Ashcam also lists a few cameras owned by
 * resorts or private operators (Timberline, Crystal Mountain, Mt. Bachelor,
 * snowcrest.net, NWCAA's contractor) whose `externalUrl` points off .gov.
 * Their imagery is not public domain, so they are DROPPED: a row is kept
 * only when its externalUrl is empty (the observatory's own camera) or on a
 * .gov host, and its current image is on volcview.wr.usgs.gov.
 *
 * HEADING: `bearingDeg` is not defined in the API docs, so it was checked
 * against the camera names that carry a compass suffix (…-N, …-NW, …): all
 * 232 non-zero bearings in the 2026-12-16 catalog lie within 50° of the
 * named direction, so the field is the direction the camera FACES. A bearing
 * of exactly 0 is a placeholder (22 cameras named -E/-S/-W… carry 0), so 0
 * is treated as NOT PUBLISHED (null) — a genuinely north-facing camera loses
 * its arrow rather than an unknown camera gaining a false one.
 *
 * Cameras do not watch a road (roadSnap:false). No sensors are linked by
 * the source. A camera whose newest image is older than STALE_DAYS is
 * dropped as no longer reporting; younger ones show their true image age.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";
import { normHeading } from "../cameras";

export const ASHCAM_URL = "https://volcview.wr.usgs.gov/ashcam-api/webcamApi/webcams";
export const ASHCAM_STALE_DAYS = 30;

const s = (v: unknown): string => (v == null ? "" : String(v)).trim();

/** true when the camera is the observatory's own (no external link) or the
 *  external link is a U.S. government host */
export function ashcamOwnerAllowed(externalUrl: unknown): boolean {
  const u = s(externalUrl);
  if (u === "") return true;
  let host = "";
  try { host = new URL(u).hostname.toLowerCase(); } catch { return false; }
  return host.endsWith(".gov");
}

/** bearingDeg -> heading: finite and non-zero only (0 = placeholder). */
export function ashcamHeading(v: unknown): number | null {
  const h = normHeading(v);
  return h == null || h === 0 ? null : h;
}

export function parseAshcam(json: unknown, nowMs: number = Date.now()): IngestedCamera[] {
  const rows = (json as { webcams?: unknown[] } | null)?.webcams;
  if (!Array.isArray(rows)) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const r of rows) {
    const w = r as Record<string, unknown>;
    const lat = Number(w.latitude), lon = Number(w.longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0)) continue;
    if (Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    if (!ashcamOwnerAllowed(w.externalUrl)) continue;
    const still = s(w.currentImageUrl);
    if (!/^https:\/\/volcview\.wr\.usgs\.gov\/ashcam-api\/images\//.test(still)) continue;
    const lastTs = Number(w.lastImageTimestamp);
    if (!Number.isFinite(lastTs) || lastTs <= 0) continue;
    if (nowMs - lastTs * 1000 > ASHCAM_STALE_DAYS * 86_400_000) continue;
    const code = s(w.webcamCode);
    if (!code) continue;
    const source_id = code.replace(/\s+/g, "_");
    if (seen.has(source_id)) continue;
    seen.add(source_id);
    const heading = ashcamHeading(w.bearingDeg);
    const volcano = s(w.vName);
    const faa = s(w.faaInd).toUpperCase() === "Y";
    const base = s(w.webcamName) || code;
    const name = [base, volcano && !base.toLowerCase().includes(volcano.toLowerCase()) ? volcano : "", faa ? "FAA camera" : ""].filter(Boolean).join(" · ");
    out.push({
      id: `usgs_ashcam:${source_id}`,
      source: "usgs_ashcam",
      source_id,
      name,
      src_lat: lat, src_lon: lon, lat, lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: heading,
      heading_field: heading == null ? null : "bearingDeg",
      road: null,
      stream_url: null,
      in_service: true,
      still_update_s: null,
      sensors: [],
      record_at: new Date(lastTs * 1000).toISOString(),
      still_url: encodeURI(still),
    });
  }
  return out;
}

export const usgsAshcamAdapter: CameraAdapter = {
  id: "usgs_ashcam",
  label: "USGS volcano webcams (Ashcam)",
  credit: "USGS Volcano Hazards Program — Ashcam (AVO, HVO, CVO, YVO; FAA cameras re-served by USGS where marked)",
  commercial_ok: true,
  terms_url: "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
  catalogTtlMs: 60 * 60_000,
  minStillIntervalMs: 120_000,
  stillRatePerSec: 2,
  stillBurst: 6,
  roadSnap: false,
  async fetchCatalog(fetchImpl) {
    const r = await fetchImpl(ASHCAM_URL, { signal: AbortSignal.timeout(30_000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    // Ashcam answers JSON with a text/html content type — parse the text
    const cams = parseAshcam(JSON.parse(await r.text()));
    if (cams.length === 0) throw new Error("Ashcam catalog parsed to 0 cameras");
    return cams;
  },
};
