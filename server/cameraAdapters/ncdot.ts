/**
 * NCDOT traffic cameras — NCDOT's own public ArcGIS feature layer
 * "NCDOT_Cameras" (ArcGIS Online item eace738dc8d44ff99b2793459572d86e,
 * owner TIMSApp.NCDOT.GOV — NCDOT's Traveler Information Management System,
 * the system behind DriveNC; published 2026-09-14), keyless:
 *   https://services.arcgis.com/NuWFvHYDMVmmxMeM/arcgis/rest/services/NCDOT_Cameras/FeatureServer/0
 * TERMS (item licenseInfo, read 2026-12-16): a liability disclaimer only —
 * "NCDOT shall not be held liable for any errors in this data ... Primary
 * sources ... must be consulted for verification". No use restriction is
 * stated; commercial_ok true on that basis (re-read at monetization).
 *
 * The layer's `LocationName` is NCDOT's device code ("CCTV10-I485-30.1O_I85"
 * = division 10, I-485 mile 30.1, Outer loop, at I-85); it is shown verbatim.
 * STATUS: `CameraStatus` (Active Streaming / Active Not Streaming / Active
 * Disconnected / Inactive / Unknown) and `ImageStatus` (Recent / Stale /
 * Unavailable) are NCDOT's own; a camera is in service when it is Active and
 * not Disconnected and its image is not Unavailable. Out-of-service cameras
 * are kept and drawn grey.
 *
 * HEADING HONESTY: no direction field. The device code's bound letter
 * (N/S/E/W/I/O/M) names the carriageway or loop the pole stands on, not where
 * the PTZ camera points — nothing is parsed out of it; heading_deg = null.
 * No sensors (the layer links none).
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";
import { arcgisQueryAll, hostOf, pointOf, str, strOrNull, type ArcgisFeature } from "./arcgis";

export const NCDOT_LAYER = "https://services.arcgis.com/NuWFvHYDMVmmxMeM/arcgis/rest/services/NCDOT_Cameras/FeatureServer/0";
const STILL_HOST = /^cf[a-z]{2}\.services\.ncdot\.gov$/;

export function ncdotInService(cameraStatus: unknown, imageStatus: unknown): boolean {
  const c = str(cameraStatus).toLowerCase(), i = str(imageStatus).toLowerCase();
  return c.startsWith("active") && !c.includes("disconnected") && i !== "unavailable";
}

export function parseNcdot(json: unknown): IngestedCamera[] {
  const feats = (json as { features?: ArcgisFeature[] } | null)?.features;
  if (!Array.isArray(feats)) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const f of feats) {
    const a = f?.attributes || {};
    const p = pointOf(f, "Latitude", "Longitude");
    const id = str(a.CameraId);
    if (!p || !id || seen.has(id)) continue;
    seen.add(id);
    const img = str(a.ImageUrl);
    const still = STILL_HOST.test(hostOf(img) ?? "") ? img : null;
    out.push({
      id: `ncdot:${id}`, source: "ncdot", source_id: id,
      name: str(a.LocationName) || str(a.Description) || `NCDOT camera ${id}`,
      src_lat: p.lat, src_lon: p.lon, lat: p.lat, lon: p.lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null, heading_field: null,
      // County is NOT used: spot checks found it wrong (CCTV05-I85-174N_US15-501 in Durham
      // labelled Wake; CCTV01-NC12-N_CHICKAHAUK in Dare labelled Brunswick)
      road: { ref: strOrNull(a.Highway), travel_direction: null, locality: null },
      stream_url: null, // the layer publishes no stream URL
      in_service: still != null && ncdotInService(a.CameraStatus, a.ImageStatus),
      still_update_s: null, // NCDOT states no refresh period; the still's Last-Modified gives its age
      sensors: [],
      record_at: null,
      still_url: still,
    });
  }
  return out;
}

export const ncdotAdapter: CameraAdapter = {
  id: "ncdot",
  label: "NCDOT (North Carolina DOT)",
  credit: "North Carolina Department of Transportation (NCDOT)",
  commercial_ok: true,
  terms_url: "https://www.arcgis.com/home/item.html?id=eace738dc8d44ff99b2793459572d86e",
  catalogTtlMs: 30 * 60_000, // statuses change through the day
  minStillIntervalMs: 60_000,
  stillRatePerSec: 2,
  stillBurst: 6,
  async fetchCatalog(fetchImpl) {
    const features = await arcgisQueryAll(fetchImpl, NCDOT_LAYER, {
      outFields: "CameraId,CameraStatus,Description,Highway,ImageUrl,LocationName,Latitude,Longitude,ImageStatus,County",
    });
    return parseNcdot({ features });
  },
};
