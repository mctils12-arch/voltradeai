/**
 * WSDOT (Washington State DOT) highway cameras — WSDOT's own public ArcGIS
 * feature layer "WSDOT – Travel Information Cameras", keyless:
 *   https://data.wsdot.wa.gov/arcgis/rest/services/TravelInformation/TravelInfoCamerasWeather/FeatureServer/0
 * (ArcGIS Online item 6692b4f163bd4ec99b5a897b2d207aa6, owner OnlineMapSupport_WSDOT,
 * credit "Washington State Department of Transportation"). WSDOT describes it as
 * "a point layer from the WSDOT Travel Center App depicting locations of WSDOT
 * cameras along the state routes. The image is refreshed approximately every
 * 5 minutes". Terms (item licenseInfo, read 2026-12-16): the feed "is intended
 * for 'low volume' use only", WSDOT "may cancel or restrict access for any
 * reason", no warranty, user indemnifies WSDOT; no commercial-use restriction
 * is stated. We honour "low volume": one catalog read per server per 6 h, stills
 * only on viewer open, ≤1 still/s with a 5-minute floor per camera.
 *
 * OWNER FILTER: the layer also lists ~75 cameras whose stills live on other
 * owners' hosts (ODOT TripCheck, NPS, Seattle, airports, a lodge). WSDOT only
 * links them; their owners' terms were not read, so they are DROPPED — only
 * stills on images.wsdot.wa.gov are served.
 *
 * HEADING HONESTY: `CompassDirection` (B/N/S/E/W/O) is undocumented (the
 * Traveler API's matching CameraLocation.Direction has no definition either),
 * and it contradicts the camera's own title where the title names a view
 * ("Vantage Br. (View East)" = W, "US 97 Interchange (View South)" = E,
 * "S 38th St looking South" = B — 8 of the 34 titled views, probed
 * 2026-12-16). It is therefore neither a heading nor a documented travel
 * direction: heading_deg = null, travel_direction = null. The title (shown
 * verbatim as the camera name) carries the view where WSDOT wrote one.
 * The layer's weather stations (FeatureServer/1) carry no camera id, so no
 * sensors are attached.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";
import { arcgisQueryAll, hostOf, pointOf, str, type ArcgisFeature } from "./arcgis";

export const WSDOT_LAYER = "https://data.wsdot.wa.gov/arcgis/rest/services/TravelInformation/TravelInfoCamerasWeather/FeatureServer/0";
export const WSDOT_STILL_HOSTS = new Set(["images.wsdot.wa.gov"]);

/** "I-5 at MP 3.2: Main St" -> "I-5"; "SR 433 at ..." -> "SR 433"; "US 12" -> "US 12". */
export function wsdotRouteRef(title: string): string | null {
  const m = /^\s*(I|SR|US)[\s-]?(\d{1,3}[A-Z]?)\b/i.exec(title);
  if (!m) return null;
  const p = m[1].toUpperCase();
  return p === "I" ? `I-${m[2]}` : `${p} ${m[2]}`;
}

export function parseWsdot(json: unknown): IngestedCamera[] {
  const feats = (json as { features?: ArcgisFeature[] } | null)?.features;
  if (!Array.isArray(feats)) return [];
  const out: IngestedCamera[] = [];
  for (const f of feats) {
    const a = f?.attributes || {};
    const p = pointOf(f);
    const id = str(a.OBJECTID);
    const img = str(a.ImageURL);
    if (!p || !id || !WSDOT_STILL_HOSTS.has(hostOf(img) ?? "")) continue;
    const name = str(a.CameraTitle) || `WSDOT camera ${id}`;
    out.push({
      id: `wsdot:${id}`, source: "wsdot", source_id: id, name,
      src_lat: p.lat, src_lon: p.lon, lat: p.lat, lon: p.lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null, heading_field: null,
      road: { ref: wsdotRouteRef(name), travel_direction: null, locality: null },
      stream_url: null,
      in_service: true, // the layer lists only cameras on WSDOT's Travel Center map
      still_update_s: 300, // "refreshed approximately every 5 minutes" (layer description)
      sensors: [],
      record_at: null,
      still_url: img,
    });
  }
  return out;
}

export const wsdotAdapter: CameraAdapter = {
  id: "wsdot",
  label: "WSDOT (Washington State DOT)",
  credit: "Washington State Department of Transportation (WSDOT)",
  commercial_ok: true,
  terms_url: "https://www.arcgis.com/home/item.html?id=6692b4f163bd4ec99b5a897b2d207aa6",
  catalogTtlMs: 6 * 60 * 60_000, // "low volume" feed; the camera list changes rarely
  minStillIntervalMs: 5 * 60_000,
  stillRatePerSec: 1,
  stillBurst: 4,
  async fetchCatalog(fetchImpl) {
    const features = await arcgisQueryAll(fetchImpl, WSDOT_LAYER, { outFields: "OBJECTID,CameraTitle,ImageURL,CompassDirection" });
    return parseWsdot({ features });
  },
};
