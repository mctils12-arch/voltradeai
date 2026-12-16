/**
 * Iowa DOT traffic cameras — Iowa DOT's own public ArcGIS feature layer
 * "Traffic Cameras" (ArcGIS Online item c4063f200a7b4da5826e2ac86c677cf5,
 * owner IowaDOT_OTO, credit "Iowa Department of Transportation"), keyless:
 *   https://services.arcgis.com/8lRhdTsQyJpO52F1/arcgis/rest/services/Traffic_Cameras_View/FeatureServer/0
 * Iowa DOT: "Intelligent Transportation System (ITS) CCTV Cameras. Includes
 * location of cameras, static image URL, and motion video URL where
 * available. This data gets updated once a day." LICENSE: Creative Commons
 * Attribution 4.0 International + "Iowa DOT's GIS Data Terms of Use"
 * (item licenseInfo, read 2026-12-16) -> commercial use allowed with credit.
 *
 * One row per camera VIEW: an RWIS site or rest area has several views (one
 * per lens, e.g. "R36: US 34 East"), all at the site's coordinates. The
 * still's file stem (qctv34hd, RWIS_36-01) is Iowa DOT's stable key, so it
 * is the source id; the view's ImageName is appended to the site name when
 * it differs. Types: "Iowa DOT" (ITS CCTV, most with HLS video on
 * video.iowadot.gov), "RWIS" (cameras at road-weather stations), "Rest
 * Area/Parking".
 *
 * HEADING HONESTY: the layer has no direction field. Descriptions sometimes
 * name a carriageway ("EB Mississippi River") and RWIS view names name a
 * road ("US 34 East") — neither is a documented camera bearing, so
 * heading_deg = null and nothing is parsed out of the text. SENSORS: the
 * RWIS views sit at road-weather stations, but this layer links no
 * reading or station feed (COMMON_ID "RWIS_36" is not tied to a published
 * observation endpoint by Iowa DOT here), so sensors stay empty rather
 * than joined by guesswork.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";
import { arcgisQueryAll, hostOf, pointOf, str, strOrNull, type ArcgisFeature } from "./arcgis";

export const IOWA_LAYER = "https://services.arcgis.com/8lRhdTsQyJpO52F1/arcgis/rest/services/Traffic_Cameras_View/FeatureServer/0";
const STILL_HOSTS = new Set(["atmsqf.iowadot.gov"]);
const VIDEO_HOSTS = new Set(["video.iowadot.gov"]);

/** UpdateDate 20261215 + UpdateTime 64258 (H)HMMSS + UTCoffset -600 (= -06:00) -> ISO. */
export function iowaRecordAt(date: unknown, time: unknown, offset: unknown): string | null {
  const d = str(date), t = str(time).padStart(6, "0"), o = Number(offset);
  if (!/^\d{8}$/.test(d) || !/^\d{6}$/.test(t) || !Number.isFinite(o)) return null;
  const sign = o < 0 ? "-" : "+";
  const ab = Math.abs(o);
  const off = `${sign}${String(Math.floor(ab / 100)).padStart(2, "0")}:${String(ab % 100).padStart(2, "0")}`;
  const ms = Date.parse(`${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}T${t.slice(0, 2)}:${t.slice(2, 4)}:${t.slice(4, 6)}${off}`);
  return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
}

export function parseIowaDot(json: unknown): IngestedCamera[] {
  const feats = (json as { features?: ArcgisFeature[] } | null)?.features;
  if (!Array.isArray(feats)) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const f of feats) {
    const a = f?.attributes || {};
    const p = pointOf(f, "latitude", "longitude");
    const img = str(a.ImageURL);
    if (!p || !STILL_HOSTS.has(hostOf(img) ?? "")) continue;
    const stem = (img.split("/").pop() || "").replace(/\.[a-z]+$/i, "");
    if (!stem || seen.has(stem.toLowerCase())) continue;
    seen.add(stem.toLowerCase());
    const site = str(a.Desc_);
    const view = str(a.ImageName);
    // a view name that already starts with the site name is the fuller label on its own
    const name = !site ? view || `Iowa DOT camera ${stem}` : !view || view === site ? site : view.startsWith(site) ? view : `${site} — ${view}`;
    const video = str(a.VideoURL);
    out.push({
      id: `iowadot:${stem}`, source: "iowadot", source_id: stem, name,
      src_lat: p.lat, src_lon: p.lon, lat: p.lat, lon: p.lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null, heading_field: null,
      road: { ref: strOrNull(a.Route), travel_direction: null, locality: null },
      stream_url: VIDEO_HOSTS.has(hostOf(video) ?? "") && /\.m3u8$/i.test(video) ? video : null,
      in_service: true, // the layer carries no status field; a dead still shows its true age in the viewer
      still_update_s: null, // Iowa DOT states no still refresh period for the public snapshots
      sensors: [],
      record_at: iowaRecordAt(a.UpdateDate, a.UpdateTime, a.UTCoffset),
      still_url: img,
    });
  }
  return out;
}

export const iowaDotAdapter: CameraAdapter = {
  id: "iowadot",
  label: "Iowa DOT",
  credit: "Iowa Department of Transportation (CC BY 4.0)",
  commercial_ok: true,
  terms_url: "https://www.arcgis.com/home/item.html?id=c4063f200a7b4da5826e2ac86c677cf5",
  catalogTtlMs: 6 * 60 * 60_000, // Iowa DOT rebuilds the layer once a day
  minStillIntervalMs: 60_000,
  stillRatePerSec: 2,
  stillBurst: 6,
  async fetchCatalog(fetchImpl) {
    const features = await arcgisQueryAll(fetchImpl, IOWA_LAYER, {
      outFields: "Desc_,UpdateDate,UpdateTime,UTCoffset,Route,ImageName,ImageURL,VideoURL,latitude,longitude,Type",
    });
    return parseIowaDot({ features });
  },
};
