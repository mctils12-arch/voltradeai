/**
 * OHGO (Ohio DOT) public API cameras:
 *   GET https://publicapi.ohgo.com/api/v1/cameras?page-all=true
 *   Authorization: APIKEY <key>      (free key on registration)
 * Docs (read 2026-12-16): publicapi.ohgo.com/docs/v1/cameras + the swagger
 * at /docs/v1/swagger.json (CameraApiResult{lastUpdated, results[Camera]},
 * Camera{id, latitude, longitude, location, description, cameraViews[]},
 * CameraView{direction, smallUrl, largeUrl, mainRoute}). "Image snapshots
 * are updated every 5 seconds."
 * TERMS (publicapi.ohgo.com/docs/terms-of-use, read 2026-12-16): "provided as
 * a free service with some stipulations to prevent abuse" — a registered key
 * on every request, ODOT-set request quotas, no excessive use / DoS / security
 * bypass / promoting illegal activity. No restriction on commercial use or on
 * display by third parties is stated -> commercial_ok true (re-read at
 * monetization). KEY: OHGO_API_KEY; unset -> no cameras, one loud log line.
 *
 * HEADING: OHGO documents CameraView.direction as "Direction the camera is
 * facing. PTZ ... means the camera has no fixed position." That IS a view
 * direction, so a plain compass value (N, NE, ..., "North East") becomes
 * heading_deg (heading_field "cameraViews.direction"); PTZ, carriageway words
 * ("Northbound" names lanes, not a bearing) and anything else stay null
 * (carriageway words go to road.travel_direction). The value vocabulary is
 * not enumerated in the docs, and no key was available this session, so the
 * mapping is tested on schema-shaped rows only: CHECK ON THE FIRST KEYED PULL
 * that fixed views' directions match their images before trusting arrows.
 * Weather sensor sites carry no camera id -> no sensors.
 */

import { cameraKeyEnv } from "../cameraKeys";
import type { CameraAdapter, IngestedCamera } from "../cameras";
import { hostOf, str, strOrNull } from "./arcgis";

export const OHGO_URL = "https://publicapi.ohgo.com/api/v1/cameras?page-all=true";
export const OHGO_ENV = ["OHGO_API_KEY"];
/** ODOT image hosts; a still elsewhere is refused (confirm on the first keyed pull). */
const STILL_SUFFIXES = ["ohgo.com", "dot.state.oh.us", "ohio.gov"];

const COMPASS: Record<string, number> = {
  n: 0, north: 0, ne: 45, northeast: 45, e: 90, east: 90, se: 135, southeast: 135,
  s: 180, south: 180, sw: 225, southwest: 225, w: 270, west: 270, nw: 315, northwest: 315,
};

/** Documented view direction -> degrees, only for a plain compass value. */
export function ohgoHeading(v: unknown): number | null {
  const k = str(v).toLowerCase().replace(/[\s_-]+/g, "");
  return k in COMPASS ? COMPASS[k] : null;
}

export function ohgoBound(v: unknown): string | null {
  const m = /^(north|south|east|west)bound$/i.exec(str(v));
  return m ? `${m[1][0].toUpperCase()}${m[1].slice(1).toLowerCase()}bound` : null;
}

function stillOk(u: string): boolean {
  const h = hostOf(u);
  return !!h && STILL_SUFFIXES.some((s) => h === s || h.endsWith(`.${s}`));
}

export function parseOhgo(json: unknown): IngestedCamera[] {
  const res = (json as { results?: unknown[]; lastUpdated?: string } | null);
  if (!res || !Array.isArray(res.results)) return [];
  const recordAt = res.lastUpdated && Number.isFinite(Date.parse(res.lastUpdated)) ? new Date(res.lastUpdated).toISOString() : null;
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const cam of res.results as Array<Record<string, unknown>>) {
    const lat = Number(cam?.latitude), lon = Number(cam?.longitude);
    const siteId = str(cam?.id);
    if (!siteId || !Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const views = Array.isArray(cam.cameraViews) ? (cam.cameraViews as Array<Record<string, unknown>>) : [];
    views.forEach((v, i) => {
      const still = [str(v?.largeUrl), str(v?.smallUrl)].find(stillOk) ?? null;
      if (!still) return;
      const source_id = `${siteId}-${i}`;
      if (seen.has(source_id)) return;
      seen.add(source_id);
      const heading = ohgoHeading(v.direction);
      const dir = str(v.direction);
      const site = str(cam.location) || str(cam.description) || `OHGO camera ${siteId}`;
      out.push({
        id: `ohgo:${source_id}`, source: "ohgo", source_id,
        name: dir ? `${site} — ${dir}` : site,
        src_lat: lat, src_lon: lon, lat, lon,
        snapped: false, snap_m: null, snap_ref: null,
        heading_deg: heading,
        heading_field: heading == null ? null : "cameraViews.direction",
        road: { ref: strOrNull(v.mainRoute), travel_direction: ohgoBound(v.direction), locality: null },
        stream_url: null,
        in_service: true, // OHGO lists cameras it is serving; the still's age shows staleness
        still_update_s: 5, // "Image snapshots are updated every 5 seconds" (the service's 60 s floor still applies)
        sensors: [],
        record_at: recordAt,
        still_url: still,
      });
    });
  }
  return out;
}

export function makeOhgoAdapter(env: NodeJS.ProcessEnv = process.env): CameraAdapter & { envVars: string[] } {
  let warned = false;
  return {
    id: "ohgo",
    label: "OHGO (Ohio DOT)",
    credit: "Ohio Department of Transportation — OHGO",
    commercial_ok: true,
    terms_url: "https://publicapi.ohgo.com/docs/terms-of-use",
    envVars: OHGO_ENV,
    catalogTtlMs: 60 * 60_000,
    minStillIntervalMs: 60_000,
    stillRatePerSec: 2,
    stillBurst: 6,
    async fetchCatalog(fetchImpl) {
      const key = OHGO_ENV.map((k) => env[k]).find((v) => typeof v === "string" && v.trim() !== "");
      if (!key) {
        if (!warned) { console.warn("[cameras] ohgo: AWAITING KEY — set OHGO_API_KEY (free registration at publicapi.ohgo.com); serving no cameras"); warned = true; }
        return [];
      }
      const r = await fetchImpl(OHGO_URL, { headers: { Authorization: `APIKEY ${key.trim()}` }, signal: AbortSignal.timeout(30_000) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return parseOhgo(await r.json());
    },
  };
}

export const ohgoAdapter = makeOhgoAdapter(cameraKeyEnv);
