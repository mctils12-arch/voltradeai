/**
 * The shared "511 platform" camera API used by several state DOTs' 511 sites
 * (same vendor software, same documented endpoint and schema):
 *   GET https://<site>/api/v2/get/cameras?key=<developer key>&format=json
 * documented per site at https://<site>/help/endpoint/cameras (read
 * 2026-12-16 for 511GA, AZ511, NVroads, Idaho 511, UDOT Traffic, 511WI):
 * each camera has Id, Source, SourceId, Roadway, Direction, Latitude,
 * Longitude, Location, Views[{Id, Url (the still image), Status
 * Enabled|Disabled, Description, VideoUrl?}]. "Requires a developer key ...
 * Throttling is enabled. Ten calls every 60 seconds." — we make ONE catalog
 * call per server per hour; stills are the Views' own image URLs on the 511
 * site, fetched only when a viewer opens.
 *
 * KEY + TERMS GATE: every one of these APIs needs a developer key issued to a
 * registered account, and the access agreement is accepted at key signup
 * (not readable without an account). Wisconsin's published agreement shows
 * how strict these can be ("Any commercial or public use ... by a
 * third-party requires explicit written consent from WisDOT") — so 511WI
 * has NO adapter, and every state built on this factory is
 * `commercial_ok: false` until the human reads that state's agreement while
 * obtaining the key. The key lives in the state's env var (never in code);
 * when it is unset the adapter returns [] with one loud log line, and the
 * layer's registry entry names the variable (requiresEnv -> awaiting_key).
 *
 * HEADING HONESTY: the docs call `Direction` "where the camera is facing",
 * but the vocabulary is carriageway words (Northbound, Inbound, Both
 * Directions, Unknown) and some sites send bare compass words (North,
 * East). A "-bound" value names the lanes the camera watches — kept as the
 * road's direction of travel. Nothing becomes `heading_deg`: no compass
 * bearing is published, and bare compass words stay unused until a real
 * keyed feed shows they match the view (UDOT's documented sample pairs
 * Direction "East" with view "Looking East" — promising, unverified).
 * Views are separate cameras (one still each), like Iowa's lenses.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";
import { hostOf, str, strOrNull } from "./arcgis";

export interface Ibi511Config {
  /** adapter id = layer suffix (cameras_<id>) */
  id: string;
  label: string;
  credit: string;
  /** API host, e.g. "511ga.org" */
  host: string;
  /** hosts whose still URLs we accept (the 511 site's own image endpoint) */
  stillHosts: string[];
  /** host suffixes accepted for an HLS VideoUrl the source publishes */
  videoHostSuffixes: string[];
  /** env vars holding the developer key; the first one set is used */
  envVars: string[];
  terms_url: string;
}

const BOUND: Record<string, string> = {
  northbound: "Northbound", southbound: "Southbound", eastbound: "Eastbound", westbound: "Westbound",
  inbound: "Inbound", outbound: "Outbound", "both directions": "Both directions", "all directions": "All directions",
};

/** Only carriageway words are a direction of travel; bare compass / Unknown / None -> null. */
export function ibiTravelDirection(v: unknown): string | null {
  return BOUND[str(v).toLowerCase()] ?? null;
}

function videoOk(url: string, suffixes: string[]): boolean {
  const h = hostOf(url);
  return !!h && /\.m3u8(\?|$)/i.test(url) && suffixes.some((s) => h === s || h.endsWith(`.${s}`));
}

export function parseIbi511(json: unknown, cfg: Ibi511Config): IngestedCamera[] {
  if (!Array.isArray(json)) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  const stillHosts = new Set(cfg.stillHosts);
  for (const cam of json as Array<Record<string, unknown>>) {
    const lat = Number(cam?.Latitude), lon = Number(cam?.Longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const views = Array.isArray(cam.Views) ? (cam.Views as Array<Record<string, unknown>>) : [];
    const site = str(cam.Location) || str(cam.Name) || str(cam.Roadway);
    for (const v of views) {
      const vid = str(v?.Id);
      if (!vid || seen.has(vid)) continue;
      const url = str(v.Url);
      if (!stillHosts.has(hostOf(url) ?? "")) continue;
      seen.add(vid);
      const desc = str(v.Description);
      const name = !site ? desc || `${cfg.label} camera ${vid}` : !desc || desc === site ? site : `${site} — ${desc}`;
      const video = str(v.VideoUrl);
      out.push({
        id: `${cfg.id}:${vid}`, source: cfg.id, source_id: vid, name,
        src_lat: lat, src_lon: lon, lat, lon,
        snapped: false, snap_m: null, snap_ref: null,
        heading_deg: null, heading_field: null,
        road: { ref: strOrNull(cam.Roadway), travel_direction: ibiTravelDirection(cam.Direction), locality: null },
        stream_url: videoOk(video, cfg.videoHostSuffixes) ? video : null,
        in_service: str(v.Status).toLowerCase() === "enabled",
        still_update_s: null,
        sensors: [],
        record_at: null,
        still_url: url,
      });
    }
  }
  return out;
}

export function makeIbi511Adapter(cfg: Ibi511Config, env: NodeJS.ProcessEnv = process.env): CameraAdapter & { envVars: string[] } {
  let warned = false;
  return {
    id: cfg.id,
    label: cfg.label,
    credit: cfg.credit,
    commercial_ok: false, // access agreement accepted at key signup, not yet read (see header)
    terms_url: cfg.terms_url,
    envVars: cfg.envVars,
    catalogTtlMs: 60 * 60_000, // API throttle is 10 calls/min per key; we use 1/h
    minStillIntervalMs: 60_000,
    stillRatePerSec: 1,
    stillBurst: 4,
    async fetchCatalog(fetchImpl) {
      const key = cfg.envVars.map((k) => env[k]).find((v) => typeof v === "string" && v.trim() !== "");
      if (!key) {
        if (!warned) { console.warn(`[cameras] ${cfg.id}: AWAITING KEY — set ${cfg.envVars.join(" or ")} (developer key from https://${cfg.host}/developers/doc); serving no cameras`); warned = true; }
        return [];
      }
      const r = await fetchImpl(`https://${cfg.host}/api/v2/get/cameras?key=${encodeURIComponent(key.trim())}&format=json`, { signal: AbortSignal.timeout(30_000) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`); // never echo the URL: it carries the key
      return parseIbi511(await r.json(), cfg);
    },
  };
}
