/**
 * USGS river cameras (HIVIS / National Imagery Management System): cameras the
 * U.S. Geological Survey runs at its streamgages. Documented public API
 * (api.waterdata.usgs.gov/docs/nims, read 2026-12-25):
 *   https://api.waterdata.usgs.gov/nims/v0/cameras  -> the whole catalog, keyless
 *   {smallDir}{camId}_newest.jpg                    -> the newest photo, 720 px
 * US government work, public domain.
 *
 * SKIPPED: cameras USGS marks hidden (hideCam). NOT REPORTING: newest photo
 * older than 24 h (most cameras report every 5 to 60 minutes).
 * HEADING: some descriptions say "looking downstream"; none gives a compass
 * direction, so heading stays null.
 * WATER LEVEL: the catalog carries each camera's own streamgage number
 * (nwisId). Gage height and flow for exactly those stations come from USGS's
 * latest-continuous service, 100 stations a request (0.3 s each; the older
 * instantaneous-values service took 7 s each on 2026-12-25). All requests share
 * one 8 s deadline, because the map waits for every camera source: past it, or
 * if the service fails, the cameras load without the missing readings.
 * PERIOD: photos land at any minute of the hour, so the published interval is
 * not used to delay a refresh; one photo is re-read at most every 2 minutes.
 */

import type { CameraAdapter, CameraSensor, IngestedCamera } from "../cameras";

export const USGS_CAMERAS_URL = "https://api.waterdata.usgs.gov/nims/v0/cameras";
export const USGS_LATEST_URL = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/latest-continuous/items";
const IMAGE_BASE = "https://usgs-nims-images.s3.amazonaws.com/720/";
const REPORTING_MS = 24 * 3600_000;
const GAUGE_BATCH = 100;
const READINGS_DEADLINE_MS = 8_000;

const s = (v: unknown): string => (v == null ? "" : String(v)).trim();

export type Readings = Map<string, CameraSensor[]>;

const QUANTITY: Record<string, { label: string; unit: string; as: string }> = {
  "00065": { label: "Water level (gage height)", unit: "ft", as: "ft" },
  "00060": { label: "Flow", unit: "ft^3/s", as: "ft³/s" },
};

/** latest-continuous GeoJSON -> newest gage height and flow per station. */
export function parseReadings(json: unknown): Readings {
  const out: Readings = new Map();
  const features = (json as { features?: unknown } | null)?.features;
  if (!Array.isArray(features)) return out;
  for (const f of features) {
    const p = (f?.properties ?? {}) as Record<string, unknown>;
    const station = s(p.monitoring_location_id).replace(/^USGS-/, "");
    const q = QUANTITY[s(p.parameter_code)];
    if (!station || !q || s(p.unit_of_measure) !== q.unit || s(p.value) === "") continue;
    const value = Number(p.value), at = Date.parse(s(p.time));
    if (!Number.isFinite(value) || value <= -999999 || !Number.isFinite(at)) continue;
    const list = out.get(station) ?? [];
    const row: CameraSensor = { kind: "other", label: q.label, value, unit: q.as, observed_at: new Date(at).toISOString(), link: "source_station_id", station_id: station };
    const same = list.findIndex((x) => x.label === q.label); // two sensors for one quantity: the newer reading
    if (same < 0) list.push(row);
    else if (at > Date.parse(list[same].observed_at ?? "")) list[same] = row;
    out.set(station, list.sort((x, y) => y.label.localeCompare(x.label)));
  }
  return out;
}

export function parseUsgsRivers(json: unknown, readings: Readings, nowMs: number): IngestedCamera[] {
  if (!Array.isArray(json)) return [];
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const r of json as Array<Record<string, unknown>>) {
    const id = s(r?.camId);
    if (!/^[\w.()'&,-]{3,160}$/.test(id) || seen.has(id) || r.hideCam === true) continue;
    const lat = r.lat == null || r.lat === "" ? NaN : Number(r.lat), lon = r.lng == null || r.lng === "" ? NaN : Number(r.lng);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180 || (lat === 0 && lon === 0)) continue;
    seen.add(id);
    const newest = Date.parse(s(r.newestImageDT));
    const live = Number.isFinite(newest) && nowMs - newest < REPORTING_MS && s(r.smallDir) === `${IMAGE_BASE}${id}/`;
    out.push({
      id: `usgs_rivers:${id}`, source: "usgs_rivers", source_id: id,
      name: s(r.camDesc).length > 0 && s(r.camDesc).length <= 90 ? s(r.camDesc) : s(r.camName) || id,
      src_lat: lat, src_lon: lon, lat, lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null, heading_field: null, road: null, stream_url: null,
      in_service: live, still_update_s: null,
      sensors: readings.get(s(r.nwisId)) ?? [],
      record_at: Number.isFinite(newest) ? new Date(newest).toISOString() : null,
      still_url: live ? `${IMAGE_BASE}${encodeURIComponent(id)}/${encodeURIComponent(id)}_newest.jpg` : null,
    });
  }
  return out;
}

async function fetchReadings(fetchImpl: typeof fetch, stations: string[]): Promise<Readings> {
  const out: Readings = new Map();
  const signal = AbortSignal.timeout(READINGS_DEADLINE_MS);
  const batches: string[][] = [];
  for (let i = 0; i < stations.length; i += GAUGE_BATCH) batches.push(stations.slice(i, i + GAUGE_BATCH));
  let failed: string | null = null;
  const worker = async () => {
    for (let b = batches.shift(); b; b = batches.shift()) {
      try {
        const r = await fetchImpl(`${USGS_LATEST_URL}?f=json&limit=1000&parameter_code=00065,00060&monitoring_location_id=${b.map((x) => `USGS-${x}`).join(",")}`, { signal });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        for (const [k, v] of parseReadings(await r.json())) out.set(k, v);
      } catch (e) {
        failed = e instanceof Error ? e.message : String(e);
      }
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  if (failed) console.warn(`[cameras] usgs_rivers: some water levels unavailable (${failed}); those cameras are shown without them`);
  return out;
}

export const usgsRiversAdapter: CameraAdapter = {
  id: "usgs_rivers",
  label: "USGS river cameras",
  credit: "U.S. Geological Survey (HIVIS river cameras)",
  commercial_ok: true,
  terms_url: "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
  catalogTtlMs: 30 * 60_000,
  minStillIntervalMs: 2 * 60_000,
  stillRatePerSec: 2,
  stillBurst: 8,
  roadSnap: false,
  async fetchCatalog(fetchImpl) {
    const r = await fetchImpl(USGS_CAMERAS_URL, { signal: AbortSignal.timeout(30_000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const json = await r.json();
    const first = parseUsgsRivers(json, new Map(), Date.now());
    if (first.length === 0) throw new Error("USGS camera catalog parsed to 0 cameras");
    const reporting = new Set(first.filter((c) => c.in_service).map((c) => c.source_id));
    const stations = [...new Set((json as Array<Record<string, unknown>>).filter((x) => reporting.has(s(x.camId))).map((x) => s(x.nwisId)))].filter((x) => /^\d{8,15}$/.test(x));
    return parseUsgsRivers(json, await fetchReadings(fetchImpl, stations), Date.now());
  },
};
