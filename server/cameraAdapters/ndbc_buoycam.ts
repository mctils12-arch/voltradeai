/**
 * NOAA NDBC BuoyCAM — cameras NOAA's National Data Buoy Center mounts on
 * its own weather buoys and publishes on ndbc.noaa.gov/buoycams.shtml.
 * Keyless JSON catalog (the BuoyCAM map's own feed):
 *   https://www.ndbc.noaa.gov/buoycams.php
 *   -> [{id, name, lat, lng, img, width, height}]
 * `img` is the newest photo's file under /images/buoycam/ (its name carries
 * the UTC capture time, e.g. Z20A_2026_12_16_0810.jpg); NDBC sets it null
 * when the camera "hasn't reported in 16 hours" (ndbc.noaa.gov/faq/
 * buoycamlinks.shtml) — those buoys are listed as not reporting.
 * US government work, public domain (ndbc.noaa.gov/disclaimer.shtml).
 *
 * HEADING: a BuoyCAM photo is a strip of several views around the buoy and
 * NDBC publishes no facing direction, so heading stays null.
 *
 * SENSORS (the `buoys` layer tie): the BuoyCAM `id` IS the NDBC station id,
 * the same key the buoys layer (server/ndbcBuoys.ts, latest_obs.txt) uses —
 * the source's own station id, not a proximity guess. Readings come from
 * that module's in-memory cache (no extra upstream call), in NDBC's native
 * units; "MM" (missing) stays absent, never zero.
 *
 * Cameras ride buoys at sea: roadSnap:false.
 */

import type { CameraAdapter, CameraSensor, IngestedCamera } from "../cameras";
import { latestBuoys, type BuoyObs } from "../ndbcBuoys";

export const BUOYCAM_CATALOG_URL = "https://www.ndbc.noaa.gov/buoycams.php";
export const BUOYCAM_IMAGE_BASE = "https://www.ndbc.noaa.gov/images/buoycam/";

const s = (v: unknown): string => (v == null ? "" : String(v)).trim();

/** "Z20A_2026_12_16_0810.jpg" -> 2026-12-16T08:10:00Z, else null */
export function buoycamImageTime(img: string): string | null {
  const m = /_(\d{4})_(\d{2})_(\d{2})_(\d{2})(\d{2})\.jpe?g$/i.exec(img);
  if (!m) return null;
  const t = Date.parse(`${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:00Z`);
  return Number.isFinite(t) ? new Date(t).toISOString() : null;
}

/** The station's latest observation -> sensor rows (native units). */
export function buoySensors(o: BuoyObs | undefined): CameraSensor[] {
  if (!o) return [];
  const at = o.time != null ? new Date(o.time).toISOString() : null;
  const row = (kind: CameraSensor["kind"], label: string, value: number | null, unit: string): CameraSensor | null =>
    value == null ? null : { kind, label, value, unit, observed_at: at, link: "source_station_id", station_id: o.station };
  return [
    row("air_temp", "Air temperature", o.airTemp, "C"),
    row("other", "Water temperature", o.waterTemp, "C"),
    row("other", "Wave height", o.waveHeight, "m"),
    row("wind_speed", "Wind speed", o.windSpeed, "m/s"),
    row("wind_dir", "Wind from", o.windDir, "° true"),
    row("other", "Pressure", o.pressure, "hPa"),
  ].filter((x): x is CameraSensor => x !== null);
}

export function parseBuoycams(json: unknown, obs: readonly BuoyObs[] = []): IngestedCamera[] {
  if (!Array.isArray(json)) return [];
  const byStation = new Map(obs.map((o) => [o.station.toUpperCase(), o]));
  const out: IngestedCamera[] = [];
  const seen = new Set<string>();
  for (const r of json) {
    const w = r as Record<string, unknown>;
    const id = s(w.id);
    if (!/^[A-Za-z0-9]{3,8}$/.test(id) || seen.has(id)) continue;
    const lat = Number(w.lat), lon = Number(w.lng);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180 || (lat === 0 && lon === 0)) continue;
    seen.add(id);
    const img = s(w.img);
    const okImg = /^[A-Za-z0-9_.-]+\.jpe?g$/i.test(img);
    out.push({
      id: `ndbc_buoycam:${id}`,
      source: "ndbc_buoycam",
      source_id: id,
      name: `Buoy ${id} — ${s(w.name) || "NDBC station"}`,
      src_lat: lat, src_lon: lon, lat, lon,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null,
      heading_field: null,
      road: null,
      stream_url: null,
      // NDBC blanks img when the camera has not reported for 16 h
      in_service: okImg,
      still_update_s: null,
      sensors: buoySensors(byStation.get(id.toUpperCase())),
      record_at: okImg ? buoycamImageTime(img) : null,
      still_url: okImg ? BUOYCAM_IMAGE_BASE + img : null,
    });
  }
  return out;
}

export function makeNdbcBuoycamAdapter(getObs: () => readonly BuoyObs[] = () => latestBuoys()?.obs ?? []): CameraAdapter {
  return {
    id: "ndbc_buoycam",
    label: "NOAA NDBC BuoyCAMs",
    credit: "NOAA National Data Buoy Center — BuoyCAM",
    commercial_ok: true,
    terms_url: "https://www.ndbc.noaa.gov/disclaimer.shtml",
    // the BuoyCAM page itself refreshes every 15 min; each new photo is a new file
    catalogTtlMs: 15 * 60_000,
    minStillIntervalMs: 10 * 60_000,
    stillRatePerSec: 2,
    stillBurst: 4,
    roadSnap: false,
    async fetchCatalog(fetchImpl) {
      const r = await fetchImpl(BUOYCAM_CATALOG_URL, { signal: AbortSignal.timeout(20_000) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const cams = parseBuoycams(await r.json(), getObs());
      if (cams.length === 0) throw new Error("BuoyCAM catalog parsed to 0 cameras");
      return cams;
    },
  };
}

export const ndbcBuoycamAdapter: CameraAdapter = makeNdbcBuoycamAdapter();
