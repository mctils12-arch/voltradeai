/**
 * Fintraffic Digitraffic weather cameras (Finland) — the Finnish Transport
 * Infrastructure Agency's road weather cameras, published as open data:
 *   catalog  https://tie.digitraffic.fi/api/weathercam/v1/stations   (GeoJSON, gzip required)
 *   detail   https://tie.digitraffic.fi/api/weathercam/v1/stations/{id}
 *   image    https://weathercam.digitraffic.fi/{presetId}.jpg
 *   weather  https://tie.digitraffic.fi/api/weather/v1/stations/data  (road weather stations)
 * Licence: CC BY 4.0, credit "Fintraffic / digitraffic.fi"
 * (https://www.digitraffic.fi/en/terms-of-service/). Rate limits
 * (digitraffic.fi/en/support/instructions): 60 requests/min per IP for
 * the APIs and 60/min for weather camera images; we send Digitraffic-User.
 *
 * ONE RECORD PER PRESET: a station has 1-9 presets, each a separately
 * published view with its own image (e.g. "Inkooseen" = toward Inkoo,
 * "Tienpinta" = road surface). They share the station's coordinates.
 *
 * HEADING: a preset's `direction` is ROAD-RELATIVE (INCREASING_DIRECTION =
 * toward increasing road address, DECREASING, SPECIAL); Digitraffic publishes
 * no compass bearing, so heading_deg stays null. The preset's own name
 * (where it looks toward) is kept in the camera name.
 *
 * SENSORS: a station's detail record carries `nearestWeatherStationId` — the
 * source's own link to a road weather station. Its live readings (air and
 * road-surface temperature, wind, visibility, humidity) are attached from
 * the bulk weather-station data call, native units. No link -> no sensors.
 *
 * DETAILS without bursting the rate limit: the catalog list carries only
 * id, name, coordinates and preset ids, while names, preset names, road
 * number and the weather-station link need one detail call per station
 * (810). They are filled IN THE BACKGROUND at DETAIL_INTERVAL_MS (one call
 * per 1.5 s, under the 60/min limit) and kept DETAIL_TTL_MS; a camera whose
 * detail has not arrived yet shows the list's name and no sensors — it is
 * never given guessed ones. The whole set fills in ~20 min after boot.
 */

import type { CameraAdapter, CameraSensor, IngestedCamera } from "../cameras";

export const DT_BASE = "https://tie.digitraffic.fi";
export const DT_STATIONS_URL = `${DT_BASE}/api/weathercam/v1/stations`;
export const DT_WEATHER_DATA_URL = `${DT_BASE}/api/weather/v1/stations/data`;
export const DT_IMAGE_HOST = "https://weathercam.digitraffic.fi/";
const HEADERS = { "Accept-Encoding": "gzip", "Digitraffic-User": "voltradeai-datacore/1.0" };
export const DETAIL_INTERVAL_MS = 1_500;
export const DETAIL_TTL_MS = 7 * 86_400_000;

const s = (v: unknown): string => (v == null ? "" : String(v)).trim();

export interface DtPresetDetail { id: string; presentationName: string | null; direction: string | null; imageUrl: string | null; inCollection: boolean }
export interface DtStationDetail {
  id: string;
  nameEn: string | null;
  municipality: string | null;
  roadNumber: number | null;
  nearestWeatherStationId: number | null;
  collectionInterval: number | null;
  presets: DtPresetDetail[];
  fetched_at: number;
}

// raw shapes of the Digitraffic responses (every field may be absent)
interface DtRawPreset { id?: unknown; presentationName?: unknown; direction?: unknown; imageUrl?: unknown; inCollection?: unknown }
interface DtRawDetailProps {
  id?: unknown; names?: { en?: unknown }; municipality?: unknown; roadAddress?: { roadNumber?: unknown };
  nearestWeatherStationId?: unknown; collectionInterval?: unknown; presets?: unknown;
}
interface DtRawSensor { name?: unknown; value?: unknown; measuredTime?: unknown; sensorValueDescriptionEn?: unknown }
interface DtRawStation { id?: unknown; sensorValues?: unknown }
interface DtRawFeature {
  id?: unknown; geometry?: { coordinates?: unknown };
  properties?: { id?: unknown; name?: unknown; collectionStatus?: unknown; dataUpdatedTime?: unknown; presets?: unknown };
}
const arr = <T>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : []);

/** One station-detail response -> the fields we keep. Pure. */
export function parseDtDetail(json: unknown, nowMs = Date.now()): DtStationDetail | null {
  const p = (json as { properties?: DtRawDetailProps } | null)?.properties;
  if (!p || !s(p.id)) return null;
  const ws = Number(p.nearestWeatherStationId);
  const road = Number(p.roadAddress?.roadNumber);
  const ci = Number(p.collectionInterval);
  return {
    id: s(p.id),
    nameEn: s(p.names?.en) || null,
    municipality: s(p.municipality) || null,
    roadNumber: Number.isFinite(road) && road > 0 ? road : null,
    nearestWeatherStationId: Number.isFinite(ws) && ws > 0 ? ws : null,
    collectionInterval: Number.isFinite(ci) && ci > 0 ? ci : null,
    presets: arr<DtRawPreset | null>(p.presets).map((x) => ({
      id: s(x?.id),
      presentationName: s(x?.presentationName) || null,
      direction: s(x?.direction) || null,
      imageUrl: s(x?.imageUrl) || null,
      inCollection: x?.inCollection !== false,
    })).filter((x: DtPresetDetail) => x.id),
    fetched_at: nowMs,
  };
}

const SENSOR_MAP: Record<string, { kind: CameraSensor["kind"]; label: string; unit: string }> = {
  ILMA: { kind: "air_temp", label: "Air temperature", unit: "C" },
  TIE_1: { kind: "pavement_temp", label: "Road surface temperature", unit: "C" },
  KESKITUULI: { kind: "wind_speed", label: "Wind speed (average)", unit: "m/s" },
  TUULENSUUNTA: { kind: "wind_dir", label: "Wind from", unit: "°" },
  "NÄKYVYYS_KM": { kind: "visibility", label: "Visibility", unit: "km" },
  ILMAN_KOSTEUS: { kind: "other", label: "Relative humidity", unit: "%" },
};

/** Bulk weather-station data -> station id -> sensor rows. Pure. */
export function parseDtWeather(json: unknown): Map<number, CameraSensor[]> {
  const out = new Map<number, CameraSensor[]>();
  const stations = (json as { stations?: unknown[] } | null)?.stations;
  if (!Array.isArray(stations)) return out;
  for (const st of stations as Array<DtRawStation | null>) {
    const id = Number(st?.id);
    if (!st || !Number.isFinite(id) || !Array.isArray(st.sensorValues)) continue;
    const values = arr<DtRawSensor | null>(st.sensorValues);
    const rows: CameraSensor[] = [];
    for (const key of Object.keys(SENSOR_MAP)) {
      const v = values.find((x) => x?.name === key);
      const n = Number(v?.value);
      if (!v || v.value == null || !Number.isFinite(n)) continue;
      const m = SENSOR_MAP[key];
      rows.push({ kind: m.kind, label: m.label, value: n, unit: m.unit, observed_at: s(v.measuredTime) || null, link: "source_station_id", station_id: String(id) });
    }
    // road-surface state: Digitraffic's own English description of the code
    const keli = values.find((x) => x?.name === "KELI_1");
    if (keli && s(keli.sensorValueDescriptionEn)) {
      rows.push({ kind: "other", label: "Road surface", value: s(keli.sensorValueDescriptionEn), unit: null, observed_at: s(keli.measuredTime) || null, link: "source_station_id", station_id: String(id) });
    }
    out.set(id, rows);
  }
  return out;
}

/** Catalog list (+ whatever details and weather we have) -> one camera per
 *  preset. Pure. */
export function parseDtStations(json: unknown, details: ReadonlyMap<string, DtStationDetail> = new Map(), weather: ReadonlyMap<number, CameraSensor[]> = new Map()): IngestedCamera[] {
  const feats = (json as { features?: unknown[] } | null)?.features;
  if (!Array.isArray(feats)) return [];
  const out: IngestedCamera[] = [];
  for (const f of feats as Array<DtRawFeature | null>) {
    const p = f?.properties || {};
    const sid = s(p.id || f?.id);
    const c = f?.geometry?.coordinates;
    if (!sid || !Array.isArray(c)) continue;
    const lon = Number(c[0]), lat = Number(c[1]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const d = details.get(sid);
    const gathering = s(p.collectionStatus).toUpperCase() === "GATHERING";
    const stationName = d?.nameEn || s(p.name).replace(/_/g, " ") || sid;
    const sensors = d?.nearestWeatherStationId != null ? weather.get(d.nearestWeatherStationId) ?? [] : [];
    for (const pr of arr<DtRawPreset | null>(p.presets)) {
      const pid = s(pr?.id);
      if (!/^[A-Z0-9]{6,12}$/.test(pid)) continue;
      const pd = d?.presets.find((x) => x.id === pid);
      const img = pd?.imageUrl && pd.imageUrl.startsWith(DT_IMAGE_HOST) ? pd.imageUrl : `${DT_IMAGE_HOST}${pid}.jpg`;
      out.push({
        id: `digitraffic_fi:${pid}`,
        source: "digitraffic_fi",
        source_id: pid,
        name: pd?.presentationName ? `${stationName} · ${pd.presentationName}` : `${stationName} · view ${pid.slice(-2)}`,
        src_lat: lat, src_lon: lon, lat, lon,
        snapped: false, snap_m: null, snap_ref: null,
        heading_deg: null,
        heading_field: null,
        road: d ? { ref: d.roadNumber != null ? `Road ${d.roadNumber}` : null, travel_direction: null, locality: d.municipality } : null,
        stream_url: null,
        in_service: gathering && pr?.inCollection !== false,
        still_update_s: d?.collectionInterval ?? null,
        sensors,
        record_at: s(p.dataUpdatedTime) || null,
        still_url: img,
      });
    }
  }
  return out;
}

/** Background detail filler: one station detail per tick, oldest/missing
 *  first, single loop per process. Exported for tests. */
export class DtDetailFiller {
  readonly details = new Map<string, DtStationDetail>();
  private queue: string[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  constructor(private fetchImpl: () => typeof fetch, private intervalMs = DETAIL_INTERVAL_MS, private now: () => number = Date.now) {}

  /** Queue every station whose detail is missing or older than the TTL. */
  want(ids: readonly string[]): void {
    const t = this.now();
    const queued = new Set(this.queue);
    for (const id of ids) {
      const d = this.details.get(id);
      if ((!d || t - d.fetched_at > DETAIL_TTL_MS) && !queued.has(id)) { this.queue.push(id); queued.add(id); }
    }
    if (!this.timer && this.queue.length) this.schedule();
  }

  pending(): number { return this.queue.length; }

  private schedule(): void {
    this.timer = setTimeout(() => { void this.tick(); }, this.intervalMs);
    (this.timer as { unref?: () => void }).unref?.();
  }

  /** Fetch one detail. Public for tests. */
  async tick(): Promise<void> {
    this.timer = null;
    const id = this.queue.shift();
    if (id) {
      try {
        const r = await this.fetchImpl()(`${DT_STATIONS_URL}/${encodeURIComponent(id)}`, { headers: HEADERS, signal: AbortSignal.timeout(20_000) });
        if (r.ok) { const d = parseDtDetail(await r.json(), this.now()); if (d) this.details.set(id, d); }
        else console.warn(`[cameras] digitraffic_fi detail ${id} HTTP ${r.status}`);
      } catch (e) {
        console.warn(`[cameras] digitraffic_fi detail ${id} failed: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    if (this.queue.length) this.schedule();
  }
}

let filler: DtDetailFiller | null = null;
let lastFetch: typeof fetch = fetch;

export const digitrafficFiAdapter: CameraAdapter = {
  id: "digitraffic_fi",
  label: "Finland road weather cameras (Digitraffic)",
  credit: "Fintraffic / digitraffic.fi, CC BY 4.0",
  commercial_ok: true,
  terms_url: "https://www.digitraffic.fi/en/terms-of-service/",
  // the weather-station bulk read is ~7 MB: twice an hour is enough for
  // readings the stations themselves refresh every ~10 minutes
  catalogTtlMs: 30 * 60_000,
  minStillIntervalMs: 120_000,
  stillRatePerSec: 0.8, // under the 60/min image limit
  stillBurst: 5,
  async fetchCatalog(fetchImpl) {
    lastFetch = fetchImpl;
    filler ??= new DtDetailFiller(() => lastFetch);
    const r = await fetchImpl(DT_STATIONS_URL, { headers: HEADERS, signal: AbortSignal.timeout(30_000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const list = await r.json();
    let weather = new Map<number, CameraSensor[]>();
    try {
      const w = await fetchImpl(DT_WEATHER_DATA_URL, { headers: HEADERS, signal: AbortSignal.timeout(60_000) });
      if (w.ok) weather = parseDtWeather(await w.json());
      else console.warn(`[cameras] digitraffic_fi weather data HTTP ${w.status} — cameras served without readings`);
    } catch (e) {
      console.warn(`[cameras] digitraffic_fi weather data failed: ${e instanceof Error ? e.message : String(e)} — cameras served without readings`);
    }
    const cams = parseDtStations(list, filler.details, weather);
    if (cams.length === 0) throw new Error("Digitraffic catalog parsed to 0 cameras");
    const ids = ((list as { features?: Array<{ properties?: { id?: string } }> }).features ?? []).map((f) => s(f?.properties?.id)).filter(Boolean);
    filler.want(ids);
    return cams;
  },
};
