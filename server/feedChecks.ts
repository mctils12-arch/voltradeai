// feedChecks.ts - one small question, on a timer, to each source no archive of
// ours covers (liveFeeds.ts turns the answers into freshness rows).
//
// WHY: seventeen layers are read by the browser straight from NASA, NOAA, FEMA and
// others, and about thirty more are read by this server only while someone has them
// on. Until 2026-12-30 nothing knew whether those sources still sent anything.
//
// WHAT IT COSTS: a header, a one-line answer or a listing of a few file names per
// question, never a picture or a data set (cameras: once a day, one source's list and
// at most a few stills). About 400 small questions a day over some 25 hosts, one at a
// time, none in the first 3 minutes of a start. The page asks for nothing extra.
// Off: VOLTRADE_FEED_CHECKS=0.
//
// Answers are kept in feed_checks.json beside the other stores, so a restart neither
// forgets what is known nor asks everything again.
import fs from "fs";
import path from "path";
import { catalogFetchPlan } from "./catalogMirror";
import { WFIGS_CURRENT_URL } from "./firePerimeters";
import { GLM_SATS, hourPrefix } from "./glmLightning";
import { FEEDS, PAGE_FEEDS, setFeedCheckStore, type FeedFact, type FeedPart } from "./liveFeeds";
import { CFS, SMAP_NEWEST_URL } from "./oceanSalinity";
import { owmTileUrl } from "./owmTiles";

const MIN = 60_000, HOUR = 60 * MIN, DAY = 24 * HOUR;
const UA = "voltradeai-datacore/1.0 (+https://voltradeai.com)";
type FetchFn = typeof fetch;
/** what a check found: the newest record's time, or the parts of a feed with several sources */
export interface CheckAnswer { dataMs?: number | null; parts?: FeedPart[] }
/** throws when the source gives no good answer */
export type CheckFn = (f: FetchFn, nowMs: number) => Promise<CheckAnswer>;
export interface FeedCheck { everyMs: number; run: CheckFn }

// ── asking ────────────────────────────────────────────────────────────────────
async function ask(f: FetchFn, url: string, init: RequestInit = {}): Promise<Response> {
  const r = await f(url, { ...init, headers: { "User-Agent": UA, ...(init.headers as Record<string, string> | undefined) }, signal: AbortSignal.timeout(20_000) });
  if (!r.ok) { void r.body?.cancel().catch(() => {}); throw new Error(`HTTP ${r.status} from ${new URL(url).host}`); }
  return r;
}
/** The start of an answer: stops reading at `max` bytes or once `done` says so. */
export async function readStart(r: Response, max: number, done: (text: string) => boolean = () => false): Promise<string> {
  if (!r.body) return (await r.text()).slice(0, max);
  const reader = r.body.getReader(), dec = new TextDecoder();
  let out = "";
  try {
    while (out.length < max && !done(out)) {
      const { value, done: end } = await reader.read();
      if (end) break;
      out += dec.decode(value, { stream: true });
    }
  } finally { void reader.cancel().catch(() => {}); }
  return out;
}
const when = (s: string | null | undefined, what: string): number => {
  const t = Date.parse(s ?? "");
  if (!Number.isFinite(t)) throw new Error(`${what} did not say how new it is`);
  return t;
};

/** NASA GIBS puts the date it served in a header; "default" is the newest it has. */
export const GIBS_FEEDS: Readonly<Record<string, { layer: string; set: string; ext: string }>> = {
  nightlights: { layer: "VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance", set: "GoogleMapsCompatible_Level8", ext: "png" },
  vegetation: { layer: "VIIRS_NOAA20_NDVI_8Day", set: "GoogleMapsCompatible_Level8", ext: "png" },
  aerosol: { layer: "MODIS_Combined_Value_Added_AOD", set: "GoogleMapsCompatible_Level6", ext: "png" },
  soilmoisture: { layer: "SMAP_L4_Analyzed_Root_Zone_Soil_Moisture", set: "GoogleMapsCompatible_Level6", ext: "png" },
  no2: { layer: "TROPOMI_L2_Nitrogen_Dioxide_Tropospheric_Column", set: "GoogleMapsCompatible_Level6", ext: "png" },
  so2: { layer: "OMPS_NOAA20_SO2_Planetary_Boundary_Layer", set: "GoogleMapsCompatible_Level6", ext: "png" },
  floods: { layer: "VIIRS_Combined_Flood_3-Day", set: "GoogleMapsCompatible_Level9", ext: "png" },
  sst: { layer: "GHRSST_L4_MUR_Sea_Surface_Temperature", set: "GoogleMapsCompatible_Level7", ext: "png" },
  firetemp: { layer: "GOES-East_ABI_FireTemp", set: "GoogleMapsCompatible_Level7", ext: "png" },
  biomass: { layer: "GEDI_ISS_L4B_Aboveground_Biomass_Density_Mean_201904-202303", set: "GoogleMapsCompatible_Level7", ext: "png" },
};
const gibsUrl = (g: { layer: string; set: string; ext: string }): string =>
  `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/${g.layer}/default/default/${g.set}/0/0/0.${g.ext}`;
const gibs = (id: string): CheckFn => async (f) => {
  const r = await ask(f, gibsUrl(GIBS_FEEDS[id]), { method: "HEAD" });
  return FEEDS[id]?.fixed ? {} : { dataMs: when(r.headers.get("layer-time-actual"), "NASA") };
};
/** a finished set: is the file still there */
const there = (url: string, type = /^image\//): CheckFn => async (f) => {
  const r = await ask(f, url, { method: "HEAD" });
  if (!type.test(r.headers.get("content-type") ?? "")) throw new Error(`${new URL(url).host} sent something that is not a picture`);
  return {};
};

/** When the newest file landed in a public NOAA bucket: the first of `prefixes` (newest first) that holds any.
 *  `startAfter` skips to the last few names of the first one, so the usual answer is a few lines. */
export async function newestInBucket(f: FetchFn, bucket: string, prefixes: readonly string[], startAfter?: string, max = 1000): Promise<number | null> {
  for (const [i, p] of prefixes.entries()) {
    const q = `list-type=2&prefix=${encodeURIComponent(p)}&max-keys=${max}${i === 0 && startAfter ? `&start-after=${encodeURIComponent(startAfter)}` : ""}`;
    const xml = await (await ask(f, `https://${bucket}.s3.amazonaws.com/?${q}`)).text();
    let newest: number | null = null;
    for (const m of xml.matchAll(/<LastModified>([^<]+)<\/LastModified>/g)) { const t = Date.parse(m[1]); if (t > (newest ?? 0)) newest = t; }
    if (newest != null) return newest;
  }
  return null;
}
const two = (n: number): string => String(n).padStart(2, "0");
const ymd = (ms: number, sep = ""): string => new Date(ms).toISOString().slice(0, 10).replace(/-/g, sep);
const hoursBack = (now: number, n: number, stepH = 1): number[] => Array.from({ length: n }, (_, i) => (Math.floor(now / (stepH * HOUR)) - i) * stepH * HOUR);

/** The buckets the 3D clouds are built from (client/src/lib/clouds3d). */
export const CLOUD_PARTS: ReadonlyArray<{ name: string; bucket: string; everyH: number; prefixes: (now: number) => string[]; startAfter?: (now: number) => string }> = [
  ...["19", "18"].map((n) => ({ name: n === "19" ? "GOES-East" : "GOES-West", bucket: `noaa-goes${n}`, everyH: 1,
    prefixes: (now: number) => hoursBack(now, 4).map((h) => hourPrefix(h).replace("GLM-L2-LCFA", "ABI-L2-ACHA2KMF")) })),
  { name: "world mosaic", bucket: "noaa-gmgsi-pds", everyH: 2, prefixes: (now) => hoursBack(now, 12).map((h) => `GMGSI_LW/${ymd(h, "/")}/${two(new Date(h).getUTCHours())}/`) },
  { name: "US radar", bucket: "noaa-mrms-pds", everyH: 1, prefixes: (now) => [now, now, now - DAY].map((d) => `CONUS/MergedReflectivityQC_00.50/${ymd(d)}/`),
    startAfter: (now) => { const t = now - 40 * MIN, d = new Date(t); return `CONUS/MergedReflectivityQC_00.50/${ymd(now)}/MRMS_MergedReflectivityQC_00.50_${ymd(t)}-${two(d.getUTCHours())}${two(d.getUTCMinutes())}`; } },
  { name: "weather model", bucket: "noaa-gfs-bdp-pds", everyH: 7, prefixes: (now) => hoursBack(now, 8, 6).map((h) => { const hh = two(new Date(h).getUTCHours()); return `gfs.${ymd(h)}/${hh}/atmos/gfs.t${hh}z.pgrb2.1p00.f000`; }) },
];
/** Each part on its own: one quiet bucket is that part's trouble, not a failed check. */
async function parts(list: ReadonlyArray<{ name: string; everyH: number; read: () => Promise<number | null> }>): Promise<FeedPart[]> {
  const out: FeedPart[] = [];
  let bad: unknown = null, good = 0;
  for (const p of list) {
    try { out.push({ name: p.name, everyH: p.everyH, dataMs: await p.read() }); good++; } catch (e) { bad = e; out.push({ name: p.name, everyH: p.everyH, dataMs: null }); }
  }
  if (!good) throw bad;
  return out;
}

const statsUrl = (base: string, field: string): string =>
  `${base}?where=1%3D1&outStatistics=${encodeURIComponent(JSON.stringify([{ statisticType: "max", onStatisticField: field, outStatisticFieldName: "newest" }]))}&f=json`;
const arcgisNewest = (base: string, field: string, who: string): CheckFn => async (f) => {
  const j = JSON.parse(await readStart(await ask(f, statsUrl(base, field)), 20_000)) as { features?: Array<{ attributes?: { newest?: unknown } }> };
  const t = Number(j.features?.[0]?.attributes?.newest);
  if (!(t > 0)) throw new Error(`${who} did not say how new it is`);
  return { dataMs: t };
};
export const RADAR_CAPS_URL = "https://nowcoast.noaa.gov/geoserver/observations/weather_radar/base_reflectivity_mosaic/ows?service=WMS&version=1.3.0&request=GetCapabilities";
export const FEMA_ZONES_URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/1/query";
export const WATER_TILE_URL = "https://storage.googleapis.com/global-surface-water/tiles2021/occurrence/2/1/1.png";
export const FOREST_TILE_URL = "https://tiles.globalforestwatch.org/jrc_global_forest_cover/latest/dynamic/3/2/3.png";
const RADAR_TIME = /<Dimension name="time"[^>]*\bdefault="([^"]+)"/;

const owm = (layer: "temp_new" | "wind_new"): CheckFn => async (f) => {
  const key = process.env.OPENWEATHERMAP_KEY || "";
  if (!key) throw new Error("no OpenWeatherMap key is set");
  const r = await f(owmTileUrl(layer, 0, 0, 0, key), { signal: AbortSignal.timeout(20_000) });
  void r.body?.cancel().catch(() => {});
  if (!r.ok) throw new Error(`HTTP ${r.status} from OpenWeatherMap`); // the address holds the key: never in the message
  return {};
};

/** Every check that needs nothing from routes.ts; it adds the cameras and the belts (their readers live there). */
export const CHECKS: Map<string, FeedCheck> = new Map<string, FeedCheck>([
  ...Object.keys(GIBS_FEEDS).map((id): [string, FeedCheck] => [id, { everyMs: FEEDS[id].readEveryH * HOUR, run: gibs(id) }]),
  ["weather", { everyMs: 30 * MIN, run: async (f) => ({ dataMs: when(RADAR_TIME.exec(await readStart(await ask(f, RADAR_CAPS_URL), 64_000, (t) => RADAR_TIME.test(t)))?.[1], "NOAA") }) }],
  ["clouds_3d", { everyMs: HOUR, run: async (f, now) => ({ parts: await parts(CLOUD_PARTS.map((p) => ({ name: p.name, everyH: p.everyH, read: () => newestInBucket(f, p.bucket, p.prefixes(now), p.startAfter?.(now)) }))) }) }],
  ["surfacewater", { everyMs: DAY, run: there(WATER_TILE_URL) }],
  ["forest", { everyMs: DAY, run: there(FOREST_TILE_URL) }],
  ["floodzones", { everyMs: 6 * HOUR, run: arcgisNewest(FEMA_ZONES_URL, "EFF_DATE", "FEMA") }],
  ["fire_perimeters", { everyMs: 6 * HOUR, run: arcgisNewest(WFIGS_CURRENT_URL, "attr_ModifiedOnDateTime_dt", "NIFC") }],
  ["orbital_sats", { everyMs: 3 * HOUR, run: async (f) => {
    // CelesTrak refuses this server; the 6-hourly copy a GitHub job makes is also the page's own fallback
    const p = catalogFetchPlan("meta.json", process.env.GITHUB_CATALOG_TOKEN || "");
    return { dataMs: when((JSON.parse(await readStart(await ask(f, p.url, { headers: p.headers }), 20_000)) as { fetched_at?: string }).fetched_at, "the satellite list") };
  } }],
  ["weather_temp", { everyMs: HOUR, run: owm("temp_new") }],
  ["weather_wind", { everyMs: HOUR, run: owm("wind_new") }],
  ["lightning", { everyMs: HOUR, run: async (f, now) => ({ parts: await parts(GLM_SATS.map((s) => ({ name: s.slot, everyH: 1, read: () => {
    const t = now - 10 * MIN, h = hourPrefix(now), stamp = `${hourPrefix(t).slice(12).replace(/\//g, "")}${two(new Date(t).getUTCMinutes())}`;
    return newestInBucket(f, s.bucket, [h, h, hourPrefix(now - HOUR), hourPrefix(now - 2 * HOUR), hourPrefix(now - 3 * HOUR)], `${h}OR_GLM-L2-LCFA_G${s.code}_s${stamp}`);
  } }))) }) }],
  ["ocean_salinity", { everyMs: 12 * HOUR, run: async (f, now) => ({ parts: await parts([
    { name: "satellite", everyH: 7 * 24, read: async () => when((await ask(f, SMAP_NEWEST_URL, { method: "HEAD" })).headers.get("layer-time-actual"), "NASA") },
    { name: "model", everyH: 12, read: () => newestInBucket(f, new URL(CFS).host.split(".")[0], hoursBack(now, 12, 6).map((h) => `cfs.${ymd(h)}/${two(new Date(h).getUTCHours())}/6hrly_grib_01/ocnf`), undefined, 5) },
  ]) }) }],
]);
/** routes.ts: a check whose reader lives there. */
export function addFeedCheck(id: string, everyMs: number, run: CheckFn): void { CHECKS.set(id, { everyMs, run }); }

// ── what is known, kept across restarts ───────────────────────────────────────
type Store = Record<string, FeedFact>;
let store: Store = {};
export const storeFile = (env: NodeJS.ProcessEnv = process.env): string =>
  path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "feed_checks.json");
export function loadStore(file = storeFile()): void {
  try {
    const d = JSON.parse(fs.readFileSync(file, "utf8")) as { v?: number; feeds?: Store };
    store = Object.fromEntries(Object.entries(d.feeds ?? {}).filter(([id, x]) => FEEDS[id] && x && (x.okMs == null || Number.isFinite(x.okMs))));
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[feeds] saved checks unreadable, starting over:", e instanceof Error ? e.message : e);
    store = {};
  }
}
function save(file: string): void {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(`${file}.tmp`, JSON.stringify({ v: 1, feeds: store }));
    fs.renameSync(`${file}.tmp`, file);
  } catch (e) { console.error("[feeds] save:", e instanceof Error ? e.message : e); }
}
/** null = nothing here ever asks about it; a check that has not had its turn yet is a feed without an answer so far */
export const checkedFact = (id: string): FeedFact | null => store[id] ?? (CHECKS.has(id) || PAGE_FEEDS.includes(id) ? { okMs: null } : null);
export function _resetFeedChecks(): void { store = {}; lastSeen.clear(); }

/** One check. A failure keeps the last good answer and records why. */
export async function runCheck(id: string, f: FetchFn = fetch, nowMs = Date.now(), file = storeFile()): Promise<FeedFact> {
  const c = CHECKS.get(id);
  if (!c) throw new Error(`no check for ${id}`);
  const was = store[id];
  try {
    const got = await c.run(f, nowMs);
    store[id] = { okMs: nowMs, triedMs: nowMs, error: null, dataMs: got.dataMs ?? null, ...(got.parts ? { parts: got.parts } : {}) };
  } catch (e) {
    const error = (e instanceof Error ? e.message : String(e)).slice(0, 200);
    store[id] = { ...(was ?? { okMs: null }), triedMs: nowMs, error };
    console.error(`[feeds] ${id}: ${error}`);
  }
  save(file);
  return store[id];
}
/** The check most overdue, or null. A failed one is tried again after a quarter of its interval, 5 min to 1 h. */
export function nextCheck(nowMs: number): string | null {
  let best: string | null = null, most = 0;
  for (const [id, c] of CHECKS) {
    const s = store[id], wait = s?.error ? Math.min(HOUR, Math.max(5 * MIN, c.everyMs / 4)) : c.everyMs;
    const over = s?.triedMs ? (nowMs - s.triedMs) / wait : Infinity;
    if (over >= 1 && over > most) { most = over; best = id; }
  }
  return best;
}
let timer: NodeJS.Timeout | null = null;
export function bootFeedChecks(opts: { fetchImpl?: FetchFn; firstMs?: number; tickMs?: number } = {}): void {
  setFeedCheckStore(checkedFact);
  if (timer) return;
  loadStore();
  if (process.env.VOLTRADE_FEED_CHECKS === "0") { console.log("[feeds] checks are off (VOLTRADE_FEED_CHECKS=0)"); return; }
  let busy = false;
  const tick = (): void => {
    if (busy) return;
    const id = nextCheck(Date.now());
    if (!id) return;
    busy = true;
    runCheck(id, opts.fetchImpl).catch((e) => console.error("[feeds]", id, e instanceof Error ? e.message : e)).finally(() => { busy = false; });
  };
  timer = setTimeout(() => { tick(); timer = setInterval(tick, opts.tickMs ?? 20_000); timer.unref?.(); }, opts.firstMs ?? 3 * MIN);
  timer.unref?.();
}
export function stopFeedChecks(): void { if (timer) { clearTimeout(timer); clearInterval(timer); timer = null; } }

// ── what the page got from a source that refuses this server ──────────────────
const lastSeen = new Map<string, number>();
/** Only numbers and a date are taken, never text: what one visitor sends, others read. */
export function noteFromPage(body: unknown, nowMs = Date.now(), file = storeFile()): { status: number; error?: string } {
  const b = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
  const id = String(b.id ?? "");
  if (!PAGE_FEEDS.includes(id)) return { status: 400, error: "unknown feed" };
  if (typeof b.ok !== "boolean") return { status: 400, error: "ok must be true or false" };
  const newest = typeof b.newest === "string" && b.newest.length <= 40 ? Date.parse(b.newest) : NaN;
  if (b.ok && !(newest > Date.UTC(2020, 0, 1) && newest < nowMs + DAY)) return { status: 400, error: "newest must be the newest record's date" };
  if (nowMs - (lastSeen.get(id) ?? 0) < 5 * MIN) return { status: 204 }; // enough: one word every five minutes
  lastSeen.set(id, nowMs);
  const http = Number.isInteger(b.http) && Number(b.http) >= 100 && Number(b.http) < 600 ? Number(b.http) : null;
  store[id] = b.ok ? { okMs: nowMs, triedMs: nowMs, error: null, dataMs: newest } : { ...(store[id] ?? { okMs: null }), triedMs: nowMs, error: http ? `HTTP ${http}` : "no answer" };
  save(file);
  return { status: 204 };
}
