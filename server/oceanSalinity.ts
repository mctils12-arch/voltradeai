/**
 * How salty the sea surface is, everywhere: the field behind the map's "Ocean salinity" layer (RAW overlay).
 *
 * TWO PUBLIC-DOMAIN SOURCES, because neither is right on its own. Checked on 2026-12-28 against the top reading of
 * 3,432 Argo dives of 8-16 December:
 *   - NASA SMAP (JPL CAP 8-day running mean, 0.25 degrees, read from GIBS): a real measurement from orbit. Best in warm
 *     open water (typically 0.16 off within 30 degrees of the equator; NOAA's model 0.22), but radio interference and
 *     cold water spoil it: 5.6 off in the Mediterranean, 0.63 above 50 degrees.
 *   - NOAA CFSv2 (the Climate Forecast System's ocean, 1 degree, 5 m deep, four runs a day, open data on AWS): a computer
 *     model. Right within 0.17 typically and never blank, but coarse.
 * So the satellite is used where it reads well (full weight to 30 degrees, none past 45) AND agrees with the model
 * (full weight within 1, none past 2); the model fills the rest. The blend against 1,538 other floats (20-25 December):
 * typically 0.15 off, 90% within 0.48; the satellite alone 0.22 and 0.95. The share is sent with the field, so the map
 * can say which one a tapped value came from. The Black Sea and the Caspian are left blank: the model has them at ocean
 * salinity (34, floats read 19) and SMAP only says "under 30".
 *
 * COST: nothing until someone turns the layer on. Then one bake at most every BAKE_EVERY_MS: about 550 KB down, a
 * second of work, one file of about 300 KB on disk (replaced, never added to). Nothing is held in memory.
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { promisify } from "util";
import type { Express } from "express";
import { getSharp } from "./lazyAssets";
import { decodeGribJ2k, type GribGrid } from "./gribJ2k";
import { packSalinity, SAL_NX, SAL_NY, SAL_STEP, SAT_NX, SAT_NY, type SalinityField } from "../shared/salinityField";

export const SMAP_LAYER = "SMAP_L3_Sea_Surface_Salinity_CAP_8Day_RunningMean";
const GIBS = "https://gibs.earthdata.nasa.gov";
export const SMAP_NEWEST_URL = `${GIBS}/wmts/epsg3857/best/${SMAP_LAYER}/default/default/GoogleMapsCompatible_Level6/0/0/0.png`;
export const SMAP_COLORS_URL = `${GIBS}/colormaps/v1.3/SMAP_Sea_Surface_Salinity.xml`;
export const smapImageUrl = (date: string): string =>
  `${GIBS}/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&LAYERS=${SMAP_LAYER}&STYLES=&SRS=EPSG:4326&BBOX=-180,-90,180,90&WIDTH=${SAL_NX}&HEIGHT=${SAL_NY}&FORMAT=image/png&TRANSPARENT=true&TIME=${date}`;
export const CFS = "https://noaa-cfs-pds.s3.amazonaws.com";

const HOUR = 3_600_000;
export const BAKE_EVERY_MS = 6 * HOUR;
const RETRY_MS = 10 * 60_000;
/** an average older than this no longer says what the sea is like now */
const SMAP_MAX_AGE_MS = 45 * 24 * HOUR;
/** a held field this young is kept rather than replaced by one without the satellite */
const KEEP_MS = 3 * 24 * HOUR;
/** seas neither source reads: [south, north, west, east] */
export const BLANK_SEAS: ReadonlyArray<readonly [number, number, number, number]> = [[40.95, 47.5, 27.4, 42], [36, 48, 46, 56]];

/** GIBS's colour table for the product: "r,g,b" -> salinity (the middle of the class); the open classes at the ends say only "under 30" and "40 or more" and carry no value. */
export function parseSmapColors(xml: string): Map<string, number> {
  const out = new Map<string, number>();
  for (const [tag] of xml.matchAll(/<ColorMapEntry\b[^>]*>/g)) {
    const rgb = /\brgb="(\d+,\d+,\d+)"/.exec(tag)?.[1], v = /\bvalue="\[([\d.]+),([\d.]+)\)"/.exec(tag);
    if (!rgb || /\btransparent="true"/.test(tag)) continue;
    const lo = v ? Number(v[1]) : NaN, hi = v ? Number(v[2]) : NaN;
    out.set(rgb, hi - lo < 1 ? (lo + hi) / 2 : NaN);
  }
  if (out.size < 100) throw new Error("SMAP colour table not understood");
  return out;
}

/** GIBS's picture (RGBA, one pixel a grid cell) -> salinity; a colour the table lacks means the picture is not what we think it is. */
export function smapValues(rgba: Uint8Array, colors: Map<string, number>): Float32Array {
  const n = rgba.length / 4, out = new Float32Array(n).fill(NaN), byRgb = new Map<number, number>();
  for (const [k, v] of colors) { const [r, g, b] = k.split(",").map(Number); byRgb.set(r * 65536 + g * 256 + b, v); }
  let seen = 0, odd = 0;
  for (let i = 0; i < n; i++) {
    if (rgba[i * 4 + 3] === 0) continue;
    seen++;
    const v = byRgb.get(rgba[i * 4] * 65536 + rgba[i * 4 + 1] * 256 + rgba[i * 4 + 2]);
    if (v === undefined) odd++; else out[i] = v;
  }
  if (seen < n * 0.2 || odd > seen * 0.005) throw new Error(`SMAP picture not understood (${seen} cells, ${odd} with an unknown colour)`);
  return out;
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
/** how far the satellite is trusted: by latitude, and by how well it agrees with the model */
export const satWeight = (lat: number, apart: number): number => clamp01((45 - Math.abs(lat)) / 15) * clamp01(2 - Math.abs(apart));

/** the model's sea cells spread a few degrees onto land, so a finer coast never meets a gap; the coast itself is cut by the map */
export function spreadToCoast(v: Float32Array, nx: number, ny: number, steps: number): Float32Array {
  let a = v;
  for (let s = 0; s < steps; s++) {
    const b = Float32Array.from(a);
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      if (!Number.isNaN(a[y * nx + x])) continue;
      let sum = 0, n = 0;
      for (let j = Math.max(0, y - 1); j <= Math.min(ny - 1, y + 1); j++) for (let i = -1; i <= 1; i++) { const q = a[j * nx + ((x + i + nx) % nx)]; if (!Number.isNaN(q)) { sum += q; n++; } }
      if (n) b[y * nx + x] = sum / n;
    }
    a = b;
  }
  return a;
}

const breathe = (): Promise<void> => new Promise((r) => setImmediate(r));
/** satellite + model -> one field on the satellite's grid; gives way to other requests every few rows */
export async function mergeSalinity(smap: Float32Array | null, model: Pick<GribGrid, "ni" | "nj" | "lat0" | "lon0" | "dLat" | "dLon" | "values">): Promise<Pick<SalinityField, "values" | "satPct">> {
  const { ni, nj, lat0, lon0, dLat, dLon } = model;
  if (Math.abs(lat0 - 90) > 0.01 || Math.abs(ni * dLon - 360) > 0.01) throw new Error("model grid is not global, north first");
  const m = spreadToCoast(model.values, ni, nj, Math.round(3 / dLat));
  const out = new Float32Array(SAL_NX * SAL_NY).fill(NaN), share = new Float32Array(SAT_NX * SAT_NY), cells = new Uint16Array(SAT_NX * SAT_NY);
  for (let y = 0; y < SAL_NY; y++) {
    if (y % 24 === 0) await breathe();
    const lat = 90 - (y + 0.5) * SAL_STEP, fy = (lat0 - lat) / dLat, y0 = Math.min(nj - 2, Math.floor(fy)), ty = fy - y0;
    for (let x = 0; x < SAL_NX; x++) {
      const lon = -180 + (x + 0.5) * SAL_STEP;
      if (BLANK_SEAS.some(([s, n, w, e]) => lat > s && lat < n && lon > w && lon < e)) continue;
      const fx = ((lon - lon0 + 360) % 360) / dLon, x0 = Math.floor(fx) % ni, x1 = (x0 + 1) % ni, tx = fx - Math.floor(fx);
      let sum = 0, w = 0;
      for (let c = 0; c < 4; c++) { const q = m[(c > 1 ? y0 + 1 : y0) * ni + (c & 1 ? x1 : x0)], k = (c > 1 ? ty : 1 - ty) * (c & 1 ? tx : 1 - tx); if (!Number.isNaN(q)) { sum += q * k; w += k; } }
      if (w <= 1e-6) continue;
      const mv = sum / w;
      let v = mv;
      if (smap && Math.abs(lat) < 45) {
        // the mean of the cell and its neighbours: one cell is noisy
        let s = 0, n = 0;
        for (let j = Math.max(0, y - 1); j <= Math.min(SAL_NY - 1, y + 1); j++) for (let i = -1; i <= 1; i++) { const q = smap[j * SAL_NX + ((x + i + SAL_NX) % SAL_NX)]; if (!Number.isNaN(q)) { s += q; n++; } }
        if (n >= 3) { const sv = s / n, k = satWeight(lat, sv - mv); v = sv * k + mv * (1 - k); share[(y >> 2) * SAT_NX + (x >> 2)] += k; }
      }
      cells[(y >> 2) * SAT_NX + (x >> 2)]++;
      out[y * SAL_NX + x] = v;
    }
  }
  return { values: out, satPct: Uint8Array.from(share, (s, i) => (cells[i] ? Math.round((s / cells[i]) * 100) : 0)) };
}

type Fetch = typeof fetch;
const get = async (f: Fetch, url: string, init: RequestInit = {}): Promise<Response> => {
  const r = await f(url, { signal: AbortSignal.timeout(45_000), ...init });
  if (!r.ok) throw new Error(`HTTP ${r.status} from ${new URL(url).host}`);
  return r;
};

async function readSmap(f: Fetch, now: number): Promise<{ date: string; values: Float32Array }> {
  const date = (await get(f, SMAP_NEWEST_URL, { method: "HEAD" })).headers.get("layer-time-actual")?.slice(0, 10) ?? "";
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("GIBS did not say which date is newest");
  if (now - Date.parse(date) > SMAP_MAX_AGE_MS) throw new Error(`newest satellite average is ${date}, too old to use`);
  const [img, xml] = await Promise.all([get(f, smapImageUrl(date)).then((r) => r.arrayBuffer()), get(f, SMAP_COLORS_URL).then((r) => r.text())]);
  const { data, info } = await (await getSharp())(Buffer.from(img)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== SAL_NX || info.height !== SAL_NY || info.channels !== 4) throw new Error("SMAP picture has the wrong size");
  return { date, values: smapValues(data, parseSmapColors(xml)) };
}

const stamp = (ms: number): string => new Date(ms).toISOString().slice(0, 13).replace(/[-T]/g, "");
/** the 6-hour file of a run */
export const cfsFile = (runMs: number): string => { const r = stamp(runMs); return `${CFS}/cfs.${r.slice(0, 8)}/${r.slice(8)}/6hrly_grib_01/ocnf${stamp(runMs + 6 * HOUR)}.01.${r}.grb2`; };
/** the byte range of a field in the file, from its index */
export function gribRange(idx: string, field: string): [number, number] {
  const L = idx.split("\n"), i = L.findIndex((l) => l.includes(`:${field}:`));
  const a = Number(L[i]?.split(":")[1]), b = Number(L[i + 1]?.split(":")[1]);
  if (i < 0 || !(b > a)) throw new Error(`no "${field}" in the model file`);
  return [a, b - 1];
}

async function readModel(f: Fetch, now: number): Promise<GribGrid> {
  const newest = Math.floor(now / (6 * HOUR)) * 6 * HOUR;
  for (let i = 0; i < 12; i++) { // the newest run that is there, up to three days back
    const url = cfsFile(newest - i * 6 * HOUR), idx = await f(`${url}.idx`, { signal: AbortSignal.timeout(20_000) });
    if (idx.status === 404 || idx.status === 403) continue;
    if (!idx.ok) throw new Error(`HTTP ${idx.status} from NOAA's model files`);
    const [a, b] = gribRange(await idx.text(), "SALTY:5 m below sea level");
    const g = decodeGribJ2k(new Uint8Array(await (await get(f, url, { headers: { Range: `bytes=${a}-${b}` } })).arrayBuffer()));
    if (g.category !== 4 || g.parameter !== 3 || g.depthM !== 5) throw new Error("the model file's field is not salinity at 5 m");
    return { ...g, values: g.values.map((v) => v * 1000) }; // kg/kg -> g/kg
  }
  throw new Error("NOAA has no model run of the last three days");
}

export const salinityDir = (env: NodeJS.ProcessEnv = process.env): string =>
  path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "ocean_salinity");

export class OceanSalinity {
  private baking: Promise<void> | null = null;
  private lastTry = 0;
  constructor(private readonly dir = salinityDir(), private readonly f: Fetch = fetch, private readonly now: () => number = Date.now) {}
  private get file(): string { return path.join(this.dir, "field.bin.gz"); }
  private age(): number { try { return this.now() - fs.statSync(this.file).mtimeMs; } catch { return Infinity; } }

  /** The file to send; bakes first only when there is none. */
  async get(): Promise<{ file: string; etag: string } | null> {
    const age = this.age();
    if (age > BAKE_EVERY_MS && this.now() - this.lastTry > RETRY_MS) void this.bake().catch(() => { /* logged in bake */ });
    if (age === Infinity) { if (!this.baking) return null; await this.baking.catch(() => { /* logged in bake */ }); }
    try { const s = fs.statSync(this.file); return { file: this.file, etag: `"sal-${s.size.toString(36)}-${Math.round(s.mtimeMs).toString(36)}"` }; } catch { return null; }
  }

  bake(): Promise<void> {
    if (!this.baking) { this.lastTry = this.now(); this.baking = this.run().catch((e) => { console.warn(`[salinity] ${(e as Error)?.message || e}`); throw e; }).finally(() => { this.baking = null; }); }
    return this.baking;
  }

  private async run(): Promise<void> {
    const now = this.now(), age = this.age();
    const [model, smap] = await Promise.all([readModel(this.f, now), readSmap(this.f, now).catch((e: Error) => { if (age < KEEP_MS) throw e; console.warn(`[salinity] no satellite, model only: ${e.message}`); return null; })]);
    const packed = packSalinity({ ...(await mergeSalinity(smap?.values ?? null, model)), header: {
      satelliteDate: smap?.date ?? null, modelRun: new Date(model.refTimeMs).toISOString(), modelValid: new Date(model.refTimeMs + model.forecastHours * HOUR).toISOString(),
      modelDepthM: model.depthM, bakedAt: new Date(now).toISOString() } });
    fs.mkdirSync(this.dir, { recursive: true });
    fs.writeFileSync(`${this.file}.new`, await promisify(zlib.gzip)(packed, { level: 9 }));
    fs.renameSync(`${this.file}.new`, this.file);
  }
}

export function registerSalinityRoutes(app: Express, store: OceanSalinity = new OceanSalinity()): void {
  app.get("/api/data/ocean-salinity", async (req, res) => {
    const got = await store.get();
    if (!got) return res.status(503).setHeader("retry-after", "600").json({ error: "NOAA's and NASA's salinity files did not answer" });
    res.setHeader("cache-control", "public, max-age=3600");
    res.setHeader("etag", got.etag);
    if (req.headers["if-none-match"] === got.etag) return res.status(304).end();
    res.setHeader("content-type", "application/octet-stream");
    // every browser this site supports takes gzip; the body is sent as it lies on disk
    res.setHeader("content-encoding", "gzip");
    fs.createReadStream(got.file).on("error", () => res.destroy()).pipe(res);
  });
}
