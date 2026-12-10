// POLAR IMAGERY — real pictures for the globe's poles (human 2026-12-10:
// "built it but it must work seamlessly with the map and get updated with the
// sat imagery").
//
// Web-mercator imagery (Esri, the GIBS daily base) stops at ±85.05°, so the
// globe had no picture above it. NASA GIBS publishes the poles in their own
// polar stereographic projections (EPSG:3413 north, EPSG:3031 south). This
// module BAKES one square image per pole per day and serves it from our own
// API; the browser never calls NASA for it (Rendering & Motion Law II.8:
// upstream is a bake-time input, never a runtime one).
//
// TWO VARIANTS, per pole and date — the cap follows the map's own base so
// the join at 85° is invisible:
//   "map"   (under the Esri base) = Blue Marble shaded relief + bathymetry, the
//           cloud-free monthly mosaic, COLOUR-MATCHED to Esri: at bake time
//           the 84–85° band (where both sources exist) is sampled from both,
//           a per-channel linear transfer is fitted, and the whole base is
//           mapped through it. Measured 2026-12-10: Esri draws the Arctic
//           Ocean as teal shaded seafloor, Blue Marble as deep blue — the
//           same relief, a different palette; unmatched, the seam showed.
//   "daily" (under the NASA daily base) = VIIRS NOAA-20 true colour for that
//           day — the same product and date the daily map shows, so it joins
//           it exactly — over the matched Blue Marble wherever the satellite
//           saw no daylit ground (polar night, swath gaps), blended softly.
//           The share from the daily pass is recorded (`dailyFraction`) and
//           shown on the map: "Arctic in December = 0%, polar night" is
//           stated, not hidden.
//
// CADENCE: a bake for yesterday (UTC) runs at boot+60 s and every 6 h; a
// dated request (the map's NASA-daily base on a chosen day) bakes on demand,
// once (in-flight requests share one bake). Files live under
// <DATA_DIR>/polar_imagery and the newest POLAR_KEEP_DAYS dates are kept.

import fs from "fs";
import path from "path";
import type { Express, Request, Response } from "express";
import { getSharp } from "./lazyAssets";
import {
  POLAR_CRS, POLAR_IMAGE_HALF_M, POLAR_IMAGE_PX, polarUv, type Pole,
} from "../shared/polarStereo";

export type PolarVariant = "map" | "daily";
export const POLAR_VARIANTS: readonly PolarVariant[] = ["map", "daily"];
export const POLAR_BASE_LAYER = "BlueMarble_ShadedRelief_Bathymetry";
export const POLAR_DAILY_LAYER = "VIIRS_NOAA20_CorrectedReflectance_TrueColor";
export const POLAR_JPEG_QUALITY = 85;
export const POLAR_KEEP_DAYS = 14;
export const POLAR_BAKE_EVERY_MS = 6 * 3_600_000;
/** earliest date both products serve on both polar endpoints (GetCapabilities 2026-12-10) */
export const POLAR_EARLIEST_DATE = "2018-03-14";
/** daily pixels darker than this (0..255 luminance) are night / no data … */
export const DAILY_DARK_LUMA = 14;
/** … and fully trusted above this; in between they blend into the base */
export const DAILY_FULL_LUMA = 40;

const GIBS_WMS: Record<Pole, string> = {
  north: "https://gibs.earthdata.nasa.gov/wms/epsg3413/best/wms.cgi",
  south: "https://gibs.earthdata.nasa.gov/wms/epsg3031/best/wms.cgi",
};

export interface PolarMeta {
  pole: Pole;
  variant: PolarVariant;
  date: string;
  /** per-channel [gain, offset] mapping Blue Marble onto Esri's palette (null = unmatched) */
  colourMatch: Array<[number, number]> | null;
  baseLayer: string;
  dailyLayer: string;
  /** share of the image's pixels that came from the daily pass, 0..1 */
  dailyFraction: number;
  /** the daily pass was unavailable for this date (fetch failed) */
  dailyMissing: boolean;
  bakedAt: string;
  px: number;
  halfM: number;
  crs: string;
}

export function polarDataDir(env: NodeJS.ProcessEnv = process.env): string {
  return path.join(env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "polar_imagery");
}

/** the WMS GetMap URL for one pole, layer and date */
export function polarWmsUrl(pole: Pole, layer: string, date: string, px = POLAR_IMAGE_PX, halfM = POLAR_IMAGE_HALF_M): string {
  const crs = POLAR_CRS[pole].epsg;
  const q = new URLSearchParams({
    SERVICE: "WMS", REQUEST: "GetMap", VERSION: "1.3.0", LAYERS: layer, STYLES: "",
    CRS: crs, BBOX: `${-halfM},${-halfM},${halfM},${halfM}`,
    WIDTH: String(px), HEIGHT: String(px), FORMAT: "image/png", TRANSPARENT: "TRUE", TIME: date,
  });
  return `${GIBS_WMS[pole]}?${q.toString()}`;
}

/** YYYY-MM-DD for `nowMs` minus `days` (UTC) */
export function utcDate(nowMs: number, days = 0): string {
  const d = new Date(nowMs);
  d.setUTCDate(d.getUTCDate() - days);
  return d.toISOString().slice(0, 10);
}

/** a date the bake may be asked for: a real day, not before the products, not after yesterday */
export function validPolarDate(date: unknown, nowMs: number): string | null {
  if (typeof date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
  const t = Date.parse(`${date}T00:00:00Z`);
  if (!Number.isFinite(t) || new Date(t).toISOString().slice(0, 10) !== date) return null;
  if (date < POLAR_EARLIEST_DATE || date > utcDate(nowMs, 1)) return null;
  return date;
}

/**
 * Composite in place: `daily` over `base`, both RGBA of the same size.
 * Weight = daily alpha × smoothstep(DARK, FULL, luminance) — night and empty
 * swath read as "not seen" and keep the base. Returns the daily share.
 */
export function compositeDailyOverBase(base: Uint8Array, daily: Uint8Array | null): number {
  if (!daily || daily.length !== base.length) return 0;
  let used = 0;
  const n = base.length / 4;
  for (let i = 0; i < base.length; i += 4) {
    const a = daily[i + 3] / 255;
    if (a <= 0) continue;
    const luma = 0.2126 * daily[i] + 0.7152 * daily[i + 1] + 0.0722 * daily[i + 2];
    let t = (luma - DAILY_DARK_LUMA) / (DAILY_FULL_LUMA - DAILY_DARK_LUMA);
    t = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);
    const w = a * t;
    if (w <= 0) continue;
    base[i] = Math.round(base[i] + (daily[i] - base[i]) * w);
    base[i + 1] = Math.round(base[i + 1] + (daily[i + 1] - base[i + 1]) * w);
    base[i + 2] = Math.round(base[i + 2] + (daily[i + 2] - base[i + 2]) * w);
    used += w;
  }
  return n ? used / n : 0;
}

// ── colour match to Esri ───────────────────────────────────────────────────
export const ESRI_TILE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}?blankTile=false";
/** the map's own NASA-daily base (client/src/lib/baseImagery.ts DAILY_TRUECOLOR), for the daily variant's match */
export function dailyMercTile(date: string): string {
  return `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/${POLAR_DAILY_LAYER}/default/${date}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg`;
}
/** Esri level whose edge row is sampled (8 tiles, 2048 px around the world) */
export const ESRI_MATCH_Z = 3;
/** the band both sources cover, degrees of latitude (absolute) */
export const MATCH_BAND: readonly [number, number] = [84.1, 85.0];

/** web-mercator pixel y (world of `worldPx`) for a latitude */
export function mercY(latDeg: number, worldPx: number): number {
  const r = (latDeg * Math.PI) / 180;
  return ((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * worldPx;
}

/** below this spread (0..255) a channel's band carries no contrast to fit a gain on */
export const MATCH_MIN_SPREAD = 8;
export const MATCH_GAIN_RANGE: readonly [number, number] = [0.6, 2.0];

/**
 * Per-channel [gain, offset] taking `src` colours onto `dst`: means and
 * spreads matched (gain = spread ratio, clamped), so the band's average tone
 * and contrast agree. Where the band has no contrast (Antarctica's ice edge
 * is uniformly white in both), only the mean shifts — a gain fitted on a flat
 * band would flatten the relief everywhere else.
 */
export function fitColourTransfer(src: number[][], dst: number[][]): Array<[number, number]> | null {
  if (src.length < 50 || src.length !== dst.length) return null;
  const n = src.length;
  const out: Array<[number, number]> = [];
  for (let c = 0; c < 3; c++) {
    let ms = 0, md = 0;
    for (let i = 0; i < n; i++) { ms += src[i][c]; md += dst[i][c]; }
    ms /= n; md /= n;
    let vs = 0, vd = 0;
    for (let i = 0; i < n; i++) { vs += (src[i][c] - ms) ** 2; vd += (dst[i][c] - md) ** 2; }
    const ss = Math.sqrt(vs / n), sd = Math.sqrt(vd / n);
    let g = ss >= MATCH_MIN_SPREAD && sd >= MATCH_MIN_SPREAD ? sd / ss : 1;
    g = Math.min(MATCH_GAIN_RANGE[1], Math.max(MATCH_GAIN_RANGE[0], g));
    out.push([Math.round(g * 1000) / 1000, Math.round((md - g * ms) * 10) / 10]);
  }
  return out;
}

/** apply a fitted transfer to an RGBA buffer in place */
export function applyColourTransfer(rgba: Uint8Array, t: Array<[number, number]>): void {
  for (let i = 0; i < rgba.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const v = rgba[i + c] * t[c][0] + t[c][1];
      rgba[i + c] = v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
    }
  }
}

/** sample pairs (Blue Marble pixel, Esri pixel) across the shared band */
export function matchSamples(pole: Pole, base: Uint8Array, px: number, esri: Uint8Array, esriW: number, esriH: number,
  halfM = POLAR_IMAGE_HALF_M): { src: number[][]; dst: number[][] } {
  const src: number[][] = [], dst: number[][] = [];
  const worldPx = esriW;
  // row-of-tiles origin: north = the top row (y 0), south = the bottom row
  const y0 = pole === "north" ? 0 : worldPx - esriH;
  for (let lat = MATCH_BAND[0]; lat <= MATCH_BAND[1] + 1e-9; lat += 0.15) {
    const sLat = pole === "north" ? lat : -lat;
    const ey = Math.round(mercY(sLat, worldPx) - y0);
    if (ey < 0 || ey >= esriH) continue;
    for (let lon = -179.5; lon < 180; lon += 1) {
      const [u, v] = polarUv(pole, lon, sLat, halfM);
      const bx = Math.min(px - 1, Math.max(0, Math.round(u * (px - 1))));
      const by = Math.min(px - 1, Math.max(0, Math.round(v * (px - 1))));
      const ex = Math.min(esriW - 1, Math.max(0, Math.round(((lon + 180) / 360) * esriW)));
      const bi = (by * px + bx) * 4, ei = (ey * esriW + ex) * 4;
      if (esri[ei + 3] < 255 || base[bi + 3] < 255) continue;
      src.push([base[bi], base[bi + 1], base[bi + 2]]);
      dst.push([esri[ei], esri[ei + 1], esri[ei + 2]]);
    }
  }
  return { src, dst };
}

type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;

async function fetchRgba(url: string, px: number, fetchImpl: FetchLike): Promise<Uint8Array | null> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 90_000);
  try {
    const r = await fetchImpl(url, { signal: ac.signal });
    if (!r.ok) {
      console.warn(`[polar] GIBS answered ${r.status} for ${url.slice(0, 160)}`);
      return null;
    }
    const sharp = await getSharp();
    const buf = Buffer.from(await r.arrayBuffer());
    const { data, info } = await sharp(buf).ensureAlpha().resize(px, px, { fit: "fill" }).raw().toBuffer({ resolveWithObject: true });
    if (info.channels !== 4) return null;
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  } catch (e) {
    console.warn(`[polar] GIBS fetch failed: ${e instanceof Error ? e.message : String(e)}`);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** a mercator base's edge row of tiles at ESRI_MATCH_Z as one RGBA strip, or null */
async function fetchEdgeStrip(pole: Pole, template: string, fetchImpl: FetchLike): Promise<{ rgba: Uint8Array; w: number; h: number } | null> {
  const n = 1 << ESRI_MATCH_Z, T = 256;
  const row = pole === "north" ? 0 : n - 1;
  const tiles = await Promise.all(Array.from({ length: n }, (_, x) =>
    fetchRgba(template.replace("{z}", String(ESRI_MATCH_Z)).replace("{y}", String(row)).replace("{x}", String(x)), T, fetchImpl)));
  if (tiles.some((t) => !t)) return null;
  const w = n * T, h = T;
  const out = new Uint8Array(w * h * 4);
  tiles.forEach((t, x) => {
    for (let y = 0; y < T; y++) out.set(t!.subarray(y * T * 4, (y + 1) * T * 4), (y * w + x * T) * 4);
  });
  return { rgba: out, w, h };
}

/** bake one pole, variant and date → JPEG + meta */
export async function bakePolar(pole: Pole, date: string, fetchImpl: FetchLike = fetch as unknown as FetchLike,
  px = POLAR_IMAGE_PX, variant: PolarVariant = "daily"): Promise<{ jpeg: Buffer; meta: PolarMeta } | null> {
  const [base, daily, esri, dailyRef] = await Promise.all([
    fetchRgba(polarWmsUrl(pole, POLAR_BASE_LAYER, date, px), px, fetchImpl),
    variant === "daily" ? fetchRgba(polarWmsUrl(pole, POLAR_DAILY_LAYER, date, px), px, fetchImpl) : Promise.resolve(null),
    fetchEdgeStrip(pole, ESRI_TILE, fetchImpl),
    variant === "daily" ? fetchEdgeStrip(pole, dailyMercTile(date), fetchImpl) : Promise.resolve(null),
  ]);
  if (!base) return null; // no base, no image: the cap keeps its edge-colour fill
  const match = (img: Uint8Array, ref: { rgba: Uint8Array; w: number; h: number }): Array<[number, number]> | null => {
    const { src, dst } = matchSamples(pole, img, px, ref.rgba, ref.w, ref.h);
    const t = fitColourTransfer(src, dst);
    if (t) applyColourTransfer(img, t);
    return t;
  };
  let colourMatch: Array<[number, number]> | null = null;
  let dailyFraction = 0;
  if (variant === "daily" && dailyRef) {
    // the daily map's own edge is the reference: the polar pass is
    // composited first, then the whole cap matched to that day's mercator
    // tiles (measured 2026-12-10: GIBS's polar VIIRS reads ~10% greyer than
    // its mercator VIIRS for the same day)
    dailyFraction = compositeDailyOverBase(base, daily);
    colourMatch = match(base, dailyRef);
  } else {
    // the Blue Marble fill joins the Esri map in Esri's palette
    if (esri) colourMatch = match(base, esri);
    else console.warn(`[polar] ${pole} ${date}: Esri edge unavailable — Blue Marble left in its own palette`);
    if (variant === "daily") dailyFraction = compositeDailyOverBase(base, daily);
  }
  const sharp = await getSharp();
  const jpeg = await sharp(Buffer.from(base.buffer, base.byteOffset, base.byteLength), { raw: { width: px, height: px, channels: 4 } })
    .removeAlpha().jpeg({ quality: POLAR_JPEG_QUALITY, mozjpeg: true }).toBuffer();
  return {
    jpeg,
    meta: {
      pole, variant, date, colourMatch, baseLayer: POLAR_BASE_LAYER, dailyLayer: POLAR_DAILY_LAYER,
      dailyFraction: Math.round(dailyFraction * 1000) / 1000, dailyMissing: variant === "daily" && !daily,
      bakedAt: new Date().toISOString(), px, halfM: POLAR_IMAGE_HALF_M, crs: POLAR_CRS[pole].epsg,
    },
  };
}

export class PolarImageryStore {
  private inflight = new Map<string, Promise<PolarMeta | null>>();

  constructor(private dir: string, private fetchImpl: FetchLike = fetch as unknown as FetchLike,
    private now: () => number = Date.now, private px = POLAR_IMAGE_PX) {}

  private file(pole: Pole, variant: PolarVariant, date: string, ext: "jpg" | "json"): string {
    return path.join(this.dir, `${pole}_${variant}_${date}.${ext}`);
  }

  meta(pole: Pole, variant: PolarVariant, date: string): PolarMeta | null {
    try { return JSON.parse(fs.readFileSync(this.file(pole, variant, date, "json"), "utf8")) as PolarMeta; } catch { return null; }
  }

  imagePath(pole: Pole, variant: PolarVariant, date: string): string | null {
    const p = this.file(pole, variant, date, "jpg");
    return fs.existsSync(p) && this.meta(pole, variant, date) ? p : null;
  }

  /** dates baked for a pole and variant, newest first */
  dates(pole: Pole, variant: PolarVariant): string[] {
    let names: string[] = [];
    try { names = fs.readdirSync(this.dir); } catch { return []; }
    const re = new RegExp(`^${pole}_${variant}_(\\d{4}-\\d{2}-\\d{2})\\.json$`);
    return names
      .map((n) => re.exec(n)?.[1])
      .filter((d): d is string => !!d && !!this.imagePath(pole, variant, d))
      .sort().reverse();
  }

  latest(pole: Pole, variant: PolarVariant): PolarMeta | null {
    const d = this.dates(pole, variant)[0];
    return d ? this.meta(pole, variant, d) : null;
  }

  /** the baked meta for (pole, variant, date), baking it once if missing */
  ensure(pole: Pole, variant: PolarVariant, date: string): Promise<PolarMeta | null> {
    const have = this.imagePath(pole, variant, date) ? this.meta(pole, variant, date) : null;
    if (have) return Promise.resolve(have);
    const key = `${pole}_${variant}_${date}`;
    const running = this.inflight.get(key);
    if (running) return running;
    const p = (async () => {
      const out = await bakePolar(pole, date, this.fetchImpl, this.px, variant);
      if (!out) return null;
      fs.mkdirSync(this.dir, { recursive: true });
      fs.writeFileSync(this.file(pole, variant, date, "jpg"), out.jpeg);
      fs.writeFileSync(this.file(pole, variant, date, "json"), JSON.stringify(out.meta));
      this.prune(pole, variant);
      return out.meta;
    })().finally(() => this.inflight.delete(key));
    this.inflight.set(key, p);
    return p;
  }

  /** data lifecycle: keep the newest POLAR_KEEP_DAYS dates per pole and variant */
  prune(pole: Pole, variant: PolarVariant): void {
    for (const d of this.dates(pole, variant).slice(POLAR_KEEP_DAYS)) {
      for (const ext of ["jpg", "json"] as const) {
        try { fs.unlinkSync(this.file(pole, variant, d, ext)); } catch (e) { console.warn(`[polar] prune ${pole} ${variant} ${d}: ${String(e)}`); }
      }
    }
  }

  /** the scheduled bake: yesterday, both poles, both variants (the day before when yesterday has no base yet) */
  async bakeLatest(): Promise<void> {
    for (const pole of ["north", "south"] as Pole[]) {
      for (const variant of POLAR_VARIANTS) {
        const y = utcDate(this.now(), 1);
        const got = (await this.ensure(pole, variant, y)) ?? (await this.ensure(pole, variant, utcDate(this.now(), 2)));
        if (got) console.log(`[polar] ${pole}/${variant} ${got.date} baked: ${(got.dailyFraction * 100).toFixed(0)}% from the daily pass, colour match ${got.colourMatch ? "fitted" : "NONE"}${got.dailyMissing ? " (daily pass unavailable)" : ""}`);
        else console.warn(`[polar] ${pole}/${variant}: no image baked for ${y} — the globe keeps the edge-colour cap`);
      }
    }
  }
}

function isPole(v: unknown): v is Pole { return v === "north" || v === "south"; }

export function registerPolarImageryRoutes(app: Express, store = new PolarImageryStore(polarDataDir())): PolarImageryStore {
  // status: what each pole is showing, for the layers panel's freshness line
  app.get("/api/data/polar/status", (_req: Request, res: Response) => {
    res.json({
      map: { north: store.latest("north", "map"), south: store.latest("south", "map") },
      daily: { north: store.latest("north", "daily"), south: store.latest("south", "daily") },
    });
  });
  // the image: ?date=YYYY-MM-DD (baked on demand once), else the newest baked
  app.get("/api/data/polar/:pole", (req: Request, res: Response) => {
    const pole = req.params.pole;
    if (!isPole(pole)) { res.status(404).json({ error: "pole must be north or south" }); return; }
    const variant = (req.query.variant ?? "map") as PolarVariant;
    if (!POLAR_VARIANTS.includes(variant)) { res.status(400).json({ error: "variant must be map or daily" }); return; }
    const want = req.query.date != null ? validPolarDate(req.query.date, Date.now()) : null;
    if (req.query.date != null && !want) { res.status(400).json({ error: "date must be YYYY-MM-DD between 2018-03-14 and yesterday (UTC)" }); return; }
    const resolve: Promise<PolarMeta | null> = want ? store.ensure(pole, variant, want)
      : Promise.resolve(store.latest(pole, variant)).then((m) => m ?? store.ensure(pole, variant, utcDate(Date.now(), 1)));
    resolve.then((meta) => {
      const file = meta ? store.imagePath(pole, variant, meta.date) : null;
      if (!meta || !file) { res.status(503).json({ error: "polar imagery not baked yet" }); return; }
      res.set({
        "Content-Type": "image/jpeg",
        // a dated image never changes; the undated "newest" moves daily
        "Cache-Control": want ? "public, max-age=604800, immutable" : "public, max-age=3600",
        "X-Polar-Date": meta.date,
        "X-Polar-Daily-Fraction": String(meta.dailyFraction),
        "Access-Control-Expose-Headers": "X-Polar-Date, X-Polar-Daily-Fraction",
      });
      fs.createReadStream(file).on("error", () => { if (!res.headersSent) res.status(500).end(); else res.end(); }).pipe(res);
    }).catch((e: unknown) => {
      console.warn(`[polar] ${pole} request failed: ${e instanceof Error ? e.message : String(e)}`);
      if (!res.headersSent) res.status(502).json({ error: "polar bake failed" });
    });
  });
  return store;
}

/** boot+60 s, then every 6 h: bake yesterday for both poles */
export function bootPolarImagery(store: PolarImageryStore): void {
  const run = () => { store.bakeLatest().catch((e: unknown) => console.warn(`[polar] scheduled bake failed: ${String(e)}`)); };
  setTimeout(run, 60_000).unref?.();
  setInterval(run, POLAR_BAKE_EVERY_MS).unref?.();
}
