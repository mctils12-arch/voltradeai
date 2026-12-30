// baseImagery — what the /data base imagery is, and how old it is.
//
// Brief A4 (2026-12-05, human: "Check what the base imagery source is and how
// old it is. If a fresher free source exists … switch to it, or let the Time
// Machine date pick the imagery. Show the imagery's date on the map").
//
// MEASURED 2026-12-05 (scratch script, the same identify request the map
// makes): Esri World Imagery is the sharpest free base we can reach (0.08 to
// 0.5 m), but its capture dates vary by place — Cushing OK 2022-01-24, New
// York 2024-03-14, Rotterdam 2025-01-13, Kyiv 2025-04-11, Lagos 2025-05-15,
// Shanghai port 2025-08-25, Denver 2025-09-06, Bandar Abbas 2025-09-25, rural
// Kansas 2025-11-10, Houston Ship Channel 2026-01-03. No free source is both
// that sharp and fresher, so Esri stays the default and says its date; the
// fresh option is a SECOND base: NASA GIBS VIIRS (NOAA-20) corrected-
// reflectance true color — one global image per day at 250 m, public domain,
// on the Time Machine's date (yesterday when live; daily products are never
// same-day). Coarse, cloudy where it was cloudy, and honest about both.
//
// Pure and DOM-free so tsx --test drives it.

import type { GibsLayerSpec } from "./gibs";
import { gibsTileUrl } from "./gibs";

/** NASA GIBS daily true color. NOAA-20 rather than Suomi-NPP: verified live
 *  2026-12-05 — NOAA-20 and NOAA-21 serve 2026-12-04 at Level9, SNPP and
 *  MODIS Terra answered 404 for that date. Level8 is rejected (WMTS 400). */
export const DAILY_TRUECOLOR: GibsLayerSpec = {
  layer: "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
  tileMatrixSet: "GoogleMapsCompatible_Level9",
  ext: "jpg",
};
export const DAILY_TRUECOLOR_MAXZOOM = 9;
export const DAILY_TRUECOLOR_RES_M = 250;
export const DAILY_TRUECOLOR_ATTRIB =
  "NASA GIBS · VIIRS NOAA-20 corrected reflectance true color, one image per day (public domain)";

export function dailyTrueColorTiles(dateISO: string): string[] {
  return [gibsTileUrl(DAILY_TRUECOLOR, dateISO)];
}

/** The status-bar label for the daily base: what it is and its date. */
export function dailyImageryLabel(dateISO: string): string {
  return `NASA ${dateISO}`;
}

// ── Esri World Imagery capture date ──────────────────────────────────────────

export const ESRI_IDENTIFY =
  "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/identify";

export interface ViewForIdentify {
  lng: number; lat: number; zoom: number;
  west: number; south: number; east: number; north: number;
  widthPx: number; heightPx: number;
}

export function esriIdentifyUrl(v: ViewForIdentify): string {
  return ESRI_IDENTIFY +
    `?geometry=${v.lng.toFixed(5)},${v.lat.toFixed(5)}&geometryType=esriGeometryPoint&sr=4326&tolerance=1` +
    `&mapExtent=${v.west},${v.south},${v.east},${v.north}` +
    `&imageDisplay=${v.widthPx || 400},${v.heightPx || 400},96&layers=all&returnGeometry=false&f=json`;
}

export interface CaptureDate {
  /** ISO date when known, else "photo date unknown" */
  label: string;
  known: boolean;
  /** the imagery vendor Esri names for the drawn tile (e.g. "Vantor",
   *  "New York State", "Earthstar Geographics") */
  source?: string;
  /** ground resolution in metres of the drawn tile, when Esri states it */
  resM?: number;
}

export const CAPTURE_UNKNOWN: CaptureDate = { label: "photo date unknown", known: false };

/**
 * The capture date of the imagery Esri DRAWS at `zoom`. Only rows that carry
 * a map-level range are trusted: Esri's "Citations" layer repeats the
 * high-resolution date with no level range, and the old picker took it at
 * every zoom — so below the high-res levels (z0-11 at most places, where the
 * undated 15 m TerraColor mosaic is what is drawn) the map showed a date
 * belonging to imagery it was not showing (measured 2026-12-05 at Cushing:
 * "2022-01-24" at z10). Now: a dated row whose range covers the zoom, else
 * the undated row's source and resolution with "photo date unknown".
 */
export function pickEsriCapture(body: unknown, zoom: number): CaptureDate {
  const results = (body as { results?: unknown[] } | null)?.results;
  if (!Array.isArray(results)) return CAPTURE_UNKNOWN;
  const z = Math.round(zoom);
  let undated: CaptureDate | null = null;
  for (const r of results) {
    const a = ((r as { attributes?: Record<string, unknown> } | null)?.attributes) || {};
    const lo = parseInt(String(a.MinMapLevel), 10), hi = parseInt(String(a.MaxMapLevel), 10);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || z < lo || z > hi) continue;
    const src = typeof a.SOURCE === "string" && a.SOURCE.trim() && a.SOURCE !== "Null" ? a.SOURCE.trim() : undefined;
    const res = parseFloat(String(a["RESOLUTION (M)"] ?? ""));
    const extra = { ...(src ? { source: src } : {}), ...(Number.isFinite(res) && res > 0 ? { resM: res } : {}) };
    const raw = a["DATE (YYYYMMDD)"];
    if (raw != null && /^\d{8}$/.test(String(raw))) {
      const s = String(raw);
      return { label: `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`, known: true, ...extra };
    }
    if (!undated && src) undated = { ...CAPTURE_UNKNOWN, ...extra };
  }
  return undated ?? CAPTURE_UNKNOWN;
}

/** Hover text for the status bar's date. */
export function captureTitle(c: CaptureDate): string {
  const what = [c.source, c.resM != null ? `${c.resM} m` : null].filter(Boolean).join(", ");
  return c.known
    ? `Esri World Imagery at the view centre: captured ${c.label}${what ? ` (${what})` : ""}. Dates vary within a view and by zoom.`
    : `Esri World Imagery at the view centre${what ? `: ${what} mosaic` : ""}, no capture date published for it at this zoom.`;
}

// ── when to look the date up again (Law I: no map-event handler) ─────────────

/** Where the camera is, coarse enough that a re-lookup only happens when the
 *  view centre has moved into another tile at the current integer zoom, or
 *  the zoom level changed. Pure. */
export function captureKey(lng: number, lat: number, zoom: number): string {
  const z = Math.max(0, Math.round(zoom));
  const n = 2 ** z;
  const x = Math.floor((((lng + 180) / 360) % 1 + 1) % 1 * n);
  const la = Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI / 180;
  const y = Math.floor((1 - Math.log(Math.tan(la) + 1 / Math.cos(la)) / Math.PI) / 2 * n);
  return `${z}/${x}/${y}`;
}

/** Quiet period: the key must hold this long before a lookup fires, so a
 *  moving camera costs nothing and the date answers where it came to rest. */
export const CAPTURE_SETTLE_MS = 1200;
/** How often the frame-loop sampler reads the camera. */
export const CAPTURE_SAMPLE_MS = 250;

/**
 * Fed one camera sample at a time (from the shared frame loop); says when to
 * look up. Fires once per settled key: the first sample fires after the
 * settle time too, and a key that comes back after a move fires again.
 */
export class SettleGate {
  private key: string | null = null;
  private since = 0;
  private fired: string | null = null;
  constructor(private readonly settleMs = CAPTURE_SETTLE_MS) {}
  /** Returns the key to look up now, or null. */
  sample(key: string, nowMs: number): string | null {
    if (key !== this.key) { this.key = key; this.since = nowMs; return null; }
    if (this.fired === key || nowMs - this.since < this.settleMs) return null;
    this.fired = key;
    return key;
  }
  /** Forget what fired (imagery toggled back on, base changed). */
  reset(): void { this.key = null; this.fired = null; }
}

// ── Esri World Imagery: never the "Map data not yet available" tile ──────────
//
// OWNER REPORT 2026-12-06 (screenshot owner_screenshots/2026-12-06_map-data-
// not-yet-available_z17.png, production /data, flat, z17.0): the whole view
// was Esri's grey "Map data not yet available" tile. Owner: "just go to the
// lowest level available ... and it stops zooming in that spot".
//
// MEASURED on the live endpoint 2026-12-06 (one request every ~4 s, open
// Pacific at lon -139.5 lat 2.0):
//  · past Esri's coverage the tile endpoint answers HTTP 200 with that grey
//    placeholder JPEG (2,521 bytes) — MapLibre cannot tell it from imagery;
//  · the same URL with `?blankTile=false` answers 404 instead; a real tile
//    is unchanged by it (Denver level 15: 200, 20,136 bytes);
//  · `tilemap/{level}/{row}/{col}/1/1` answers {"data":[1|0],"valid":true}
//    with CORS `*`: data to level 13 there, 0 from level 14;
//  · the identify request's MaxMapLevel (11 there) is the METADATA range of
//    the dated layers, not tile availability (the tiles go to 13), so it
//    cannot be the stop.

export const ESRI_IMAGERY_SERVICE =
  "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer";
/** The tile template every Esri imagery source uses (main AND pinned): a
 *  missing tile is a 404, so MapLibre keeps the deepest loaded ancestor on
 *  screen (overzoomed) instead of drawing the placeholder. */
export const ESRI_IMAGERY_TILES = `${ESRI_IMAGERY_SERVICE}/tile/{z}/{y}/{x}?blankTile=false`;
/** Deepest level Esri's tiling scheme defines. */
export const ESRI_MAX_LEVEL = 23;
/** Bound on availability probes per lookup (2 when the hint is right). */
export const ESRI_MAX_PROBES = 8;
/** Map zoom below which no lookup runs: every place measured has imagery
 *  deeper than this (the open ocean stops at level 13). */
export const ESRI_PROBE_MIN_ZOOM = 10;
/** Margin under the rounding edge, so the stop never asks for the missing level. */
export const ESRI_ZOOM_STOP_MARGIN = 0.02;

/** The tile column/row of a point at an Esri (= XYZ) level. Pure. */
export function esriTileOf(lng: number, lat: number, level: number): { x: number; y: number } {
  const n = 2 ** level;
  const x = Math.min(n - 1, Math.floor(((((lng + 180) / 360) % 1) + 1) % 1 * n));
  const la = Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI / 180;
  const y = Math.min(n - 1, Math.max(0, Math.floor((1 - Math.log(Math.tan(la) + 1 / Math.cos(la)) / Math.PI) / 2 * n)));
  return { x, y };
}

/** One tile's availability: the service's tilemap for a 1x1 block. */
export function esriTilemapUrl(level: number, x: number, y: number): string {
  return `${ESRI_IMAGERY_SERVICE}/tilemap/${level}/${y}/${x}/1/1`;
}

/** true / false from a tilemap answer, null when it is not one. */
export function parseTilemapHas(body: unknown): boolean | null {
  const b = body as { data?: unknown; valid?: unknown } | null;
  if (!b || b.valid !== true || !Array.isArray(b.data) || b.data.length < 1) return null;
  const v = b.data[0];
  return v === 1 ? true : v === 0 ? false : null;
}

/**
 * The deepest level with real imagery, given `has(level)`. Pyramids nest (a
 * tile implies its ancestors), so this is a search for the last true: the
 * hint and hint + 1 first (2 probes when the neighbourhood is the same), then
 * a binary search between what is known. At most `maxProbes` probes (it
 * returns the deepest level KNOWN to have data if the bound is hit); null when
 * any answer is unreadable (the caller then sets no stop — the 404 path still
 * keeps real imagery on screen). Level 0 is taken as present.
 */
export async function deepestEsriLevel(
  has: (level: number) => Promise<boolean | null>,
  hint = 16,
  maxProbes = ESRI_MAX_PROBES,
): Promise<number | null> {
  let lo = 0;                  // deepest level known to have data
  let hi = ESRI_MAX_LEVEL + 1; // shallowest level known to have none
  let probes = 0;
  const ask = async (level: number): Promise<boolean> => {
    probes++;
    const r = await has(level);
    if (r == null) throw new Error("unreadable");
    if (r) lo = Math.max(lo, level); else hi = Math.min(hi, level);
    return r;
  };
  try {
    const h = Math.max(1, Math.min(ESRI_MAX_LEVEL, Math.round(hint)));
    if (await ask(h) && h + 1 <= ESRI_MAX_LEVEL) await ask(h + 1);
    while (hi - lo > 1 && probes < maxProbes) await ask((lo + hi) >> 1);
  } catch {
    return null;
  }
  return lo;
}

/**
 * The map zoom the camera stops at, for the deepest level with imagery. The
 * imagery is a 256-px raster source on a 512-px map and MapLibre rounds for
 * rasters, so map zoom z requests level round(z + 1): level `deepest` is the
 * one requested up to z = deepest - 0.5. The stop sits just under that edge —
 * the last zoom at which the real level is what the map asks for, at most
 * 1.41x magnified (the same softness as any x.5 zoom anywhere on the map), and
 * no request for a level that is not there. Chosen over a further overzoom
 * allowance because the owner asked for the zoom to stop where the data stops.
 */
export function esriZoomStop(deepest: number): number {
  return deepest - 0.5 - ESRI_ZOOM_STOP_MARGIN;
}

/** The smallest ground a pixel of the photo shows at a level, in metres, as Esri states it for the
 *  photo drawn there; null when it states none. */
export function pickEsriResolution(body: unknown, level: number): number | null {
  const results = (body as { results?: unknown[] } | null)?.results;
  let best: number | null = null;
  for (const r of Array.isArray(results) ? results : []) {
    const a = ((r as { attributes?: Record<string, unknown> } | null)?.attributes) || {};
    const lo = parseInt(String(a.MinMapLevel), 10), hi = parseInt(String(a.MaxMapLevel), 10), res = parseFloat(String(a["RESOLUTION (M)"] ?? ""));
    if (!(level >= lo && level <= hi) || !(res > 0)) continue;
    if (best == null || res < best) best = res;
  }
  return best;
}

/** One pixel of the photo covers this many of the screen's at the closest zoom. Esri also has
 *  tiles deeper than its photo is sharp: those are the same picture, enlarged. */
export const PHOTO_PX_MOST = 2;

/** The map zoom at which a photo of this resolution is as large as it may get. */
export function photoZoomStop(resM: number, latDeg: number): number {
  return Math.log2((40_075_016.686 / 512) * Math.cos((latDeg * Math.PI) / 180) * (PHOTO_PX_MOST / resM));
}

/** The zoom whose imagery is DRAWN: past the stop the view shows the deepest
 *  level's tiles, so its date is the one to show. */
export function drawnEsriZoom(zoom: number, stop: number | null): number {
  return stop == null ? zoom : Math.min(zoom, stop);
}
