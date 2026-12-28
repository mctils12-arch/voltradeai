// imageryZoomLimit — the camera stops zooming where Esri's imagery stops.
//
// OWNER REPORT 2026-12-06 (screenshot owner_screenshots/2026-12-06_map-data-
// not-yet-available_z17.png): at z17 the whole /data view was Esri's grey "Map
// data not yet available" tile; "just go to the lowest level available ... and
// it stops zooming in that spot". Two halves:
//  1. the tile URL asks Esri for a 404 instead of the placeholder
//     (lib/baseImagery ESRI_IMAGERY_TILES), so MapLibre keeps the deepest real
//     ancestor on screen — the placeholder is never drawn;
//  2. this module: the deepest level with imagery under the view centre, read
//     from the service's own tilemap, becomes the map's max zoom there.
//
// OWNER, 2026-12-28 (by voice): "you can only zoom in so close to the ground at
// certain layers as well. Because like you only have imagery probably 200 feet
// in this area, maybe 10 feet in this area". So the stop now also asks how
// sharp the photo is there (Esri has tiles deeper than some photos are sharp),
// it holds under every picture of the ground, the zoom buttons go as close as
// the place allows instead of 17.5 everywhere (MapNavCluster), a craft that is
// held or tapped may be seen up close wherever it is, and the camera is never
// taken out of the user's hand: past the stop it goes no deeper, and it backs
// off once it is at rest.
//
// Law I: no map-event handler. A sample on the shared frame loop reads the
// camera; a SettleGate keyed on the centre's tile at a FIXED level (so a
// zoom-in at one spot keeps one key and the lookup lands mid-zoom, before the
// camera gets deep) starts at most one lookup at a time; the result is
// applied on a later sample. Requests are abortable (a new key or dispose
// aborts the one in flight) and bounded (ESRI_MAX_PROBES per lookup, results
// cached per key).
//
// No overshoot where the answer is known: a cached spot's stop is applied at
// ANY zoom (only a new lookup waits for z >= ESRI_PROBE_MIN_ZOOM), so zooming
// back in at a spot already looked up meets a max zoom that already clamps the
// zoom TARGET — wheel, ease and fly all stop there. Only a spot never looked
// up can be overshot, and then the camera eases back once the answer lands.

import {
  deepestEsriLevel, esriTileOf, esriTilemapUrl, esriZoomStop, ESRI_PROBE_MIN_ZOOM,
  esriIdentifyUrl, parseTilemapHas, photoZoomStop, pickEsriResolution, SettleGate,
} from "../lib/baseImagery";
import { closestPlaneZoom } from "../lib/planeCamera";
import { frameCore, PRIORITY } from "./frameCore";

export const ZOOM_LIMIT = {
  /** Level whose tile names "this spot" (~1.2 km at the equator). */
  KEY_LEVEL: 15,
  /** How often the frame-loop sampler reads the camera. */
  SAMPLE_MS: 100,
  /** Quiet period on one key before its lookup starts. */
  SETTLE_MS: 300,
  /** Cached lookups (spots), oldest dropped first. */
  CACHE: 128,
  /** An unreadable lookup is not retried for this long (offline, or Esri down). */
  RETRY_MS: 30_000,
  /** The ease back to the stop when the camera is past it. */
  EASE_MS: 450,
  /** Rounding slack on a zoom. */
  EPS: 0.01,
  /** Past the stop by less than this (a pan to a place a little less sharp), the camera stays. */
  SLACK: 0.35,
  /** The camera has stood still this long before it is eased back. */
  REST_MS: 250,
} as const;

export type FetchJson = (url: string, signal: AbortSignal) => Promise<unknown>;

const defaultFetchJson: FetchJson = async (url, signal) => {
  const r = await fetch(url, { signal });
  if (!r.ok) return null;
  return r.json();
};

/** The lookup half, DOM- and map-free: feed it camera samples, read `stop`. */
export class ImageryZoomLimiter {
  private readonly gate = new SettleGate(ZOOM_LIMIT.SETTLE_MS);
  private readonly cache = new Map<string, { deepest: number; stop: number }>();
  private readonly failedAt = new Map<string, number>();
  private ctrl: AbortController | null = null;
  private inflightKey: string | null = null;
  private key: string | null = null;
  private lastDeepest = 16;
  private disposed = false;
  /** lookups started (for the harness and the tests) */
  lookups = 0;

  constructor(private readonly fetchJson: FetchJson = defaultFetchJson) {}

  /** The stop (map zoom) for the current spot, or null = no stop known. */
  get stop(): number | null {
    if (this.key == null) return null;
    return this.cache.get(this.key)?.stop ?? null;
  }

  /** The deepest level for the current spot, if known. */
  get deepest(): number | null {
    return this.key == null ? null : (this.cache.get(this.key)?.deepest ?? null);
  }

  sample(lng: number, lat: number, zoom: number, nowMs: number): void {
    if (this.disposed) return;
    const t = esriTileOf(lng, lat, ZOOM_LIMIT.KEY_LEVEL);
    const key = `${t.x}/${t.y}`;
    if (key !== this.key && this.inflightKey != null && this.inflightKey !== key) {
      this.ctrl?.abort(); // the camera left that spot: its answer no longer matters
      this.ctrl = null;
      this.inflightKey = null;
    }
    this.key = key;
    // a known spot's stop holds at any zoom (read through `stop`)
    if (this.cache.has(key) || this.inflightKey === key) return;
    if (zoom < ESRI_PROBE_MIN_ZOOM) return; // continental zooms cost no request
    const failed = this.failedAt.get(key);
    if (failed != null && nowMs - failed < ZOOM_LIMIT.RETRY_MS) return;
    if (this.gate.sample(key, nowMs) == null) return;
    void this.lookup(key, lng, lat, zoom, nowMs);
  }

  private async lookup(key: string, lng: number, lat: number, zoom: number, nowMs: number): Promise<void> {
    const ctrl = new AbortController();
    this.ctrl = ctrl;
    this.inflightKey = key;
    this.lookups++;
    const has = async (level: number): Promise<boolean | null> => {
      const { x, y } = esriTileOf(lng, lat, level);
      try {
        return parseTilemapHas(await this.fetchJson(esriTilemapUrl(level, x, y), ctrl.signal));
      } catch {
        return null;
      }
    };
    // how sharp the photo is there: a second question, and no stop hangs on its answer
    const e = 0.001;
    const sharp = this.fetchJson(esriIdentifyUrl({ lng, lat, zoom, west: lng - e, south: lat - e, east: lng + e, north: lat + e, widthPx: 400, heightPx: 400 }), ctrl.signal).catch(() => null);
    const d = await deepestEsriLevel(has, this.lastDeepest);
    const res = d == null ? null : pickEsriResolution(await sharp, d);
    if (ctrl.signal.aborted || this.disposed) return;
    this.inflightKey = null;
    this.ctrl = null;
    if (d == null) {
      // unreadable: no stop here (the 404 path still shows real imagery);
      // asked again after RETRY_MS
      this.failedAt.set(key, nowMs);
      this.gate.reset();
      return;
    }
    this.failedAt.delete(key);
    this.lastDeepest = d;
    this.cache.set(key, { deepest: d, stop: Math.min(esriZoomStop(d), res == null ? Infinity : photoZoomStop(res, lat)) });
    if (this.cache.size > ZOOM_LIMIT.CACHE) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) this.cache.delete(oldest);
    }
  }

  dispose(): void {
    this.disposed = true;
    this.ctrl?.abort();
    this.ctrl = null;
    this.inflightKey = null;
  }
}

/** The slice of a MapLibre map the clamp drives (a test can pass a shim). */
export interface ZoomLimitMap {
  getCenter(): { lng: number; lat: number };
  getZoom(): number;
  getMaxZoom(): number;
  setMaxZoom(z: number | null): unknown;
  easeTo(o: { zoom: number; duration: number }): unknown;
  isMoving(): boolean;
  transform?: MapCamera;
  /** MapLibre's copy of where the camera was asked to be (3D terrain, or a held object). */
  _requestedCameraState?: MapCamera;
}
interface MapCamera { cameraToCenterDistance: number; width: number; height: number; apply?(from: unknown, constrain: boolean): void }

/**
 * The map's max zoom, on every camera it keeps. MapLibre's globe camera is
 * three in one, and setMaxZoom tells the inner two only when the zoom changes
 * with it. A camera standing AT the old stop does not change when the stop is
 * raised, so the next pan or the start of a pinch copied the old stop back
 * from the inner camera, and the view stayed stuck there (seen in Chrome on
 * 2026-12-28: the Sahara's 16.48 held in Charlotte). Applied to itself, a
 * camera passes its limits on.
 */
export function setMapMaxZoom(map: ZoomLimitMap, z: number): void {
  map.setMaxZoom(z);
  for (const t of [map.transform, map._requestedCameraState]) t?.apply?.(t, false);
}

/** What the clamp remembers between samples. */
export interface ClampState { easing: number | null; at: string; since: number }
export const clampState = (): ClampState => ({ easing: null, at: "", since: 0 });

/**
 * The clamp half: what to do with the map given the current stop. Raising the
 * limit is immediate. Lowering it: the camera under it, set; past it, the map
 * may go no deeper than it is, and once it has stood still for REST_MS it is
 * eased back. Never while the hand, a flight or the buttons move it.
 */
export function applyZoomStop(map: ZoomLimitMap, stop: number | null, baseMax: number, s: ClampState, nowMs: number): void {
  const want = stop == null ? baseMax : Math.min(baseMax, stop);
  const z = map.getZoom(), c = map.getCenter(), at = `${z.toFixed(3)}|${c.lng.toFixed(6)}|${c.lat.toFixed(6)}`;
  if (at !== s.at || map.isMoving()) { s.at = at; s.since = nowMs; }
  const limit = Math.max(want, z > want + ZOOM_LIMIT.EPS ? z : -Infinity);
  // asked of the map, not remembered: whatever else moved its limit, it is right again on the next sample
  if (Math.abs(limit - map.getMaxZoom()) > 1e-6) setMapMaxZoom(map, limit);
  if (z <= want + ZOOM_LIMIT.EPS) { s.easing = null; return; }
  if (z <= want + ZOOM_LIMIT.SLACK && s.easing !== want) return;
  if (nowMs - s.since < ZOOM_LIMIT.REST_MS) return;
  s.easing = want;
  s.since = nowMs;
  map.easeTo({ zoom: want, duration: ZOOM_LIMIT.EASE_MS });
}

// One live limiter per map, so the status bar's date can ask which level is drawn.
const live = new WeakMap<object, ImageryZoomLimiter>();

/** The stop in force for this map, or null (none known, or not attached). */
export function imageryZoomStop(map: object): number | null {
  return live.get(map)?.stop ?? null;
}

/** How close a craft may be seen: its place and length, "held" when it has a stop of its own, or none. */
export type CloserLook = () => "held" | { lng: number; lat: number; lengthM: number } | null;
/** A tapped craft lifts the stop while the view is centred this near to it, in its lengths and in metres. */
const NEAR_LENGTHS = 3, NEAR_M = 3000;

/** The stop with a craft to look at: none for one that is held, and for one that was
 *  tapped, where it fills the view. The ground under it may be soft then; the craft is not. */
export function stopWithCraft(stop: number | null, craft: ReturnType<CloserLook>, at: { lng: number; lat: number }, view: { camPx: number; shortSidePx: number }): number | null {
  if (stop == null || craft === "held") return null;
  if (!craft) return stop;
  const k = 111_320, dx = (((craft.lng - at.lng + 540) % 360) - 180) * k * Math.cos((at.lat * Math.PI) / 180), dy = (craft.lat - at.lat) * k;
  if (Math.hypot(dx, dy) > Math.max(NEAR_M, NEAR_LENGTHS * craft.lengthM)) return stop;
  return Math.max(stop, closestPlaneZoom({ lat: craft.lat, altM: 0, pitch: 0, lengthM: craft.lengthM, mapMax: 22, ...view }));
}

/**
 * Attach the stop to a map while a picture of the ground is drawn. Returns the
 * disposer: it aborts the lookup, leaves the frame loop and gives the map back
 * the max zoom it had.
 */
export function attachImageryZoomLimit(map: ZoomLimitMap & object, closer: CloserLook = () => null, fetchJson?: FetchJson): () => void {
  const limiter = new ImageryZoomLimiter(fetchJson);
  live.set(map, limiter);
  const baseMax = map.getMaxZoom(), state = clampState();
  let last = -Infinity;
  const off = frameCore().register((_dt, nowMs) => {
    if (nowMs - last < ZOOM_LIMIT.SAMPLE_MS) return;
    last = nowMs;
    const c = map.getCenter(), t = map.transform;
    limiter.sample(c.lng, c.lat, map.getZoom(), nowMs);
    const view = { camPx: t?.cameraToCenterDistance || 1300, shortSidePx: Math.min(t?.width || 800, t?.height || 800) };
    applyZoomStop(map, stopWithCraft(limiter.stop, closer(), c, view), baseMax, state, nowMs);
  }, PRIORITY.INPUT, { label: "imagery-zoom-stop" });
  return () => {
    off();
    limiter.dispose();
    if (live.get(map) === limiter) live.delete(map);
    setMapMaxZoom(map, baseMax);
  };
}
