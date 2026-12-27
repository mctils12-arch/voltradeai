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
  parseTilemapHas, SettleGate,
} from "../lib/baseImagery";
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
  /** Zoom slack before an ease back is asked for. */
  EPS: 0.01,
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
  private readonly cache = new Map<string, number>();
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
    const d = this.cache.get(this.key);
    return d == null ? null : esriZoomStop(d);
  }

  /** The deepest level for the current spot, if known. */
  get deepest(): number | null {
    return this.key == null ? null : (this.cache.get(this.key) ?? null);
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
    void this.lookup(key, lng, lat, nowMs);
  }

  private async lookup(key: string, lng: number, lat: number, nowMs: number): Promise<void> {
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
    const d = await deepestEsriLevel(has, this.lastDeepest);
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
    this.cache.set(key, d);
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
}

/**
 * The clamp half: what to do with the map given the current stop. Pure on its
 * inputs; returns the new applied max zoom. Raising the limit is immediate;
 * lowering it below the current zoom first eases the camera down to it (one
 * ease per stop, asked again only if something stopped it — a wheel turn
 * cancels an ease), and the max zoom is set once the camera is under it, so
 * the view never jumps.
 */
export function applyZoomStop(
  map: ZoomLimitMap, stop: number | null, baseMax: number, applied: number, easing: { to: number | null },
): number {
  const want = stop == null ? baseMax : Math.min(baseMax, stop);
  if (want === applied) return applied;
  const z = map.getZoom();
  if (z > want + ZOOM_LIMIT.EPS) {
    if (easing.to !== want || !map.isMoving()) { easing.to = want; map.easeTo({ zoom: want, duration: ZOOM_LIMIT.EASE_MS }); }
    return applied;
  }
  easing.to = null;
  map.setMaxZoom(want);
  return want;
}

// One live limiter per map, so the status bar's date can ask which level is drawn.
const live = new WeakMap<object, ImageryZoomLimiter>();

/** The stop in force for this map, or null (none known, or not attached). */
export function imageryZoomStop(map: object): number | null {
  return live.get(map)?.stop ?? null;
}

/**
 * Attach the stop to a map while Esri is the drawn base. Returns the disposer:
 * it aborts the lookup, leaves the frame loop and gives the map back the max
 * zoom it had (the Daily and Night bases keep their own behaviour).
 */
export function attachImageryZoomLimit(map: ZoomLimitMap & object, fetchJson?: FetchJson): () => void {
  const limiter = new ImageryZoomLimiter(fetchJson);
  live.set(map, limiter);
  const baseMax = map.getMaxZoom();
  let applied = baseMax;
  const easing = { to: null as number | null };
  let last = -Infinity;
  const off = frameCore().register((_dt, nowMs) => {
    if (nowMs - last < ZOOM_LIMIT.SAMPLE_MS) return;
    last = nowMs;
    const c = map.getCenter();
    limiter.sample(c.lng, c.lat, map.getZoom(), nowMs);
    applied = applyZoomStop(map, limiter.stop, baseMax, applied, easing);
  }, PRIORITY.INPUT, { label: "imagery-zoom-stop" });
  return () => {
    off();
    limiter.dispose();
    if (live.get(map) === limiter) live.delete(map);
    map.setMaxZoom(baseMax);
  };
}
