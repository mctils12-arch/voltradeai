// cameraTarget — WHERE the Earth map's camera is going, read on the frame loop
// (Rendering & Motion Law II.4: "prefetch from the target, not the current
// position"; Law I: never from a map-event handler).
//
// The Earth map's zoom is MapLibre's own camera, not render/zoomInput.ts (the
// celestial views' spring). Two sources of a destination exist today:
//  · our own easeTo / flyTo calls — recorded where they are issued, by
//    wrapping the two methods once at map creation (wrapCameraCalls), with
//    an expiry at the animation's end;
//  · a wheel / trackpad zoom — MapLibre's ScrollZoomHandler keeps its target
//    in the private field `_targetZoom`. Reading it is pinned by a test
//    (cameraTarget.test.ts) so a MapLibre upgrade that renames it fails
//    loudly; at runtime a missing or non-finite value means "no target" (one
//    warning, never a throw), and prefetch simply does not run.
// Filed, not built (research/open_questions.md): moving the Earth map's wheel
// and pinch onto zoomInput, the "one zoom model" Law I asks for.
//
// Pure apart from the method wrapper; tsx --test drives it.

export interface CameraTarget {
  lng: number;
  lat: number;
  zoom: number;
  source: "ease" | "wheel";
}

/** Web-mercator helpers (unit square, y down). */
export function lngLatToUnit(lng: number, lat: number): { x: number; y: number } {
  const la = Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI / 180;
  return { x: (lng + 180) / 360, y: (1 - Math.log(Math.tan(la) + 1 / Math.cos(la)) / Math.PI) / 2 };
}
export function unitToLngLat(x: number, y: number): { lng: number; lat: number } {
  const lng = x * 360 - 180;
  const lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180 / Math.PI;
  return { lng, lat };
}

/** Pure: the view centre after zooming from z0 to z1 about a fixed anchor
 *  point (the point under the cursor stays put on screen). */
export function zoomAboutAnchor(
  centre: { lng: number; lat: number }, anchor: { lng: number; lat: number }, z0: number, z1: number,
): { lng: number; lat: number } {
  const c = lngLatToUnit(centre.lng, centre.lat), a = lngLatToUnit(anchor.lng, anchor.lat);
  const k = 2 ** (z0 - z1);
  return unitToLngLat(a.x + (c.x - a.x) * k, a.y + (c.y - a.y) * k);
}

/** The MapLibre surface this module reads. */
export interface CameraMapLike {
  getCenter(): { lng: number; lat: number };
  getZoom(): number;
  scrollZoom?: unknown;
  unproject?(p: [number, number]): { lng: number; lat: number };
}

/** A target closer than this to the current zoom is "arrived": nothing to prefetch. */
export const TARGET_EPS_ZOOM = 0.05;

export class CameraTargetTracker {
  private ease: { lng: number; lat: number; zoom: number; until: number } | null = null;
  private warned = false;
  constructor(private readonly warn: (msg: string) => void = (m) => console.warn(m)) {}

  /** Record a destination WE asked for (easeTo / flyTo options). */
  recordEase(opts: { center?: unknown; zoom?: unknown; duration?: unknown } | undefined, map: CameraMapLike, nowMs: number): void {
    if (!opts) return;
    const cur = map.getCenter();
    const c = toLngLat(opts.center) ?? cur;
    const z = typeof opts.zoom === "number" && Number.isFinite(opts.zoom) ? opts.zoom : map.getZoom();
    const d = typeof opts.duration === "number" && Number.isFinite(opts.duration) ? opts.duration : 1500;
    this.ease = { lng: c.lng, lat: c.lat, zoom: z, until: nowMs + Math.max(0, d) + 250 };
  }

  /** The destination now, or null (none, arrived, or unreadable). Never throws. */
  read(map: CameraMapLike, nowMs: number): CameraTarget | null {
    try {
      const curZ = map.getZoom();
      if (this.ease && nowMs <= this.ease.until && Math.abs(this.ease.zoom - curZ) > TARGET_EPS_ZOOM) {
        return { lng: this.ease.lng, lat: this.ease.lat, zoom: this.ease.zoom, source: "ease" };
      }
      if (this.ease && nowMs > this.ease.until) this.ease = null;
      return this.readWheel(map, curZ);
    } catch {
      return null;
    }
  }

  private readWheel(map: CameraMapLike, curZ: number): CameraTarget | null {
    const h = map.scrollZoom as { _targetZoom?: unknown; _aroundPoint?: { x?: unknown; y?: unknown } } | undefined;
    if (!h || typeof h !== "object") return null;
    if (!("_targetZoom" in h) || h._targetZoom === undefined) return null; // idle: MapLibre deletes it after a gesture
    const tz = h._targetZoom;
    if (typeof tz !== "number" || !Number.isFinite(tz)) {
      if (!this.warned) { this.warned = true; this.warn("[VT] cameraTarget: MapLibre's scroll target is unreadable — target prefetch off"); }
      return null;
    }
    if (Math.abs(tz - curZ) <= TARGET_EPS_ZOOM) return null;
    const centre = map.getCenter();
    let c = centre;
    const ap = h._aroundPoint;
    if (ap && typeof ap.x === "number" && typeof ap.y === "number" && map.unproject) {
      const anchor = map.unproject([ap.x, ap.y]);
      if (anchor && Number.isFinite(anchor.lng) && Number.isFinite(anchor.lat)) c = zoomAboutAnchor(centre, anchor, curZ, tz);
    }
    return { lng: c.lng, lat: c.lat, zoom: tz, source: "wheel" };
  }
}

function toLngLat(c: unknown): { lng: number; lat: number } | null {
  if (Array.isArray(c) && c.length >= 2 && Number.isFinite(c[0]) && Number.isFinite(c[1])) return { lng: c[0] as number, lat: c[1] as number };
  if (c && typeof c === "object") {
    const o = c as { lng?: unknown; lat?: unknown; lon?: unknown };
    const lng = typeof o.lng === "number" ? o.lng : typeof o.lon === "number" ? o.lon : NaN;
    if (Number.isFinite(lng) && typeof o.lat === "number" && Number.isFinite(o.lat)) return { lng, lat: o.lat };
  }
  return null;
}

/** Wrap a map's easeTo / flyTo once so every destination we issue is
 *  recorded. Returns the unwrap (teardown, Law IV). */
export function wrapCameraCalls(
  map: { easeTo: (...a: unknown[]) => unknown; flyTo: (...a: unknown[]) => unknown } & CameraMapLike,
  tracker: CameraTargetTracker,
  now: () => number = () => performance.now(),
): () => void {
  const ease = map.easeTo, fly = map.flyTo;
  map.easeTo = function (this: unknown, ...a: unknown[]) {
    tracker.recordEase(a[0] as never, map, now());
    return ease.apply(map, a);
  };
  map.flyTo = function (this: unknown, ...a: unknown[]) {
    tracker.recordEase(a[0] as never, map, now());
    return fly.apply(map, a);
  };
  return () => { map.easeTo = ease; map.flyTo = fly; };
}
