// CAMERAS — the client half of the shared camera foundation (item 22,
// 2026-12-16; server half: server/cameras.ts, adapters:
// server/cameraAdapters/README.md). Pure, unit-tested pieces:
//
//   - the wire types (mirrors server/cameras.ts CameraRecord);
//   - map features: the camera ICON is rotated to the source's published
//     heading; a camera without one gets the un-rotated icon and NO arrow
//     and NO cone (direction is never invented);
//   - ZOOM TIERS as maplibre layer specs: far = cluster counts only, mid =
//     individual icons (no labels), close = arrow + faint view cone + road
//     label. Every tier boundary is an opacity ramp on ["zoom"] evaluated
//     by the GPU per frame — no map-event handler sets visual state (Law I);
//     labels go through symbol collision (text-allow-overlap false);
//   - the STILL REFRESHER: a viewer's still loads only when it opens, refreshes
//     at the source's own period, pauses while the viewer is off-screen or the
//     tab is hidden, and stops for good on close (Law IV: never prefetch);
//   - the FLOATING VIEWER layout: fully on-screen at every width, clear of the
//     layers panel, resized within bounds, remembered per session, capped and
//     stacked.

// ── wire types ─────────────────────────────────────────────────────────

export interface CameraSensor {
  kind: string;
  label: string;
  value: number | string | null;
  unit: string | null;
  observed_at: string | null;
  link: "source_station_id" | "source_documented_colocation";
  station_id: string | null;
}

export interface Camera {
  id: string;
  source: string;
  source_id: string;
  name: string;
  src_lat: number;
  src_lon: number;
  lat: number;
  lon: number;
  snapped: boolean;
  snap_m: number | null;
  snap_ref: string | null;
  heading_deg: number | null;
  heading_field: string | null;
  road: { ref: string | null; travel_direction: string | null; locality: string | null } | null;
  stream_url: string | null;
  in_service: boolean;
  still_update_s: number | null;
  sensors: CameraSensor[];
  record_at: string | null;
}

export interface CameraSource {
  id: string;
  label: string;
  credit: string;
  commercial_ok: boolean;
  terms_url: string;
  count: number;
  fetched_at: string | null;
  error: string | null;
  /** the server is still fetching this source: what came is the last held copy, or nothing yet */
  refreshing?: boolean;
}

/** Sub-layer ids are `cameras_<source id>` (one panel toggle per source,
 *  all under the one "Cameras" group). */
export const CAMERA_LAYER_PREFIX = "cameras_";
export function cameraLayerId(source: string): string { return CAMERA_LAYER_PREFIX + source; }
export function sourceOfLayer(layerId: string): string | null {
  return layerId.startsWith(CAMERA_LAYER_PREFIX) ? layerId.slice(CAMERA_LAYER_PREFIX.length) : null;
}

/** The one switch for every camera source reads ON only when every source is on. */
export function allCamerasOn(enabled: Record<string, boolean>, ids: readonly string[]): boolean {
  return ids.length > 0 && ids.every((id) => !!enabled[id]);
}

/** Next `enabled` state for that switch. ON: every camera source in the registry.
 *  OFF: every cameras_* key, including one saved from an older registry.
 *  Input is never mutated; other layers are untouched. */
export function setAllCameras(enabled: Record<string, boolean>, ids: readonly string[], on: boolean): Record<string, boolean> {
  const next = { ...enabled };
  if (!on) for (const k of Object.keys(next)) if (k.startsWith(CAMERA_LAYER_PREFIX)) next[k] = false;
  for (const id of ids) next[id] = on;
  return next;
}

export const CAMERA_COLOR = "#38bdf8";
export const CAMERA_OUT_COLOR = "#64748b";
export const CAMERA_ICON = "vt-camera";
/** direction not published: a round icon that points nowhere */
export const CAMERA_ROUND_ICON = "vt-camera-round";
export const CAMERA_ARROW_ICON = "vt-camera-arrow";

// ── icon + features ────────────────────────────────────────────────────

export interface CameraIcon { icon: string; rotate: number; arrow: boolean }

/** The icon a camera draws with. Rotation equals the published heading;
 *  unknown heading -> un-rotated, no arrow. */
export function cameraIconFor(c: Pick<Camera, "heading_deg">): CameraIcon {
  const h = c.heading_deg;
  if (h == null || !Number.isFinite(h)) return { icon: CAMERA_ROUND_ICON, rotate: 0, arrow: false };
  return { icon: CAMERA_ICON, rotate: ((h % 360) + 360) % 360, arrow: true };
}

export function cameraFeatures(cams: readonly Camera[]) {
  return {
    type: "FeatureCollection" as const,
    // a camera its owner marks out of service shows a dead/"under construction" frame;
    // it is left off the map rather than drawn as a camera you can't watch
    features: cams.filter((c) => c.in_service).map((c) => {
      const ic = cameraIconFor(c);
      return {
        type: "Feature" as const,
        geometry: { type: "Point" as const, coordinates: [c.lon, c.lat] },
        properties: {
          id: c.id,
          rot: ic.rotate,
          dir: ic.arrow ? 1 : 0,
          live: c.in_service ? 1 : 0,
          label: roadLabel(c),
        },
      };
    }),
  };
}

/** "I-580 · West" — the source's own route ref and travel direction. */
export function roadLabel(c: Pick<Camera, "road">): string {
  const r = c.road;
  if (!r) return "";
  return [r.ref, r.travel_direction].filter(Boolean).join(" · ");
}

/** Display-only wedge for the close-zoom view cone. The cone's AXIS is the
 *  published heading; its WIDTH and LENGTH are a drawing convention (no
 *  source publishes field of view) and the legend says so. */
export const CONE_HALF_DEG = 25;
export const CONE_LEN_M = 120;

export function viewCone(lat: number, lon: number, headingDeg: number, halfDeg = CONE_HALF_DEG, lenM = CONE_LEN_M, steps = 8): number[][] {
  const mPerDegLat = 111_320;
  const mPerDegLon = 111_320 * Math.cos((lat * Math.PI) / 180) || 1e-9;
  const ring: number[][] = [[lon, lat]];
  for (let i = 0; i <= steps; i++) {
    const a = ((headingDeg - halfDeg + (2 * halfDeg * i) / steps) * Math.PI) / 180;
    ring.push([lon + (Math.sin(a) * lenM) / mPerDegLon, lat + (Math.cos(a) * lenM) / mPerDegLat]);
  }
  ring.push([lon, lat]);
  return ring;
}

export function coneFeatures(cams: readonly Camera[]) {
  return {
    type: "FeatureCollection" as const,
    features: cams.filter((c) => cameraIconFor(c).arrow).map((c) => ({
      type: "Feature" as const,
      geometry: { type: "Polygon" as const, coordinates: [viewCone(c.lat, c.lon, c.heading_deg!)] },
      properties: { id: c.id },
    })),
  };
}

/** Every camera the source places on the same road (its own route ref),
 *  ordered along the road's main axis. The tap-a-road trace reuses this
 *  once the road layer lands; until then the viewer lists them. */
export function camerasAlongRoute(cams: readonly Camera[], ref: string | null | undefined): Camera[] {
  if (!ref) return [];
  const on = cams.filter((c) => c.road?.ref === ref);
  if (on.length < 2) return on;
  const lats = on.map((c) => c.lat), lons = on.map((c) => c.lon);
  const ns = Math.max(...lats) - Math.min(...lats) >= Math.max(...lons) - Math.min(...lons);
  return on.slice().sort((a, b) => (ns ? b.lat - a.lat : a.lon - b.lon));
}

// ── zoom tiers (maplibre layer specs) ──────────────────────────────────

export const CAMERA_TIERS = {
  /** below: hidden entirely */
  clusterMin: 5,
  /** clusters merge points up to this zoom; above it every camera stands alone */
  clusterMaxZoom: 9,
  /** individual icons fully in */
  individualMin: 10,
  /** arrow, view cone and road label fully in */
  detailMin: 14,
  /** width of every opacity ramp, zoom levels */
  fade: 1,
} as const;

const ramp = (from: number, to: number, a: number, b: number) => ["interpolate", ["linear"], ["zoom"], from, a, to, b];

export interface CameraLayerIds { src: string; cone: string; clusters: string; icons: string; arrows: string; labels: string }
export function cameraLayerIds(prefix = "cameras"): CameraLayerIds {
  return { src: prefix, cone: `${prefix}-cone`, clusters: `${prefix}-clusters`, icons: `${prefix}-icons`, arrows: `${prefix}-arrows`, labels: `${prefix}-labels` };
}

/** The camera layers in draw order. Pure — the tier test reads it. */
export function cameraLayerSpecs(ids: CameraLayerIds = cameraLayerIds()) {
  const T = CAMERA_TIERS;
  const live = ["case", ["==", ["get", "live"], 1], CAMERA_COLOR, CAMERA_OUT_COLOR];
  return [
    {
      id: ids.cone, type: "fill", source: `${ids.src}-cones`, minzoom: T.detailMin - T.fade,
      paint: { "fill-color": CAMERA_COLOR, "fill-opacity": ramp(T.detailMin - T.fade, T.detailMin, 0, 0.12) },
    },
    {
      id: ids.clusters, type: "symbol", source: ids.src, minzoom: T.clusterMin - T.fade / 2, maxzoom: T.clusterMaxZoom + 1,
      filter: ["has", "point_count"],
      layout: {
        "icon-image": CAMERA_ROUND_ICON, "icon-size": 0.42, "icon-allow-overlap": false,
        "text-field": ["get", "point_count_abbreviated"], "text-size": 10, "text-offset": [0.9, -0.6], "text-anchor": "left",
        "text-allow-overlap": false, "text-optional": true,
      },
      paint: {
        "icon-color": CAMERA_COLOR, "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.2,
        "icon-opacity": ramp(T.clusterMin - T.fade / 2, T.clusterMin + T.fade / 2, 0, 0.85),
        "text-color": "#e2e8f0", "text-halo-color": "rgba(5,10,19,0.95)", "text-halo-width": 1.2,
        "text-opacity": ramp(T.clusterMin - T.fade / 2, T.clusterMin + T.fade / 2, 0, 1),
      },
    },
    {
      id: ids.icons, type: "symbol", source: ids.src, minzoom: T.clusterMin - T.fade / 2,
      filter: ["!", ["has", "point_count"]],
      layout: {
        "icon-image": ["case", ["==", ["get", "dir"], 1], CAMERA_ICON, CAMERA_ROUND_ICON],
        "icon-rotate": ["get", "rot"],
        "icon-rotation-alignment": "map",
        "icon-size": ["interpolate", ["linear"], ["zoom"], T.clusterMin, 0.35, T.individualMin, 0.6, T.detailMin, 0.85],
        "icon-allow-overlap": true, "icon-ignore-placement": true,
      },
      paint: {
        "icon-color": live, "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.3,
        // an isolated camera far out is a faint single; full strength from the individual tier
        "icon-opacity": ramp(T.individualMin - T.fade, T.individualMin, 0.45, 1),
      },
    },
    {
      id: ids.arrows, type: "symbol", source: ids.src, minzoom: T.detailMin - T.fade,
      filter: ["all", ["!", ["has", "point_count"]], ["==", ["get", "dir"], 1]],
      layout: {
        "icon-image": CAMERA_ARROW_ICON, "icon-rotate": ["get", "rot"], "icon-rotation-alignment": "map",
        "icon-size": 0.85, "icon-allow-overlap": true, "icon-ignore-placement": true,
      },
      paint: { "icon-color": live, "icon-opacity": ramp(T.detailMin - T.fade, T.detailMin, 0, 1) },
    },
    {
      id: ids.labels, type: "symbol", source: ids.src, minzoom: T.detailMin - T.fade,
      filter: ["all", ["!", ["has", "point_count"]], ["!=", ["get", "label"], ""]],
      layout: {
        "text-field": ["get", "label"], "text-size": 10.5, "text-offset": [0, 1.4], "text-anchor": "top",
        "text-allow-overlap": false, "text-optional": true, "text-max-width": 10,
      },
      paint: {
        "text-color": "#e2e8f0", "text-halo-color": "rgba(5,10,19,0.95)", "text-halo-width": 1.3,
        "text-opacity": ramp(T.detailMin - T.fade, T.detailMin, 0, 1),
      },
    },
  ];
}

/** What a zoom level shows (for the tier test + the panel note). */
export function tierAt(zoom: number): "hidden" | "clusters" | "icons" | "detail" {
  const T = CAMERA_TIERS;
  if (zoom < T.clusterMin - T.fade / 2) return "hidden";
  if (zoom < T.clusterMaxZoom + 1) return "clusters";
  if (zoom < T.detailMin) return "icons";
  return "detail";
}

// ── still refresher (lazy, pauses off-screen, stops on close) ─────────

export const STILL_MIN_REFRESH_MS = 30_000;

export interface RefreshEnv {
  setTimeout(fn: () => void, ms: number): unknown;
  clearTimeout(h: unknown): void;
}

/**
 * Drives ONE viewer's still. `load()` is called on start (the viewer opened —
 * never before), then every max(source period, 30 s) while the viewer is
 * visible; `setVisible(false)` (off-screen, minimized, hidden tab) pauses
 * the clock, `setVisible(true)` reloads at once if a refresh came due, and
 * `stop()` ends it for good. Pure scheduling — the component wires
 * IntersectionObserver + visibilitychange into setVisible.
 */
export class StillRefresher {
  private h: unknown = null;
  private visible = true;
  private stopped = false;
  private due = false;
  readonly periodMs: number;
  loads = 0;

  constructor(private load: () => void, sourcePeriodS: number | null, private env: RefreshEnv = { setTimeout: (f, ms) => setTimeout(f, ms), clearTimeout: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) }) {
    this.periodMs = Math.max(STILL_MIN_REFRESH_MS, (sourcePeriodS ?? 0) * 1000);
  }

  start(): void {
    if (this.stopped) return;
    this.fire();
  }

  private fire(): void {
    if (this.stopped) return;
    if (!this.visible) { this.due = true; return; }
    this.due = false;
    this.loads++;
    this.load();
    this.arm();
  }

  private arm(): void {
    this.env.clearTimeout(this.h);
    this.h = this.env.setTimeout(() => { this.h = null; this.fire(); }, this.periodMs);
  }

  setVisible(v: boolean): void {
    if (this.stopped || v === this.visible) return;
    this.visible = v;
    if (v && this.due) this.fire();
  }

  stop(): void {
    this.stopped = true;
    this.env.clearTimeout(this.h);
    this.h = null;
  }

  get running(): boolean { return !this.stopped && this.h != null; }
}

/** Image age: the upstream Last-Modified when the source sends one, else
 *  our proxy's fetch time — and which one it is. */
export function stillAge(headers: { get(n: string): string | null }, nowMs: number): { ageMs: number | null; basis: "source" | "fetched" | null; stale: boolean } {
  const up = Date.parse(headers.get("x-image-upstream-modified") || "");
  const got = Date.parse(headers.get("x-image-fetched-at") || "");
  const stale = headers.get("x-image-stale") === "1";
  if (Number.isFinite(up)) return { ageMs: Math.max(0, nowMs - up), basis: "source", stale };
  if (Number.isFinite(got)) return { ageMs: Math.max(0, nowMs - got), basis: "fetched", stale };
  return { ageMs: null, basis: null, stale };
}

export function fmtAge(ms: number | null): string {
  if (ms == null) return "age not published";
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s old`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min old`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ${m % 60} min old`;
  return `${Math.floor(h / 24)} days old`;
}

// ── floating viewer layout ─────────────────────────────────────────────

export interface Box { left: number; top: number; width: number; height: number }

export const MAX_VIEWERS = 4;
/** A phone fits two (owner, 2026-12-25). */
export function viewerCap(vw: number): number { return vw < 768 ? 2 : MAX_VIEWERS; }
export const VIEWER_STACK_PX = 28;
export const VIEWER_MIN = { width: 200, height: 170 } as const;
export const VIEWER_MARGIN = 8;

/** Default size: smaller floating panel on phones, roomier on desktop. */
export function defaultViewerSize(vw: number, vh: number): { width: number; height: number } {
  if (vw < 768) return { width: Math.min(280, vw - 2 * VIEWER_MARGIN), height: Math.min(250, Math.round(vh * 0.4)) };
  return { width: 380, height: 330 };
}

/** Largest a viewer may be in this window. */
export function maxViewerSize(bounds: Box): { width: number; height: number } {
  return { width: Math.max(VIEWER_MIN.width, bounds.width - 2 * VIEWER_MARGIN), height: Math.max(VIEWER_MIN.height, bounds.height - 2 * VIEWER_MARGIN) };
}

const overlaps = (a: Box, b: Box) =>
  a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height;

/**
 * Fit a viewer box: size clamped into [VIEWER_MIN, window], position clamped
 * so the WHOLE box is on-screen, then — if it covers an avoid box (the
 * layers panel, its controls) — moved to the nearest side of that box that
 * keeps it on-screen. If no side fits, it shrinks toward VIEWER_MIN to fit
 * beside the panel; last resort it stays on-screen (overlap is the only
 * thing given up, never visibility). Pure.
 */
export function fitViewer(box: Box, bounds: Box, avoid: readonly Box[] = []): Box {
  const max = maxViewerSize(bounds);
  const width = Math.min(Math.max(box.width, VIEWER_MIN.width), max.width);
  const height = Math.min(Math.max(box.height, VIEWER_MIN.height), max.height);
  const clampTo = (l: number, t: number, w: number, h: number): Box => ({
    left: Math.min(Math.max(l, bounds.left + VIEWER_MARGIN), bounds.left + bounds.width - w - VIEWER_MARGIN),
    top: Math.min(Math.max(t, bounds.top + VIEWER_MARGIN), bounds.top + bounds.height - h - VIEWER_MARGIN),
    width: w, height: h,
  });
  const b = clampTo(box.left, box.top, width, height);
  const live = avoid.filter((a) => a.width > 0 && a.height > 0);
  const clear = (x: Box) => !live.some((a) => overlaps(x, a));
  const inside = (x: Box) => x.left >= bounds.left + VIEWER_MARGIN - 0.5 && x.top >= bounds.top + VIEWER_MARGIN - 0.5 &&
    x.left + x.width <= bounds.left + bounds.width - VIEWER_MARGIN + 0.5 && x.top + x.height <= bounds.top + bounds.height - VIEWER_MARGIN + 0.5;
  if (clear(b)) return b;
  // nearest clear spot of this size, else shrink toward the minimum and look again;
  // candidates: flush against every obstacle side and the window edges, then a coarse grid
  const g = VIEWER_MARGIN;
  for (let k = 0; k < 6; k++) {
    const w = Math.max(VIEWER_MIN.width, Math.round(width * (1 - 0.15 * k)));
    const h = Math.max(VIEWER_MIN.height, Math.round(height * (1 - 0.15 * k)));
    const xs = new Set<number>([b.left, bounds.left + g, bounds.left + bounds.width - w - g]);
    const ys = new Set<number>([b.top, bounds.top + g, bounds.top + bounds.height - h - g]);
    for (const a of live) { xs.add(a.left + a.width + g); xs.add(a.left - w - g); ys.add(a.top + a.height + g); ys.add(a.top - h - g); }
    for (let x = bounds.left + g; x <= bounds.left + bounds.width - w - g; x += 24) xs.add(x);
    for (let y = bounds.top + g; y <= bounds.top + bounds.height - h - g; y += 24) ys.add(y);
    let best: Box | null = null, bestD = Infinity;
    for (const x of xs) for (const y of ys) {
      const c = { left: x, top: y, width: w, height: h };
      if (!inside(c) || !clear(c)) continue;
      const d = Math.hypot(x - b.left, y - b.top);
      if (d < bestD) { bestD = d; best = c; }
    }
    if (best) return best;
    if (w === VIEWER_MIN.width && h === VIEWER_MIN.height) break;
  }
  return b; // no clear spot at any size: on-screen wins, the overlap is all that is given up
}

/** Where the n-th open viewer opens: stacked down-right of the first. */
export function stackedOrigin(n: number, first: { left: number; top: number }): { left: number; top: number } {
  return { left: first.left + n * VIEWER_STACK_PX, top: first.top + n * VIEWER_STACK_PX };
}

/** Open list with the cap: re-opening brings it to the front; past the cap
 *  the oldest closes. Pure. */
export function openViewerList(open: readonly string[], id: string, cap = MAX_VIEWERS): string[] {
  const rest = open.filter((x) => x !== id);
  const next = [...rest, id];
  return next.length > cap ? next.slice(next.length - cap) : next;
}

/** Pinch resize: scale a size by the pinch ratio, clamped. Pure. */
export function pinchResize(size: { width: number; height: number }, startDist: number, dist: number, bounds: Box): { width: number; height: number } {
  if (!(startDist > 0) || !(dist > 0)) return size;
  const k = dist / startDist;
  const max = maxViewerSize(bounds);
  return {
    width: Math.round(Math.min(max.width, Math.max(VIEWER_MIN.width, size.width * k))),
    height: Math.round(Math.min(max.height, Math.max(VIEWER_MIN.height, size.height * k))),
  };
}

// session memory of each viewer slot's box (per session, per Mike)
export const VIEWER_SESSION_KEY = "vt-camera-viewer-v1";
export function loadViewerBox(slot: number): Box | null {
  try {
    const all = JSON.parse(window.sessionStorage.getItem(VIEWER_SESSION_KEY) || "{}") as Record<string, Box>;
    const b = all[String(slot)];
    return b && [b.left, b.top, b.width, b.height].every(Number.isFinite) ? b : null;
  } catch { return null; }
}
/** false when session storage is unavailable (private mode: no memory). */
export function saveViewerBox(slot: number, b: Box): boolean {
  try {
    const all = JSON.parse(window.sessionStorage.getItem(VIEWER_SESSION_KEY) || "{}") as Record<string, Box>;
    all[String(slot)] = b;
    window.sessionStorage.setItem(VIEWER_SESSION_KEY, JSON.stringify(all));
    return true;
  } catch { return false; }
}

// ── open-viewer store (the layer opens, the viewer host renders) ──────

let openIds: string[] = [];
const camById = new Map<string, Camera>();
const listeners = new Set<() => void>();
const emit = () => { for (const f of listeners) f(); };

export function rememberCameras(cams: readonly Camera[]): void { for (const c of cams) camById.set(c.id, c); }
export function cameraById(id: string): Camera | undefined { return camById.get(id); }
export function allCameras(): Camera[] { return Array.from(camById.values()); }
export function openCameraViewer(id: string): void { openIds = openViewerList(openIds, id, viewerCap(typeof window === "undefined" ? 1440 : window.innerWidth)); emit(); }
export function closeCameraViewer(id: string): void { openIds = openIds.filter((x) => x !== id); emit(); }
export function closeAllCameraViewers(): void { if (openIds.length) { openIds = []; emit(); } }
export function openCameraViewers(): readonly string[] { return openIds; }
export function subscribeCameraViewers(fn: () => void): () => void { listeners.add(fn); return () => { listeners.delete(fn); }; }
