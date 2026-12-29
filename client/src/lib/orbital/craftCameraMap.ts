// The satellite camera's two contacts with the world: MapLibre (one writer)
// and the pointer (one reader). The thinking is in craftCamera.ts.

import { DELTA_MODE, centroid, pinchToLogDelta, spread, wheelToLogDelta } from "../../render/zoomInput";
import { RIG_DRAG_ROTATE_DEG_PX, RIG_DRAG_TILT_DEG_PX } from "../cameraRig";
import type { CraftCamera, CraftFrame, View } from "./craftCamera";
import type { MapPose } from "./craftPose";
import { installGlobeCenterElevation, setGlobeCenterElevationActive } from "./globeCenterElevation";

interface Tr {
  width: number; height: number; fov: number; elevation: number; zoom: number; bearing: number; pitch: number;
  center: { lng: number; lat: number };
  setCenter(c: unknown): void; setZoom(z: number): void; setBearing(b: number): void; setPitch(p: number): void;
  roll?: number;
  setRoll?(r: number): void;
  setElevation(m: number): void; setFov(f: number): void;
  padding?: { top: number; bottom: number; left: number; right: number };
  setPadding(p: { top: number; bottom: number; left: number; right: number }): void;
  maxPitch?: number;
  setMaxPitch?(p: number): void;
  setConstrainOverride?: (f: ((c: unknown, z: number) => { center: unknown; zoom: number }) | null) => void;
}
interface Toggle { enable(): void; disable(): void; isEnabled(): boolean }
export interface CameraMap {
  transform: Tr;
  getMinZoom(): number;
  getCanvasContainer(): HTMLElement;
  stop(): unknown;
  jumpTo(o: Record<string, unknown>): unknown;
  fire(type: string): unknown;
  setCenterClampedToGround?(on: boolean): void;
  _getTransformForUpdate?(): Tr;
  _applyUpdatedTransform?(t: Tr): void;
  terrain?: unknown;
  transformCameraUpdate?: unknown;
  _requestedCameraState?: unknown;
  style?: { projection?: { _verticalPerspectiveProjection?: { _errorMeasurement?: { _measureWaitFrames?: number } } } };
}

const FREE = (c: unknown, z: number) => ({ center: c, zoom: z });
const nothing = () => {};

/** Every setter on a MapLibre transform rebuilds all of its matrices (flat and globe, about a dozen, with their
 *  inverses). A camera write sets seven things: hold the rebuild back and do it once. An unknown build just does it
 *  seven times. */
export function setOnce(t: object, set: () => void): void {
  const calls = (t as { _helper?: { _callbacks?: { calcMatrices?: () => void } } })._helper?._callbacks;
  const rebuild = calls?.calcMatrices;
  if (!calls || typeof rebuild !== "function") { set(); return; }
  calls.calcMatrices = nothing;
  try { set(); } finally { calls.calcMatrices = rebuild; }
  rebuild();
}

export function readView(map: CameraMap): View {
  const t = map.transform;
  return { widthPx: t.width, heightPx: t.height, fovDeg: t.fov, minZoom: map.getMinZoom() };
}
export function readPose(map: CameraMap): MapPose {
  const t = map.transform, p = t.padding; // a card can hold the middle of the view off the middle of the map
  return {
    lng: t.center.lng, lat: t.center.lat, elevM: 0, zoom: t.zoom, bearing: t.bearing, pitch: t.pitch, roll: t.roll ?? 0,
    shiftX: p ? (p.left - p.right) / 2 : 0, shiftY: p ? (p.top - p.bottom) / 2 : 0,
  };
}

/** How often a moving lock tells the map it has "arrived", so layers that load on moveend keep up with the
 *  ground passing under the craft. Every frame (what jumpTo does) re-armed their debounce forever. */
export const SETTLE_EVERY_MS = 1000;

export class CraftCameraWriter {
  private lastSettle = 0;
  private lastZoom = NaN;
  private held = false;
  private maxPitch: number | null = null;
  private probeEvery: number | null = null;
  /** the map's own jump, from before the host listens for other people's (craftCameraHost.watchFlights) */
  private readonly jump: CameraMap["jumpTo"];
  constructor(private readonly map: CameraMap, private readonly LngLat: new (lng: number, lat: number) => unknown) { this.jump = map.jumpTo; }

  /** can this MapLibre draw a raised centre? (false: the lock stays top-down over the craft) */
  ready(): boolean { try { return installGlobeCenterElevation(this.map.transform); } catch { return false; } }

  hold(nowMs: number): void {
    if (this.held) return;
    this.held = true;
    this.map.stop(); // end any flight in progress, once; never again while held
    this.map.setCenterClampedToGround?.(false);
    // the map's own tilt limit keeps the camera above its centre on the ground; around a craft it may go under
    const t = this.map.transform;
    if (t.setMaxPitch && typeof t.maxPitch === "number") { this.maxPitch = t.maxPitch; t.setMaxPitch(180); }
    this.lastSettle = nowMs;
    this.lastZoom = this.map.transform.zoom;
    this.probe(false);
  }

  /** On the globe MapLibre reads one pixel back from the GPU every ten frames or so, to correct for sloppy trig on
   *  some chips. Each read waits for everything the GPU still has queued: a hitch several times a second. The last
   *  correction is good for a lock's zooms (it is worth about 130 m on the ground at most, under a pixel), so the
   *  reading rests while the lock is on. */
  private probe(on: boolean): void {
    const m = this.map.style?.projection?._verticalPerspectiveProjection?._errorMeasurement;
    if (!m || typeof m._measureWaitFrames !== "number") return;
    if (on) { if (this.probeEvery != null) m._measureWaitFrames = this.probeEvery; this.probeEvery = null; }
    else if (this.probeEvery == null) { this.probeEvery = m._measureWaitFrames; m._measureWaitFrames = Infinity; }
  }

  write(f: CraftFrame, nowMs: number): void {
    const map = this.map;
    setGlobeCenterElevationActive(f.raised);
    const pad = {
      left: Math.max(0, 2 * f.shiftX), right: Math.max(0, -2 * f.shiftX),
      top: Math.max(0, 2 * f.shiftY), bottom: Math.max(0, -2 * f.shiftY),
    };
    const center = new this.LngLat(f.pose.lng, f.pose.lat);
    // MapLibre's own update clones the transform twice to ask "is the camera inside a mountain?" and "does the page
    // object?". From a craft neither can be yes, so the live transform is written directly.
    const own = !f.released && (f.raised || (!map.terrain && !map.transformCameraUpdate));
    const t = own ? map.transform : map._getTransformForUpdate?.();
    if (t && map._applyUpdatedTransform) {
      setOnce(t, () => {
        // The craft's latitude can pass the flat map's 85 degree limit, and its range is held in kilometres, so
        // MapLibre's own centre/zoom limits stand aside while the lock (which has limits of its own) is on.
        t.setConstrainOverride?.(f.released ? null : FREE);
        t.setFov(f.fovDeg);
        t.setPadding(pad);
        t.setCenter(center);
        t.setElevation(f.pose.elevM);
        t.setZoom(f.pose.zoom);
        t.setBearing(f.pose.bearing);
        t.setPitch(f.pose.pitch);
        t.setRoll?.(f.pose.roll ?? 0);
      });
      if (own) delete map._requestedCameraState; // MapLibre's copy of where the camera was asked to be: now it is here
      else map._applyUpdatedTransform(t);
      map.fire("move");
      if (Math.abs(f.pose.zoom - this.lastZoom) > 1e-3) { this.lastZoom = f.pose.zoom; map.fire("zoom"); }
    } else {
      this.jump.call(map, { center, zoom: f.pose.zoom, bearing: f.pose.bearing, pitch: f.pose.pitch, roll: f.pose.roll ?? 0, elevation: f.pose.elevM, padding: pad });
    }
    if (f.released) { this.letGo(); return; }
    if (nowMs - this.lastSettle >= SETTLE_EVERY_MS) { this.lastSettle = nowMs; map.fire("zoomend"); map.fire("moveend"); }
  }

  private letGo(): void {
    this.held = false;
    this.probe(true);
    setGlobeCenterElevationActive(false);
    if (this.maxPitch != null) { this.map.transform.setMaxPitch?.(this.maxPitch); this.maxPitch = null; }
    this.map.setCenterClampedToGround?.(true);
    this.map.fire("zoomend");
    this.map.fire("moveend");
  }
}

// ── the pointer ─────────────────────────────────────────────────────────────

/** Movement (px) before a press is a drag; below it the press stays a click. */
export const DRAG_SLOP_PX = 4;
/** Two fingers must travel this far together before the craft slides, so a pinch does not also nudge it. */
export const PINCH_PAN_SLOP_PX = 18;
/** ...and turn this far before the view turns. */
export const TWIST_SLOP_DEG = 9;
/** a flick keeps turning for this long, ms of its speed */
const FLING_MS = 130;
/** ...at most this fast, px per ms: a hard flick is a nudge, not a spin */
const FLING_MAX_PX_MS = 1;

const NATIVE = ["scrollZoom", "dragPan", "dragRotate", "doubleClickZoom", "touchZoomRotate", "touchPitch"] as const;

interface P { x: number; y: number }

/** What the host hears of single taps: every press (a tap still waiting is not one after all), and every tap that was not the second of two. */
export interface Taps { press(): void; tap(clientX: number, clientY: number): void }
/** two taps this close together, ms, are a double tap */
export const DOUBLE_TAP_MS = 320;
/** a press held longer than this is not a tap, ms */
const LONG_PRESS_MS = 600;

/**
 * Give the craft camera the map's gestures until the returned function is
 * called: MapLibre's own handlers are switched off (they aim at the ground)
 * and put back as they were.
 *   one finger / left drag       turn and tilt around the craft (on board: look)
 *   two fingers / right or shift  slide the craft in the frame; pinch zooms, twist turns
 *   wheel, trackpad pinch         zoom
 *   double click / double tap     back to the middle
 *   one click / tap               told to `taps`: off the craft it lets go
 */
export function bindCraftGestures(map: CameraMap, cam: CraftCamera, nowFn: () => number = () => performance.now(), taps?: Taps): () => void {
  const el = map.getCanvasContainer();
  const handlers = map as unknown as Record<string, Toggle | undefined>;
  const wasOn = NATIVE.filter((n) => handlers[n]?.isEnabled());
  wasOn.forEach((n) => handlers[n]!.disable());
  const touchAction = el.style.touchAction;
  el.style.touchAction = "none"; // MapLibre drops its own touch-action class with its handlers; the browser must not scroll the page instead

  const down = new Map<number, P>();
  let mode: "turn" | "slide" | null = null;
  let start: P | null = null, dragging = false;
  let pair: { d: number; c: P; a: number; twist: number; slide: P; sliding: boolean; turning: boolean } | null = null;
  let vel: P = { x: 0, y: 0 }, velAt = 0;
  let lastTap = 0, lastTapAt: P = { x: 0, y: 0 }, pressedAt = 0;

  const two = (): [P, P] => { const v: P[] = []; down.forEach((p) => v.push(p)); return [v[0], v[1]]; };
  const angle = (a: P, b: P) => (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
  const openPair = () => {
    const [a, b] = two();
    pair = { d: spread(a, b), c: centroid(a, b), a: angle(a, b), twist: 0, slide: { x: 0, y: 0 }, sliding: false, turning: false };
  };

  const onDown = (e: PointerEvent) => {
    if (e.pointerType === "mouse" && e.button !== 0 && e.button !== 2) return;
    down.set(e.pointerId, { x: e.clientX, y: e.clientY });
    taps?.press();
    if (down.size === 1) {
      pressedAt = nowFn();
      mode = e.pointerType === "mouse" && (e.button === 2 || e.shiftKey || e.ctrlKey) ? "slide" : "turn";
      start = { x: e.clientX, y: e.clientY }; dragging = false; vel = { x: 0, y: 0 }; velAt = nowFn();
    } else if (down.size === 2) { openPair(); dragging = true; cam.grip(true); } else pair = null;
  };
  const onMove = (e: PointerEvent) => {
    const p = down.get(e.pointerId);
    if (!p) return;
    const q = { x: e.clientX, y: e.clientY };
    if (down.size === 1) {
      if (!dragging) {
        const far = start ? Math.hypot(q.x - start.x, q.y - start.y) : 0;
        if (!start || far <= DRAG_SLOP_PX) return;
        dragging = true;
        cam.grip(true);
        // the slop itself is not travel (the view must not jump by it); the rest of a quick first move is
        p.x = start.x + ((q.x - start.x) * DRAG_SLOP_PX) / far; p.y = start.y + ((q.y - start.y) * DRAG_SLOP_PX) / far;
        try { el.setPointerCapture?.(e.pointerId); } catch (err) { console.debug("[sat camera] pointer gone before capture", err); }
      }
      down.set(e.pointerId, q);
      const dx = q.x - p.x, dy = q.y - p.y;
      if (mode === "slide") { cam.panBy(dx, dy); return; }
      cam.drag(dx, dy, RIG_DRAG_ROTATE_DEG_PX, RIG_DRAG_TILT_DEG_PX);
      const t = nowFn(), dt = Math.max(1, t - velAt), k = Math.min(1, dt / 40);
      vel = { x: vel.x + (dx / dt - vel.x) * k, y: vel.y + (dy / dt - vel.y) * k }; velAt = t;
      return;
    }
    down.set(e.pointerId, q);
    if (down.size !== 2 || !pair) return;
    const [a, b] = two();
    const d = spread(a, b), c = centroid(a, b), g = angle(a, b);
    if (pair.d > 0 && d > 0) cam.zoomBy(pinchToLogDelta(d / pair.d));
    const turn = ((g - pair.a + 540) % 360) - 180;
    pair.twist += turn;
    if (!pair.turning && Math.abs(pair.twist) > TWIST_SLOP_DEG) pair.turning = true;
    else if (pair.turning) cam.twistBy(-turn);
    pair.slide = { x: pair.slide.x + c.x - pair.c.x, y: pair.slide.y + c.y - pair.c.y };
    if (!pair.sliding && Math.hypot(pair.slide.x, pair.slide.y) > PINCH_PAN_SLOP_PX) pair.sliding = true;
    else if (pair.sliding) cam.panBy(c.x - pair.c.x, c.y - pair.c.y);
    pair.d = d; pair.c = c; pair.a = g;
  };
  const onUp = (e: PointerEvent) => {
    if (!down.delete(e.pointerId)) return;
    if (down.size === 2) { openPair(); return; }
    pair = null;
    if (down.size === 1) { // one finger left on the glass keeps turning from where it is
      mode = "turn"; dragging = true; vel = { x: 0, y: 0 }; velAt = nowFn();
      return;
    }
    cam.grip(false);
    if (dragging) {
      if (mode === "turn" && e.type === "pointerup" && nowFn() - velAt < 60) {
        const k = FLING_MS * Math.min(1, FLING_MAX_PX_MS / Math.max(1e-6, Math.hypot(vel.x, vel.y)));
        cam.drag(vel.x * k, vel.y * k, RIG_DRAG_ROTATE_DEG_PX, RIG_DRAG_TILT_DEG_PX);
      }
    } else if (e.type === "pointerup" && e.button === 0) {
      const t = nowFn();
      if (t - lastTap < DOUBLE_TAP_MS && Math.hypot(e.clientX - lastTapAt.x, e.clientY - lastTapAt.y) < 30) { cam.centre(); lastTap = 0; }
      else {
        lastTap = t; lastTapAt = { x: e.clientX, y: e.clientY };
        if (t - pressedAt < LONG_PRESS_MS) taps?.tap(e.clientX, e.clientY);
      }
    }
    dragging = false; start = null; mode = null;
  };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    // a trackpad pinch arrives as ctrl + small deltas; a wheel notch as 100-ish
    const k = e.ctrlKey && e.deltaMode === DELTA_MODE.PIXEL && Math.abs(e.deltaY) < 50 ? 5 : 1;
    cam.zoomBy(wheelToLogDelta(e.deltaY * k, e.deltaMode, el.clientHeight || map.transform.height));
  };
  const onMenu = (e: Event) => e.preventDefault(); // right-drag slides

  el.addEventListener("pointerdown", onDown);
  // moves and releases are followed on the window, as MapLibre does: a drag that slides over a panel is still the same drag
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);
  el.addEventListener("wheel", onWheel, { passive: false });
  el.addEventListener("contextmenu", onMenu);
  return () => {
    cam.grip(false);
    el.removeEventListener("pointerdown", onDown);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    el.removeEventListener("wheel", onWheel);
    el.removeEventListener("contextmenu", onMenu);
    el.style.touchAction = touchAction;
    wasOn.forEach((n) => { try { handlers[n]!.enable(); } catch (e) { console.debug(`[sat camera] ${n} not restored`, e); } });
  };
}

type Edges = { left: number; top: number; right: number; bottom: number };
/**
 * How much of the map the panels cover, from their boxes: a wide one takes the top or bottom, a tall one a side.
 * `loose` ones (the legend) count only when they lie over the middle that leaves, and then push it off by the
 * shortest way: up, down or to a side.
 */
export function insetsFrom(map: Edges, boxes: Edges[], loose: Edges[] = []): Edges {
  const w = map.right - map.left, h = map.bottom - map.top;
  const out = { left: 0, top: 0, right: 0, bottom: 0 };
  for (const b of boxes) {
    const l = Math.max(b.left, map.left), r = Math.min(b.right, map.right), t = Math.max(b.top, map.top), m = Math.min(b.bottom, map.bottom);
    if (r - l < 2 || m - t < 2) continue;
    if (r - l > 0.7 * w) { // a sheet or a bar
      if ((t + m) / 2 > (map.top + map.bottom) / 2) out.bottom = Math.max(out.bottom, map.bottom - t);
      else out.top = Math.max(out.top, m - map.top);
    } else if (m - t > 0.35 * h) { // a side card
      if ((l + r) / 2 > (map.left + map.right) / 2) { if (map.right - r < 0.2 * w) out.right = Math.max(out.right, map.right - l); }
      else if (l - map.left < 0.2 * w) out.left = Math.max(out.left, r - map.left);
    }
  }
  const GAP = 40; // px of clear map wanted around the craft
  for (const b of loose) {
    const x = (map.left + out.left + map.right - out.right) / 2, y = (map.top + out.top + map.bottom - out.bottom) / 2;
    if (b.right - b.left < 2 || b.bottom - b.top < 2 || b.left > x + GAP || b.right < x - GAP || b.top > y + GAP || b.bottom < y - GAP) continue;
    const ways = [
      { ...out, bottom: map.bottom - b.top }, { ...out, top: b.bottom - map.top }, { ...out, right: map.right - b.left }, { ...out, left: b.right - map.left },
    ].filter((o) => w - o.left - o.right > 0.4 * w && h - o.top - o.bottom > 0.4 * h);
    const moved = (o: Edges) => Math.abs(o.left - out.left - o.right + out.right) + Math.abs(o.top - out.top - o.bottom + out.bottom);
    ways.sort((p, q) => moved(p) - moved(q));
    if (ways[0]) Object.assign(out, ways[0]);
  }
  return out;
}
