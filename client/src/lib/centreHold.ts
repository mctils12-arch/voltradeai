// CENTERED, NOT LOCKED (owner 2026-12-27: "when you click on an object it sends
// you to it but does not lock you to it but if you zoom out your still centered
// on it").
//
// After a click the object is the camera's center, softly:
//   - zoom (wheel, pinch, buttons), rotate and tilt keep it in the center;
//   - the first real drag, a pan key or pan button, a double-click somewhere
//     else, or anything else that takes the camera away lets go of it at once,
//     and nothing pulls the view back;
//   - a plane moves, so the camera rides along with it until that first drag
//     (the page's camera rig does the riding, components/MapNavCluster.tsx).
//     The card's Follow button is the lock for those who want one.
//
// Over a plane the target is the ground point BEHIND it (lib/planeCamera.ts
// groundBehind), which is where the camera's center is, not its shadow.
//
// A pinch also pans, and the wheel zooms about the cursor. MapLibre's
// transformCameraUpdate lets the center be decided per camera update without
// ending the gesture (jumpTo ends it), so it is set for as long as such a
// gesture runs on a held object, and removed with it. Nothing here runs
// while the hand is off the map.

export interface HoldTarget { lng: number; lat: number; elevM?: number | null }
interface LngLatLike { lng: number; lat: number }
interface Pt { x: number; y: number }

/** the slice of the MapLibre map used here (a fake one drives the unit test) */
export interface HoldMap {
  getCanvasContainer(): HTMLElement;
  getCenter(): LngLatLike;
  project(p: [number, number]): Pt;
  isEasing?(): boolean;
  on(type: "moveend", fn: () => void): unknown;
  off(type: "moveend", fn: () => void): unknown;
  transformCameraUpdate?: ((tr: unknown) => object) | null;
}

/** a drag this long is a drag, not an unsteady click */
export const RELEASE_DRAG_PX = 8;
/** an object this far from the center when the camera comes to rest is not centered any more */
export const OFF_CENTER_PX = 48;
/** a card's object is shown from at least this near (a point; lines and areas keep the zoom) */
export const POINT_ZOOM = 8;

/** a one-pointer press that pans the map (not a rotate, not a second finger) */
export function isPanPress(e: Pick<PointerEvent, "pointerType" | "button" | "ctrlKey" | "metaKey" | "shiftKey">, pointers: number): boolean {
  if (pointers !== 1) return false;
  if (e.pointerType !== "mouse") return true;
  return e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey;
}

/** The center for this camera update: the object, or part of the way to it
 *  while it is still far off (a wheel turned before the flight there ended). */
export function holdCenter(cur: LngLatLike, t: HoldTarget, offPx: number): LngLatLike {
  if (offPx <= OFF_CENTER_PX) return { lng: t.lng, lat: t.lat };
  const d = (((t.lng - cur.lng) % 360) + 540) % 360 - 180; // the short way round
  return { lng: cur.lng + d * 0.25, lat: cur.lat + (t.lat - cur.lat) * 0.25 };
}

export interface CentreHoldOptions {
  /** where the held object is now; null = nothing is held */
  target: () => HoldTarget | null;
  /** the camera rig rides a moving object and zooms the wheel itself */
  riding: () => boolean;
  /** the Follow button's lock: a drag does not end it here */
  locked: () => boolean;
  release: () => void;
}

export interface CentreHold {
  /** the camera rig must not write now: the hand, or a flight, has the camera */
  busy: () => boolean;
  detach: () => void;
}

export function attachCentreHold(map: HoldMap, o: CentreHoldOptions): CentreHold {
  const el = map.getCanvasContainer();
  const down = new Map<number, { x: number; y: number }>();
  let pan: { id: number; x: number; y: number } | null = null;
  let armed = false;
  let flew = false; // some flight had the camera while the rig rides

  const offCenter = (t: HoldTarget): number => {
    // ground to ground: over a plane the camera's own center is up at its height
    const at = map.getCenter();
    const p = map.project([t.lng, t.lat]), c = map.project([at.lng, at.lat]);
    return Math.hypot(p.x - c.x, p.y - c.y);
  };
  const arm = () => {
    if (armed || !o.target()) return;
    armed = true;
    map.transformCameraUpdate = () => {
      const t = o.target();
      if (!t) return {};
      const center = map.getCenter();
      Object.assign(center, holdCenter(center, t, offCenter(t)));
      return t.elevM != null ? { center, elevation: t.elevM } : { center };
    };
  };
  const disarm = () => { if (armed) { armed = false; map.transformCameraUpdate = null; } };

  const onDown = (e: PointerEvent) => {
    if (e.isPrimary) down.clear(); // the first finger down: whatever was still listed is long gone
    down.set(e.pointerId, { x: e.clientX, y: e.clientY });
    pan = isPanPress(e, down.size) ? { id: e.pointerId, x: e.clientX, y: e.clientY } : null;
    if (down.size > 1 && !o.riding()) arm(); // over a plane the rig reads the two fingers (lib/twoFinger.ts)
  };
  const onMove = (e: PointerEvent) => {
    if (!pan || e.pointerId !== pan.id || o.locked()) return;
    if (Math.hypot(e.clientX - pan.x, e.clientY - pan.y) <= RELEASE_DRAG_PX) return;
    pan = null;
    if (o.target()) { disarm(); o.release(); }
  };
  const onUp = (e: PointerEvent) => { down.delete(e.pointerId); if (pan?.id === e.pointerId) pan = null; };
  const onWheel = () => { if (!o.riding()) arm(); };
  const onDbl = () => { if (!o.locked() && o.target()) { disarm(); o.release(); } };
  const onRest = () => {
    if (down.size > 1) return;
    const was = armed;
    disarm();
    if (was || down.size || o.locked()) return;
    const t = o.target();
    if (!t || map.isEasing?.()) return;
    // a riding rig is always a little behind its plane: only a flight that went elsewhere counts
    if (o.riding() && !flew) return;
    flew = false;
    if (offCenter(t) > OFF_CENTER_PX) o.release();
  };

  const cap = { capture: true, passive: true } as const;
  el.addEventListener("pointerdown", onDown, cap);
  el.addEventListener("wheel", onWheel, cap);
  el.addEventListener("dblclick", onDbl, cap);
  // a drag is followed on the window, as MapLibre follows its own
  window.addEventListener("pointermove", onMove, cap);
  window.addEventListener("pointerup", onUp, cap);
  window.addEventListener("pointercancel", onUp, cap);
  map.on("moveend", onRest);
  return {
    busy: () => {
      const flight = !o.locked() && !!map.isEasing?.() && !!o.target();
      if (flight && !armed) flew = true;
      return armed || flight || (down.size > 0 && !o.locked() && !(o.riding() && down.size > 1));
    },
    detach: () => {
      el.removeEventListener("pointerdown", onDown, cap);
      el.removeEventListener("wheel", onWheel, cap);
      el.removeEventListener("dblclick", onDbl, cap);
      window.removeEventListener("pointermove", onMove, cap);
      window.removeEventListener("pointerup", onUp, cap);
      window.removeEventListener("pointercancel", onUp, cap);
      map.off("moveend", onRest);
      disarm();
    },
  };
}

/** Hand a camera that was centered on something in the air back to the ground
 *  without moving the picture: the same view, described by the ground it looks at. */
export function groundCamera(map: unknown): void {
  const m = map as {
    terrain?: unknown; _elevationFreeze?: boolean;
    transform?: { recalculateZoomAndCenter?: (terrain?: unknown) => void };
    setCenterClampedToGround?: (v: boolean) => void;
  };
  // mid-drag over terrain MapLibre keeps the height itself and settles it when the drag ends
  if (!(m.terrain && m._elevationFreeze)) m.transform?.recalculateZoomAndCenter?.(m.terrain);
  m.setCenterClampedToGround?.(true);
}

/** Wheel and pinch zoom about the center of the view while an object is held
 *  there, about the cursor or the fingers otherwise. A gesture the page has
 *  switched off (the space view) stays off. */
export function zoomAboutCenter(map: unknown, on: boolean): void {
  type Handler = { isEnabled?(): boolean; enable(o?: { around: "center" }): void; disable(): void };
  const m = map as { scrollZoom?: Handler; touchZoomRotate?: Handler };
  for (const h of [m.scrollZoom, m.touchZoomRotate]) {
    if (!h?.isEnabled?.()) continue;
    h.disable(); // enable() on an enabled handler keeps its old setting
    h.enable(on ? { around: "center" } : undefined);
  }
}
