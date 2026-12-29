// MAP NAVIGATION CLUSTER — the handoff-approved button-driven camera
// (design_handoff_flight_track_3d, installed 2026-07-20). Fixed to the
// right edge of every 3D map view: compass dial (drag = rotate 360°,
// click = animate to north), rotate/tilt/zoom hold-buttons, pan D-pad,
// RESET VIEW — so the map can be moved 360° without mouse-dragging.
//
// The camera is the damped orbit rig from lib/cameraRig.ts: every channel
// {bearing, pitch, zoom, center} carries a goal; one rAF loop steps the
// values toward the goals (k = 1 − e^(−7·dt)) and drives map.jumpTo. The
// loop runs ONLY while something is moving (holds, keys, unsettled goals,
// follow) — an idle cluster costs zero frames (perf-gate requirement).
//
// ARBITRATION with the map's other camera writers (satellite follow's
// per-frame jumpTo, the space frame, MapLibre's own touch gestures and
// inertia): the rig is PASSIVE unless it has active input or unsettled
// goals — while passive it re-seeds cur+goal from the live camera on every
// loop start, so it never fights an external move.
//
// MOUSE SCHEME IS PLANE-VIEW ONLY (human 2026-07-20: "i still want to be
// able to move around the map with mouse controls"): the base map keeps
// MapLibre's NATIVE mouse gestures — left-drag pans, wheel zooms,
// right-drag rotates — exactly as before the handoff. Only while the
// caller sets dragScheme (an open flight card) are mouse gestures
// intercepted at capture BEFORE MapLibre's handlers (the zoom-seam
// precedent in datamap): left-drag rotates/orbits, right/shift-drag pans,
// wheel zooms exponentially, double-click recenters — the exact prototype
// scheme, in the context it was designed for. TOUCH pointers always pass
// through untouched (phones keep standard one-finger pan / pinch).
//
// Keyboard (prototype-exact): Q/E rotate, R/F tilt, arrows pan, +/− zoom.
// Space is owned by the flight profile panel (play/pause), not here.
//
// EMPIRICAL SIGN NOTE (probe vs the approved prototype, 2026-07-20): the
// prototype's N/S pan buttons moved opposite their own "Pan forward"
// tooltip and the handoff README ("up = away from camera") while E/W
// matched — a prototype sign slip. This implements the documented intent:
// ↑ pans away from the camera. All other signs (dial, drag, tilt, zoom,
// rotate) were probe-verified and match the prototype exactly.

import { useEffect, useMemo, useRef, useState } from "react";
import type maplibregl from "maplibre-gl";
import { PanelGrip } from "@/components/PanelGrip";
import { groundCamera } from "@/lib/centreHold";
import { stepPad, type Pad } from "@/lib/cardSheet";
import { applyPanelPos, applyPanelScale, clampScale, clearPanelPos, getPanelPrefs, panelDragProps, savePanelPrefs, stepPanelScale } from "@/lib/panelLayout";
import { isOverloaded } from "@/lib/deviceTier";
import { camMetersAtZoom, closestPlaneZoom, CLOSEST_LENGTH_M, glideEase, globenessOf, zoomAtLength, planeCamera, planeZoomFromMap, engageLock, rideZoom, centreHeight, groundShare, holdGround, type CraftCam, stepLock, type FollowLock, type HeldGlide } from "@/lib/planeCamera";
import { freeShortSide } from "@/lib/models/craftField";
import { imageryZoomStop } from "@/render/imageryZoomLimit";
import { TwoFingerGesture } from "@/lib/twoFinger";
import { VIEW_SWITCH_OPTIONS, viewSwitchView, type ViewSwitchState } from "@/lib/viewSwitch";
import {
  RIG_DAMPING_PER_S,
  RIG_DRAG_ROTATE_DEG_PX,
  RIG_DRAG_TILT_DEG_PX,
  RIG_PITCH_MAX,
  RIG_PITCH_MIN,
  RIG_ROTATE_DEG_S,
  RIG_TILT_DEG_S,
  RIG_WHEEL_ZOOM_PER_DY,
  RIG_TAP_ZOOM_LEVELS,
  RIG_ZOOM_LEVELS_S,
  bearingDeltaToNorth,
  clampLat,
  clampPitch,
  dialBearing,
  makeHoldRegistry,
  panDelta,
  stepRig,
  zoomGoalStep,
  FOLLOW_MAP_MAX_ZOOM,
  RIG_BUTTON_MAX_ZOOM,
  type Rig,
} from "@/lib/cameraRig";
import { heldKeyId, isShortcut, mapTakesKey, zoomKeySign } from "@/lib/mapKeys";
import type { CraftCamera } from "@/lib/orbital/craftCamera";

export /** each 160ms space-hold repeat applies this fraction of one zoom level:
 *  0.42 x (1000/160) ≈ 2.6 levels/s — the moon.html hold rate, here eased by
 *  the space frame's zoom glide into one continuous flight. */
const SPACE_HOLD_TICK_SCALE = 0.42;

/** what a click with no pointer and no key behind it (a screen reader) does on a hold button: this long a hold */
const TAP_HOLD_S = 0.15;

/** Enter and Space on a hold button: down starts it, up (or leaving the button) ends it. A button that only listens to
 *  the pointer does nothing for a keyboard. */
const pressProps = (down: () => void, up: () => void, click: () => void) => ({
  onKeyDown: (e: React.KeyboardEvent) => {
    if ((e.key !== "Enter" && e.key !== " ") || isShortcut(e)) return;
    e.preventDefault();
    e.stopPropagation(); // Space also plays the flight profile
    if (!e.repeat) down();
  },
  onKeyUp: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); up(); } },
  onBlur: up,
  onClick: (e: React.MouseEvent) => { if (e.detail === 0) click(); },
});

interface MapNavClusterProps {
  map: maplibregl.Map | null;
  /** true once the map fired ready (the cluster stays inert before). */
  mapReady: boolean;
  /** the space frame owns the camera — cluster hides & rig stays passive. */
  suspended?: boolean;
  /** zoom-out pressed at the map's zoom floor — the continuous-zoom seam
   *  (space-frame entry). Return true when the seam consumed the step. */
  onZoomOutAtFloor?: () => boolean;
  /** any user pan/recenter — the flight Follow toggle auto-disables. */
  onUserPan?: () => void;
  /** per-frame follow target or null — the Follow-aircraft camera lock:
   *  the rig's center goal tracks it while set; heading/tilt/zoom stay
   *  free (handoff flight-card spec). elevM (optional) is the craft's
   *  DISPLAY altitude: the view axis passes through the craft at that height
   *  (lib/planeCamera), so the plane sits mid-window instead of its ground
   *  shadow, on the globe too. replay = a recorded position (a long jump
   *  glides; a live one is taken at once). */
  followTarget?: () => { lng: number; lat: number; elevM?: number | null; /** the ground under it as it is drawn */ groundM?: number | null; replay?: boolean; /** how long the craft is: zooming in stops at it */ lengthM?: number | null } | null;
  /** true while a follow is engaged — WAKES the rig (a follow that starts
   *  while the rig sleeps otherwise never recenters until the next user
   *  input; the 300ms fallback tick lurched instead — the 2026-07-21
   *  'moving all over the place' video). */
  followActive?: boolean;
  /** the satellite camera while a satellite lock is on, else null. It owns the
   *  view then: every button, key and the dial move IT, and the rig writes
   *  nothing (two writers on one camera is what broke the lock before). */
  craftCamera?: () => CraftCamera | null;
  /** true while the hand (a drag on a centered plane, two fingers) or a
   *  flight has the camera: the rig stands still, since its jumpTo would end
   *  the gesture, and glides back to its target after (lib/centreHold.ts).
   *  "slide": the page only moves the middle of the view for a moment, and a view on its way goes on after it. */
  yieldRig?: () => boolean | "slide";
  /** what the panels cover: the held craft stands in the middle of the rest, however its flight there ended */
  viewPad?: () => Pad;
  /** a glide the held craft's camera is on (Inspect); the rig sets it to null when it is over, or when a hand takes the
   *  zoom or the tilt */
  heldGlide?: { current: HeldGlide | null };
  /** the camera has just been aimed at this followTarget: whatever draws the craft puts it exactly there, in the same
   *  step (lib/air/planeTag). `craftZoom`: how close it is to the craft, as a zoom */
  onFollowFrame?: (at: { lng: number; lat: number; elevM?: number | null; replay?: boolean }, craftZoom: number) => void;
  /** double-click recenter fires this with the clicked point. */
  onRecenter?: (lngLat: { lng: number; lat: number }) => void;
  /** true = the prototype ORBIT mouse scheme owns the canvas (left-drag
   *  rotate, right-drag pan, wheel rig-zoom) — the flight view. false
   *  (default) = MapLibre's native gestures untouched: left-drag PANS,
   *  the standard map feel (human directive 2026-07-20). */
  dragScheme?: boolean;
  /** suspended (space-frame) mode: the rig is inert but zoom buttons stay —
   *  each press forwards one seam step to the space camera (out = true). */
  /** space-mode zoom. `scale` is the fraction of one zoom level (x2) this
   *  call should apply: 1 for a discrete press, SPACE_HOLD_TICK_SCALE for
   *  each 160ms hold repeat — so holding is a continuous ~2.6 levels/s glide
   *  instead of x2 teleports (2026-07-31 "laggy...not smooth"). */
  onSuspendedZoom?: (out: boolean, scale?: number) => void;
  /** suspended mode FLY HOME — a continuous flight back through the seam
   *  (the space frame's Escape behavior, given a button so the controls
   *  never "go away when you zoom out" — live report 2026-07-20). */
  onSuspendedReset?: () => void;
  /** the 2D / 3D view switch (lib/viewSwitch; owner's layout 2026-12-16: the
   *  switch is "folded into" the navigation cluster). Given by a page whose
   *  map has the two projections; left out, nothing is drawn and no slot is
   *  kept for it. */
  viewSwitch?: ViewSwitchState & { onToggle: () => void };
}

type HoldFn = (dt: number) => void;

/** arrow buttons and keys while a satellite is locked: px of slide per second */
const CRAFT_PAN_PX_S = 420;

/** RESET VIEW home — the /data map's initial camera (datamap map init). */
export const NAV_HOME = { lng: -96.77, lat: 37.5, zoom: 3.6, bearing: 0, pitch: 0 };

export default function MapNavCluster({
  map,
  mapReady,
  suspended,
  onZoomOutAtFloor,
  onUserPan,
  followTarget,
  followActive = false,
  craftCamera,
  yieldRig,
  viewPad,
  heldGlide,
  onFollowFrame,
  onRecenter,
  onSuspendedZoom,
  onSuspendedReset,
  dragScheme = false,
  viewSwitch: viewSwitchState,
}: MapNavClusterProps) {
  // out in space the globe is drawn whatever is saved, and it cannot be switched there
  const viewSwitch = viewSwitchState && { ...viewSwitchState, inSpace: !!suspended };
  const ringRef = useRef<SVGGElement | null>(null);
  const rigRef = useRef<Rig>({
    cur: { ...NAV_HOME },
    goal: { ...NAV_HOME },
  } as unknown as Rig);
  // held buttons keyed by BUTTON NAME, not closure identity — the page
  // re-renders every data tick, re-creating the handlers; a release that
  // removes by function identity misses after a re-render and the camera
  // spins forever (live latch report 2026-07-20, round 3).
  const heldRef = useRef(makeHoldRegistry());
  // held keys: the key's place on the keyboard -> what it does (lib/mapKeys)
  const keysRef = useRef<Map<string, string>>(new Map());
  const rafRef = useRef<number | null>(null);
  const activeRef = useRef(false);
  const suspendedRef = useRef(!!suspended);
  suspendedRef.current = !!suspended;
  const followRef = useRef<MapNavClusterProps["followTarget"]>(followTarget);
  followRef.current = followTarget;
  const craftRef = useRef(craftCamera);
  craftRef.current = craftCamera;
  const craft = (): CraftCamera | null => craftRef.current?.() ?? null;
  const yieldRef = useRef(yieldRig);
  yieldRef.current = yieldRig;
  const viewPadRef = useRef(viewPad);
  viewPadRef.current = viewPad;
  const aimedRef = useRef(onFollowFrame);
  aimedRef.current = onFollowFrame;
  const followWasRef = useRef(false); // follow engaged last frame — restore ground clamp on release
  // the lock on the followed craft and the last map zoom this rig wrote (a
  // zoom written by anyone else since is taken over as the user's)
  const lockRef = useRef<{ lock: FollowLock; mapZoom: number } | null>(null);
  const groundRef = useRef(0); // the ground's height the held craft's camera counts from (holdGround)
  const dtRef = useRef(0);
  const overloadParityRef = useRef(false); // half-rate camera frames while deviceTier reports overload
  const dragActiveRef = useRef(false); // a mouse orbit/pan drag is in progress — never pace those frames
  // FOLLOW ENGAGE (2026-07-21 video): wake the rig — a follow that starts
  // while the loop sleeps otherwise never recenters (the 300ms fallback
  // tick lurched instead) — and make wheel zoom orbit the CENTER, which
  // the rig pins to the craft, so zooming keeps the plane mid-window.
  useEffect(() => {
    if (!map || !mapReady) return;
    // a satellite lock holds the gestures and the centre: it gives them back itself
    if (!followActive && craft()) { followWasRef.current = false; return; }
    try {
      if (followActive) {
        wakeRef.current?.();
      } else if (followWasRef.current) {
        // the follow is over: the same picture, held to the ground again
        followWasRef.current = false;
        groundCamera(map);
        syncRef.current?.();
      }
    } catch { /* handler unavailable mid-teardown */ }
  }, [followActive, map, mapReady]);
  // phone: NO cluster at all (human 2026-07-20: "mobile does not need the
  // new controls just the north lock … it just too much for mobile") — CSS
  // hides the cluster <640px and shows one compass button instead (and,
  // since 2026-12-16, the 2D / 3D view switch under it: viewSwitchBtn).
  // layout memory (human 2026-07-20): the cluster is draggable by its grip,
  // minimizable to a chip, lockable, and the placement/state is remembered.
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [navLocked, setNavLocked] = useState<boolean>(() => !!getPanelPrefs("nav-cluster").locked);
  const navLockedRef = useRef(navLocked);
  navLockedRef.current = navLocked;
  const [navMin, setNavMin] = useState<boolean>(() => !!getPanelPrefs("nav-cluster").min);
  const navDrag = useMemo(
    () => panelDragProps("nav-cluster", () => rootRef.current, () => navLockedRef.current,
      { defaultOrigin: "center right" }),
    [],
  );
  const toggleNavLock = () =>
    setNavLocked((v) => { const n = !v; savePanelPrefs("nav-cluster", { locked: n }); return n; });
  const setNavMinimized = (v: boolean) => { setNavMin(v); savePanelPrefs("nav-cluster", { min: v }); };
  const minChipActive = navMin;
  // panel SCALE (human 2026-07-20: "ability to scale them up or down to fit
  // your screen") — ± buttons in the grip step a remembered CSS transform;
  // the right-anchored cluster grows from its right edge into the map.
  const [navScale, setNavScale] = useState<number>(() => clampScale(getPanelPrefs("nav-cluster").scale));
  const bumpNavScale = (dir: number) => setNavScale(stepPanelScale("nav-cluster", dir));
  // re-apply the remembered spot + scale whenever the rendered variant swaps
  // (the suspended stack, the mini chip and the full cluster are separate nodes)
  useEffect(() => {
    const el = rootRef.current;
    if (el && !applyPanelPos(el, "nav-cluster")) clearPanelPos(el);
    applyPanelScale(el, "nav-cluster", "center right");
  }, [suspended, minChipActive, mapReady, navScale]);

  // compass ring rotation follows the LIVE camera (also when other systems
  // move it): cheap DOM write on the map's own move events. The phone
  // compass button's needle rides the same paint.
  const fabRingRef = useRef<SVGGElement | null>(null);
  useEffect(() => {
    if (!map || !mapReady) return;
    const paint = () => {
      const b = -map.getBearing();
      ringRef.current?.setAttribute("transform", `rotate(${b} 46 46)`);
      fabRingRef.current?.setAttribute("transform", `rotate(${b} 12 12)`);
    };
    paint();
    map.on("move", paint);
    return () => { try { map.off("move", paint); } catch {} };
  }, [map, mapReady]);

  // NORTH LOCK (human 2026-07-20): the phone's single control. Tap = face
  // north; when already squared on a 90° step, each tap turns one quarter
  // further — 0 → 90 → 180 → 270 → 0, always the short way. Runs through
  // the RIG (damped goal), never map.easeTo: while a flight follow owns
  // the center, an ease would fight the follow recenter — rig goals
  // compose (bearing turns while the center stays locked on the plane).
  const tapNorthCycle = () => {
    if (!map) return;
    try {
      const raw = ((map.getBearing() % 360) + 360) % 360;
      const nearest = Math.round(raw / 90) * 90;
      const onStep = Math.abs(raw - nearest) < 2;
      const target = onStep ? (nearest + 90) % 360 : 0;
      const c = craft();
      if (c) { c.faceBearing(target); return; }
      wake(); // re-seeds goals from the live camera when passive
      const r = rig();
      const delta = (((target - r.goal.bearing) % 360) + 540) % 360 - 180;
      r.goal.bearing += delta;
    } catch {}
  };

  // ── the rig loop ──────────────────────────────────────────────────────
  useEffect(() => {
    if (!map || !mapReady) return;
    const rig = rigRef.current;

    let projection: { type: unknown; at: (z: number) => number } | null = null;
    /** how much of a globe the map is at a zoom: the follow camera has to know (lib/planeCamera) */
    const globeness = (): ((z: number) => number) => {
      const type = (map.getProjection?.() as { type?: unknown } | undefined)?.type;
      if (projection?.type !== type || !projection) projection = { type, at: globenessOf(type) };
      return projection.at;
    };

    /** The followed craft's camera for this frame. The rig's zoom means
     *  "distance to the craft" while a follow is on; rig.lng/lat are the
     *  craft's. Engaging, or a jump in a replay, leaves an offset that
     *  closes; otherwise the camera moves with the craft exactly. */
    const followCamera = (ft: { lng: number; lat: number; elevM?: number | null; groundM?: number | null; replay?: boolean }): CraftCam => {
      const alt = ft.elevM ?? 0;
      const camPx = (map as any).transform?.cameraToCenterDistance || 1.5 * viewportH();
      const at = () => planeCamera({ lng: ft.lng, lat: ft.lat, altM: alt, bearing: rig.cur.bearing, pitch: rig.cur.pitch, craftZoom: rig.cur.zoom, camPx, globeAt: globeness(), groundM: groundRef.current });
      groundRef.current = holdGround(groundRef.current, ft.groundM, camMetersAtZoom(lockRef.current ? rig.cur.zoom : map.getZoom(), ft.lat, camPx));
      let f = lockRef.current;
      if (!f) {
        const c = map.getCenter(), mapZoom = map.getZoom(), elevM = centreHeight(map as any);
        rig.cur.zoom = rig.goal.zoom = planeZoomFromMap(mapZoom, ft.lat, alt - elevM, rig.cur.pitch, camPx);
        f = lockRef.current = { lock: engageLock({ lng: c.lng, lat: c.lat, zoom: mapZoom, elevM }, at(), ft), mapZoom };
      }
      // a quarter of the view is the longest replay step taken without a glide
      const maxJump = ft.replay ? camMetersAtZoom(rig.cur.zoom, ft.lat, camPx) / 6 / 111_320 : null;
      stepLock(f.lock, ft, dtRef.current, maxJump);
      // a plane that comes down to land under a close camera: it backs off, to where the map still has a picture
      rig.goal.zoom = Math.min(rig.goal.zoom, closest(ft, FOLLOW_MAP_MAX_ZOOM));
      const want = at();
      const zoom = rideZoom(map.getZoom(), Math.min(map.getMaxZoom(), Math.max(map.getMinZoom(), want.zoom + f.lock.dZoom)));
      f.mapZoom = zoom;
      return { lng: want.lng + f.lock.dLng, lat: clampLat(want.lat + f.lock.dLat), zoom, elevM: want.elevM + f.lock.dElev };
    };

    /** the rig's numbers are the map's again. A lock measures from the craft, so it cannot outlive this: one kept
     *  from the last follow made the next begin with a jump, half a zoom level out */
    const syncFromMap = () => {
      lockRef.current = null;
      const c = map.getCenter();
      const v = { bearing: map.getBearing(), pitch: map.getPitch(), zoom: map.getZoom(), lng: c.lng, lat: c.lat };
      rig.cur = { ...v };
      rig.goal = { ...v };
    };

    let last = performance.now();
    const frame = (now: number) => {
      rafRef.current = null;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      dtRef.current = dt;
      if (suspendedRef.current) { activeRef.current = false; lockRef.current = null; return; }
      if (craft()) { // held buttons and keys turn the satellite camera; its own frame draws it
        syncFromMap(); // a plane follow left behind starts again from the view it is given
        heldRef.current.tick(dt);
        keysRef.current.forEach((k) => keyFns[k]?.(dt));
        if (heldRef.current.size() > 0 || keysRef.current.size > 0) rafRef.current = requestAnimationFrame(frame);
        else activeRef.current = false;
        return;
      }
      const yields = !heldRef.current.size() && !keysRef.current.size && yieldRef.current?.();
      if (yields) {
        // on from the view the hand or the flight leaves. The page's own quarter-second slide (a card or the Legend changed
        // size) only holds up a view the buttons are on the way to: Reset view stopped halfway home, at zoom 8.5
        const to = yields === "slide" && !followRef.current?.() && (["bearing", "pitch", "zoom", "lng", "lat"] as const).some((k) => rig.cur[k] !== rig.goal[k]) ? { ...rig.goal } : null;
        syncFromMap();
        if (to) rig.goal = to;
        if (to || followRef.current?.()) rafRef.current = requestAnimationFrame(frame);
        else activeRef.current = false;
        return;
      }

      // PER-CHANNEL ARBITRATION: a channel the rig is NOT actively moving
      // (cur === goal — snap-settle guarantees exact equality) adopts the
      // live camera every frame, so an external writer (pinch, wheel, a
      // jumpTo, the space seam) is never stomped mid-gesture just because
      // some OTHER channel is still settling (e.g. a north-lock turn).
      try {
        const lc = map.getCenter();
        const live = { bearing: map.getBearing(), pitch: map.getPitch(), zoom: map.getZoom(), lng: lc.lng, lat: lc.lat };
        const f = lockRef.current;
        if (f) {
          // following: the map's centre and zoom are DERIVED from the craft's.
          // Someone else's zoom (a double tap, a keyboard step) is a change
          // of distance to the craft, never a new centre
          for (const k of ["bearing", "pitch"] as const) {
            if (rig.cur[k] === rig.goal[k]) { rig.cur[k] = live[k]; rig.goal[k] = live[k]; }
          }
          const dz = live.zoom - f.mapZoom;
          if (Math.abs(dz) > 1e-4) { rig.cur.zoom += dz; rig.goal.zoom += dz; f.mapZoom = live.zoom; }
        } else {
          for (const k of ["bearing", "pitch", "zoom", "lng", "lat"] as const) {
            if (rig.cur[k] === rig.goal[k]) { rig.cur[k] = live[k]; rig.goal[k] = live[k]; }
          }
        }
      } catch { /* map torn down mid-frame */ }

      const held = heldRef.current;
      const keys = keysRef.current;
      held.tick(dt);
      keys.forEach((k) => keyFns[k]?.(dt));

      // Follow-aircraft: the camera is locked to the live/replayed craft IN
      // 3D (lib/planeCamera): the view axis passes through the plane, so it
      // stays mid-window at any zoom, tilt or exaggeration. Until 2026-12-27
      // this passed the plane's height as the centre's `elevation`, which the
      // GLOBE ignores: zoomed in, the plane left the top of the screen.
      const ft = followRef.current?.();
      // OVERLOAD PACING (round 17: two governor step-downs while following —
      // this loop is itself a 60fps repaint driver, and with terrain every
      // frame pays the full drape bill): while the device is overloaded and
      // a follow is active, run the PASSIVE follow-glide at half rate. But
      // NEVER pace-skip while the user is actively driving the camera (mouse
      // drag / held nav button / key) — that made mouse-look feel frozen
      // during follow (round 18: "when i have the follow button pushed, I
      // want to be able to move around with my mouse; right now it stops
      // working"). User input always gets a full-rate, immediate frame.
      const userDriving = dragActiveRef.current || held.size() > 0 || keys.size > 0;
      if (ft && !userDriving && isOverloaded() && (overloadParityRef.current = !overloadParityRef.current)) {
        rafRef.current = requestAnimationFrame(frame);
        return;
      }
      if (ft) {
        // the craft's own place, exactly: no chase (see FollowLock)
        rig.cur.lng = rig.goal.lng = ft.lng;
        rig.cur.lat = rig.goal.lat = clampLat(ft.lat);
        (map as any).setCenterClampedToGround?.(false); // a plain flag on the camera: it cannot throw
        followWasRef.current = true;
      } else if (followWasRef.current) {
        // follow just ended — hand the ground-clamped camera back, and take
        // the rig's own numbers from it (they were the craft's)
        followWasRef.current = false;
        groundCamera(map);
        syncFromMap();
      }

      const glide = heldGlide?.current;
      if (glide && !ft) heldGlide!.current = null; // let go on the way
      else if (glide && ft && lockRef.current) {
        if (userDriving) heldGlide!.current = null;
        else {
          glide.t0 ??= now;
          glide.from ??= { zoom: rig.cur.zoom, pitch: rig.cur.pitch };
          const stop = closest(ft, FOLLOW_MAP_MAX_ZOOM), to = Math.min(stop, glide.fill ? Math.max(glide.from.zoom, zoomAtLength(ft.lengthM || CLOSEST_LENGTH_M, glide.fill * freeShortSide(map), ft.lat, (map as any).transform?.cameraToCenterDistance || 1.5 * viewportH())) : glide.zoom ?? glide.from.zoom);
          const k = glideEase((now - glide.t0) / glide.ms);
          rig.cur.zoom = rig.goal.zoom = glide.from.zoom + (to - glide.from.zoom) * k;
          if (glide.pitch != null) rig.cur.pitch = rig.goal.pitch = clampPitch(glide.from.pitch + (glide.pitch - glide.from.pitch) * k);
          if (now - glide.t0 >= glide.ms) { heldGlide!.current = null; glide.done?.(glide); }
        }
      }

      const was = { ...rig.cur };
      const moving = stepRig(rig, dt);
      // a rig with nothing to change writes nothing: jumpTo ends whatever gesture is under way
      const write = !!ft || (Object.keys(was) as Array<keyof typeof was>).some((k) => was[k] !== rig.cur[k]);
      if (write) try {
        const fc = ft ? followCamera(ft) : null;
        // the padding is the page's (cardSheet viewPadding): the plane sits mid of what the panels leave
        const pad = ft && viewPadRef.current ? stepPad(map.getPadding(), viewPadRef.current(), dt) : null;
        // elevation rides INSIDE the jumpTo options: with terrain enabled
        // maplibre's jumpTo unconditionally re-clamps center elevation to
        // the ground FIRST and only then applies options.elevation
        // (camera.ts jumpTo) — a separate setCenterElevation call is wiped
        // by the very next jumpTo (probe-caught 2026-07-21). A follow's
        // centre is the point planeCamera computed, at the height it computed.
        map.jumpTo({
          center: fc ? [fc.lng, fc.lat] : [rig.cur.lng, rig.cur.lat],
          bearing: rig.cur.bearing,
          pitch: rig.cur.pitch,
          zoom: fc ? fc.zoom : rig.cur.zoom,
          ...(fc ? { elevation: fc.elevM } : {}),
          ...(pad ? { padding: pad } : {}),
        } as any);
        if (ft) aimedRef.current?.(ft, rig.cur.zoom);
        // TERRAIN CAMERA COLLISION (round-17 smeared-wall screenshot):
        // maplibre's _applyUpdatedTransform elevates a camera that would
        // land inside the mesh by CORRECTING pitch/zoom — but this rig
        // re-imposed its own values on the very next frame, pinning the
        // camera under the mountain (60 corrections/s, all overwritten).
        // Adopt any correction into cur AND goal: the collision guard
        // wins, and a held tilt just "resists" at the mountain face.
        const lp = map.getPitch(), lz = map.getZoom();
        if (Math.abs(lp - rig.cur.pitch) > 0.2) { rig.cur.pitch = lp; rig.goal.pitch = lp; }
        const wroteZ = fc ? fc.zoom : rig.cur.zoom;
        if (Math.abs(lz - wroteZ) > 0.02) {
          if (lockRef.current) { rig.cur.zoom += lz - wroteZ; lockRef.current.mapZoom = lz; }
          else rig.cur.zoom = lz;
          rig.goal.zoom = rig.cur.zoom;
        }
      } catch { /* map torn down mid-frame */ }

      if (moving || held.size() > 0 || keys.size > 0 || ft) {
        rafRef.current = requestAnimationFrame(frame);
      } else {
        activeRef.current = false;
      }
    };

    /** Wake the rig: re-seed from the live camera if it was passive (so an
     *  external move — touch, satellite follow, easing — is adopted, never
     *  fought), then start the loop. */
    const wake = () => {
      if (activeRef.current) return;
      syncFromMap();
      activeRef.current = true;
      last = performance.now();
      rafRef.current = requestAnimationFrame(frame);
    };
    wakeRef.current = wake;
    syncRef.current = syncFromMap;

    // keyboard — prototype bindings; what is not the map's to take is in
    // lib/mapKeys; never fights the space frame or the zoom-floor seam handler (+/− at the
    // floor is the seam's job; we skip so it can act).
    const onKeyDown = (e: KeyboardEvent) => {
      if (isShortcut(e)) keysRef.current.clear(); // the browser may keep the other key's "up" to itself
      if (suspendedRef.current || !mapTakesKey(e, window.location.hash)) return;
      const k = e.key.toLowerCase();
      if (!(k in keyFns)) return;
      if ((k === "-" || k === "_") && atZoomFloor()) return; // seam owns zoom-out at the floor
      const first = !keysRef.current.has(heldKeyId(e));
      keysRef.current.set(heldKeyId(e), k);
      wake();
      if (first && zoomKeySign(k)) zoomBy(zoomKeySign(k) * RIG_TAP_ZOOM_LEVELS);
      e.preventDefault();
    };
    const onKeyUp = (e: KeyboardEvent) => keysRef.current.delete(heldKeyId(e));
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      activeRef.current = false;
      lockRef.current = null;
      wakeRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, mapReady]);

  const wakeRef = useRef<(() => void) | null>(null);
  const syncRef = useRef<(() => void) | null>(null);
  const wake = () => wakeRef.current?.();
  const rig = () => rigRef.current;
  const atZoomFloor = () => {
    try { return !!map && !craft() && map.getZoom() <= map.getMinZoom() + 0.05; } catch { return false; }
  };
  const viewportH = () => {
    try { return map?.getCanvas().clientHeight || 600; } catch { return 600; }
  };

  // one place per verb, so the satellite camera and the rig can never differ on a button
  const turnBy = (deg: number) => { const c = craft(); if (c) c.rotateBy(deg); else rig().goal.bearing += deg; };
  const tiltBy = (deg: number) => { const c = craft(); if (c) c.tiltBy(deg); else rig().goal.pitch = clampPitch(rig().goal.pitch + deg); };
  /** Let go of a centered plane BEFORE a new goal is set. The hand-over takes the rig's numbers from the live view, so
   *  one that came a frame later wiped the goal just set: Reset view needed two presses (found live, 2026-12-28). */
  const letGo = () => {
    onUserPan?.();
    if (!map || !followWasRef.current || followRef.current?.()) return; // nothing was held, or Follow keeps its plane
    followWasRef.current = false;
    groundCamera(map);
    syncRef.current?.();
  };
  const panHold = (fx: number, fz: number): HoldFn => (dt) => {
    const c = craft();
    // the camera goes the arrow's way, so the craft slides the other way (and stops at the edge)
    if (c) { c.panBy(-fx * CRAFT_PAN_PX_S * dt, -fz * CRAFT_PAN_PX_S * dt); return; }
    letGo();
    const r = rig();
    const d = panDelta(r.goal.bearing, fx, fz, r.cur.zoom, r.cur.lat, viewportH(), dt);
    r.goal.lng += d.dLng;
    r.goal.lat = clampLat(r.goal.lat + d.dLat);
  };

  // hold-button verbs (prototype rates; goals only — the loop damps)
  const keyFns: Record<string, HoldFn> = useMemo(() => {
    const fns: Record<string, HoldFn> = {
      q: (dt) => turnBy(RIG_ROTATE_DEG_S * dt),
      e: (dt) => turnBy(-RIG_ROTATE_DEG_S * dt),
      // R = flatter (toward the grazing tilt), F = toward top-down —
      // probe-verified prototype directions
      r: (dt) => tiltBy(RIG_TILT_DEG_S * dt),
      f: (dt) => tiltBy(-RIG_TILT_DEG_S * dt),
      arrowup: panHold(0, -1),
      arrowdown: panHold(0, 1),
      arrowleft: panHold(-1, 0),
      arrowright: panHold(1, 0),
      "=": (dt) => { zoomBy(RIG_ZOOM_LEVELS_S * dt); },
      "+": (dt) => { zoomBy(RIG_ZOOM_LEVELS_S * dt); },
      "-": (dt) => { zoomBy(-RIG_ZOOM_LEVELS_S * dt); },
      _: (dt) => { zoomBy(-RIG_ZOOM_LEVELS_S * dt); },
    };
    return fns;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map]);

  /** the closest the camera goes to the held craft, as a zoom (lib/planeCamera) */
  const closest = (ft: { lat: number; elevM?: number | null; lengthM?: number | null }, mapMax: number): number => closestPlaneZoom({
    lat: ft.lat, altM: (ft.elevM ?? 0) - Math.min(groundRef.current, ft.elevM ?? 0) * groundShare(globenessOf((map?.getProjection?.() as { type?: unknown } | undefined)?.type), mapMax), pitch: rig().cur.pitch, lengthM: ft.lengthM, mapMax, shortSidePx: freeShortSide(map),
    camPx: (map as unknown as { transform?: { cameraToCenterDistance?: number } } | null)?.transform?.cameraToCenterDistance || 1.5 * viewportH(),
  });

  /** all button/key/wheel zoom goes through the runaway-proof step:
   *  map bounds + imagery ceiling + goal-ahead cap (live fix 2026-07-20:
   *  hold-zoom flew uncontrollably into blank placeholder tiles). */
  const zoomBy = (delta: number) => {
    const c = craft();
    if (c) { c.zoomBy(-delta * Math.LN2); return; }
    if (heldGlide) heldGlide.current = null; // a hand on the zoom has it from here
    const r = rig();
    let minZ = 0, maxZ = 22;
    try { if (map) { minZ = map.getMinZoom(); maxZ = map.getMaxZoom(); } } catch {}
    const ft = lockRef.current ? followRef.current?.() : null;
    // on a held plane the zoom is the distance to it: way in, and a stop before the camera goes through it
    if (ft) r.goal.zoom = zoomGoalStep(r.cur.zoom, r.goal.zoom, delta, minZ, Infinity, Math.max(r.goal.zoom, closest(ft, Math.min(maxZ, RIG_BUTTON_MAX_ZOOM))));
    // where the photo's sharpness is known, that is how close the buttons go too (render/imageryZoomLimit)
    else r.goal.zoom = zoomGoalStep(r.cur.zoom, r.goal.zoom, delta, minZ, maxZ, map && imageryZoomStop(map) != null ? maxZ : RIG_BUTTON_MAX_ZOOM);
  };

  // hold-to-repeat wiring (pointer capture; touch-friendly). Press/release
  // are keyed by BUTTON — the page re-renders every data tick, and closure-
  // identity releases missed after a re-render, latching the camera into a
  // spin (live report 2026-07-20). Keys survive re-renders by construction.
  const holdProps = (key: string, fn: HoldFn, opts: { zoomOut?: boolean; tap?: () => void } = {}) => {
    const press = (): boolean => {
      // the continuous-zoom seam: a zoom-out step at the floor enters the
      // space frame instead of no-oping (the NavigationControl precedent)
      if (opts.zoomOut && atZoomFloor() && onZoomOutAtFloor?.()) return false;
      wake();
      // a quick tap ends before the hold has moved anything: it has a step of its own
      opts.tap?.();
      return true;
    };
    return {
      onPointerDown: (e: React.PointerEvent) => {
        e.preventDefault();
        if (!press()) return;
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        heldRef.current.press(key, fn);
      },
      onPointerUp: () => heldRef.current.release(key),
      onPointerCancel: () => heldRef.current.release(key),
      onLostPointerCapture: () => heldRef.current.release(key),
      ...pressProps(
        () => { if (press()) heldRef.current.press(key, fn); },
        () => heldRef.current.release(key),
        () => { if (press() && !opts.tap) fn(TAP_HOLD_S); },
      ),
    };
  };

  // space-mode hold-repeat (interval-based — the rig loop is off in space;
  // the space camera takes discrete seam impulses)
  const spaceIvRef = useRef<number | null>(null);
  const stopSpaceHold = () => {
    if (spaceIvRef.current != null) {
      window.clearInterval(spaceIvRef.current);
      spaceIvRef.current = null;
    }
  };
  useEffect(() => () => stopSpaceHold(), []);

  // GLOBAL RELEASE FAILSAFES (latch bug, round 3): any pointer release
  // anywhere, a lost tab, or a window blur stops every held button — a
  // missed per-button pointerup can never leave the camera spinning. Blur/
  // hidden also drop held KEYS (their keyup would never arrive).
  useEffect(() => {
    const stopAll = () => { heldRef.current.clear(); stopSpaceHold(); };
    const stopAllAndKeys = () => { stopAll(); keysRef.current.clear(); };
    const onVis = () => { if (document.hidden) stopAllAndKeys(); };
    window.addEventListener("pointerup", stopAll, { capture: true });
    window.addEventListener("pointercancel", stopAll, { capture: true });
    window.addEventListener("blur", stopAllAndKeys);
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.removeEventListener("pointerup", stopAll, { capture: true } as any);
      window.removeEventListener("pointercancel", stopAll, { capture: true } as any);
      window.removeEventListener("blur", stopAllAndKeys);
      document.removeEventListener("visibilitychange", onVis);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // the space view swaps the buttons: a key still down on one of them never gets its "up"
  useEffect(() => { heldRef.current.clear(); keysRef.current.clear(); }, [suspended]);

  // ── two fingers while following (touch) ───────────────────────────────
  // The follow writes the camera every frame and each write cancels the
  // map's own gesture in progress, so a pinch on a followed plane died one
  // frame after it began. While following, the rig reads the two fingers
  // itself (lib/twoFinger) and the map's own two-finger handlers rest.
  useEffect(() => {
    if (!map || !mapReady || !followActive) return;
    const el = map.getCanvasContainer();
    const g = new TwoFingerGesture();
    const own = ["touchZoomRotate", "touchPitch"] as const;
    const were = own.map((h) => !!(map as any)[h]?.isEnabled?.());
    own.forEach((h) => (map as any)[h]?.disable?.());
    const onDown = (e: PointerEvent) => { if (e.pointerType === "touch") g.down(e.pointerId, e.clientX, e.clientY); };
    const onMove = (e: PointerEvent) => {
      if (suspendedRef.current || e.pointerType !== "touch") return;
      const d = g.move(e.pointerId, e.clientX, e.clientY);
      if (!d) return;
      dragActiveRef.current = true; // full-rate frames under the fingers
      wake();
      const r = rig();
      if (d.zoom) zoomBy(d.zoom);
      r.goal.bearing += d.bearing;
      if (d.pitch) r.goal.pitch = clampPitch(r.goal.pitch + d.pitch);
    };
    const onUp = (e: PointerEvent) => {
      if (e.pointerType !== "touch") return;
      g.up(e.pointerId);
      if (!g.active) dragActiveRef.current = false;
    };
    el.addEventListener("pointerdown", onDown, { passive: true });
    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("pointerup", onUp, { passive: true });
    window.addEventListener("pointercancel", onUp, { passive: true });
    return () => {
      dragActiveRef.current = false;
      el.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      own.forEach((h, i) => { if (were[i]) (map as any)[h]?.enable?.(); });
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, mapReady, followActive]);

  // ── canvas mouse scheme (prototype-exact; mouse pointers only) ────────
  // FOLLOW ONLY (dragScheme; the wheel also while the rig rides a centered
  // plane, so zoom stays about the plane): everywhere else this effect stays off and
  // MapLibre's native mouse handling owns the canvas — left-drag pans,
  // wheel zooms, right-drag rotates, exactly the pre-handoff map feel.
  useEffect(() => {
    if (!map || !mapReady || !(dragScheme || followActive)) return;
    const el = map.getCanvasContainer();
    let drag: { x: number; y: number; mode: "rot" | "pan"; moved: boolean } | null = null;

    const onMouseDown = (e: MouseEvent) => {
      if (suspendedRef.current) return;
      if (e.button !== 0 && e.button !== 2) return;
      drag = { x: e.clientX, y: e.clientY, mode: e.button === 2 || e.shiftKey ? "pan" : "rot", moved: false };
      dragActiveRef.current = true; // frame loop must not pace-skip during a live drag
      wake();
      // MapLibre's own drag handlers never see mouse drags (capture phase);
      // touch events pass through untouched — native gestures keep working.
      e.stopPropagation();
      e.preventDefault();
    };
    const onMouseMove = (e: MouseEvent) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (Math.abs(dx) + Math.abs(dy) > 1) drag.moved = true;
      const r = rig();
      if (drag.mode === "rot") {
        // probe-verified: drag-right → bearing decreases; drag-down → toward top-down
        r.goal.bearing -= dx * RIG_DRAG_ROTATE_DEG_PX;
        r.goal.pitch = clampPitch(r.goal.pitch - dy * RIG_DRAG_TILT_DEG_PX);
      } else {
        const d = panDelta(r.goal.bearing, -dx / 3, -dy / 3, r.cur.zoom, r.cur.lat, viewportH(), 1 / 60);
        // drag pan: content follows the pointer (prototype 'pan' drag mode)
        r.goal.lng += d.dLng;
        r.goal.lat = clampLat(r.goal.lat + d.dLat);
        onUserPan?.();
      }
      e.stopPropagation();
    };
    const onMouseUp = () => {
      // a rotate/pan drag must not become a feature click on release —
      // MapLibre normally suppresses click-after-drag itself; with its drag
      // handlers bypassed for mouse, we swallow the one synthetic click.
      if (drag?.moved) suppressNextClick = true;
      drag = null;
      dragActiveRef.current = false;
    };
    let suppressNextClick = false;
    const onClickCapture = (e: MouseEvent) => {
      if (suppressNextClick) {
        suppressNextClick = false;
        e.stopPropagation();
        e.preventDefault();
      }
    };
    const onWheel = (e: WheelEvent) => {
      if (suspendedRef.current) return;
      // zoom-out at the floor belongs to the continuous-zoom seam (it has
      // its own capture listener on this container) — stay out of its way
      if (e.deltaY > 0 && atZoomFloor()) return;
      wake();
      zoomBy(-e.deltaY * RIG_WHEEL_ZOOM_PER_DY);
      e.preventDefault();
      e.stopPropagation();
    };
    const onDblClick = (e: MouseEvent) => {
      if (suspendedRef.current) return;
      try {
        const rect = map.getCanvas().getBoundingClientRect();
        const ll = map.unproject([e.clientX - rect.left, e.clientY - rect.top]);
        const r = rig();
        letGo();
        wake();
        r.goal.lng = ll.lng;
        r.goal.lat = clampLat(ll.lat);
        onRecenter?.({ lng: ll.lng, lat: ll.lat });
      } catch {}
      e.stopPropagation();
      e.preventDefault();
    };
    const onCtx = (e: MouseEvent) => e.preventDefault();

    if (dragScheme) el.addEventListener("mousedown", onMouseDown, { capture: true });
    window.addEventListener("mousemove", onMouseMove, { capture: true });
    window.addEventListener("mouseup", onMouseUp, { capture: true });
    el.addEventListener("click", onClickCapture, { capture: true });
    el.addEventListener("wheel", onWheel, { capture: true, passive: false });
    if (dragScheme) el.addEventListener("dblclick", onDblClick, { capture: true });
    if (dragScheme) el.addEventListener("contextmenu", onCtx);
    return () => {
      el.removeEventListener("mousedown", onMouseDown, { capture: true } as any);
      window.removeEventListener("mousemove", onMouseMove, { capture: true } as any);
      window.removeEventListener("mouseup", onMouseUp, { capture: true } as any);
      el.removeEventListener("click", onClickCapture, { capture: true } as any);
      el.removeEventListener("wheel", onWheel, { capture: true } as any);
      el.removeEventListener("dblclick", onDblClick, { capture: true } as any);
      el.removeEventListener("contextmenu", onCtx);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, mapReady, dragScheme, followActive]);

  // compass dial drag/click
  const dialState = useRef<{ grab: number; startBearing: number; moved: boolean } | null>(null);
  const dialAngle = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    return Math.atan2(e.clientY - (r.top + r.height / 2), e.clientX - (r.left + r.width / 2));
  };
  const onDialDown = (e: React.PointerEvent) => {
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dialState.current = { grab: dialAngle(e), startBearing: craft()?.bearingTarget ?? rig().goal.bearing, moved: false };
    wake();
  };
  const onDialMove = (e: React.PointerEvent) => {
    const d = dialState.current;
    if (!d) return;
    const a = dialAngle(e);
    if (Math.abs(a - d.grab) > 0.02) d.moved = true;
    const c = craft();
    if (c) { c.faceBearing(dialBearing(d.startBearing, d.grab, a)); return; }
    rig().goal.bearing = dialBearing(d.startBearing, d.grab, a);
    wake();
  };
  const onDialUp = () => {
    const d = dialState.current;
    dialState.current = null;
    if (d && !d.moved) {
      // click → animate heading to north, shortest way (prototype-exact)
      const c = craft();
      if (c) { c.faceBearing(0); return; }
      const r = rig();
      wake();
      r.goal.bearing += bearingDeltaToNorth(r.goal.bearing);
    }
  };

  const resetView = () => {
    const c = craft();
    if (c) { c.reset(performance.now()); return; } // the plain view OF the satellite, not a flight away from it
    const r = rig();
    letGo();
    wake();
    r.goal = { ...NAV_HOME } as typeof r.goal;
  };

  // 30°-tick ring (90° ticks longer) — generated once, prototype geometry
  const ticks = useMemo(() => {
    const t: JSX.Element[] = [];
    for (let a = 0; a < 360; a += 30) {
      const r1 = a % 90 ? 34.5 : 32.5;
      const rad = (a * Math.PI) / 180;
      t.push(
        <line key={a}
          x1={46 + Math.sin(rad) * r1} y1={46 - Math.cos(rad) * r1}
          x2={46 + Math.sin(rad) * 38} y2={46 - Math.cos(rad) * 38}
          stroke="rgba(180,205,235,.5)" strokeWidth={a % 90 ? 1 : 1.6} />,
      );
    }
    return t;
  }, []);

  const Icon = ({ d, size = 16, sw = 2 }: { d: string; size?: number; sw?: number }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={sw}>
      {d.split("|").map((p, i) => <path key={i} d={p} />)}
    </svg>
  );

  // shared move/lock/minimize grip (layout memory, human 2026-07-20) —
  // desktop only (the phone FAB pattern stands; CSS hides this <768px)
  const gripRow = (
    <div className="vt-nav-grip" {...navDrag}
         style={{ cursor: navLocked ? "default" : "grab", touchAction: "none" }}
         title={navLocked ? "Position locked" : "Drag to move · double-click to reset · spot is remembered"}>
      <PanelGrip id="nav-cluster" name="the map controls" getEl={() => rootRef.current} resize={false} />
      <button className={`vt-nav-gripbtn${navLocked ? " on" : ""}`} aria-pressed={navLocked}
              aria-label={navLocked ? "Unlock controls position" : "Lock controls position"}
              title={navLocked ? "Position locked — click to unlock" : "Lock position"}
              onClick={toggleNavLock}>
        {navLocked
          ? <Icon d="M8 11V7a4 4 0 0 1 8 0v4|M5 11h14v9H5z" size={12} />
          : <Icon d="M8 11V7a4 4 0 0 1 7.6-1.7|M5 11h14v9H5z" size={12} />}
      </button>
      <button className="vt-nav-gripbtn" data-vt-scale-down aria-label="Shrink controls"
              title="Smaller (size is remembered)" onClick={() => bumpNavScale(-1)}>
        <Icon d="M10 10m-6 0a6 6 0 1 0 12 0a6 6 0 1 0-12 0|M14.5 14.5 20 20|M7.5 10h5" size={12} />
      </button>
      <button className="vt-nav-gripbtn" data-vt-scale-up aria-label="Enlarge controls"
              title="Bigger (size is remembered)" onClick={() => bumpNavScale(1)}>
        <Icon d="M10 10m-6 0a6 6 0 1 0 12 0a6 6 0 1 0-12 0|M14.5 14.5 20 20|M10 7.5v5M7.5 10h5" size={12} />
      </button>
      <button className="vt-nav-gripbtn" aria-label="Minimize map controls" title="Minimize controls"
              onClick={() => setNavMinimized(true)}>
        <Icon d="M5 12h14" size={12} />
      </button>
    </div>
  );

  // THE 2D / 3D VIEW SWITCH (lib/viewSwitch). One control, drawn in whichever
  // form of the cluster is on screen: a wide pill in the cluster ("cluster"),
  // a button in the minimized chip ("chip"), and a round button under the
  // north-lock button ("fab") wherever CSS folds the cluster to that button
  // (below 640px, and the mid-width cases index.css lists beside
  // .vt-nav-fab). Both views are written on it and the one the map is drawn
  // in is lit. It carries the .vt-nav-fab class in its round form, so every
  // rule that shows, hides or lifts the north-lock button applies to it too.
  const vs = viewSwitch ? viewSwitchView(viewSwitch) : null;
  const viewSwitchBtn = (form: "cluster" | "chip" | "fab") => vs && (
    <button type="button" data-vt-globe={form}
            className={form === "fab" ? "vt-nav-fab vt-nav-viewfab"
              : `vt-nav-btn vt-nav-view${form === "cluster" ? " vt-nav-wide vt-nav-card" : " vt-nav-view-chip"}`}
            aria-label={vs.ariaLabel} aria-pressed={vs.pressed} disabled={vs.disabled} title={vs.title}
            onClick={viewSwitch!.onToggle}>
      {VIEW_SWITCH_OPTIONS.map((v) => (
        <span key={v} className="vt-nav-view-opt" data-on={v === vs.view ? "" : undefined} aria-hidden>{v}</span>
      ))}
    </button>
  );

  if (minChipActive) {
    // minimized: one compass chip, still draggable/remembered; click restores
    return (
      <>
        {viewSwitchBtn("fab")}
        <div ref={rootRef} className="vt-nav-cluster" data-vt-nav data-vt-nav-min>
          <div className="vt-nav-card vt-nav-chiprow" {...navDrag}
               style={{ cursor: navLocked ? "default" : "grab", touchAction: "none" }}
               title={navLocked ? "Position locked" : "Drag to move · click the compass to restore"}>
            <PanelGrip id="nav-cluster" name="the map controls" getEl={() => rootRef.current} resize={false} />
            <button className="vt-nav-btn" data-vt-nav-restore aria-label="Show map controls"
                    title="Show map controls" onClick={() => setNavMinimized(false)}>
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="9" />
                <path d="M15.5 8.5 13 13l-4.5 2.5L11 11z" fill="currentColor" stroke="none" />
              </svg>
            </button>
            {viewSwitchBtn("chip")}
          </div>
        </div>
      </>
    );
  }

  if (suspended) {
    // space frame owns the camera — the rig stays inert, but button zoom
    // survives (the old NavigationControl kept working in space; the seam's
    // per-press nudge moves with the cluster). HOLD repeats (160ms seam
    // impulses), and FLY HOME gives the space view a reset — the controls
    // never "go away when you zoom out" (live report 2026-07-20).
    const spaceHoldProps = (out: boolean) => ({
      onPointerDown: (e: React.PointerEvent) => {
        e.preventDefault();
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        stopSpaceHold();
        onSuspendedZoom?.(out, 1);
        spaceIvRef.current = window.setInterval(() => onSuspendedZoom?.(out, SPACE_HOLD_TICK_SCALE), 160);
      },
      onPointerUp: stopSpaceHold,
      onPointerCancel: stopSpaceHold,
      onLostPointerCapture: stopSpaceHold,
      ...pressProps(() => onSuspendedZoom?.(out, 1), stopSpaceHold, () => onSuspendedZoom?.(out, 1)),
    });
    return (
      <>
        {/* phone: just the way home (pinch covers zoom; the cluster is
            hidden <640px) — the space view must never strand a phone user */}
        <button className="vt-nav-fab vt-nav-flyhome" data-vt-nav-fab
                title="Fly home to the live map" aria-label="Fly home to the live map"
                onClick={() => onSuspendedReset?.()}>
          FLY HOME
        </button>
        {viewSwitchBtn("fab")}
        <div ref={rootRef} className="vt-nav-cluster" data-vt-nav role="group" aria-label="Space view navigation">
        {gripRow}
        <div className="vt-nav-lbl">ZOOM</div>
        <div className="vt-nav-card vt-nav-btncol">
          <div className="vt-nav-row">
            <button className="vt-nav-btn" data-vt-nav-zoomin title="Zoom in (hold)" aria-label="Zoom in"
                    {...spaceHoldProps(false)}>
              <Icon d="M12 5v14M5 12h14" size={15} sw={2.2} />
            </button>
            <button className="vt-nav-btn" data-vt-nav-zoomout title="Zoom out (hold)" aria-label="Zoom out"
                    {...spaceHoldProps(true)}>
              <Icon d="M5 12h14" size={15} sw={2.2} />
            </button>
          </div>
        </div>
        {viewSwitchBtn("cluster")}
        <button className="vt-nav-btn vt-nav-wide vt-nav-card" data-vt-nav-reset
                title="Fly home to the live map" onClick={() => onSuspendedReset?.()}>
          FLY HOME
        </button>
        </div>
      </>
    );
  }

  const holdRot = (sign: 1 | -1): HoldFn => (dt) => turnBy(sign * RIG_ROTATE_DEG_S * dt);
  const holdTilt = (sign: 1 | -1): HoldFn => (dt) => tiltBy(sign * RIG_TILT_DEG_S * dt);
  const holdZoom = (sign: 1 | -1): HoldFn => (dt) => { zoomBy(sign * RIG_ZOOM_LEVELS_S * dt); };
  const tapZoom = (sign: 1 | -1) => () => zoomBy(sign * RIG_TAP_ZOOM_LEVELS);
  const holdPan = panHold;

  return (
    <>
      {/* phone (and analyst-collapsed mid widths): ONE compass button —
          the whole cluster is too much for a phone (human 2026-07-20).
          The needle tracks the live bearing; tap = face north; when
          already squared, each tap turns 90° further. CSS decides when
          this shows (<640px, or analyst open ≤1279px). */}
      <button className="vt-nav-fab" data-vt-nav-fab aria-label="Rotate view: face north, then 90° steps"
              title="Tap: face north · tap again: turn 90°" onClick={tapNorthCycle}>
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
          <g ref={fabRingRef}>
            <circle cx="12" cy="12" r="9" />
            <path d="M12 4.6 14.3 12l-2.3-1.4L9.7 12z" fill="#ff6b6b" stroke="none" />
            <path d="M12 19.4 9.7 12l2.3 1.4 2.3-1.4z" fill="currentColor" stroke="none" opacity="0.65" />
          </g>
        </svg>
      </button>
      {viewSwitchBtn("fab")}
      <div ref={rootRef} className="vt-nav-cluster" data-vt-nav role="group" aria-label="Map navigation">
        {gripRow}
        <div className="vt-nav-compass" data-vt-nav-compass title="Drag to rotate · click N to reset"
             onPointerDown={onDialDown} onPointerMove={onDialMove}
             onPointerUp={onDialUp} onPointerCancel={onDialUp}>
          <svg viewBox="0 0 92 92">
            <g ref={ringRef}>
              <circle cx="46" cy="46" r="38" fill="none" stroke="rgba(130,170,230,.25)" strokeWidth="1" />
              {ticks}
              <text x="46" y="18" textAnchor="middle" fontSize="12" fontWeight="700" fill="#ff6b6b">N</text>
              <text x="46" y="82" textAnchor="middle" fontSize="9" fill="#8fa3bf">S</text>
              <text x="79" y="49.5" textAnchor="middle" fontSize="9" fill="#8fa3bf">E</text>
              <text x="13" y="49.5" textAnchor="middle" fontSize="9" fill="#8fa3bf">W</text>
            </g>
            <path d="M46 40 l4 9 -4 -2.4 -4 2.4 z" fill="#dfe8f5" />
          </svg>
        </div>
        <div className="vt-nav-lbl">ROTATE · TILT</div>
        <div className="vt-nav-card vt-nav-btncol">
          <div className="vt-nav-row">
            <button className="vt-nav-btn" data-vt-nav-rotl title="Rotate left (hold) — Q" aria-label="Rotate left"
                    {...holdProps("rotl", holdRot(1))}><Icon d="M3 12a9 9 0 1 0 3-6.7|M6 2v4h4" /></button>
            <button className="vt-nav-btn" data-vt-nav-rotr title="Rotate right (hold) — E" aria-label="Rotate right"
                    {...holdProps("rotr", holdRot(-1))}><Icon d="M21 12a9 9 0 1 1-3-6.7|M18 2v4h-4" /></button>
          </div>
          <div className="vt-nav-row">
            <button className="vt-nav-btn" data-vt-nav-tiltup title="Tilt up / flatter (hold) — R" aria-label="Tilt toward horizon"
                    {...holdProps("tiltup", holdTilt(1))}><Icon d="M4 17h16M6 12l6-6 6 6" /></button>
            <button className="vt-nav-btn" data-vt-nav-tiltdn title="Tilt down / top view (hold) — F" aria-label="Tilt toward top-down"
                    {...holdProps("tiltdn", holdTilt(-1))}><Icon d="M4 7h16M6 12l6 6 6-6" /></button>
          </div>
          <div className="vt-nav-row">
            <button className="vt-nav-btn" data-vt-nav-zoomin title="Zoom in (hold)" aria-label="Zoom in"
                    {...holdProps("zoomin", holdZoom(1), { tap: tapZoom(1) })}><Icon d="M12 5v14M5 12h14" size={15} sw={2.2} /></button>
            <button className="vt-nav-btn" data-vt-nav-zoomout title="Zoom out (hold)" aria-label="Zoom out"
                    {...holdProps("zoomout", holdZoom(-1), { zoomOut: true, tap: tapZoom(-1) })}><Icon d="M5 12h14" size={15} sw={2.2} /></button>
          </div>
        </div>
        <div className="vt-nav-lbl">PAN</div>
        <div className="vt-nav-card vt-nav-dpad">
          <span />
          <button className="vt-nav-btn" data-vt-nav-pann title="Pan forward (hold) — ↑" aria-label="Pan forward"
                  {...holdProps("pann", holdPan(0, -1))}><Icon d="M12 19V5M5 12l7-7 7 7" size={14} sw={2.4} /></button>
          <span />
          <button className="vt-nav-btn" data-vt-nav-panw title="Pan left (hold) — ←" aria-label="Pan left"
                  {...holdProps("panw", holdPan(-1, 0))}><Icon d="M19 12H5M12 5l-7 7 7 7" size={14} sw={2.4} /></button>
          <span className="vt-nav-btn vt-nav-ctr" aria-hidden />
          <button className="vt-nav-btn" data-vt-nav-pane title="Pan right (hold) — →" aria-label="Pan right"
                  {...holdProps("pane", holdPan(1, 0))}><Icon d="M5 12h14M12 5l7 7-7 7" size={14} sw={2.4} /></button>
          <span />
          <button className="vt-nav-btn" data-vt-nav-pans title="Pan back (hold) — ↓" aria-label="Pan back"
                  {...holdProps("pans", holdPan(0, 1))}><Icon d="M12 5v14M5 12l7 7 7-7" size={14} sw={2.4} /></button>
          <span />
        </div>
        {viewSwitchBtn("cluster")}
        <button className="vt-nav-btn vt-nav-wide vt-nav-card" data-vt-nav-reset title="Reset view" onClick={resetView}>
          RESET VIEW
        </button>
      </div>
    </>
  );
}
