// THE SATELLITE CAMERA — follow, look around and ride a craft that never stops
// moving. Pure controller: no MapLibre, no DOM (craftCameraMap.ts has both).
//
// WHY A CONTROLLER OF ITS OWN (2026-12-27). Until now the follow wrote the
// camera with map.jumpTo() every frame while MapLibre's own drag, pinch and
// wheel handlers were meant to turn it. They never could: jumpTo() starts with
// stop(), and stop() resets every gesture in progress, so a finger drag was
// cancelled one frame after it began. Wheel zoom had the opposite patch (the
// follow stood still while zooming, then snapped back). Two writers, one
// camera. Here there is ONE: gestures move TARGETS (Law I), the frame loop
// glides toward them (glide.ts), and the craft's place is recomputed from physics in
// the same frame, so zoom, turn, tilt and pan all happen around a craft that
// stays put on the screen.
//
//   mode "craft"  — the camera circles the craft
//   mode "board"  — the camera is AT the craft and looks around; zoom is a lens
//
// PAN never lets go: it slides the craft inside the part of the map that no
// panel covers, and stops at its edge. Letting go is a button, and hands the
// ordinary map the same picture (craftPose.groundPose).

import { SPRING } from "../../render/frameCore";
import { GLIDE_MAX_DT_MS, Glide } from "./glide";
import { MODEL_PIXELS } from "./modelLayer";
import {
  type Craft, type MapPose, type Viewport, type Vec,
  arcKm, between, clamp, foldTilt, frameAt, fromVec, groundPose, groundableTilt, lookPose, lookVec, orbitCamera, orbitPose,
  rangeKmForZoom, rangeUnderKm, readLook, toVec, zoomForRangeKm, dot,
} from "./craftPose";

export type CraftMode = "craft" | "board";

export interface View { widthPx: number; heightPx: number; fovDeg: number; minZoom: number }
export interface Insets { left: number; top: number; right: number; bottom: number }

export interface CraftFrame {
  pose: MapPose;
  /** the pose's height is a real raised centre (globeCenterElevation on) */
  raised: boolean;
  /** where the target sits, px from the middle of the map */
  shiftX: number;
  shiftY: number;
  fovDeg: number;
  /** false on board: the craft is where the camera is */
  showCraft: boolean;
  /** latitude-free zoom, for sizing the model (map zoom swings with the craft's latitude) */
  sizeZoom: number;
  /** the release has finished: this pose is the ordinary map's */
  released: boolean;
}

/** The ordinary map's ceiling: its centre is on the ground, nothing is below it. */
export const TILT_MAX = 84;
/** Looking out from a craft the view goes from straight down to straight up. Around it there is no end: over the top,
 *  under it and round again (craftPose.foldTilt). */
export const SWING_MAX = 180;
/** the lock's limits for a centre this high: the ground's own at the ground, none from 120 km up */
const tiltWithin = (tilt: number, altKm: number): number => {
  const k = clamp(altKm / 120, 0, 1);
  return k >= 1 ? tilt : clamp(tilt, (-90 * k) / (1 - k), TILT_MAX + (96 * k) / (1 - k));
};
/** the same tilt, counted in the turn nearest to `from` (no going round the long way) */
const nearestTurn = (tilt: number, from: number): number => tilt + 360 * Math.round((from - tilt) / 360);
/** Straight down and straight up are stops for a hand: past them the picture stands on its head and a sideways drag runs
 *  the other way, so a drag that only went too far, or a swipe, must not end there. Pushing on by this much, for this long, goes over. */
export const PAST_STOP_DEG = 30, PAST_STOP_MS = 500;
/** let go this close behind a stop, the view comes back to it */
const BACK_TO_STOP_DEG = 12;
/** a button or key pushes on in one go: after a pause this long the push starts anew, ms */
const PUSH_PAUSE_MS = 400;
/** letting go from below: swing back up to here first, then hand over */
const SWING_BACK_TILT = 60, SWING_BACK_MS = 1300;
const FOV_MIN = 4, FOV_MAX = 70;
const ENGAGE_MS = 1100, BOARD_MS = 1200, RELEASE_MS = 450, STAND_BACK_MS = 900;
/** from here up a craft sees the whole Earth as a ball: framing goes by its height, not by its size on screen */
const HIGH_KM = 3000;
/** closest the craft may be panned to the edge of the free area, px */
export const PAN_MARGIN_PX = 48;

const smooth = (k: number): number => { const x = clamp(k, 0, 1); return x * x * (3 - 2 * x); };

/** A 0..1 value that eases to its end in a fixed time (mode changes, not input). */
class Fade {
  private from = 0; private t0 = 0; private ms = 1;
  constructor(public to = 0) { this.from = to; }
  go(to: number, now: number, ms: number): void { if (to === this.to) return; this.from = this.at(now); this.to = to; this.t0 = now; this.ms = ms; }
  set(v: number): void { this.from = v; this.to = v; }
  at(now: number): number { return this.from + (this.to - this.from) * smooth((now - this.t0) / this.ms); }
}

/** Carry a compass bearing from one place to another without turning it against the ground (a polar craft
 *  crossing the pole would otherwise spin the view half a turn in a couple of minutes). */
export function carryBearing(a: Craft, b: Craft, bearing: number): number {
  const fa = frameAt(a.lonDeg, a.latDeg), fb = frameAt(b.lonDeg, b.latDeg), r = (bearing * Math.PI) / 180;
  const h: Vec = [
    fa.north[0] * Math.cos(r) + fa.east[0] * Math.sin(r),
    fa.north[1] * Math.cos(r) + fa.east[1] * Math.sin(r),
    fa.north[2] * Math.cos(r) + fa.east[2] * Math.sin(r)];
  // rotate h by the turn that takes up_a to up_b (Rodrigues for the minimal rotation)
  const c = dot(fa.up, fb.up);
  if (c < -0.999999) return bearing;
  const k = dot(h, fb.up) / (1 + c);
  const g: Vec = [h[0] - k * (fa.up[0] + fb.up[0]), h[1] - k * (fa.up[1] + fb.up[1]), h[2] - k * (fa.up[2] + fb.up[2])];
  return (Math.atan2(dot(g, fb.east), dot(g, fb.north)) * 180) / Math.PI;
}

const rot = (v: number) => new Glide(v, Math.sqrt(SPRING.ROTATE_STIFFNESS));
const pan = (v: number) => new Glide(v, Math.sqrt(SPRING.PAN_STIFFNESS), 0.05);
const zoom = (v: number) => new Glide(v, Math.sqrt(SPRING.ZOOM_STIFFNESS));
/** While a finger or the mouse holds the view it follows closely (it trails the hand by 2/45 s, not by the 0.15 s
 *  that suits a button press or a wheel notch); let go, it settles at the usual rate. */
const HELD_RATE = 45;

export class CraftCamera {
  /** the ones a hand moves directly */
  private readonly handled: Glide[];
  private held = false;
  private clock = NaN;
  private readonly yaw = rot(0);
  private readonly tilt = rot(0);
  private readonly logR = zoom(Math.log(5000));
  private readonly panX = pan(0);
  private readonly panY = pan(0);
  private readonly insX = pan(0);
  private readonly insY = pan(0);
  private readonly lookYaw = rot(0);
  private readonly lookTilt = rot(0);
  private readonly logFov = zoom(Math.log(36.87));

  private _mode: CraftMode | null = null;
  private view: View = { widthPx: 1280, heightPx: 800, fovDeg: 36.87, minZoom: 0 };
  private insets: Insets = { left: 0, top: 0, right: 0, bottom: 0 };
  private baseFov = 36.87;
  private last: Craft | null = null;
  /** carried heading; yaw is the user's turn on top of it */
  private heading = 0;
  private from: Craft | null = null;
  private readonly near = new Fade(1);
  private readonly board = new Fade(0);
  private hump = 0;
  private leave: { at: Craft; bearing: number; roll: number; t0: number; tilt0: number; tilt1: number; t: number; ms: number; sx: number; sy: number; fov: number; to: { under: Craft; rangeKm: number; tilt: number } | null } | null = null;
  /** let go while below the craft or upside down: the way back up */
  private swing: { t0: number; tilt0: number; tilt1: number } | null = null;
  private lastCam: { at: Craft; look: Vec; bearing: number; roll: number } | null = null;
  /** which way a sideways drag and a twist turn the view so that the picture goes with the hand; set when a hand takes hold */
  private dragSign = 1;
  private twistSign = 1;
  /** how far past a stop the hand has pushed so far, degrees */
  private push = 0;
  private pushFrom = 0;
  private pushedAt = -Infinity;
  private settle = false;

  constructor() {
    this.handled = [this.yaw, this.tilt, this.logR, this.panX, this.panY, this.lookYaw, this.lookTilt, this.logFov];
  }

  get mode(): CraftMode | null { return this._mode; }
  get active(): boolean { return this._mode != null || this.releasing; }
  get releasing(): boolean { return this.leave != null || this.swing != null; }

  // ── limits ────────────────────────────────────────────────────────────────
  private vp(fov = this.baseFov): Viewport { return { heightPx: this.view.heightPx, fovDeg: fov }; }
  /** zoom (latitude-free) at which the model is `frac` of the screen's short side */
  private zoomForModel(frac: number): number {
    return 4.3 + Math.log2((frac * Math.min(this.view.widthPx, this.view.heightPx)) / MODEL_PIXELS);
  }
  private maxZoom(): number { return clamp(this.zoomForModel(1.6), 6.5, 9); }
  private clampLogR(l: number): number {
    const v = this.vp();
    return clamp(l, Math.log(rangeKmForZoom(this.maxZoom(), 0, v)), Math.log(rangeKmForZoom(this.view.minZoom + 0.15, 0, v)));
  }
  private free(): { w: number; h: number; x: number; y: number } {
    const i = this.insets, w = this.view.widthPx, h = this.view.heightPx;
    return { w: w - i.left - i.right, h: h - i.top - i.bottom, x: (i.left - i.right) / 2, y: (i.top - i.bottom) / 2 };
  }
  private clampPan(): void {
    const f = this.free();
    const mx = Math.max(0, f.w / 2 - PAN_MARGIN_PX), my = Math.max(0, f.h / 2 - PAN_MARGIN_PX);
    this.panX.setTarget(clamp(this.panX.target, -mx, mx));
    this.panY.setTarget(clamp(this.panY.target, -my, my));
  }

  setView(v: View): void {
    if (v.widthPx === this.view.widthPx && v.heightPx === this.view.heightPx && v.minZoom === this.view.minZoom) return;
    this.view = { ...v };
    this.clampPan();
    this.logR.setTarget(this.clampLogR(this.logR.target));
  }
  /** the part of the map covered by panels, px from each edge */
  setInsets(i: Insets): void {
    const w = this.view.widthPx, h = this.view.heightPx;
    // never give more than 60% of a side away: the craft still needs a place to be
    const x = Math.min(1, (0.6 * w) / Math.max(1, i.left + i.right)), y = Math.min(1, (0.6 * h) / Math.max(1, i.top + i.bottom));
    this.insets = { left: i.left * x, right: i.right * x, top: i.top * y, bottom: i.bottom * y };
    const f = this.free();
    this.insX.setTarget(f.x); this.insY.setTarget(f.y);
    this.clampPan();
  }

  // ── taking hold ───────────────────────────────────────────────────────────

  /** Take the camera from the ordinary map: nothing jumps, the craft glides to its place. */
  engage(now: MapPose, craft: Craft, mode: CraftMode, view: View, nowMs: number, goal?: { zoom?: number; tilt?: number }): void {
    this.view = { ...view };
    this.baseFov = view.fovDeg;
    this.leave = null;
    this.swing = null;
    this.held = false;
    this.clock = nowMs;
    this._mode = mode;
    this.from = { lonDeg: now.lng, latDeg: now.lat, altKm: now.elevM / 1000 };
    const r0 = rangeKmForZoom(now.zoom, now.lat, this.vp());
    this.last = craft;
    // taken from another craft while upside down: the same view, counted from before straight down
    const over = Math.abs(now.roll ?? 0) > 90, bearing = over ? now.bearing + 180 : now.bearing;
    // the bearing on screen now, carried to the craft's own compass
    this.heading = carryBearing(this.from, craft, bearing);
    // arrive facing the compass bearing we left with: a glide over the pole turns the view on the way
    this.yaw.snap(0); this.yaw.setTarget((((bearing - this.heading) % 360) + 540) % 360 - 180);
    this.tilt.snap(tiltWithin(over ? -now.pitch : now.pitch, this.from.altKm));
    this.logR.snap(Math.log(r0));
    this.panX.snap(0); this.panY.snap(0);
    this.insX.snap(now.shiftX ?? 0); this.insY.snap(now.shiftY ?? 0);
    const f = this.free(); this.insX.setTarget(f.x); this.insY.setTarget(f.y);
    this.logFov.snap(Math.log(this.baseFov));
    this.near.set(0); this.near.go(1, nowMs, ENGAGE_MS);
    this.board.set(0);
    // as near as it was: the same zoom number stands for a longer way at the equator than in the north or south
    const z = goal?.zoom ?? this.zoomFor("select", craft, zoomForRangeKm(r0, 0, this.vp()));
    this.logR.setTarget(this.clampLogR(Math.log(rangeKmForZoom(z, 0, this.vp()))));
    // the Earth stays in the first picture: a grazing tilt left over from the last view would look past it
    this.tilt.setTarget(nearestTurn(clamp(goal?.tilt ?? Math.min(now.pitch, craft.altKm >= HIGH_KM ? 20 : 60), 0, TILT_MAX), this.tilt.value));
    // a craft on the other side of the world: back out far enough to see where we are going
    this.hump = Math.max(0, Math.log(Math.max(1, arcKm(this.from, craft) * 0.9)) - Math.max(this.logR.value, this.logR.target));
    if (mode === "board") this.goBoard(nowMs);
  }

  /** Framing per action. LEO is framed by the model's size on screen; higher orbits by their own height, so the
   *  Earth stays in the picture behind the craft. */
  private zoomFor(kind: "select" | "inspect" | "orbit", craft: Craft, zoomNow = 0): number {
    const far = craft.altKm >= HIGH_KM;
    const byRange = (km: number) => zoomForRangeKm(km, 0, this.vp());
    if (kind === "inspect") return this.zoomForModel(0.8);
    if (kind === "orbit") return far ? byRange(craft.altKm) : this.zoomForModel(0.35);
    return far ? byRange(craft.altKm * 1.3) : clamp(zoomNow, 4.3, this.maxZoom());
  }

  /** The card's buttons, and the lock chips. */
  go(kind: "inspect" | "orbit" | "board" | "craft", craft: Craft, nowMs: number): void {
    if (!this._mode) return;
    if (kind === "board") { this._mode = "board"; this.goBoard(nowMs); return; }
    if (this._mode === "board") { this.board.go(0, nowMs, BOARD_MS); this.logFov.setTarget(Math.log(this.baseFov)); }
    this._mode = "craft";
    if (kind === "craft") return;
    this.panX.setTarget(0); this.panY.setTarget(0);
    this.logR.setTarget(this.clampLogR(Math.log(rangeKmForZoom(this.zoomFor(kind, craft), 0, this.vp()))));
    // a high orbit sees the Earth as a small ball: a shallower tilt keeps it in view
    const tilt = kind === "inspect" ? (craft.altKm >= HIGH_KM ? 12 : 62) : (craft.altKm >= HIGH_KM ? 20 : 45);
    this.tilt.setTarget(nearestTurn(tilt, this.tilt.target));
  }
  private goBoard(nowMs: number): void {
    this.board.go(1, nowMs, BOARD_MS);
    // start looking the way we were, tipped toward the ground so the first view has something in it
    const f = foldTilt(this.tilt.value);
    this.lookYaw.snap(this.yaw.value + (f.over ? 180 : 0));
    const alt = this.last?.altKm ?? 400;
    const horizon = (Math.asin(1 / (1 + alt / 6371)) * 180) / Math.PI;
    this.lookTilt.snap(clamp(Math.min(f.tilt, horizon * 0.75), 0, SWING_MAX));
  }

  /** a finger or button is holding the view (true) or has let go */
  grip(on: boolean): void {
    this.held = on;
    this.push = 0;
    this.settle = !on;
    if (!on) return; // the flick that follows goes the way of the drag
    const t = this.tilt.target;
    this.dragSign = foldTilt(t).over ? -1 : 1;
    this.twistSign = this._mode === "craft" && Math.cos((t * Math.PI) / 180) < 0 ? -1 : 1;
  }

  /** bring every glide to this frame's moment */
  private advance(nowMs: number): void {
    const dt = Math.min(GLIDE_MAX_DT_MS, Math.max(0, nowMs - this.clock)) / 1000;
    this.clock = nowMs;
    if (!(dt > 0)) return;
    this.handled.forEach((g) => g.advance(dt, this.held ? HELD_RATE : g.rate));
    this.insX.advance(dt); this.insY.advance(dt);
    if (!this.settle || Math.abs(this.tilt.value - this.tilt.target) > 0.5) return;
    this.settle = false;
    const t = this.tilt.target, f = foldTilt(t), past = Math.min(f.tilt, 180 - f.tilt);
    if (this._mode === "craft" && f.over && past < BACK_TO_STOP_DEG) this.tilt.setTarget(180 * Math.round(t / 180));
  }

  // ── input (moves targets only) ────────────────────────────────────────────

  /** degrees; + turns the camera clockwise on the compass */
  rotateBy(deg: number): void { const s = this._mode === "board" ? this.lookYaw : this.yaw; s.setTarget(s.target + deg); }
  /** two fingers turning on the glass: the picture turns with them, looking down or up */
  twistBy(deg: number): void { this.rotateBy(deg * this.twistSign); }
  /** degrees; + tilts toward the horizon, past it and under the craft, and on round it (on board: it looks up) */
  tiltBy(deg: number): void {
    if (this._mode === "board") this.lookTilt.setTarget(clamp(this.lookTilt.target + deg, 0, SWING_MAX));
    else this.tilt.setTarget(this.tilt.target + deg);
  }
  /** The same from a hand, a button or a key: it stops where the view looks straight down or straight up, and goes on
   *  over when that hand keeps pushing (never on a flick's own speed: `push` false). */
  tiltTo(deg: number, push = true): void {
    const t = this.tilt.target;
    if (this._mode === "board" || foldTilt(t).over) { this.tiltBy(deg); return; } // back to the right way up nothing is in the way
    const lo = 360 * Math.floor(t / 360 + 1e-9), edge = t + deg < lo ? lo : t + deg > lo + 180 ? lo + 180 : null;
    if (edge == null) { this.push = 0; this.tiltBy(deg); return; }
    if (!push || (!this.held && this.clock - this.pushedAt > PUSH_PAUSE_MS)) this.push = 0;
    this.pushedAt = this.clock;
    if (this.push === 0) this.pushFrom = this.clock;
    const more = t + deg - edge;
    if (push) this.push += more;
    const over = Math.abs(this.push) > PAST_STOP_DEG && this.clock - this.pushFrom >= PAST_STOP_MS;
    this.tilt.setTarget(over ? edge + more : edge); // on from here with the hand, never catching up what it pushed
    if (over) this.push = 0;
  }
  /** change in log range (render/zoomInput units: + = out) */
  zoomBy(dLog: number): void {
    if (this._mode === "board") this.logFov.setTarget(clamp(this.logFov.target + dLog, Math.log(FOV_MIN), Math.log(FOV_MAX)));
    else this.logR.setTarget(this.clampLogR(this.logR.target + dLog));
  }
  /** px; slides the craft inside the free area, never out of it. On board there is nothing to slide: it looks. */
  panBy(dx: number, dy: number): void {
    if (this._mode === "board") { this.dragLook(dx, dy); return; }
    this.panX.setTarget(this.panX.target + dx); this.panY.setTarget(this.panY.target + dy);
    this.clampPan();
  }
  /** a one-finger / left-button drag, px */
  drag(dx: number, dy: number, degPerPxTurn: number, degPerPxTilt: number): void {
    if (this._mode === "board") { this.dragLook(dx, dy); return; }
    this.rotateBy(-dx * degPerPxTurn * this.dragSign);
    this.tiltTo(-dy * degPerPxTilt, this.held);
  }
  private dragLook(dx: number, dy: number): void { // the scene sticks to the finger
    const k = Math.exp(this.logFov.target) / Math.max(1, this.view.heightPx);
    this.rotateBy((-dx * k) / Math.max(0.2, Math.sin((this.lookTilt.target * Math.PI) / 180)));
    this.tiltBy(dy * k);
  }
  /** face a compass bearing the short way */
  faceBearing(deg: number): void {
    const s = this._mode === "board" ? this.lookYaw : this.yaw;
    const d = (((deg - this.bearingTarget) % 360) + 540) % 360 - 180;
    s.setTarget(s.target + d);
  }
  /** the tilt the view is going to; past 180 or below 0 it is upside down (craftPose.foldTilt) */
  get tiltTarget(): number { return this.tilt.target; }
  /** the compass bearing the view is going to, as the map shows it */
  get bearingTarget(): number {
    if (this._mode === "board") return this.heading + this.lookYaw.target;
    return this.heading + this.yaw.target + (foldTilt(this.tilt.target).over ? 180 : 0);
  }
  /** Is this spot (px from the middle of the map) on the craft as it is drawn? It never claims the whole screen:
   *  however close the view, there is somewhere to tap off it. On board there is no craft to tap. */
  covers(dx: number, dy: number, nowMs: number): boolean {
    if (this._mode === "board") return false;
    const size = MODEL_PIXELS * 2 ** (zoomForRangeKm(Math.exp(this.logR.value), 0, this.vp()) - 4.3);
    const r = clamp(size / 2, 28, 0.35 * Math.min(this.view.widthPx, this.view.heightPx));
    return Math.hypot(dx - this.shiftX(nowMs), dy - this.shiftY(nowMs)) <= r;
  }
  centre(): void { this.panX.setTarget(0); this.panY.setTarget(0); }
  /** back to the plain view of it: centred, north up, the Orbit framing */
  reset(nowMs: number): void { if (!this._mode || !this.last) return; this.go("orbit", this.last, nowMs); this.faceBearing(0); }

  // ── letting go ────────────────────────────────────────────────────────────

  /** Hand back to the ordinary map. Low craft: the same picture, easing only what it cannot draw. High craft:
   *  its picture is mostly sky, which the ordinary map (centre on the ground) cannot hold without a grazing
   *  tilt far below its zoom floor, so the camera stands back over the point below, the craft still in view. */
  release(nowMs: number): void {
    if (!this._mode) return;
    // below the craft, looking up at space, or upside down: there is no such view on the ordinary map, and the straight way out of
    // it runs through the craft. Swing back up around it first.
    if (this.last && this._mode === "craft" && this.board.at(nowMs) <= 0) {
      const f = foldTilt(this.tilt.value);
      if (f.over || f.tilt > TILT_MAX) {
        this._mode = null;
        this.swing = { t0: nowMs, tilt0: this.tilt.value, tilt1: nearestTurn(Math.min(SWING_BACK_TILT, f.tilt), this.tilt.value) };
        return;
      }
    }
    this._mode = null;
    this.letGo(nowMs);
  }
  private letGo(nowMs: number): void {
    const c = this.lastCam;
    if (!c) { this.leave = null; return; }
    const l = readLook(c.at, c.look, c.bearing);
    const fov = Math.exp(this.logFov.value);
    const k = this.last;
    if (k && k.altKm >= HIGH_KM) {
      const rangeKm = Math.exp(this.clampLogR(Math.log(Math.max(Math.exp(this.logR.value), k.altKm * 1.6))));
      this.leave = {
        at: c.at, bearing: l.bearing, roll: c.roll, t0: nowMs, tilt0: l.tilt, tilt1: l.tilt, t: 0, ms: STAND_BACK_MS, sx: this.shiftX(nowMs), sy: this.shiftY(nowMs), fov,
        to: { under: { ...k, altKm: 0 }, rangeKm, tilt: 0 }, // straight above it: the one view of the ground that has the craft in the middle
      };
      return;
    }
    const t1 = groundableTilt(c.at, l.bearing, l.tilt, this.vp(), TILT_MAX - 0.5);
    const sx = this.shiftX(nowMs), sy = this.shiftY(nowMs);
    const still = Math.abs(t1 - l.tilt) < 0.01 && Math.hypot(sx, sy) < 1 && Math.abs(fov - this.baseFov) < 0.05 && c.roll === 0;
    this.leave = { at: c.at, bearing: l.bearing, roll: c.roll, t0: nowMs, tilt0: l.tilt, tilt1: t1, t: 0, ms: still ? 0 : RELEASE_MS * clamp(Math.abs(t1 - l.tilt) / 45, 1, 3), sx, sy, fov, to: null };
  }
  /** Drop it now (the follow itself ended or the layer went). The next frame() is the last. */
  releaseNow(nowMs: number): void {
    this.release(nowMs);
    if (this.swing && this.last) { this.swing.t0 = -Infinity; this.frame(this.last, nowMs); }
    if (this.leave) this.leave.ms = 0;
  }

  private shiftX(now: number): number { return (this.panX.value + this.insX.value) * (1 - this.board.at(now)); }
  private shiftY(now: number): number { return (this.panY.value + this.insY.value) * (1 - this.board.at(now)); }

  // ── the frame ─────────────────────────────────────────────────────────────

  /** Where the camera is this frame, for a craft that is HERE this frame. Null when idle. */
  frame(craft: Craft, nowMs: number): CraftFrame | null {
    let done = false;
    if (this.leave) return this.leaveFrame(nowMs);
    if (!this._mode && !this.swing) return null;
    this.advance(nowMs);
    if (this.swing) {
      const k = smooth((nowMs - this.swing.t0) / SWING_BACK_MS);
      this.tilt.snap(this.swing.tilt0 + (this.swing.tilt1 - this.swing.tilt0) * k);
      if (k >= 1) { this.swing = null; done = true; }
    }
    if (this.last) this.heading = carryBearing(this.last, craft, this.heading);
    this.last = craft;

    const near = this.near.at(nowMs), b = this.board.at(nowMs);
    const aim: Craft = { lonDeg: craft.lonDeg, latDeg: craft.latDeg, altKm: Math.max(0, craft.altKm) };
    const target = near < 1 && this.from ? between(this.from, aim, near) : aim;
    // the distance the user set; below the craft the ground may leave less room than that, and the craft keeps
    // the size the user gave it
    const wanted = Math.exp(this.logR.value + (near < 1 ? this.hump * Math.sin(Math.PI * near) : 0));
    // on board now: the view around it that waits underneath stands the right way up again
    if (b >= 1 && foldTilt(this.tilt.value).over) { this.yaw.snap(this.yaw.value + 180); this.tilt.snap(foldTilt(this.tilt.value).tilt); }
    const { tilt, over } = foldTilt(tiltWithin(this.tilt.value, target.altKm));
    const bearing = this.heading + this.yaw.value + (over ? 180 : 0), roll = over ? 180 : 0;
    // The limit is for passing UNDER the craft. While the view glides up from the ground it was measured from a
    // target still near the ground: from a tilted map that left a hundred metres, and the first frames fell to the
    // surface and back (seen live 2026-12-28: zoom 4.8, 17, 7.6, 4.7). Above the horizon it is measured from the
    // craft, and comes in with the glide; below it nothing changes.
    const above = 1 - smooth((tilt - TILT_MAX) / 12);
    const limited = rangeUnderKm(wanted, Math.max(target.altKm, target.altKm + (aim.altKm - target.altKm) * above), tilt);
    const range = wanted * Math.pow(limited / wanted, 1 - (1 - near) * above);
    const fov = Math.exp(this.logFov.value);
    const sizeZoom = zoomForRangeKm(wanted, 0, this.vp());

    if (b <= 0) {
      this.lastCam = { ...orbitCamera(target, range, bearing, tilt), bearing, roll };
      if (done) this.letGo(nowMs); // back above it: from the next frame the ordinary hand-over
      return {
        pose: { ...orbitPose(target, range, bearing, tilt, this.vp()), roll }, raised: target.altKm > 0,
        shiftX: this.shiftX(nowMs), shiftY: this.shiftY(nowMs), fovDeg: this.baseFov,
        showCraft: true, sizeZoom, released: false,
      };
    }
    // moving into (or out of) the craft: camera place and look direction both travel
    const cam = orbitCamera(target, range, bearing, tilt);
    const p0 = toVec(cam.at), p1 = toVec(craft);
    const at = b >= 1 ? craft : fromVec([p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b, p0[2] + (p1[2] - p0[2]) * b]);
    const l0 = readLook(cam.at, cam.look, bearing);
    const yawB = this.heading + this.lookYaw.value;
    const turn = ((((yawB - l0.bearing) % 360) + 540) % 360) - 180;
    const lookB = l0.bearing + turn * b, lookT = clamp(l0.tilt + (this.lookTilt.value - l0.tilt) * b, 0, SWING_MAX);
    const look = lookVec(at, lookB, lookT);
    const turned = roll * (1 - b);
    this.lastCam = { at, look, bearing: lookB, roll: turned };
    return {
      pose: { ...lookPose(at, look, this.vp(fov), lookB), roll: turned }, raised: true,
      shiftX: this.shiftX(nowMs), shiftY: this.shiftY(nowMs), fovDeg: fov,
      showCraft: b < 0.6, sizeZoom, released: false,
    };
  }

  private leaveFrame(nowMs: number): CraftFrame {
    const L = this.leave!;
    const k = L.ms > 0 ? smooth((nowMs - L.t0) / L.ms) : 1;
    const fov = L.fov + (this.baseFov - L.fov) * k;
    if (L.to) return this.standBack(L.to, L, k, fov);
    const tilt = L.tilt0 + (L.tilt1 - L.tilt0) * k;
    const look = lookVec(L.at, L.bearing, tilt);
    const done = k >= 1;
    const v = this.vp(fov);
    const pose = (done ? groundPose(L.at, look, v, TILT_MAX, L.bearing) : null) ?? lookPose(L.at, look, v, L.bearing);
    if (done) { this.leave = null; pose.elevM = 0; }
    pose.roll = L.roll * (1 - k);
    return {
      pose, raised: !done, shiftX: L.sx * (1 - k), shiftY: L.sy * (1 - k), fovDeg: fov, showCraft: true,
      sizeZoom: pose.zoom - Math.log2(Math.max(1e-3, Math.cos((pose.lat * Math.PI) / 180))), released: done,
    };
  }

  private standBack(to: { under: Craft; rangeKm: number; tilt: number }, L: { at: Craft; bearing: number; roll: number; tilt0: number; sx: number; sy: number }, k: number, fov: number): CraftFrame {
    const shared = { shiftX: L.sx * (1 - k), shiftY: L.sy * (1 - k), fovDeg: fov, showCraft: true, sizeZoom: zoomForRangeKm(to.rangeKm, 0, this.vp()) };
    if (k >= 1) { this.leave = null; return { pose: orbitPose(to.under, to.rangeKm, L.bearing, to.tilt, this.vp()), raised: false, ...shared, released: true }; }
    const end = orbitCamera(to.under, to.rangeKm, L.bearing, to.tilt), p0 = toVec(L.at), p1 = toVec(end.at);
    const at = fromVec([p0[0] + (p1[0] - p0[0]) * k, p0[1] + (p1[1] - p0[1]) * k, p0[2] + (p1[2] - p0[2]) * k]);
    const l1 = readLook(end.at, end.look, L.bearing), turn = ((((l1.bearing - L.bearing) % 360) + 540) % 360) - 180;
    const b = L.bearing + turn * k, look = lookVec(at, b, L.tilt0 + (l1.tilt - L.tilt0) * k);
    return { pose: { ...lookPose(at, look, this.vp(fov), b), roll: L.roll * (1 - k) }, raised: true, ...shared, released: false };
  }
}
