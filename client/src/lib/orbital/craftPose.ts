// CAMERA GEOMETRY AROUND A CRAFT — pure, no MapLibre, no DOM.
//
// Everything is in MapLibre's globe frame (unit sphere, y = north pole, lon 0
// on +z) so a pose computed here is the pose the map draws. Ranges and
// heights are kilometres. "Tilt" is degrees from straight down: 0 looks at the
// ground under the craft, 90 at the horizon line through it, 180 straight up
// (the camera is then below the craft).

import { GLOBE_RADIUS_M } from "./occlusion";

const R_KM = GLOBE_RADIUS_M / 1000;
const D2R = Math.PI / 180;

export type Vec = [number, number, number];

/** What MapLibre is told. elevM = height of the centre; 0 = a point on the ground. */
export interface MapPose { lng: number; lat: number; elevM: number; zoom: number; bearing: number; pitch: number; /** degrees the picture is turned about the view's own axis (MapLibre's roll): 180 = past straight up or down, heels over head */ roll?: number; /** px the middle of the view stands off the middle of the map */ shiftX?: number; shiftY?: number }
export interface Viewport { heightPx: number; fovDeg: number }
export interface Craft { lonDeg: number; latDeg: number; altKm: number }

export const dot = (a: Vec, b: Vec): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: Vec, b: Vec, k = 1): Vec => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: Vec): number => Math.hypot(a[0], a[1], a[2]);
const wrap180 = (d: number): number => ((d + 540) % 360 + 360) % 360 - 180;
export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/**
 * One turn of tilt goes all the way round: 0 straight down, 90 the horizon, 180 straight up, 270 the horizon behind,
 * 360 straight down again. MapLibre knows 0 to 180. Past either end the same view is the other compass way at the
 * tilt counted back, upside down: the two agree exactly at the end itself, so nothing jumps on the way through.
 */
export function foldTilt(tiltDeg: number): { tilt: number; over: boolean } {
  const t = ((tiltDeg % 360) + 360) % 360;
  return t <= 180 ? { tilt: t, over: false } : { tilt: 360 - t, over: true };
}

/** Up, east and north at a longitude/latitude. */
export function frameAt(lonDeg: number, latDeg: number): { up: Vec; east: Vec; north: Vec } {
  const lo = lonDeg * D2R, la = latDeg * D2R;
  const sl = Math.sin(lo), cl = Math.cos(lo), sp = Math.sin(la), cp = Math.cos(la);
  return { up: [sl * cp, sp, cl * cp], east: [cl, 0, -sl], north: [-sl * sp, cp, -cl * sp] };
}

export function toVec(c: Craft): Vec {
  const u = frameAt(c.lonDeg, c.latDeg).up, k = 1 + c.altKm / R_KM;
  return [u[0] * k, u[1] * k, u[2] * k];
}
export function fromVec(v: Vec): Craft {
  const r = len(v);
  return {
    lonDeg: Math.atan2(v[0], v[2]) / D2R,
    latDeg: Math.asin(clamp(v[1] / r, -1, 1)) / D2R,
    altKm: (r - 1) * R_KM,
  };
}

/** The unit view direction at a point, from a compass bearing and a tilt. */
export function lookVec(at: Craft, bearingDeg: number, tiltDeg: number): Vec {
  const f = frameAt(at.lonDeg, at.latDeg), b = bearingDeg * D2R, t = tiltDeg * D2R;
  const h = add([f.north[0] * Math.cos(b), f.north[1] * Math.cos(b), f.north[2] * Math.cos(b)], f.east, Math.sin(b));
  return add([-f.up[0] * Math.cos(t), -f.up[1] * Math.cos(t), -f.up[2] * Math.cos(t)], h, Math.sin(t));
}
/** The compass course from one place to a nearby one. */
export function courseBetween(a: Craft, b: Craft): number {
  const f = frameAt(a.lonDeg, a.latDeg), u = frameAt(b.lonDeg, b.latDeg).up;
  return Math.atan2(dot(u, f.east), dot(u, f.north)) / D2R;
}
/** The bearing and tilt of a direction, read at a point (inverse of lookVec). */
export function readLook(at: Craft, look: Vec, bearingIfDown: number): { bearing: number; tilt: number } {
  const f = frameAt(at.lonDeg, at.latDeg);
  const e = dot(look, f.east), n = dot(look, f.north), u = dot(look, f.up);
  const flat = Math.hypot(e, n);
  return { bearing: flat < 1e-9 ? bearingIfDown : Math.atan2(e, n) / D2R, tilt: Math.atan2(flat, -u) / D2R };
}

// ── zoom <-> range ──────────────────────────────────────────────────────────
// MapLibre keeps the camera a fixed number of PIXELS from its centre, so its
// zoom means "kilometres per pixel at this latitude". The craft's latitude
// changes by up to 160 degrees an orbit; holding the ZOOM would make the
// camera breathe in and out by the cosine of it. The lock holds the RANGE.

const camPx = (v: Viewport): number => (0.5 * Math.max(1, v.heightPx)) / Math.tan((v.fovDeg * D2R) / 2);

export function zoomForRangeKm(rangeKm: number, latDeg: number, v: Viewport): number {
  const cos = Math.max(1e-3, Math.cos(latDeg * D2R));
  return Math.log2((camPx(v) * 2 * Math.PI * R_KM * cos) / (512 * Math.max(1e-6, rangeKm)));
}
export function rangeKmForZoom(zoom: number, latDeg: number, v: Viewport): number {
  const cos = Math.max(1e-3, Math.cos(latDeg * D2R));
  return (camPx(v) * 2 * Math.PI * R_KM * cos) / (512 * Math.pow(2, zoom));
}

// ── under the craft ─────────────────────────────────────────────────────────

/** Closest the camera comes to the ground when it swings below a craft, km. */
export const GROUND_CLEAR_KM = 80;

/**
 * How far from a craft the camera may stand at this tilt. Past 90 degrees it is
 * BELOW the craft looking up, and the ground is in the way: it keeps above the
 * level plane GROUND_CLEAR_KM over the point below the craft. The Earth curves
 * away under that plane, so the Earth is never between the two either. A view
 * from far out has to come a long way in to pass under a low craft, so the limit
 * is eased over the last stretch before, instead of all at the horizon.
 */
export function rangeUnderKm(rangeKm: number, altKm: number, tiltDeg: number): number {
  if (tiltDeg <= EASE_FROM) return rangeKm;
  const plane = (t: number) => Math.max(1e-3, altKm - Math.min(GROUND_CLEAR_KM, 0.4 * altKm)) / Math.cos((180 - t) * D2R);
  const d = PLANE_FROM - tiltDeg;
  const most = d <= 0 ? plane(tiltDeg) : plane(PLANE_FROM) * Math.exp(Math.tan((180 - PLANE_FROM) * D2R) * D2R * d + 0.0015 * d * d);
  const k = 6; // a soft minimum: no corner where the limit takes over
  return Math.pow(Math.pow(rangeKm, -k) + Math.pow(most, -k), -1 / k);
}
const EASE_FROM = 50, PLANE_FROM = 115;

/**
 * How the model stands on screen: the craft flies level along `courseDeg`
 * (model +y away from the Earth, +z forward) and the camera looks at it from
 * wherever it is, so its underside is what shows from below. Column-major.
 */
export function modelRotation(view: { lng: number; lat: number; bearing: number; pitch: number; roll?: number }, craft: { lonDeg: number; latDeg: number }, courseDeg: number): Float32Array {
  const at = { lonDeg: view.lng, latDeg: view.lat, altKm: 0 };
  const look = lookVec(at, view.bearing, view.pitch), up = lookVec(at, view.bearing, view.pitch + 90), right = cross(look, up);
  const y = frameAt(craft.lonDeg, craft.latDeg).up, z = lookVec({ ...craft, altKm: 0 }, courseDeg, 90), x = cross(y, z);
  const c = Math.cos((view.roll ?? 0) * D2R), s = Math.sin((view.roll ?? 0) * D2R);
  const col = (a: Vec) => { const r = dot(right, a), u = dot(up, a); return [r * c - u * s, r * s + u * c, -dot(look, a)]; };
  return new Float32Array([...col(x), ...col(y), ...col(z)]);
}

// ── poses ───────────────────────────────────────────────────────────────────

/** Camera `rangeKm` from the target, looking at it. */
export function orbitPose(target: Craft, rangeKm: number, bearingDeg: number, tiltDeg: number, v: Viewport): MapPose {
  return {
    lng: target.lonDeg, lat: target.latDeg, elevM: Math.max(0, target.altKm) * 1000,
    zoom: zoomForRangeKm(rangeKm, target.latDeg, v), bearing: wrap180(bearingDeg), pitch: tiltDeg,
  };
}

/** Where the camera of an orbit pose is, and which way it looks. */
export function orbitCamera(target: Craft, rangeKm: number, bearingDeg: number, tiltDeg: number): { at: Craft; look: Vec } {
  const look = lookVec(target, bearingDeg, tiltDeg);
  return { at: fromVec(add(toVec(target), look, -rangeKm / R_KM)), look };
}

/** Distance (km) along a ray to the ground, or null when it misses the Earth. */
export function groundRangeKm(from: Craft, look: Vec): number | null {
  const p = toVec(from), b = dot(p, look), c = dot(p, p) - 1;
  const disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  return t > 0 ? t * R_KM : null;
}

/** Deepest zoom the globe draws as a globe; past it MapLibre blends to the flat map. */
export const GLOBE_MAX_ZOOM = 10.9;

/**
 * Camera AT a point, looking along a direction: the view from on board. The
 * map needs a centre to look at, so one is put on the ray, short of the ground
 * and close enough that the Earth's curve does not bend the tilt.
 */
export function lookPose(at: Craft, look: Vec, v: Viewport, bearingIfDown = 0): MapPose {
  const nearest = rangeKmForZoom(GLOBE_MAX_ZOOM, 0, v);
  const ground = groundRangeKm(at, look);
  const range = Math.min(Math.max(nearest, 100), ground != null ? ground * 0.98 : Infinity);
  const c = fromVec(add(toVec(at), look, range / R_KM));
  const l = readLook(c, look, bearingIfDown);
  return {
    lng: c.lonDeg, lat: c.latDeg, elevM: Math.max(0, c.altKm) * 1000,
    zoom: zoomForRangeKm(range, c.latDeg, v), bearing: l.bearing, pitch: l.tilt,
  };
}

/**
 * The same picture with the centre back on the ground, for handing the camera
 * to the ordinary map. Null when the view does not meet the ground at a tilt
 * the map allows (looking past the Earth's edge).
 */
export function groundPose(at: Craft, look: Vec, v: Viewport, maxPitch: number, bearingIfDown = 0): MapPose | null {
  const range = groundRangeKm(at, look);
  if (range == null) return null;
  const g = fromVec(add(toVec(at), look, range / R_KM));
  const l = readLook(g, look, bearingIfDown);
  if (l.tilt > maxPitch) return null;
  return { lng: g.lonDeg, lat: g.latDeg, elevM: 0, zoom: zoomForRangeKm(range, g.latDeg, v), bearing: l.bearing, pitch: l.tilt };
}

/** The steepest tilt at or below `tiltDeg` from which groundPose exists (0 always does). */
export function groundableTilt(at: Craft, bearingDeg: number, tiltDeg: number, v: Viewport, maxPitch: number): number {
  const ok = (t: number) => groundPose(at, lookVec(at, bearingDeg, t), v, maxPitch) != null;
  if (ok(tiltDeg)) return tiltDeg;
  let lo = 0, hi = tiltDeg;
  for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (ok(m)) lo = m; else hi = m; }
  return lo;
}

/** Great-circle step from a to b; heights are interpolated by the same k. */
export function between(a: Craft, b: Craft, k: number): Craft {
  const ua = frameAt(a.lonDeg, a.latDeg).up, ub = frameAt(b.lonDeg, b.latDeg).up;
  const w = Math.acos(clamp(dot(ua, ub), -1, 1));
  const alt = a.altKm + (b.altKm - a.altKm) * k;
  if (w < 1e-9 || k >= 1) return { ...(k >= 1 ? b : { lonDeg: b.lonDeg, latDeg: b.latDeg }), altKm: alt } as Craft;
  const s = Math.sin(w), ka = Math.sin((1 - k) * w) / s, kb = Math.sin(k * w) / s;
  const m = fromVec([ua[0] * ka + ub[0] * kb, ua[1] * ka + ub[1] * kb, ua[2] * ka + ub[2] * kb]);
  return { lonDeg: m.lonDeg, latDeg: m.latDeg, altKm: alt };
}
export function arcKm(a: Craft, b: Craft): number {
  return Math.acos(clamp(dot(frameAt(a.lonDeg, a.latDeg).up, frameAt(b.lonDeg, b.latDeg).up), -1, 1)) * R_KM;
}
