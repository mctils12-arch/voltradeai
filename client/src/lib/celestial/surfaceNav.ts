// surfaceNav — moving over a solid body the way Google Earth moves over the ground. Pure maths, used by spaceFrame.
//
// WHAT WAS WRONG (measured on the live site, 2026-12-27). Zooming toward the cursor slid the look-at point sideways,
// up to 1.2 radii, while the zoom floor was measured from that point: eighteen notches INTO a crater from 378 miles
// ended 812 miles up. And a drag turned the globe a fixed 0.25 degrees per pixel at every height, so 20 miles above
// the Moon one pixel of finger was nearly five miles of ground, and it turned the globe AGAINST the finger (a drag of
// 40 px right moved the Apollo 11 marker 337 px left).
//
// THE MODEL. The camera hangs over one ground point `n` (unit, body to camera) at `dist` from the centre; `tilt` and
// `heading` lean it about that point. Zoom keeps the ground under the cursor under the cursor. A drag moves the ground
// with the finger at any height. Tilt and heading fade out as the body becomes an object in space again, so the same
// pose runs continuously from the surface to the far planets.

export interface Vec3 { x: number; y: number; z: number }
export interface Basis { f: Vec3; r: Vec3; u: Vec3 }
export interface SurfacePose { n: Vec3; dist: number; tiltDeg: number; headingDeg: number }

const D2R = Math.PI / 180;
export const MAX_TILT_DEG = 82;
/** Tilt is whole below LO radii of altitude and gone above HI. */
export const TILT_FADE_LO_R = 0.35;
export const TILT_FADE_HI_R = 1.6;
/** The far-view turn rate, degrees per pixel; near the ground the rate follows the height instead. */
export const FAR_DRAG_DEG_PER_PX = 0.25;

const mul = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const unit = (a: Vec3): Vec3 => mul(a, 1 / (Math.hypot(a.x, a.y, a.z) || 1));

/** How much of the chosen tilt applies at this distance, 0..1. */
export function tiltWeight(dist: number, R: number): number {
  const t = Math.max(0, Math.min(1, ((dist - R) / R - TILT_FADE_LO_R) / (TILT_FADE_HI_R - TILT_FADE_LO_R)));
  return 1 - t * t * (3 - 2 * t);
}

/** Camera offset from the body's centre and its axes. `upRef` levels the view at heading 0 (the ecliptic pole). With
 *  no tilt and no heading this is exactly the centred orbit camera the space frame always had. */
export function surfaceCamera(p: SurfacePose, R: number, upRef: Vec3): { off: Vec3; basis: Basis } {
  let r0 = cross(mul(p.n, -1), upRef);
  if (Math.hypot(r0.x, r0.y, r0.z) < 1e-6) r0 = cross(mul(p.n, -1), Math.abs(upRef.x) < 0.9 ? { x: 1, y: 0, z: 0 } : { x: 0, y: 0, z: 1 });
  r0 = unit(r0);
  const u0 = unit(cross(r0, mul(p.n, -1)));
  const w = tiltWeight(p.dist, R);
  const H = p.headingDeg * w * D2R, T = p.tiltDeg * w * D2R;
  const ahead = add(mul(u0, Math.cos(H)), mul(r0, Math.sin(H)));
  const r = add(mul(r0, Math.cos(H)), mul(u0, -Math.sin(H)));
  const back = add(mul(p.n, Math.cos(T)), mul(ahead, -Math.sin(T)));
  return {
    off: add(mul(p.n, R), mul(back, p.dist - R)),
    basis: { f: mul(back, -1), r, u: add(mul(ahead, Math.cos(T)), mul(p.n, Math.sin(T))) },
  };
}

/** The unit ground direction under a screen point (px from the view centre, y up), or null when it misses the body. */
export function groundUnder(p: SurfacePose, R: number, upRef: Vec3, k: number, dx: number, dy: number): Vec3 | null {
  const { off, basis } = surfaceCamera(p, R, upRef);
  const d = unit(add(add(mul(basis.r, dx / k), mul(basis.u, dy / k)), basis.f));
  const b = dot(off, d), c = dot(off, off) - R * R, disc = b * b - c;
  if (disc < 0) return null;
  // c / (-b + sqrt) keeps the near root exact when the camera almost touches the ground
  const den = -b + Math.sqrt(disc);
  const t = den !== 0 ? c / den : -1;
  return t > 0 ? unit(add(off, mul(d, t))) : null;
}

/** Turn `v` by the rotation that carries unit `from` onto unit `to`. */
export function carry(v: Vec3, from: Vec3, to: Vec3): Vec3 {
  const ax = cross(from, to), s = Math.hypot(ax.x, ax.y, ax.z), c = dot(from, to);
  if (s < 1e-15) return v;
  const a = mul(ax, 1 / s);
  return unit(add(add(mul(v, c), mul(cross(a, v), s)), mul(a, dot(a, v) * (1 - c))));
}

/** Move the pose so that ground point `g` sits under the screen point again. Three passes settle well under a pixel;
 *  a cursor off the body changes nothing. */
export function holdGround(p: SurfacePose, R: number, upRef: Vec3, k: number, dx: number, dy: number, g: Vec3): SurfacePose {
  let q = p;
  for (let i = 0; i < 3; i++) {
    const now = groundUnder(q, R, upRef, k, dx, dy);
    if (!now) return i ? q : p;
    q = { ...q, n: carry(q.n, now, g) };
  }
  return q;
}

/** Degrees of turn per pixel of drag: the ground follows the finger near a body, the familiar fixed rate far out. */
export function dragDegPerPx(dist: number, R: number, k: number): number {
  return Math.min(FAR_DRAG_DEG_PER_PX, (Math.max(0, dist - R) / (Math.max(1, k) * R)) / D2R);
}

/** A screen drag turned into yaw (about the up reference) and pitch, for the heading and tilt in force. */
export function dragToTurn(dx: number, dy: number, p: SurfacePose, R: number, k: number, upRef: Vec3): { yaw: number; pitch: number } {
  const w = tiltWeight(p.dist, R), H = p.headingDeg * w * D2R, T = p.tiltDeg * w * D2R;
  const rate = dragDegPerPx(p.dist, R, k);
  const sy = dy / Math.max(0.3, Math.cos(T));          // tilted ground runs away from you: a pixel up covers more of it
  const east = dx * Math.cos(H) - sy * Math.sin(H), north = dx * Math.sin(H) + sy * Math.cos(H);
  const sinPolar = Math.sqrt(Math.max(0, 1 - dot(p.n, upRef) ** 2));
  const near = rate < FAR_DRAG_DEG_PER_PX;             // meridians close up toward the pole; far out keep the old feel
  // the camera turns against the finger, so the ground goes with it
  return { yaw: (-east * rate) / (near ? Math.max(0.12, sinPolar) : 1), pitch: -north * rate };
}
