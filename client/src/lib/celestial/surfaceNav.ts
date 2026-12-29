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
// with the finger at any height. The lean has a ceiling that comes down as the body becomes an object in space again.
//
// NOTHING TURNS BY ITSELF ON THE WAY IN (owner, 2026-12-29: "when i zoon into the moon it does this weird turny
// thing"). The lean and heading used to be kept whole and faded with height, so the 48 degrees a site visit left behind
// came back over the next zoom in, wherever that was. The ceiling now takes them away for good on the way out. And
// "level" is measured from the ecliptic pole, where that direction is undefined: a zoom over a pole spun the ground by
// up to 50 degrees in one frame. keepTurn() hands the turn to the heading there, so the ground keeps its direction.

export interface Vec3 { x: number; y: number; z: number }
export interface Basis { f: Vec3; r: Vec3; u: Vec3 }
export interface SurfacePose { n: Vec3; dist: number; tiltDeg: number; headingDeg: number }

const D2R = Math.PI / 180;
export const MAX_TILT_DEG = 82;
/** The camera may lean fully below LO radii of altitude and not at all above HI. */
export const TILT_FADE_LO_R = 0.35;
export const TILT_FADE_HI_R = 1.6;
/** The far-view turn rate, degrees per pixel; near the ground the rate follows the height instead. */
export const FAR_DRAG_DEG_PER_PX = 0.25;

const mul = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const unit = (a: Vec3): Vec3 => mul(a, 1 / (Math.hypot(a.x, a.y, a.z) || 1));

/** 1 near the ground, 0 out in space. */
export function tiltWeight(dist: number, R: number): number {
  const t = Math.max(0, Math.min(1, ((dist - R) / R - TILT_FADE_LO_R) / (TILT_FADE_HI_R - TILT_FADE_LO_R)));
  return 1 - t * t * (3 - 2 * t);
}

/** The furthest the camera may lean at this distance, degrees. */
export const leanCeilingDeg = (dist: number, R: number): number => MAX_TILT_DEG * tiltWeight(dist, R);

/** Right and up of a level camera straight above `n`. */
function levelAxes(n: Vec3, upRef: Vec3): { r: Vec3; u: Vec3 } {
  let r = cross(mul(n, -1), upRef);
  if (Math.hypot(r.x, r.y, r.z) < 1e-6) r = cross(mul(n, -1), Math.abs(upRef.x) < 0.9 ? { x: 1, y: 0, z: 0 } : { x: 0, y: 0, z: 1 });
  r = unit(r);
  return { r, u: unit(cross(r, mul(n, -1))) };
}

/** Camera offset from the body's centre and its axes. `upRef` levels the view at heading 0 (the ecliptic pole). With
 *  no tilt and no heading this is exactly the centred orbit camera the space frame always had. */
export function surfaceCamera(p: SurfacePose, R: number, upRef: Vec3): { off: Vec3; basis: Basis } {
  const { r: r0, u: u0 } = levelAxes(p.n, upRef);
  const H = p.headingDeg * D2R, T = p.tiltDeg * D2R;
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

/** Below this latitude (degrees from the up reference's equator) north stays up; above HI the ground keeps its turn. */
export const KEEP_TURN_LO_DEG = 35;
export const KEEP_TURN_HI_DEG = 60;
export function keepTurnShare(n: Vec3, upRef: Vec3): number {
  const lat = Math.asin(Math.min(1, Math.abs(dot(n, upRef)))) / D2R;
  const t = Math.max(0, Math.min(1, (lat - KEEP_TURN_LO_DEG) / (KEEP_TURN_HI_DEG - KEEP_TURN_LO_DEG)));
  return t * t * (3 - 2 * t);
}

const wrap180 = (d: number): number => ((d % 360) + 540) % 360 - 180;

/** The heading over `to` that shows the ground turned as it was over `from`. share 0 leaves the heading, 1 is whole. */
export function keepTurn(from: Vec3, to: Vec3, headingDeg: number, upRef: Vec3, share: number): number {
  if (share <= 0) return headingDeg;
  const a = levelAxes(from, upRef), b = levelAxes(to, upRef), H = headingDeg * D2R;
  const ahead = carry(add(mul(a.u, Math.cos(H)), mul(a.r, Math.sin(H))), from, to);
  return wrap180(headingDeg + wrap180(Math.atan2(dot(ahead, b.r), dot(ahead, b.u)) / D2R - headingDeg) * share);
}

/** A move of the ground point from `p.n` to `n`, with the heading that goes with it. */
export function moveTo(p: SurfacePose, n: Vec3, upRef: Vec3): SurfacePose {
  return { ...p, n, headingDeg: keepTurn(p.n, n, p.headingDeg, upRef, keepTurnShare(n, upRef)) };
}

/** Pull a cursor near the edge of the disc inward. Out there a pixel is many degrees of ground, and holding it rolled
 *  the globe 15 degrees a notch. */
export const HOLD_DISC_SHARE = 0.75;
export function holdPoint(dist: number, R: number, k: number, dx: number, dy: number): { dx: number; dy: number } {
  const most = (HOLD_DISC_SHARE * k) / Math.sqrt(Math.max(1e-9, (dist / R) ** 2 - 1)), l = Math.hypot(dx, dy);
  return l > most ? { dx: (dx / l) * most, dy: (dy / l) * most } : { dx, dy };
}

/** Move the pose so that ground point `g` sits under the screen point again. Three passes settle well under a pixel;
 *  a cursor off the body changes nothing. */
export function holdGround(p: SurfacePose, R: number, upRef: Vec3, k: number, dx: number, dy: number, g: Vec3): SurfacePose {
  let q = p;
  for (let i = 0; i < 3; i++) {
    const now = groundUnder(q, R, upRef, k, dx, dy);
    if (!now) return i ? q : p;
    q = moveTo(q, carry(q.n, now, g), upRef);
  }
  return q;
}

/** Degrees of turn per pixel of drag: the ground follows the finger near a body, the familiar fixed rate far out. */
export function dragDegPerPx(dist: number, R: number, k: number): number {
  return Math.min(FAR_DRAG_DEG_PER_PX, (Math.max(0, dist - R) / (Math.max(1, k) * R)) / D2R);
}

/** A drag near the ground, as degrees over the ground along the camera's own right and ahead (the finger's direction
 *  reversed: the camera goes against it, so the ground goes with it). */
export function dragOverGround(dx: number, dy: number, p: SurfacePose, R: number, k: number): { right: number; ahead: number } {
  const rate = dragDegPerPx(p.dist, R, k);
  // tilted ground runs away from you: a pixel up covers more of it
  return { right: -dx * rate, ahead: (dy * rate) / Math.max(0.3, Math.cos(p.tiltDeg * D2R)) };
}

/** Go that far over the ground, over a pole as over anywhere else. */
export function goOver(p: SurfacePose, right: number, ahead: number, upRef: Vec3): SurfacePose {
  const l = Math.hypot(right, ahead);
  if (l < 1e-12) return p;
  const { r, u } = levelAxes(p.n, upRef), H = p.headingDeg * D2R;
  const e = (right * Math.cos(H) + ahead * Math.sin(H)) / l, n = (ahead * Math.cos(H) - right * Math.sin(H)) / l;
  const a = l * D2R;
  return moveTo(p, unit(add(mul(p.n, Math.cos(a)), mul(add(mul(r, e), mul(u, n)), Math.sin(a)))), upRef);
}
