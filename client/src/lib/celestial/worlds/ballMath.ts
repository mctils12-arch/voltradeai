// ballMath: where a ball lies in a camera's picture, in doubles, so that the graphics chip only ever sees small numbers: at
// 1000 radii its own arithmetic would lose the edge. Pure.
import type { MoonView, Vec3 } from "../moonGlobeMath.ts";

const D = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const less = (a: Vec3, b: Vec3, k: number): Vec3 => ({ x: a.x - b.x * k, y: a.y - b.y * k, z: a.z - b.z * k });

export interface BallFrame {
  /** eye to the middle, radii. */
  dist: number;
  /** toward the middle; its share of "into the picture". */
  c: Vec3; into: number;
  /** where the middle is in the picture, in tangents right and up. */
  x: number; y: number;
  /** the picture's right and up without their part along c, and that part. */
  a: Vec3; b: Vec3; rc: number; uc: number;
  /** close enough (or the middle is behind the camera): start the rays at the eye itself. */
  near: boolean;
}
export function ballFrame(v: Pick<MoonView, "eye" | "r" | "u" | "f">): BallFrame {
  const dist = Math.hypot(v.eye.x, v.eye.y, v.eye.z) || 1e-9;
  const c = { x: -v.eye.x / dist, y: -v.eye.y / dist, z: -v.eye.z / dist };
  const into = D(c, v.f), rc = D(c, v.r), uc = D(c, v.u);
  return { dist, c, into, x: rc / into, y: uc / into, a: less(v.r, c, rc), b: less(v.u, c, uc), rc, uc, near: dist < 6 || into < 0.3 };
}

export interface BallBox { x: number; y: number; w: number; h: number }
/** The part of the window everything within `reach` radii falls in, css px, a little generous; null = all of it. */
export function ballBox(v: Pick<MoonView, "k" | "cx" | "cy" | "w" | "h">, f: BallFrame, reach: number): BallBox | null {
  if (f.dist <= reach * 1.05 || f.into < 0.3) return null;
  // the cone round the ball, cut by the picture: wider the further it is off the middle
  const sin = reach / f.dist, half = Math.asin(sin), off = Math.acos(Math.min(1, f.into));
  if (off + half > 1.35) return null;
  const r = Math.max(Math.tan(off + half) - Math.tan(off), Math.tan(off) - Math.tan(off - half)) * v.k + 2;
  const x = v.cx + f.x * v.k, y = v.cy - f.y * v.k;
  const x0 = Math.max(0, Math.floor(x - r)), y0 = Math.max(0, Math.floor(y - r)), x1 = Math.min(v.w, Math.ceil(x + r)), y1 = Math.min(v.h, Math.ceil(y + r));
  return { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
}

/** Middle to surface in a direction (planetocentric), for a body of the given half-lengths, in the same unit. */
export function surfaceRadius(lonDeg: number, latDeg: number, axes: readonly number[]): number {
  const la = (latDeg * Math.PI) / 180, lo = (lonDeg * Math.PI) / 180;
  return 1 / Math.hypot((Math.cos(la) * Math.cos(lo)) / axes[0], (Math.cos(la) * Math.sin(lo)) / axes[1], Math.sin(la) / axes[2]);
}

/** The way to look at a ringed body from: `dir` (body to camera, unit) kept at least `minDeg` off the plane of its rings, on
 *  the side the Sun shines on. */
export function awayFromRings(dir: Vec3, axis: Vec3, toSun: Vec3, minDeg: number): Vec3 {
  const side = D(toSun, axis) < 0 ? -1 : 1, up = side * D(dir, axis), sin = Math.sin((minDeg * Math.PI) / 180);
  if (up >= sin) return dir;
  const flat = less(dir, axis, D(dir, axis)), l = Math.hypot(flat.x, flat.y, flat.z);
  if (l < 1e-9) return { x: axis.x * side, y: axis.y * side, z: axis.z * side };
  return less({ x: (flat.x / l) * Math.sqrt(1 - sin * sin), y: (flat.y / l) * Math.sqrt(1 - sin * sin), z: (flat.z / l) * Math.sqrt(1 - sin * sin) }, axis, -side * sin);
}
