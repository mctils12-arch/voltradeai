// orbitCurve — an orbit drawn as the curve it is, at any zoom.
//
// WHY (owner, 2026-12-29, with a picture of the Moon's path as straight pieces with corners: "how are we drawing the
// lines in space are they like that not curved ?"). An orbit was 96 or 192 points joined by straight lines. For our Moon
// one piece is 25,000 km long and leaves the real path by up to 206 km: a corner as soon as you are close.
//
// WHAT THIS DOES. The same points are kept as a coarse line. Where a piece is on the screen and would bend away from its
// straight line by more than a third of a pixel, it is halved at the real position for that moment, and again, until it
// does not. Every added point is the body's own ephemeris; nothing is smoothed or guessed. Off the screen nothing is
// added, so the work follows what you see. Points are kept: a still view costs nothing new.
//
// THE LINE IS TIED TO NOW. The points run from half a period before to half a period after the moment shown, so the path
// goes exactly through the body and the trail behind it is where it really came from. An orbit does not quite close (the
// Moon misses its own start by 10,000 km a month); that join is now on the far side, as far from the body as it can be.
//
// Pure maths, no DOM: `path` is anything with moveTo and lineTo.

export interface CurveView {
  /** camera position and axes (right, up, forward), the line's own space. */
  x: number; y: number; z: number;
  r: { x: number; y: number; z: number }; u: { x: number; y: number; z: number }; f: { x: number; y: number; z: number };
  /** pixels per unit slope, the principal point and the size of the picture. */
  k: number; cx: number; cy: number; w: number; h: number;
}
export interface CurvePath { moveTo(x: number, y: number): void; lineTo(x: number, y: number): void }

/** how far a straight piece may leave the curve, px. */
export const CURVE_TOL_PX = 0.35;
const MAX_LEVEL = 16;
const SPAN = 1 << MAX_LEVEL;
const EDGE_PX = 40;
/** added points kept per orbit before the store starts afresh (3 numbers and a key each, about 0.5 MB). */
const KEEP = 6000;

type At = (timeMs: number, out: Float64Array, o: number) => void;

export class OrbitCurve {
  readonly stepMs: number;
  private raw: Float64Array;                        // real positions
  private pts: Float64Array;                        // where they are drawn (the same array when nothing is compressed)
  private slot: Float64Array;                       // which piece index each kept point belongs to
  private extra = new Map<number, Float64Array>();
  private mid = NaN;
  private full = false;
  /** real positions worked out so far (the cost of this module, for the tests and the timing). */
  evals = 0;
  /** farthest point worked out so far, metres. */
  maxR = 0;

  /** `at` writes the real position for a moment, relative to the parent (or to the Sun); `place` moves a real position
   *  in the buffer to where it is drawn (the distance slider), nothing when they are the same. */
  constructor(private at: At, readonly periodMs: number, readonly n: number, private place?: (p: Float64Array, o: number) => void) {
    this.stepMs = periodMs / n;
    this.raw = new Float64Array(n * 3);
    this.pts = place ? new Float64Array(n * 3) : this.raw;
    this.slot = new Float64Array(n).fill(NaN);
  }

  /** The distance slider moved: the real positions stay, only their places change. */
  replace(): void {
    this.extra.clear();
    if (this.place) for (let o = 0; o < this.raw.length; o += 3) this.put(o);
  }
  private put(o: number): void {
    this.pts[o] = this.raw[o]; this.pts[o + 1] = this.raw[o + 1]; this.pts[o + 2] = this.raw[o + 2];
    this.place!(this.pts, o);
  }

  /** Have the coarse points for the period around `nowMs`; true when all were there or fitted in `budget`. */
  ready(nowMs: number, budget = Infinity): boolean {
    const mid = Math.floor(nowMs / this.stepMs);
    if (mid === this.mid && this.full) return true;
    this.mid = mid;
    this.full = false;
    const i0 = this.mid - (this.n >> 1) + 1;
    // nearest the body first, so a short budget leaves only the far side for the next frame
    for (let d = 0; d < this.n; d++) {
      const i = this.mid + (d & 1 ? (d + 1) >> 1 : -(d >> 1));
      if (i < i0 || i >= i0 + this.n) continue;
      const s = ((i % this.n) + this.n) % this.n;
      if (this.slot[s] === i) continue;
      if (budget-- <= 0) return false;
      const o = s * 3;
      this.at(i * this.stepMs, this.raw, o);
      this.maxR = Math.max(this.maxR, Math.hypot(this.raw[o], this.raw[o + 1], this.raw[o + 2]));
      if (this.place) this.put(o);
      this.evals++;
      this.slot[s] = i;
    }
    return this.full = true;
  }

  /** the point `part`/SPAN of the way along piece i. */
  private point(i: number, part: number): Float64Array {
    const key = i * SPAN + part;
    let p = this.extra.get(key);
    if (!p) {
      if (this.extra.size >= KEEP) this.extra.clear();
      p = new Float64Array(3);
      this.at((i + part / SPAN) * this.stepMs, p, 0);
      this.place?.(p, 0);
      this.evals++;
      this.extra.set(key, p);
    }
    return p;
  }

  /**
   * Draw the path from `fromMs` to `toMs` (both inside the period around the moment given to ready()), moved by the
   * parent's place. `body` is where the body is drawn, `bodyMs` its moment: the line passes through that point.
   * Returns the pieces drawn. The caller strokes.
   */
  draw(path: CurvePath, v: CurveView, px: number, py: number, pz: number, bodyMs: number, body: { x: number; y: number; z: number } | null, fromMs = -Infinity, toMs = Infinity): number {
    const i0 = this.mid - (this.n >> 1) + 1, i1 = i0 + this.n - 1, whole = fromMs === -Infinity && toMs === Infinity;
    const ox = v.x - px, oy = v.y - py, oz = v.z - pz;
    const tw = Math.hypot(v.k, Math.max(v.cx, v.w - v.cx) + EDGE_PX), th = Math.hypot(v.k, Math.max(v.cy, v.h - v.cy) + EDGE_PX);
    const sw = (Math.max(v.cx, v.w - v.cx) + EDGE_PX) / tw, cw = v.k / tw, sh = (Math.max(v.cy, v.h - v.cy) + EDGE_PX) / th, ch = v.k / th;
    let drawn = 0, lastX = NaN, lastY = NaN;
    const line = (ax: number, ay: number, az: number, bx: number, by: number, bz: number): void => {
      // to camera axes, cut at the eye's plane, then at the picture's edge (a far-off end would be millions of px away)
      let x0 = (ax - ox) * v.r.x + (ay - oy) * v.r.y + (az - oz) * v.r.z, y0 = (ax - ox) * v.u.x + (ay - oy) * v.u.y + (az - oz) * v.u.z, z0 = (ax - ox) * v.f.x + (ay - oy) * v.f.y + (az - oz) * v.f.z;
      let x1 = (bx - ox) * v.r.x + (by - oy) * v.r.y + (bz - oz) * v.r.z, y1 = (bx - ox) * v.u.x + (by - oy) * v.u.y + (bz - oz) * v.u.z, z1 = (bx - ox) * v.f.x + (by - oy) * v.f.y + (bz - oz) * v.f.z;
      const near = 1e-6 * (Math.abs(x0) + Math.abs(y0) + Math.abs(z0) + Math.abs(x1) + Math.abs(y1) + Math.abs(z1)) + 1e-9;
      if (z0 < near && z1 < near) return;
      if (z0 < near) { const t = (near - z0) / (z1 - z0); x0 += (x1 - x0) * t; y0 += (y1 - y0) * t; z0 = near; }
      else if (z1 < near) { const t = (near - z1) / (z0 - z1); x1 += (x0 - x1) * t; y1 += (y0 - y1) * t; z1 = near; }
      let sx0 = v.cx + (v.k * x0) / z0, sy0 = v.cy - (v.k * y0) / z0, sx1 = v.cx + (v.k * x1) / z1, sy1 = v.cy - (v.k * y1) / z1;
      const dx = sx1 - sx0, dy = sy1 - sy0;
      const L = -EDGE_PX, Rx = v.w + EDGE_PX, By = v.h + EDGE_PX;
      let t0 = 0, t1 = 1;
      if (sx0 < L || sx0 > Rx || sy0 < L || sy0 > By || sx1 < L || sx1 > Rx || sy1 < L || sy1 > By) {
        for (let e = 0; e < 4; e++) {
          const p = e === 0 ? -dx : e === 1 ? dx : e === 2 ? -dy : dy;
          const q = e === 0 ? sx0 - L : e === 1 ? Rx - sx0 : e === 2 ? sy0 - L : By - sy0;
          if (p === 0) { if (q < 0) return; continue; }
          const t = q / p;
          if (p < 0) { if (t > t1) return; if (t > t0) t0 = t; } else { if (t < t0) return; if (t < t1) t1 = t; }
        }
      }
      const cut1 = t1 < 1;
      sx1 = sx0 + dx * t1; sy1 = sy0 + dy * t1; sx0 += dx * t0; sy0 += dy * t0;
      if (t0 > 0 || !(Math.abs(sx0 - lastX) < 1e-6 && Math.abs(sy0 - lastY) < 1e-6)) path.moveTo(sx0, sy0);
      path.lineTo(sx1, sy1);
      drawn++;
      lastX = cut1 ? NaN : sx1; lastY = cut1 ? NaN : sy1;
    };
    /** one piece, halved while it is seen to bend. */
    const go = (i: number, p0: number, p1: number, a: Float64Array, ao: number, b: Float64Array, bo: number): void => {
      const s0 = (i + p0 / SPAN) * this.stepMs, s1 = (i + p1 / SPAN) * this.stepMs;
      if (s1 <= fromMs || s0 >= toMs) return;
      const ax = a[ao], ay = a[ao + 1], az = a[ao + 2], bx = b[bo], by = b[bo + 1], bz = b[bo + 2];
      const chord2 = (bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2;
      const sag = (chord2 / (8 * Math.max(1e-9, Math.sqrt(Math.min(ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz))))) * 1.7;
      const rad = Math.sqrt(chord2) / 2 + sag;
      const mx = (ax + bx) / 2 - ox, my = (ay + by) / 2 - oy, mz = (az + bz) / 2 - oz;
      const cz = mx * v.f.x + my * v.f.y + mz * v.f.z;
      if (cz < -rad) return;
      const cx = Math.abs(mx * v.r.x + my * v.r.y + mz * v.r.z), cy = Math.abs(mx * v.u.x + my * v.u.y + mz * v.u.z);
      if (cx * cw - cz * sw > rad || cy * ch - cz * sh > rad) return;     // wholly beside the picture
      const part = (p0 + p1) >> 1, z = cz - rad;
      const cuts = (s0 < fromMs && s1 > fromMs) || (s0 < toMs && s1 > toMs);
      if (p1 - p0 > 1 && (z <= 0 || (sag * v.k) / z > CURVE_TOL_PX || (cuts && (rad * v.k) / z > 1))) {
        const m = this.point(i, part);
        go(i, p0, part, a, ao, m, 0);
        go(i, part, p1, m, 0, b, bo);
        return;
      }
      if (body && s0 <= bodyMs && bodyMs < s1) {
        const qx = body.x - px, qy = body.y - py, qz = body.z - pz;
        line(ax, ay, az, qx, qy, qz);
        if (bodyMs < toMs) line(qx, qy, qz, bx, by, bz);
        return;
      }
      line(ax, ay, az, bx, by, bz);
    };
    const n = this.n;
    for (let i = i0, a = ((i0 % n) + n) % n; i < i1; i++) {
      const b = a + 1 === n ? 0 : a + 1;
      if (this.slot[a] === i && this.slot[b] === i + 1) go(i, 0, SPAN, this.pts, a * 3, this.pts, b * 3);   // else: next frame
      a = b;
    }
    if (whole) {                                                                     // the join, on the far side
      const a = ((i1 % n) + n) % n, b = ((i0 % n) + n) % n, p = this.pts;
      if (this.slot[a] === i1 && this.slot[b] === i0) line(p[a * 3], p[a * 3 + 1], p[a * 3 + 2], p[b * 3], p[b * 3 + 1], p[b * 3 + 2]);
    }
    return drawn;
  }
}
