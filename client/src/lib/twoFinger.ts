// TWO-FINGER GESTURES WHILE FOLLOWING — pinch, twist and two-finger tilt as
// goals for the camera rig.
//
// WHY: following a plane writes the camera every frame, and MapLibre's jumpTo
// begins with stop(), which cancels whatever its own gesture handlers are in
// the middle of. On a phone a pinch therefore died on the frame after it
// began: a followed plane could not be zoomed with two fingers at all. While
// a follow is on, the rig reads the fingers itself and stays the only writer.
//
// Same feel as MapLibre's own handlers (twist threshold, tilt rate, the
// up-drag that tilts toward the horizon); the pinch goes through zoomInput's
// one pinch rule. Pointer Events in, deltas out. Pure: no DOM, no map.

import { centroid, pinchToLogDelta, spread } from "../render/zoomInput.ts";

interface Pt { x: number; y: number }

/** degrees two fingers must turn before a pinch also rotates */
export const TWIST_START_DEG = 10;
/** px both fingers must travel the same way before it is a tilt */
export const TILT_START_PX = 6;
/** tilt per px of two-finger vertical drag (MapLibre's rate) */
export const TILT_DEG_PER_PX = 0.5;

export interface TwoFingerDelta {
  /** zoom levels (+ = in) */
  zoom: number;
  bearing: number;
  pitch: number;
}

export class TwoFingerGesture {
  private readonly pts = new Map<number, Pt>();
  private start: { a: Pt; b: Pt; d: number; ang: number } | null = null;
  private last: { d: number; ang: number; c: Pt } | null = null;
  private mode: "undecided" | "zoom" | "tilt" = "undecided";
  private twisting = false;

  get active(): boolean { return this.pts.size === 2; }

  down(id: number, x: number, y: number): void {
    this.pts.set(id, { x, y });
    this.restart();
  }

  up(id: number): void {
    this.pts.delete(id);
    this.restart();
  }

  clear(): void {
    this.pts.clear();
    this.restart();
  }

  private pair(): { a: Pt; b: Pt; d: number; ang: number } | null {
    if (this.pts.size !== 2) return null;
    const [a, b] = Array.from(this.pts.values());
    return { a: { ...a }, b: { ...b }, d: spread(a, b), ang: (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI };
  }

  private restart(): void {
    this.start = this.pair();
    this.last = this.start && { d: this.start.d, ang: this.start.ang, c: centroid(this.start.a, this.start.b) };
    this.mode = "undecided";
    this.twisting = false;
  }

  /** a finger moved; null = nothing to apply (yet) */
  move(id: number, x: number, y: number): TwoFingerDelta | null {
    const p = this.pts.get(id);
    if (!p) return null;
    p.x = x;
    p.y = y;
    const now = this.pair();
    if (!now || !this.start || !this.last) return null;
    if (this.mode === "undecided") {
      const da = now.a.y - this.start.a.y, db = now.b.y - this.start.b.y;
      const grew = Math.abs(now.d - this.start.d);
      const together = Math.min(Math.abs(da), Math.abs(db)) >= TILT_START_PX && Math.sign(da) === Math.sign(db);
      if (together && grew < Math.abs(da + db) / 2) this.mode = "tilt";
      else if (grew >= TILT_START_PX || Math.abs(turn(now.ang - this.start.ang)) >= TWIST_START_DEG) this.mode = "zoom";
      else return null;
    }
    const c = centroid(now.a, now.b);
    const prev = this.last;
    this.last = { d: now.d, ang: now.ang, c };
    if (this.mode === "tilt") return { zoom: 0, bearing: 0, pitch: -(c.y - prev.c.y) * TILT_DEG_PER_PX };
    if (!this.twisting && Math.abs(turn(now.ang - this.start.ang)) >= TWIST_START_DEG) this.twisting = true;
    return {
      zoom: prev.d > 0 && now.d > 0 ? -pinchToLogDelta(now.d / prev.d) / Math.LN2 : 0,
      // the map turns with the fingers: clockwise fingers, falling bearing
      bearing: this.twisting ? -turn(now.ang - prev.ang) : 0,
      pitch: 0,
    };
  }
}

function turn(d: number): number {
  return ((((d + 180) % 360) + 360) % 360) - 180;
}
