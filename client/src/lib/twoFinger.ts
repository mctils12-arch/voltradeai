// TWO-FINGER GESTURES — pinch, twist and two-finger tilt as goals for the
// camera rig: all three while following, the tilt everywhere (2026-12-29,
// owner on his phone: "it's sort of hard to move like up and down, as in like
// your tilt"). MapLibre's own tilt refuses the gesture when the fingers land
// more above than beside each other, which is how a thumb and a finger land,
// and when the first finger has already begun a pan. This one looks at what
// the two fingers do TOGETHER against what they do about their middle.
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
/** px the two must travel, together or about their middle, before it is decided which gesture this is */
export const DECIDE_PX = 9;
/** A tilt: the way they go together, against the way each goes about their middle. One finger alone is 1 : 1, so a pinch
 *  over a planted thumb is never one; 2 : 1 is a thumb that goes a third as far as the finger. */
const TOGETHER = 2;
/** tilt per px of two-finger vertical drag (MapLibre's rate) */
export const TILT_DEG_PER_PX = 0.5;

export interface TwoFingerDelta {
  /** zoom levels (+ = in) */
  zoom: number;
  bearing: number;
  pitch: number;
}

/** What two fingers are doing since they landed; null while it cannot be told. */
export function whichGesture(a0: Pt, b0: Pt, a: Pt, b: Pt): "tilt" | "zoom" | null {
  const dax = a.x - a0.x, day = a.y - a0.y, dbx = b.x - b0.x, dby = b.y - b0.y;
  const alongX = Math.abs(dax + dbx) / 2, alongY = Math.abs(day + dby) / 2;
  const about = Math.hypot(dax - dbx, day - dby) / 2;
  if (Math.max(alongX, alongY, about) < DECIDE_PX) return null;
  return alongY > alongX && alongY > TOGETHER * about ? "tilt" : "zoom";
}

export class TwoFingerGesture {
  private readonly pts = new Map<number, Pt>();
  private start: { a: Pt; b: Pt; d: number; ang: number } | null = null;
  private last: { d: number; ang: number; c: Pt } | null = null;
  private mode: "undecided" | "zoom" | "tilt" = "undecided";
  private twisting = false;

  get active(): boolean { return this.pts.size === 2; }
  /** "zoom" is every gesture that is not a tilt: pinch, twist, a two-finger pan */
  get doing(): "undecided" | "zoom" | "tilt" { return this.mode; }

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
  move(id: number, x: number, y: number): TwoFingerDelta | null { return this.moveAll([{ id, x, y }]); }

  /** Fingers moved, all that moved at once: told one by one, the first of two that go together looks like one alone. */
  moveAll(moved: ReadonlyArray<{ id: number; x: number; y: number }>): TwoFingerDelta | null {
    let any = false;
    for (const m of moved) {
      const p = this.pts.get(m.id);
      if (p) { p.x = m.x; p.y = m.y; any = true; }
    }
    const now = any ? this.pair() : null;
    if (!now || !this.start || !this.last) return null;
    if (this.mode === "undecided") {
      const g = whichGesture(this.start.a, this.start.b, now.a, now.b);
      if (!g) return null;
      this.mode = g;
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
