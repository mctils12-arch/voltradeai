// planeTag.ts: keeps the callsign tag still over the selected plane (2026-12-28).
//
// WHY. Mike, following a plane on a tilted map: "It get laggy on the plane and the card that is
// displayed above as well shakes". Three things ran on their own animation callbacks: the camera, the
// plane's position and the map's drawing. The tag was placed with the view of the LAST drawn frame and
// the plane's NEXT position, so it stood off by a frame's travel, and since frames are not equally long
// that distance changed all the time. The plane itself was off the camera's aim by the same kind of gap.
//
// NOW. A held plane is moved in the same step that moves the camera (HeldPlane), and the tag is placed
// while the frame is being drawn, with that frame's own view (FlightTrackLayer.setTag). SteadyTag only
// rounds: a tag that stands still sits on whole pixels, so its text is sharp and cannot flicker between
// two of them; one that moves goes exactly where the plane goes.

/** The camera's word on where the held plane is. While it is fresh, nothing else moves the plane. */
export class HeldPlane<T> {
  private aim: T | null = null;
  private left = 0;
  /** the camera has just been aimed at the plane here */
  set(aim: T): void { this.aim = aim; this.left = HELD_FRAMES; }
  /** once per page frame: is the camera moving the plane? (it lets go two frames after its last word) */
  tick(): boolean {
    if (this.left <= 0) return false;
    this.left--;
    return true;
  }
  /** where the camera was last aimed, or null when it holds no plane */
  get(): T | null { return this.left > 0 ? this.aim : null; }
  clear(): void { this.aim = null; this.left = 0; }
}
/** On a slow machine the camera moves on every other page frame (MapNavCluster's overload pacing). */
export const HELD_FRAMES = 2;

/** CSS px a frame: slower than this counts as standing still. */
export const TAG_STILL_PX = 0.1;
/** Frames in a row it has to stand still before it is put on whole pixels. */
export const TAG_STILL_FRAMES = 6;
/** Device px the exact place may stray from the whole pixel before the tag moves on to the next one. */
export const TAG_KEEP_PX = 0.75;

export class SteadyTag {
  private px = NaN;
  private py = NaN;
  private still = 0;
  private at: { x: number; y: number } | null = null;

  /** The tag's top-left corner (CSS px) for this frame, from its exact place. */
  place(x: number, y: number, dpr = 1): { x: number; y: number } {
    const moved = Math.hypot(x - this.px, y - this.py);
    this.px = x; this.py = y;
    this.still = moved < TAG_STILL_PX ? this.still + 1 : 0; // NaN (the first frame) counts as moving
    if (this.still < TAG_STILL_FRAMES) { this.at = null; return { x, y }; }
    const d = dpr > 0 ? dpr : 1, keep = TAG_KEEP_PX / d;
    if (!this.at || Math.abs(x - this.at.x) > keep || Math.abs(y - this.at.y) > keep) {
      this.at = { x: Math.round(x * d) / d, y: Math.round(y * d) / d };
    }
    return this.at;
  }
  reset(): void { this.px = this.py = NaN; this.still = 0; this.at = null; }
}
