// A damped value for a camera that is watched closely: the same critically
// damped spring as render/frameCore's, solved exactly for the time that really
// passed instead of stepped.
//
// WHY (2026-12-27, "very choppy"). The shared spring moves in fixed 4 ms steps,
// at most 8 a frame. A 120 Hz phone frame is 8.33 ms: two steps, two steps, and
// every twelfth frame three, so an even turn arrives as an uneven one (half as
// much again on that frame). And past 32 ms a frame the rest of the time is
// dropped, so on a busy machine the same drag moves slower, by a different
// amount every frame. The exact solution has neither: whatever the frames do,
// the view is where it should be at the moment it is drawn, and a slow machine
// shows fewer pictures of the same motion.

/** longest gap that counts as motion, ms: a tab that was away owes the view nothing */
export const GLIDE_MAX_DT_MS = 100;

export class Glide {
  value: number;
  target: number;
  velocity = 0;

  /** `rate`: how fast it closes in, 1/s (sqrt of the spring's stiffness; it trails a moving target by 2/rate) */
  constructor(value: number, readonly rate: number, private readonly epsilon = 1e-4) { this.value = value; this.target = value; }

  setTarget(v: number): void { if (Number.isFinite(v)) this.target = v; }
  /** place it, at rest */
  snap(v: number): void { if (!Number.isFinite(v)) return; this.value = v; this.target = v; this.velocity = 0; }

  advance(dtSec: number, rate = this.rate): void {
    const y = this.value - this.target;
    if (y === 0 && this.velocity === 0) return;
    const j = (this.velocity + rate * y) * dtSec, e = Math.exp(-rate * dtSec);
    this.value = this.target + (y + j) * e;
    this.velocity = (this.velocity - rate * j) * e;
    if (Math.abs(this.value - this.target) < this.epsilon && Math.abs(this.velocity) < this.epsilon) this.snap(this.target);
  }
}
