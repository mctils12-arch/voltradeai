// THE GOVERNOR: how much 3D city this device can draw. No list of phones or graphics chips: it times the frames the
// device really produces while the map moves, and steps the quality down when they are slow and up when there is room.
import { STEPS } from "./worldGrid.ts";

export const SLOW_MS = 30;     // a moving map under about 33 frames a second is worth less detail
export const FAST_MS = 19;     // room to spare at 60
const NEED = 24;               // moving frames per decision
const HOLD_AFTER_DROP_MS = 20_000;

export class Governor {
  step: number;
  private n = 0;
  private slow = 0;
  private fast = 0;
  private heldUntil = 0;
  private readonly max: number;
  constructor(opts: { phone: boolean; memoryGB?: number }) {
    this.max = opts.phone ? 3 : STEPS.length - 1;
    this.step = opts.phone ? ((opts.memoryGB ?? 8) < 4 ? 0 : 1) : 2;
  }
  /** One frame drawn while the camera moves. Returns true when the step changed. */
  frame(dtMs: number, nowMs: number): boolean {
    if (!(dtMs > 0) || dtMs > 400) return false; // a pause or a hidden tab, not a slow frame
    this.n++;
    if (dtMs > SLOW_MS) this.slow++; else if (dtMs < FAST_MS) this.fast++;
    if (this.n < NEED) return false;
    const slow = this.slow / this.n, fast = this.fast / this.n;
    this.n = this.slow = this.fast = 0;
    if (slow > 0.5 && this.step > 0) { this.step--; this.heldUntil = nowMs + HOLD_AFTER_DROP_MS; return true; }
    if (fast > 0.85 && this.step < this.max && nowMs > this.heldUntil) { this.step++; this.heldUntil = nowMs + 2500; return true; }
    return false;
  }
}
