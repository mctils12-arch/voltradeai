// pace - how much the clouds may work, by how fast this machine's frames come.
//
// The clouds are the one thing on the map that can always be drawn with less:
// fewer dots, fewer steps, less often. So when frames get slow, whatever the
// cause, they give way first, and take it back only after it has gone well for
// a while. Where giving way changes nothing (the map is busy with its own
// tiles), they take it back at once and wait before they try again. Pure.

export interface Effort {
  /** share of the dots walked while the view moves, and at rest */
  moving: number; rest: number;
  /** share of the steps along a line of sight */
  steps: number;
  /** ms between two walks while the view moves (in between the last one is slid) */
  everyMs: number;
  /** how often a resting view is walked, a frame each */
  passes: number;
}
export const EFFORT: readonly Effort[] = [
  { moving: 1, rest: 1, steps: 1, everyMs: 33, passes: 16 },
  { moving: 0.65, rest: 0.8, steps: 0.88, everyMs: 50, passes: 14 },
  { moving: 0.4, rest: 0.55, steps: 0.72, everyMs: 80, passes: 13 },
  { moving: 0.22, rest: 0.4, steps: 0.6, everyMs: 130, passes: 12 },
];
/** ms a frame: slower than this gives way, faster takes back */
export const SLOW_MS = 25, QUICK_MS = 18.5;
const SEEN = 8, WELL = 100, AGAIN_MS = 60_000;
/** a step down must make frames this much quicker within so many frames, or it wasn't the clouds */
const HELPS = 0.9, TRIAL = 24, NOT_US_MS = 15_000;

export class Pace {
  /** nobody starts at the top: it is earned on this machine */
  level = 1;
  private trial: { from: number; mean: number; sum: number; n: number } | null = null; private notUs = -1e9;
  private sum = 0; private n = 0; private well = 0; private last = -1e9; private failedAt = -1e9;
  get effort(): Effort { return EFFORT[this.level]; }

  /** A frame in which the clouds were worked out; frames far apart say nothing. True when the effort changed. */
  frame(nowMs: number): boolean {
    const gap = nowMs - this.last;
    this.last = nowMs;
    if (!(gap > 0) || gap > 1500) { this.sum = this.n = 0; return false; }
    this.sum += Math.min(gap, 250); this.n++;
    this.well = gap < QUICK_MS + 4 ? this.well + 1 : Math.max(0, this.well - 12);
    const t = this.trial;
    if (t && (t.sum += Math.min(gap, 250), ++t.n >= TRIAL)) {
      this.trial = null;
      // hopelessly slow stays down: every bit counts there
      if (t.sum / t.n > t.mean * HELPS && t.mean < SLOW_MS * 3) { this.level = t.from; this.notUs = nowMs; this.sum = this.n = 0; return true; }
    }
    if (this.n < SEEN) return false;
    const mean = this.sum / this.n;
    this.sum = this.n = 0;
    if (mean > SLOW_MS && this.level < EFFORT.length - 1 && !this.trial && nowMs - this.notUs > NOT_US_MS) { this.trial = { from: this.level, mean, sum: 0, n: 0 }; this.level += mean > SLOW_MS * 3 ? Math.min(2, EFFORT.length - 1 - this.level) : 1; this.failedAt = nowMs; this.well = 0; return true; }
    if (mean < QUICK_MS && this.level > 0 && this.well >= WELL && nowMs - this.failedAt > AGAIN_MS) { this.level--; this.well = 0; return true; }
    return false;
  }
  /** the view stood still: the next gap is not a slow frame */
  pause(): void { this.last = -1e9; this.trial = null; this.sum = this.n = 0; }
}
