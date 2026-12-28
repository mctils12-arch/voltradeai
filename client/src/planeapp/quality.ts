// Keeps the picture smooth on the phone it runs on: when frames come too slowly
// while something moves, draw fewer pixels. The choice is kept for next time.
export const RATIOS = [2, 1.75, 1.5, 1.25] as const;
/** a median frame slower than this, twice in a row, means one step down */
export const SLOW_FRAME_MS = 21;
const WINDOW = 45, KEY = "plane-ratio";

export class Quality {
  ratio: number;
  private gaps: number[] = [];
  private slow = 0;
  private last = 0;
  constructor(private apply: (r: number) => void, private store: Pick<Storage, "getItem" | "setItem"> | null = null) {
    const kept = Number(store?.getItem(KEY)); this.ratio = (RATIOS as readonly number[]).includes(kept) ? kept : RATIOS[0];
  }
  /** once per screen frame; moving: is the whole picture being redrawn each frame? */
  frame(now: number, moving: boolean): void {
    const gap = now - this.last; this.last = now;
    if (!moving || gap > 250) { if (!moving) this.gaps.length = 0; return; }
    this.gaps.push(gap);
    if (this.gaps.length < WINDOW) return;
    const mid = this.gaps.sort((a, b) => a - b)[WINDOW >> 1]; this.gaps = [];
    this.slow = mid > SLOW_FRAME_MS ? this.slow + 1 : 0;
    const next = RATIOS.find((r) => r < this.ratio);
    if (this.slow < 2 || !next) return;
    this.slow = 0; this.ratio = next; this.apply(next);
    try { this.store?.setItem(KEY, String(next)); } catch (e) { console.warn("planes: the picture setting can't be kept", e); }
  }
}
