// spaceTargets: what a tap in the space view lands on. A symbol and its name are one target (owner, 2026-12-29: "when
// clicking on the stuff on the moon on the text, nothing happens; it's just the symbol"), and where several are in reach
// the nearest is meant, not the first in the list. Pure.

export interface NamedSpot {
  id: string;
  /** the symbol's middle and how far around it a tap still counts, CSS px. */
  x: number; y: number; r: number;
  /** the box of its name, when one is drawn. */
  label?: { x: number; y: number; w: number; h: number };
}

/** How far outside a name a tap still means it: a finger covers the 11 px letters it aims at. */
export const LABEL_SLOP_MOUSE_PX = 3;
export const LABEL_SLOP_TOUCH_PX = 12;

const toBox = (x: number, y: number, b: { x: number; y: number; w: number; h: number }): number =>
  Math.hypot(Math.max(b.x - x, 0, x - b.x - b.w), Math.max(b.y - y, 0, y - b.y - b.h));

/** The spot under a tap, or null. On a symbol wins over beside a name; then the nearest. */
export function spotAt<T extends NamedSpot>(spots: readonly T[], x: number, y: number, touch = false): T | null {
  const slop = touch ? LABEL_SLOP_TOUCH_PX : LABEL_SLOP_MOUSE_PX;
  let best: T | null = null;
  let score = Infinity;
  for (const s of spots) {
    const on = Math.hypot(x - s.x, y - s.y), box = s.label ? toBox(x, y, s.label) : Infinity;
    // inside a name counts as nearly on its symbol, so a neighbour's circle does not steal the word you pressed
    const d = Math.min(on <= s.r ? on : Infinity, box === 0 ? 1 : box <= slop ? s.r + box : Infinity);
    if (d < score) { score = d; best = s; }
  }
  return best;
}
