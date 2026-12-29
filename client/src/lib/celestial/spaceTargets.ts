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

export interface NameBox { x: number; y: number; w: number; h: number }
export type NameSide = "right" | "left" | "above" | "below";
const SIDES: readonly NameSide[] = ["right", "left", "below", "above"];
/** The whole box is on a screen this large. */
export const fitsWindow = (b: NameBox, w: number, h: number): boolean => b.x >= 2 && b.y >= 0 && b.x + b.w <= w - 2 && b.y + b.h <= h;
export const boxesMeet = (a: NameBox, b: NameBox): boolean => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

/** Where a name goes beside its symbol: the first side that is clear of everything written so far, trying the side it had
 *  last so names do not hop about while the view turns. Null where there is no room: the symbol stands without it. */
export function placeName(s: { x: number; y: number }, r: number, w: number, taken: readonly NameBox[], last?: NameSide, screen?: { w: number; h: number }): { box: NameBox; side: NameSide } | null {
  const h = 15, at = (side: NameSide): NameBox => ({
    x: side === "right" ? s.x + r + 1 : side === "left" ? s.x - r - 1 - w : s.x - w / 2,
    y: side === "above" ? s.y - r - h : side === "below" ? s.y + r : s.y - 8, w, h,
  });
  let cut: { box: NameBox; side: NameSide } | null = null;
  for (const side of last ? [last, ...SIDES.filter((x) => x !== last)] : SIDES) {
    const box = at(side);
    if (taken.some((b) => boxesMeet(box, b))) continue;
    if (!screen || fitsWindow(box, screen.w, screen.h)) return { box, side };
    cut ??= { box, side };          // the edge of the screen would cut it: only where no other side is clear
  }
  return cut;
}
