// The number boxes at the top of a card. Four of equal width cut anything
// longer than seven characters ("6 d 11 h", "under 1 h", "Container ship"), so
// each box now says how wide its own words are and the row decides: all of them
// side by side when they fit, else two to a line. Nothing is shortened. The
// stylesheet does the measuring (.vt-card-stat), so a card the reader has
// resized, or a phone's larger type, needs no code here.
//
// Hermetic: `npx tsx --test client/src/lib/cardChips.test.ts`.

import type { CSSProperties } from "react";
import type { CardRow } from "./liveCard";

/** px a character takes at the side card's sizes: 12.5 px mono, and 9.5 px mono capitals spaced 0.1 em */
export const VALUE_CH_PX = 7.6;
export const LABEL_CH_PX = 6.7;
/** the box's own padding and border */
export const CHIP_PAD_PX = 18;
export const CHIP_GAP_PX = 6;

export function chipWidthPx(s: CardRow): number {
  return Math.ceil(Math.max(s.value.length * VALUE_CH_PX, s.label.length * LABEL_CH_PX)) + CHIP_PAD_PX;
}

/** one style per box: its own width, and what the whole row needs */
export function chipStyles(stats: readonly CardRow[]): CSSProperties[] {
  const own = stats.map(chipWidthPx);
  const row = own.reduce((a, b) => a + b, 0) + CHIP_GAP_PX * Math.max(0, own.length - 1);
  return own.map((w) => ({ "--vt-chip-w": `${w}px`, "--vt-chip-row": `${row}px` }) as CSSProperties);
}
