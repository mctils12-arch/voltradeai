// Where the "2 things here" list opens: beside the finger, on a part of the map no panel stands on. Seen Dec 28 on a
// short window: the open legend covered half of the list, so the thing meant could not be chosen.
//
// Hermetic. `npx tsx --test client/src/lib/pickMenuPlace.test.ts`.

export interface Rect { left: number; top: number; right: number; bottom: number }

/** the panels the list may not open under */
export const PICK_MENU_OBSTACLES =
  ".vt-legend-float, .vt-map-search, .vt-nav-cluster, .vt-layer-panel, .vt-site-card, .vt-timescrub-panel, .vt-analyst-panel, .vt-flight-profile, .vt-map-fab, .vt-nav-fab";

const GAP = 18;
const covered = (a: Rect, b: Rect): number =>
  Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));

/**
 * Below the finger, above it, to its right, to its left: the first place clear of every panel. With none clear, the
 * one with the least of it covered (the list is drawn over the panels, so it stays readable there too).
 * `room` is the part of the map that shows; all numbers are pixels from the map's top left corner.
 */
export function placePickMenu(at: { x: number; y: number }, size: { w: number; h: number }, room: Rect, panels: readonly Rect[]): { left: number; top: number } {
  const x = (v: number) => Math.max(room.left, Math.min(v, room.right - size.w));
  const y = (v: number) => Math.max(room.top, Math.min(v, room.bottom - size.h));
  const mid = x(at.x - size.w / 2), below = at.y + GAP, above = at.y - GAP - size.h, right = at.x + GAP, left = at.x - GAP - size.w, level = y(at.y - size.h / 2);
  const spots = [
    ...(below + size.h <= room.bottom ? [mid, x(at.x), x(at.x - size.w)].map((l) => [l, below]) : []),
    ...(above >= room.top ? [mid, x(at.x), x(at.x - size.w)].map((l) => [l, above]) : []),
    ...(right + size.w <= room.right ? [[right, level]] : []),
    ...(left >= room.left ? [[left, level]] : []),
    [mid, y(below)],
  ];
  let best = spots[0], least = Infinity;
  for (const [l, t] of spots) {
    const r = { left: l, top: t, right: l + size.w, bottom: t + size.h };
    const c = panels.reduce((n, p) => n + covered(r, p), 0);
    if (c < least) { least = c; best = [l, t]; }
    if (c === 0) break;
  }
  return { left: best[0], top: best[1] };
}
