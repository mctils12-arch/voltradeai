// SELECTION CAMERA — FOLLOW and FREE LOOK around a selected moving thing
// (owner 2026-12-15, by voice on his Galaxy S24): "You still see the route,
// and you can pan around it ... walking with the plane on that path, but you
// can still rotate, pan and tilt around the plane" and "the plane's still
// visibly highlighted with its curve and path, but you can move anywhere.
// You can be in China, but it's still there."
//
// Two camera states, both keeping the selection:
//   FOLLOW    — the camera rides the craft; rotate, tilt, zoom and SMALL pans
//               orbit / offset around it and never break the lock;
//   FREE LOOK — a DELIBERATE pan (a one-finger drag longer than a third of
//               the screen's short side) frees the camera to go anywhere. The
//               craft stays highlighted with its track; when it is off screen
//               an arrow on the screen edge points to it (name + distance) and
//               a tap flies back and resumes FOLLOW.
//
// This module is the pure part: when a drag is deliberate, where the edge
// arrow sits, the great-circle distance it shows. The page drives it from the
// one frame loop (render/frameCore.ts) — never from a map event (Law I).

import { GLOBE_RADIUS_M } from "./orbital/occlusion";

/** A one-finger / mouse drag longer than this fraction of the viewport's
 *  short side is a deliberate pan away: it ends FOLLOW. */
export const FREE_LOOK_DRAG_FRACTION = 1 / 3;

/** Inset (CSS px) of the edge arrow from the viewport edge. */
export const ARROW_INSET_PX = 36;

export function isDeliberatePan(dx: number, dy: number, w: number, h: number): boolean {
  const short = Math.min(w, h);
  if (!(short > 0)) return false;
  return Math.hypot(dx, dy) > short * FREE_LOOK_DRAG_FRACTION;
}

export interface EdgeArrow {
  /** arrow centre, CSS px from the top-left of the map container */
  x: number;
  y: number;
  /** direction to the target, degrees clockwise from screen-up */
  angleDeg: number;
}

export interface Insets { left: number; top: number; right: number; bottom: number }

/**
 * Where the edge arrow sits for a target projected at `p` (container px), or
 * null when the target is comfortably on screen. `behind` = the point is on
 * the far side of the globe (its projection is not where it is seen): the
 * arrow then points from the centre toward the projected direction anyway,
 * which is the way the camera has to turn.
 */
export function edgeArrow(
  p: { x: number; y: number } | null,
  w: number,
  h: number,
  behind = false,
  inset: number | Insets = ARROW_INSET_PX,
): EdgeArrow | null {
  const ins: Insets = typeof inset === "number" ? { left: inset, top: inset, right: inset, bottom: inset } : inset;
  const L = ins.left, T = ins.top, R = w - ins.right, B = h - ins.bottom;
  if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !(R - L > 2) || !(B - T > 2)) return null;
  const onScreen = p.x >= L && p.x <= R && p.y >= T && p.y <= B;
  if (onScreen && !behind) return null;
  // the ray from the centre of the inset rectangle toward the target, clipped to that rectangle
  const cx = (L + R) / 2, cy = (T + B) / 2;
  let dx = p.x - cx, dy = p.y - cy;
  if (Math.hypot(dx, dy) < 1e-6) { dx = 0; dy = -1; } // behind the globe dead centre: point up
  const hx = (R - L) / 2, hy = (B - T) / 2;
  const s = Math.min(dx !== 0 ? hx / Math.abs(dx) : Infinity, dy !== 0 ? hy / Math.abs(dy) : Infinity);
  const x = cx + dx * s, y = cy + dy * s;
  const angleDeg = (Math.atan2(dx, -dy) * 180) / Math.PI;
  return { x, y, angleDeg: (angleDeg + 360) % 360 };
}

/** Great-circle distance in km (haversine, MapLibre's mean Earth radius). */
export function greatCircleKm(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const R = GLOBE_RADIUS_M / 1000;
  const r = Math.PI / 180;
  const dLat = (lat2 - lat1) * r, dLon = (lon2 - lon1) * r;
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

export interface Rect { left: number; top: number; right: number; bottom: number }

const hit = (a: Rect, b: Rect) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;

/**
 * Slide the arrow (centre x/y, size w×h) along the edge it sits on until it covers none of `obstacles` (the
 * map's own chrome: Legend, nav cluster, rail, bars — Standing UI Law: no popup covers another element). On a
 * left/right edge it moves up past an obstacle (then down if up runs out of room); on a top/bottom edge it moves
 * sideways. `bounds` is the usable rectangle. Returns the new centre, or null when no free spot exists on that
 * edge (the caller then hides the arrow rather than cover a control).
 */
export function avoidRects(
  c: { x: number; y: number }, w: number, h: number,
  obstacles: Rect[], bounds: Rect,
): { x: number; y: number } | null {
  const box = (x: number, y: number): Rect => ({ left: x - w / 2, top: y - h / 2, right: x + w / 2, bottom: y + h / 2 });
  const clampX = (x: number) => Math.min(Math.max(x, bounds.left + w / 2), bounds.right - w / 2);
  const clampY = (y: number) => Math.min(Math.max(y, bounds.top + h / 2), bounds.bottom - h / 2);
  const vertical = Math.abs(c.x - (bounds.left + w / 2)) < 2 || Math.abs(c.x - (bounds.right - w / 2)) < 2
    || c.x - w / 2 <= bounds.left + 1 || c.x + w / 2 >= bounds.right - 1;
  const free = (x: number, y: number) => !obstacles.some((o) => hit(box(x, y), o));
  let x = clampX(c.x), y = clampY(c.y);
  if (free(x, y)) return { x, y };
  // candidate positions just past each obstacle edge along the sliding axis, nearest first
  const cands: number[] = [];
  for (const o of obstacles) {
    if (vertical) cands.push(o.top - h / 2 - 8, o.bottom + h / 2 + 8);
    else cands.push(o.left - w / 2 - 8, o.right + w / 2 + 8);
  }
  const origin = vertical ? y : x;
  cands.sort((a, b) => Math.abs(a - origin) - Math.abs(b - origin));
  for (const v of cands) {
    const nx = vertical ? x : clampX(v), ny = vertical ? clampY(v) : y;
    if ((vertical ? Math.abs(ny - v) < 0.5 : Math.abs(nx - v) < 0.5) && free(nx, ny)) return { x: nx, y: ny };
  }
  return null;
}

/**
 * When the arrow's own edge has no free spot (avoidRects returned null), the NEAREST spot anywhere inside `bounds`
 * that covers no obstacle: the arrow leaves its edge and floats over open map. It still points at the selection
 * and still carries its name and distance; what it must never do is vanish, because it is the only way back to a
 * selection that is off screen (dc-1, 2026-12-17: at 768 px the card, the Legend and the nav cluster between them
 * filled the top edge and the arrow was hidden). Candidates are the wanted centre and the positions just clear of
 * each obstacle's four sides, in every combination; the nearest free one wins. Null only when the map area is
 * full.
 */
export function nearestFreeSpot(
  c: { x: number; y: number }, w: number, h: number,
  obstacles: Rect[], bounds: Rect,
): { x: number; y: number } | null {
  const minX = bounds.left + w / 2, maxX = bounds.right - w / 2;
  const minY = bounds.top + h / 2, maxY = bounds.bottom - h / 2;
  if (maxX < minX || maxY < minY) return null;
  const clampX = (x: number) => Math.min(Math.max(x, minX), maxX);
  const clampY = (y: number) => Math.min(Math.max(y, minY), maxY);
  const xs = new Set<number>([clampX(c.x)]), ys = new Set<number>([clampY(c.y)]);
  for (const o of obstacles) {
    xs.add(clampX(o.left - w / 2 - 8)); xs.add(clampX(o.right + w / 2 + 8));
    ys.add(clampY(o.top - h / 2 - 8)); ys.add(clampY(o.bottom + h / 2 + 8));
  }
  let best: { x: number; y: number } | null = null, bestD = Infinity;
  for (const x of xs) for (const y of ys) {
    const d = (x - c.x) ** 2 + (y - c.y) ** 2;
    if (d >= bestD) continue;
    const b: Rect = { left: x - w / 2, top: y - h / 2, right: x + w / 2, bottom: y + h / 2 };
    if (obstacles.some((o) => hit(b, o))) continue;
    best = { x, y }; bestD = d;
  }
  return best;
}

/** Where a selection with HEIGHT is drawn on the screen. `ground` is the
 *  projection of the point under it. A plane is drawn at its altitude: close
 *  and tilted, its shadow is hundreds of px away and may be off screen while
 *  the plane sits in the middle (the arrow then pointed "back" to a plane in
 *  plain view, 2026-12-27). `project` returns null when the craft itself is
 *  outside the view; then a shadow still on screen means it is above the top
 *  edge, since height only ever moves it up. */
export function drawnPoint(
  ground: { x: number; y: number },
  hasHeight: boolean | null | undefined,
  project: () => { x: number; y: number } | null,
  w: number,
  h: number,
): { x: number; y: number } {
  if (!hasHeight) return ground;
  const p = project();
  if (p) return p;
  const shadowInView = ground.x >= 0 && ground.x <= w && ground.y >= 0 && ground.y <= h;
  return shadowInView ? { x: ground.x, y: -h } : ground;
}
