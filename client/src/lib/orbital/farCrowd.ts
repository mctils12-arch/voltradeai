// A CROWD IN FRONT OF A SMALL EARTH. A mark keeps its size on the screen while
// the Earth shrinks, so far enough out 12,500 pieces of junk or 17,000
// satellites paint the whole Earth over (2026-12-27, phone size, camera above
// about 60,000 km: one solid disc). The marks near the Earth get smaller first,
// then see-through, so that together they cover about a third of it at any
// distance. Every mark is still drawn, at its true place, and marks far from the
// Earth, like the ring of fixed satellites, keep their full look.
//
// A few marks never reach that share, so they never change.

import { GLOBE_RADIUS_M } from './occlusion.js';

/** the share of the Earth's face the marks may cover together */
const SHARE = 0.35;
/** the painted part of a mark's square, averaged over the glyphs */
const INK = 0.15;
/** a mark never gets smaller than this part of its size: it must stay a mark */
export const CROWD_MIN_SIZE = 0.45;

/** The Earth's radius on the screen, in the pixels `focalPx` is given in. */
export function earthRadiusPx(camAltKm: number, focalPx: number): number {
  const d = 1 + (camAltKm * 1000) / GLOBE_RADIUS_M;
  return d > 1 ? focalPx / Math.sqrt(d * d - 1) : Infinity;
}

/** Size and opacity factors for the marks near the Earth. Broken numbers: 1, 1. */
export function farCrowd(count: number, markPx: number, earthPx: number): { size: number; opacity: number } {
  const ink = (count / 2) * INK * markPx * markPx; // half of them are behind the Earth
  const room = (SHARE * Math.PI * earthPx * earthPx) / ink;
  if (!(room < 1)) return { size: 1, opacity: 1 };
  const size = Math.sqrt(room);
  if (size >= CROWD_MIN_SIZE) return { size, opacity: 1 };
  return { size: CROWD_MIN_SIZE, opacity: room / CROWD_MIN_SIZE ** 2 };
}
