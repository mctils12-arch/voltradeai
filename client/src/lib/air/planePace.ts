// planePace - how fast the planes in view move on the screen.
//
// WHY. A layer of its own cannot be drawn alone: every step a plane takes is a whole map frame. From about zoom 10 the
// planes asked for every frame the screen has, for the fastest airliner there could be. Seen from there the real ones
// move 2 to 6 pixels a second, so most of those frames showed the same picture, and a map standing still kept the page and
// the graphics chip as busy as one that moves (all layers on, 2026-12-29: 63 percent of the page's time at rest).
//
// Now a still map waits until the fastest plane really in view has moved a quarter of a pixel, as the satellites do
// (../orbital/glidePace.ts). From about 7 pixels a second on that is every frame, as before.
import { projectFrameClip, type FrameProjection } from '../glElev.js';

/** a little past the edge counts as in view: a plane is wider than its place */
const EDGE = 1.2;
const a = new Float64Array(3), b = new Float64Array(3);

/**
 * CSS pixels a second of the fastest plane in view, 0 for none. `data` holds `stride` numbers a plane: place x and y,
 * height in metres at 0 to 2, and what x and y change by in a second at 6 and 7 (airLayer.ts AIR_INST_STRIDE).
 * Stops looking at `enough`: past it every frame is wanted.
 */
export function fastestPlanePx(
  data: Float32Array, stride: number, count: number, frame: FrameProjection,
  width: number, height: number, glideSec: number, altScale: number, enough: number,
): number {
  let best = 0;
  for (let i = 0, o = 0; i < count; i++, o += stride) {
    const vx = data[o + 6], vy = data[o + 7];
    if (vx === 0 && vy === 0) continue; // parked, or its speed isn't known
    const x = data[o] + vx * glideSec, y = data[o + 1] + vy * glideSec, z = data[o + 2] * altScale;
    projectFrameClip(frame, x, y, z, a);
    if (!(a[2] > 0)) continue; // behind the camera
    const ax = a[0] / a[2], ay = a[1] / a[2];
    if (Math.abs(ax) > EDGE || Math.abs(ay) > EDGE) continue;
    projectFrameClip(frame, x + vx, y + vy, z, b);
    if (!(b[2] > 0)) return enough; // passes the camera itself
    const speed = Math.hypot((b[0] / b[2] - ax) * width, (b[1] / b[2] - ay) * height) / 2;
    if (speed > best) { best = speed; if (best >= enough) return best; }
  }
  return best;
}
