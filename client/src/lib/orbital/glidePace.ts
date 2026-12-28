// WHAT GLIDING SATELLITES COST A STILL MAP.
//
// A custom layer cannot be redrawn alone: every step a satellite takes is a
// whole map frame. SatLayer therefore asks for the next frame when the fastest
// satellite has moved a quarter pixel. Three things made that far dearer than
// it had to be, and this file takes them out:
//
//  1. fastestOnScreen(): the pace came from the worst case anywhere on Earth.
//     Now it is what is really in view, and nothing in view asks for nothing.
//  2. waitForFrame(): satellites, space junk and its mark share one wait, and
//     the earliest of them sets it.
//  3. restLabels(): MapLibre places the labels again about every 150 ms while
//     frames come, and asks for frames of its own until that is done. Asked for
//     8 frames a second, the still map drew 49. When nothing the labels depend
//     on has changed, those extra frames are not drawn.
import type { Map as MapLibreMap } from 'maplibre-gl';
import { SAT_STRIDE } from './satBuffer.js';
import { earthOccludes, mercatorToSphere, type Vec3 } from './occlusion.js';
import { type FrameProjection, projectFrameClip } from '../glElev.js';

/** How far past the screen's edge counts as in view: a 3D shape is wider than its dot. */
const EDGE = 1.3;

const a = new Float64Array(3), b = new Float64Array(3);

/**
 * CSS pixels a second of the fastest satellite in view at any moment of the
 * `glideSec` after its pass; 0 when there is none. Stops looking at `enough`:
 * past it every frame is wanted.
 */
export function fastestOnScreen(
  data: Float32Array, count: number, frame: FrameProjection, camera: Vec3 | null,
  width: number, height: number, glideSec: number, enough: number,
): number {
  let best = 0;
  for (let i = 0; i < count; i++) {
    const o = i * SAT_STRIDE;
    if (data[o + 3] < 0) continue; // no real position, not drawn
    const x = data[o], y = data[o + 1], z = data[o + 2];
    projectFrameClip(frame, x, y, z, a);
    if (!(a[2] > 0)) continue; // behind the camera
    const ax = a[0] / a[2], ay = a[1] / a[2];
    if (Math.abs(ax) > 6 || Math.abs(ay) > 6) continue; // no satellite crosses that in a pass
    const x2 = x + data[o + 4] * glideSec, y2 = y + data[o + 5] * glideSec, z2 = z + data[o + 6] * glideSec;
    projectFrameClip(frame, x2, y2, z2, b);
    if (!(b[2] > 0)) return enough; // passes the camera itself: draw every frame
    const bx = b[0] / b[2], by = b[1] / b[2];
    if (Math.min(ax, bx) > EDGE || Math.max(ax, bx) < -EDGE || Math.min(ay, by) > EDGE || Math.max(ay, by) < -EDGE) continue;
    const speed = Math.hypot((bx - ax) * width, (by - ay) * height) / 2 / glideSec;
    if (!(speed > best)) continue;
    if (camera && earthOccludes(camera, mercatorToSphere(x, y, z)) && earthOccludes(camera, mercatorToSphere(x2, y2, z2))) continue; // behind the Earth
    best = speed;
    if (best >= enough) return best;
  }
  return best;
}

interface Wait { due: number; cancel: () => void }
const waits = new WeakMap<object, Wait>();

/**
 * One waiting frame per map. A layer that needs it sooner moves it forward.
 * Returns the way to call it off, or null when a frame as early is coming already.
 */
export function waitForFrame(
  map: { triggerRepaint(): void }, ms: number, now: number,
  setTimer: (cb: () => void, ms: number) => unknown, clearTimer: (h: unknown) => void,
): (() => void) | null {
  const old = waits.get(map);
  if (old) {
    if (old.due <= now + ms + 1) return null;
    old.cancel();
  }
  const handle = setTimer(() => {
    if (waits.get(map) === w) waits.delete(map);
    map.triggerRepaint();
  }, ms);
  const w: Wait = {
    due: now + ms,
    cancel: () => { if (waits.get(map) === w) { waits.delete(map); clearTimer(handle); } },
  };
  waits.set(map, w);
  return w.cancel;
}

// ── labels at rest ──────────────────────────────────────────────────────────

interface Round { isDone(): boolean }
interface Labels { lastPlacementChangeTime?: number; fadeDuration?: number }
interface Insides {
  style?: { pauseablePlacement?: Round; placement?: Labels };
  _placementDirty?: boolean;
}
/** Whatever can change which labels show: the camera, tiles, layers, terrain. */
const CHANGES = ['move', 'data', 'terrain', 'resize'] as const;
const resting = new WeakMap<object, { users: number; stop: () => void }>();

/**
 * While a satellite layer is on the map: once a full round of label placement
 * has run on what is on screen, and its fades are over, later rounds find the
 * same labels, so MapLibre is not left asking for frames to run them. Any change
 * lifts this until a round that began after it is through.
 * Reads MapLibre internals (pinned by glidePace.test.ts against the installed
 * source) and does nothing when one is missing. Returns the way to end it.
 */
export function restLabels(map: MapLibreMap, now: () => number = () => performance.now()): () => void {
  if (typeof map.on !== 'function') return () => undefined;
  let r = resting.get(map);
  if (!r) {
    const m = map as unknown as Insides;
    // the round that stood at the last change, or was under way in it, may have missed it
    let missed = m.style?.pauseablePlacement, settled = false;
    const changed = () => { missed = m.style?.pauseablePlacement; settled = false; };
    const drawn = () => {
      const round = m.style?.pauseablePlacement, labels = m.style?.placement;
      if (!round || typeof labels?.lastPlacementChangeTime !== 'number' || typeof labels.fadeDuration !== 'number') return;
      if (now() - labels.lastPlacementChangeTime < labels.fadeDuration) return; // a label is fading: keep it smooth
      if (!settled) settled = round !== missed && round.isDone();
      if (settled) m._placementDirty = false;
    };
    for (const e of CHANGES) map.on(e, changed);
    map.on('render', drawn);
    r = {
      users: 0,
      stop: () => {
        for (const e of CHANGES) map.off(e, changed);
        map.off('render', drawn);
        resting.delete(map);
      },
    };
    resting.set(map, r);
  }
  const mine = r;
  mine.users++;
  let done = false;
  return () => {
    if (done) return;
    done = true;
    if (--mine.users === 0) mine.stop();
  };
}
