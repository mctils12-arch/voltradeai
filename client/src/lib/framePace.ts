// FRAME PACE — how long a frame of the map may take on the screen it is on, and what the work that can be spread over frames
// gets of it.
//
// WHY (owner, 2026-12-28: "can my website know what the pc has from the user like a phone monitors etc"; "60hz is the fastest
// for my pc"; "I have monitors that I think are high that I plug my pc into at work"). A browser does not say how often a
// screen shows a new picture, but it calls the page once for each: the time between two calls, with nothing to draw, is it.
// It is read again all the time, so moving the window to another monitor is noticed within a second or two.
//
// WHAT IT DECIDES. Two pieces of work in a moving map have a fixed time in every frame and go on in the next one: working out
// each source's tiles (4 ms) and placing labels (MapLibre's 2 ms). On a fast frame that is the difference between making the
// next picture of the screen and missing it. While the map moves they get what is left after the rest of the frame, between a
// third and all of it. Where even a third does not fit, the frame aims for every second picture of the screen, and so on: a
// screen of 144 pictures a second does not starve the labels for a rate the PC can't reach. At rest nothing is held back.
//
// Nothing is left out and nothing gets softer (that is lib/deviceTier.ts, the last resort): new tiles are asked for and
// labels settle a few frames later while the map moves. All of it stays in the page: nothing about the device is sent.
//
// Hermetic. `npx tsx --test client/src/lib/framePace.test.ts`.

/** the time those two pieces have in a frame when there is room */
export const SPREAD_MS = 6;
/** and the least share of it */
export const LEAST = 1 / 3;
/** of a picture's time, what the page's own work may fill: the browser and the chip need the rest */
export const FILL = 0.85;
const RATES = [30, 48, 50, 60, 72, 75, 90, 100, 120, 144, 165, 180, 200, 240, 300, 360];

/** the nearest rate screens really have, as ms a picture; null when nothing is near */
export function screenStep(ms: number): number | null {
  let best: number | null = null;
  for (const r of RATES) if (best === null || Math.abs(1000 / r - ms) < Math.abs(best - ms)) best = 1000 / r;
  return best !== null && Math.abs(best - ms) <= best * 0.08 ? best : null;
}

/** the share for a frame whose other work takes `restMs` on a screen with a picture every `screenMs` */
export function shareFor(restMs: number, screenMs: number): number {
  for (let k = 1; k <= 4; k++) {
    if (k * screenMs - restMs < SPREAD_MS * LEAST) continue; // not even the least of it fits
    return Math.min(1, Math.max(LEAST, (k * screenMs * FILL - restMs) / SPREAD_MS));
  }
  return 1; // so slow that the two are not what matters
}

export interface FramePace {
  /** every call of requestAnimationFrame, by its own clock */
  refresh(at: number): void;
  /** a frame of the map: how long the page worked on it, and how much of that was the two spread pieces */
  drew(workMs: number, spreadMs: number, moving: boolean): void;
  /** what one of the two pieces may take of its `full` time in this frame */
  allow(full: number): number;
  /** ms between two pictures of the screen; 60 a second until measured */
  screenMs(): number;
  share(): number;
}

export function createFramePace(): FramePace {
  let screen = 1000 / 60, last = 0, busy = true, share = 1, rest = 0, seen = 0;
  // steps read with nothing drawn, and steps shorter than the screen is thought to have
  let quiet: number[] = [], quick: number[] = [];
  const middle = (l: number[]) => [...l].sort((a, b) => a - b)[l.length >> 1];
  return {
    refresh(at) {
      const d = at - last, drawn = busy;
      last = at; busy = false;
      if (!(d > 1.5 && d < 60)) return;
      // a page at work can only miss pictures: shorter steps than known are the screen's own, whatever is being drawn
      if (d < screen * 0.92) {
        quick.push(d);
        if (quick.length >= 8) { const s = screenStep(middle(quick)); if (s) screen = s; quick = []; quiet = []; }
        return;
      }
      if (d < screen * 1.08) quick = [];
      if (drawn) { quiet = []; return; }
      quiet.push(d);
      if (quiet.length >= 30) { const s = screenStep(middle(quiet)); if (s) screen = s; quiet = []; }
    },
    drew(workMs, spreadMs, moving) {
      busy = true;
      if (!moving) { share = 1; seen = 0; return; }
      const r = Math.max(0, workMs - spreadMs);
      // a single long frame (a tile landing) says little: it counts for a little
      rest = seen++ ? rest + (Math.min(r, rest * 2 + 4) - rest) * 0.1 : r;
      if (seen >= 5) share = shareFor(rest, screen);
    },
    allow: (full) => full * share,
    screenMs: () => screen,
    share: () => share,
  };
}

/** the page's one map */
export const framePace: FramePace = createFramePace();

interface MapLike { _render?: (...a: unknown[]) => unknown; isMoving?(): boolean; transform?: unknown }

/** Times each frame of the map. `spread` tells what the two pieces took since it was last asked. */
export function installFramePace(map: unknown, spread: () => number, pace: FramePace = framePace, now: () => number = () => performance.now()): () => void {
  const m = map as MapLike | null, stock = m?._render;
  if (!m || typeof stock !== "function") return () => undefined;
  let camera = "";
  const key = (t: unknown) => { const c = (t ?? {}) as { center?: { lng: number; lat: number }; zoom?: number; pitch?: number; bearing?: number }; return `${c.center?.lng},${c.center?.lat},${c.zoom},${c.pitch},${c.bearing}`; };
  const render = function (this: unknown, ...a: unknown[]): unknown {
    const t0 = now();
    spread();
    try { return stock.apply(this, a); } finally {
      const cam = key(m.transform), moving = cam !== camera;
      camera = cam;
      pace.drew(now() - t0, spread(), moving);
    }
  };
  m._render = render;
  return () => { if (m._render === render) m._render = stock; };
}
