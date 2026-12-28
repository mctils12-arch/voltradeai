// groundDepth — the 3D ground costs the graphics chip less, the picture stays.
//
// WHY (owner, 2026-12-28: "It need to run smoothly"). With 3D terrain MapLibre
// draws the whole ground twice on every frame the camera moves: once as you see
// it, and once more, unseen, into a picture of depths. Only labels, icons and
// dots read that picture, to fade behind a hill. Timed by the chip itself on the
// owner's PC (Iris Xe, 2560x1305): 9 ms for the ground seen, 7 to 9 ms for the
// depths, of about 27 ms a frame.
//
// WHAT THIS DOES.
//  The depths are drawn at half the width and height. The labels look them up
//     by share of the screen, so nothing else changes. Off when the picture is
//     small already (a phone: it is made in page pixels, not screen pixels).
//
// It reads MapLibre internals, pinned by groundDepth.test.ts; if one is missing
// the map behaves as stock. Numbers: research/followed_plane_2026-12-28.md.

type Restore = () => void;
const none: Restore = () => undefined;

/** below this many page pixels on the long side the depths stay whole */
export const HALF_FROM_PX = 1200;

interface Target { destroy(): void; width?: number; height?: number }
interface TerrainLike {
  _fbo?: Target | null; _fboCoordsTexture?: Target | null; _fboDepthTexture?: Target | null;
}
interface PainterLike {
  width: number; height: number;
  drawFunctions?: { terrainDepth?(p: PainterLike, t: TerrainLike): void };
  terrainFacilitator?: { depthDirty: boolean };
  context: {
    gl: { canvas?: { clientWidth?: number; clientHeight?: number } };
    viewport: { set(v: number[]): void };
  };
}

const drop = (t: Target | null | undefined): void => { t?.destroy(); };

/** Wrap the painter's depth drawing. */
export function depthsAtHalfSize(painter: PainterLike | null | undefined): Restore {
  const fns = painter?.drawFunctions, stock = fns?.terrainDepth;
  if (!painter || !fns || typeof stock !== "function" || typeof painter.context?.viewport?.set !== "function") return none;
  let own: Pick<TerrainLike, "_fbo" | "_fboCoordsTexture" | "_fboDepthTexture"> = {}, of: TerrainLike | null = null;
  // the depths themselves belong to the terrain, which throws them away when it goes
  const free = () => { drop(own._fbo); drop(own._fboCoordsTexture); own = {}; of = null; };
  const whole = (t: TerrainLike) => { drop(t._fboDepthTexture); drop(t._fbo); drop(t._fboCoordsTexture); delete t._fbo; delete t._fboCoordsTexture; delete t._fboDepthTexture; };
  const half = (p: PainterLike, t: TerrainLike): void => {
    const w = p.width, h = p.height, page = p.context.gl.canvas;
    if (Math.max(page?.clientWidth ?? w, page?.clientHeight ?? h) < HALF_FROM_PX) {
      if (of) { free(); whole(t); }
      stock(p, t);
      return;
    }
    if (of !== t) { free(); whole(t); of = t; }
    const seen: { fbo?: Target | null; coords?: Target | null } = { fbo: t._fbo, coords: t._fboCoordsTexture };
    const put = (k: "_fbo" | "_fboCoordsTexture" | "_fboDepthTexture", v: Target | null | undefined) => { if (v) t[k] = v; else delete t[k]; };
    put("_fbo", own._fbo); put("_fboCoordsTexture", own._fboCoordsTexture); put("_fboDepthTexture", own._fboDepthTexture);
    const pw = Math.ceil(w / 2), ph = Math.ceil(h / 2);
    p.width = pw; p.height = ph;
    try { stock(p, t); } finally {
      own = { _fbo: t._fbo, _fboCoordsTexture: t._fboCoordsTexture, _fboDepthTexture: t._fboDepthTexture };
      // MapLibre throws both pictures away when the window, or the browser's own zoom, changes: a whole one of another size than this frame's goes here, before it can take the half one along
      const off = (whole = 0, half = 0, by = 1) => Math.abs(whole - half * by) > 0.01;
      if (seen.fbo && (off(seen.fbo.width, t._fbo?.width, w / pw) || off(seen.fbo.height, t._fbo?.height, h / ph))) { drop(seen.fbo); drop(seen.coords); seen.fbo = seen.coords = null; }
      put("_fbo", seen.fbo); put("_fboCoordsTexture", seen.coords); // the depths stay where the labels look for them
      p.width = w; p.height = h;
      p.context.viewport.set([0, 0, w, h]);
    }
  };
  painter.drawFunctions = { ...fns, terrainDepth: half };
  const mine = painter.drawFunctions;
  return () => {
    if (painter.drawFunctions === mine) painter.drawFunctions = fns;
    if (of) { const t = of; free(); whole(t); }
    if (painter.terrainFacilitator) painter.terrainFacilitator.depthDirty = true;
  };
}
