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
//  A. The depths are drawn at half the width and height. The labels look them up
//     by share of the screen, so nothing else changes. Off when the picture is
//     small already (a phone: it is made in page pixels, not screen pixels).
//  B. The ground's triangles are handed over in bands of 8 cells instead of rows
//     of 128: the chip then still remembers a corner when the next row needs it.
//     The same triangles, in another order; the ground never covers itself with
//     two triangles of the same depth, so the order can't be seen.
//
// It reads MapLibre internals, pinned by groundDepth.test.ts; if one is missing
// the map behaves as stock. Numbers: research/followed_plane_2026-12-28.md.

type Restore = () => void;
const none: Restore = () => undefined;

/** below this many page pixels on the long side the depths stay whole */
export const HALF_FROM_PX = 1200;
export const BAND = 8;

interface Target { destroy(): void; width?: number; height?: number }
interface TerrainLike {
  _fbo?: Target | null; _fboCoordsTexture?: Target | null; _fboDepthTexture?: Target | null;
  meshSize?: number;
  getTerrainMesh?(id: unknown): MeshLike;
  painter?: PainterLike;
}
interface MeshLike { indexBuffer?: { buffer?: unknown } }
interface PainterLike {
  width: number; height: number; pixelRatio?: number;
  drawFunctions?: { terrainDepth?(p: PainterLike, t: TerrainLike): void };
  terrainFacilitator?: { depthDirty: boolean };
  context: {
    gl: { ELEMENT_ARRAY_BUFFER: number; bufferSubData(target: number, at: number, data: Uint16Array): void };
    viewport: { set(v: number[]): void };
    unbindVAO?(): void;
    bindElementBuffer?: { set(b: unknown): void };
  };
}

const drop = (t: Target | null | undefined): void => { t?.destroy(); };

/** A. Wrap the painter's depth drawing. */
export function depthsAtHalfSize(painter: PainterLike | null | undefined): Restore {
  const fns = painter?.drawFunctions, stock = fns?.terrainDepth;
  if (!painter || !fns || typeof stock !== "function" || typeof painter.context?.viewport?.set !== "function") return none;
  let own: Pick<TerrainLike, "_fbo" | "_fboCoordsTexture" | "_fboDepthTexture"> = {}, of: TerrainLike | null = null;
  // the depths themselves belong to the terrain, which throws them away when it goes
  const free = () => { drop(own._fbo); drop(own._fboCoordsTexture); own = {}; of = null; };
  const whole = (t: TerrainLike) => { drop(t._fboDepthTexture); drop(t._fbo); drop(t._fboCoordsTexture); delete t._fbo; delete t._fboCoordsTexture; delete t._fboDepthTexture; };
  const half = (p: PainterLike, t: TerrainLike): void => {
    const w = p.width, h = p.height;
    if (Math.max(w, h) / (p.pixelRatio || 1) < HALF_FROM_PX) {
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
      // MapLibre throws both pictures away when the window changes size: a whole one of another size goes here, before it can take the half one along
      const now = t._fbo;
      if (seen.fbo && now && (Math.abs(seen.fbo.width! - now.width! * w / pw) > 0.01 || Math.abs(seen.fbo.height! - now.height! * h / ph) > 0.01)) { drop(seen.fbo); drop(seen.coords); seen.fbo = seen.coords = null; }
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

/** The ground mesh's cells, n by n, as triangles in bands. The corners of each triangle are MapLibre's. */
export function bandedCells(n: number, band = BAND): Uint16Array {
  const row = n + 1, out = new Uint16Array(6 * n * n);
  let i = 0;
  for (let x0 = 0; x0 < n; x0 += band) for (let y = 0; y < n; y++) for (let x = x0; x < Math.min(n, x0 + band); x++) {
    const q = y * row + x;
    out[i++] = q; out[i++] = q + row; out[i++] = q + row + 1;
    out[i++] = q; out[i++] = q + row + 1; out[i++] = q + 1;
  }
  return out;
}

/** B. Each ground mesh, once, when it is made. */
export function groundInBands(terrain: TerrainLike | null | undefined): Restore {
  const proto = terrain ? (Object.getPrototypeOf(terrain) as TerrainLike) : null, stock = proto?.getTerrainMesh;
  const c = terrain?.painter?.context;
  if (!proto || typeof stock !== "function" || typeof c?.unbindVAO !== "function" || typeof c.bindElementBuffer?.set !== "function" || typeof c.gl?.bufferSubData !== "function") return none;
  const done = new WeakSet<object>();
  const banded = function (this: TerrainLike, id: unknown): MeshLike {
    const mesh = stock.call(this, id), ctx = this.painter?.context, n = this.meshSize ?? 0;
    if (!done.has(mesh)) {
      done.add(mesh);
      if (ctx && mesh.indexBuffer?.buffer && Number.isInteger(n) && n > BAND && (n + 1) ** 2 <= 65536) {
        ctx.unbindVAO!(); // the buffer in use belongs to whichever mesh is bound
        ctx.bindElementBuffer!.set(mesh.indexBuffer.buffer);
        ctx.gl.bufferSubData(ctx.gl.ELEMENT_ARRAY_BUFFER, 0, bandedCells(n));
      }
    }
    return mesh;
  };
  proto.getTerrainMesh = banded;
  return () => { if (proto.getTerrainMesh === banded) proto.getTerrainMesh = stock; };
}
