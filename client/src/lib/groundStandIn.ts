// groundStandIn — a new piece of 3D ground shows the picture that was there until its own is drawn.
//
// WHY (owner's PC, 2026-12-28, every layer on, map moving). With 3D ground each
// piece shows a picture made of the photo and every area and line on it, 5 ms of the
// page's time per picture. A piece that comes into view has none, so MapLibre draws
// it in that very frame: at a change of zoom level ten at once, 50 to 60 ms, in
// frames that should take 22. During a fast zoom most of them are gone again before
// anyone could look at them.
//
// WHAT THIS DOES. The pictures of the pieces just left are still on the chip. A new
// piece gets a copy of what covered its place: its own earlier picture, the pieces
// it is made of, or its part of the larger one. The chip does the copying. Where
// nothing covers the place it starts with the photo alone, one layer instead of
// hundreds (terrainBakeBatcher.ts); without a photo it is drawn at once as before.
// There is never a hole. Its own picture is drawn as soon as its turn comes, a few
// a frame by what they cost on this machine.
//
// It reads MapLibre internals (webgl/render_pool.ts, webgl/render_to_texture.ts),
// pinned by groundStandIn.test.ts; if one is missing every new piece is drawn at once.

interface Ref { id: number; stamp: number }
interface Picture { id: number; stamp: number; inUse: boolean; fbo: { framebuffer: unknown; width: number; height: number } }
interface Pool {
  _objects?: Picture[]; _context?: { gl: WebGL2RenderingContext; bindFramebuffer?: { set(f: unknown): void } };
  /** `tile`: whom it is for, so that the picture gets its size (groundPictures.ts) */
  getOrCreateFreeObject?(tile: GroundTile): Picture; useObject?(p: Picture): void; stampObject?(p: Picture): void; isFull?(): boolean;
}
interface Id { wrap?: number; overscaledZ?: number; canonical?: { x: number; y: number; z: number } }
export interface GroundTile { tileID: Id; rtt: unknown[] }
interface Kept { z: number; x: number; y: number; rtt: Ref[]; look: string }
/** a picture, and which part of it goes to which part of the new one: [left, top, size] of 0 to 1 */
interface Piece { from: Kept; src: [number, number, number]; dst: [number, number, number] }

/** Larger pieces further up than this, or smaller ones further down, are too coarse, or too many, to stand in. */
export const LEVELS = 3;
/** pieces remembered; those whose picture is gone are dropped first */
const MOST = 240;

const name = (w: number, z: number, x: number, y: number) => `${w}/${z}/${x}/${y}`;

export function createStandIns() {
  const kept = new Map<string, Kept>();
  const alive = (pool: Pool, k: Kept | undefined, look: string): k is Kept =>
    !!k && k.look === look && k.rtt.length > 0 && k.rtt.every((r) => r && pool._objects?.[r.id]?.stamp === r.stamp);

  /** what covers this place now, best first: itself, all the smaller ones, a larger one */
  const cover = (pool: Pool, tile: GroundTile, look: string): Piece[] | null => {
    const { canonical: c, wrap: w = 0, overscaledZ } = tile.tileID;
    if (!c || overscaledZ !== c.z) return null;
    const at = (z: number, x: number, y: number) => { const k = kept.get(name(w, z, x, y)); return alive(pool, k, look) ? k : null; };
    const down = (z: number, x: number, y: number, left: number, top: number, size: number): Piece[] | null => {
      const k = at(z, x, y);
      if (k) return [{ from: k, src: [0, 0, 1], dst: [left, top, size] }];
      if (z - c.z >= LEVELS) return null;
      const out: Piece[] = [];
      for (let i = 0; i < 4; i++) {
        const p = down(z + 1, x * 2 + (i & 1), y * 2 + (i >> 1), left + (i & 1) * size / 2, top + (i >> 1) * size / 2, size / 2);
        if (!p) return null;
        out.push(...p);
      }
      return out;
    };
    const smaller = down(c.z, c.x, c.y, 0, 0, 1);
    if (smaller) return smaller;
    for (let up = 1; up <= LEVELS && up <= c.z; up++) {
      const k = at(c.z - up, c.x >> up, c.y >> up);
      if (k) { const n = 2 ** up; return [{ from: k, src: [(c.x % n) / n, (c.y % n) / n, 1 / n], dst: [0, 0, 1] }]; }
    }
    return null;
  };

  return {
    /** Tell it of the pieces with a picture of their own, also one MapLibre is about to
     *  draw into `rtt`. Copies are not told, or a copy of a copy of a copy would follow.
     *  `look`: pictures of another look don't fit (how many parts a picture has). */
    remember(tiles: Iterable<GroundTile>, look: string): void {
      for (const t of tiles) {
        const { canonical: c, wrap: w = 0, overscaledZ } = t.tileID;
        if (!c || overscaledZ !== c.z) continue;
        const n = name(w, c.z, c.x, c.y), was = kept.get(n);
        if (was?.rtt === t.rtt) continue; // the look it was drawn with stays with it
        kept.delete(n); // the newest last
        kept.set(n, { z: c.z, x: c.x, y: c.y, rtt: t.rtt as Ref[], look });
      }
    },
    forget(): void { kept.clear(); },
    size: () => kept.size,
    has: (pool: unknown, tile: GroundTile, look: string) => !!cover(pool as Pool, tile, look),
    /**
     * Give each of these pieces a stand-in, where there is one. Returns those that
     * got one; the others have to be drawn now. All are found before any is made, so
     * that a new picture never takes the place of one that is still to be copied.
     */
    give(pool_: unknown, tiles: readonly GroundTile[], look: string): Set<GroundTile> {
      const pool = pool_ as Pool, got = new Set<GroundTile>(), ctx = pool?._context, gl = ctx?.gl;
      if (!gl || typeof gl.blitFramebuffer !== "function" || typeof ctx?.bindFramebuffer?.set !== "function" || !pool._objects
        || typeof pool.getOrCreateFreeObject !== "function" || typeof pool.useObject !== "function" || typeof pool.stampObject !== "function" || typeof pool.isFull !== "function") return got;
      const plans = tiles.map((t) => [t, cover(pool, t, look)] as const).filter((p): p is readonly [GroundTile, Piece[]] => !!p[1]);
      if (!plans.length) return got;
      const held = new Set<Picture>();
      const hold = (p: Picture) => { if (!p.inUse) { p.inUse = true; held.add(p); } };
      // how many copies are still to be taken of each: after the last its room is free
      // for the next new picture, so the pool hardly grows
      const due = new Map<Picture, number>();
      for (const [, pieces] of plans) for (const p of pieces) for (const r of p.from.rtt) { const o = pool._objects[r.id]; hold(o); due.set(o, (due.get(o) ?? 0) + 1); }
      const taken = (pieces: Piece[]) => { for (const p of pieces) for (const r of p.from.rtt) {
        const o = pool._objects![r.id], n = due.get(o)! - 1;
        due.set(o, n);
        if (!n && held.delete(o)) o.inUse = false;
      } };
      try {
        for (const [tile, pieces] of plans) {
          const own = pieces.length === 1 && pieces[0].dst[2] === 1 && pieces[0].src[2] === 1 ? pieces[0].from : null;
          if (own) { tile.rtt = own.rtt; got.add(tile); for (const r of own.rtt) due.set(pool._objects[r.id], Infinity); continue; } // back in view: its own picture is still there
          const stacks = pieces[0].from.rtt.length;
          if (pieces.some((p) => p.from.rtt.length !== stacks)) { taken(pieces); continue; }
          const made: Ref[] = [];
          for (let s = 0; s < stacks && !pool.isFull(); s++) {
            const to = pool.getOrCreateFreeObject(tile);
            hold(to);
            pool.useObject(to);
            pool.stampObject(to);
            ctx.bindFramebuffer.set(to.fbo.framebuffer);
            for (const { from, src, dst } of pieces) {
              const f = pool._objects[from.rtt[s].id].fbo;
              gl.bindFramebuffer(gl.READ_FRAMEBUFFER, f.framebuffer as WebGLFramebuffer);
              // a picture has north at the top of the chip's upside-down picture
              const box = (b: { width: number; height: number }, [l, t, n]: [number, number, number]) => [l * b.width, (1 - t - n) * b.height, (l + n) * b.width, (1 - t) * b.height].map(Math.round) as [number, number, number, number];
              gl.blitFramebuffer(...box(f, src), ...box(to.fbo, dst), gl.COLOR_BUFFER_BIT, gl.LINEAR);
            }
            gl.bindFramebuffer(gl.READ_FRAMEBUFFER, to.fbo.framebuffer as WebGLFramebuffer); // as MapLibre believes it is
            made.push({ id: to.id, stamp: to.stamp });
          }
          if (made.length === stacks) { tile.rtt = made; got.add(tile); }
          taken(pieces);
        }
      } finally { for (const p of held) p.inUse = false; }
      if (kept.size > MOST) for (const [n, k] of kept) if (!alive(pool, k, k.look)) kept.delete(n);
      return got;
    },
  };
}

/** Milliseconds of a frame that new pictures may take while the map moves, how many
 *  are drawn whatever they cost, and how much more fits when it stands still. */
export const NEW_MS = 8, NEW_LEAST = 2, STILL = 3;
/** How many new pictures fit in a frame when one costs `each` ms. Not measured yet: all. */
export const newPictures = (each: number | null, still = false): number =>
  each === null ? Infinity : Math.max(NEW_LEAST * (still ? 2 : 1), Math.floor(NEW_MS * (still ? STILL : 1) / Math.max(0.01, each)));

/** What is at hand for a piece that came into view without a picture. */
export interface NewPiece { key: string; whole: boolean; copy: boolean }
/**
 * Which new pieces are drawn in this frame and what the others show until their turn.
 * Those nothing can stand in for go first; one that can is only drawn now when its
 * photo is all there, or it would be drawn again a moment later.
 */
export function planNew(pieces: readonly NewPiece[], room: number, photo: boolean): { draw: string[]; copy: string[]; light: string[] } {
  const draw: string[] = [], copy: string[] = [], light: string[] = [];
  for (const p of pieces) if (!p.copy) (draw.length < room || !photo ? draw : light).push(p.key);
  for (const p of pieces) if (p.copy) (draw.length < room && p.whole ? draw : copy).push(p.key);
  return { draw, copy, light };
}
