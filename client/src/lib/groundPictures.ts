// groundPictures — the 3D terrain keeps the ground pictures it still needs.
//
// WHY. With terrain on, MapLibre draws the imagery and every area and line into
// a picture per ground tile and shows the picture until something changes. The
// pictures live in a pool with room for 30 (webgl/render_pool.ts), and two rules
// of that pool make it draw them again for nothing:
//   1. a ground tile that comes into view takes the picture used longest ago,
//      also when a tile still in view needs it. That one is drawn again, takes
//      the next one's, and so on: with MapLibre's own pool 3 to 6 pictures are
//      drawn for each new tile instead of one (groundPictures.test.ts);
//   2. with more than 30 ground tiles in view every picture is drawn again on
//      every frame, also when nothing moves. Looking straight down a large
//      window has 11 to 18; tilted it has 28 to 34.
//
// WHAT THIS DOES. A new tile takes a picture no tile in view uses, or a new one,
// and the pool grows to what the view needs, up to MOST. MapLibre gives each
// picture a depth buffer of its own, as large as the picture and never read
// after it is drawn; one is shared instead, so 60 pictures take the memory
// 30 took. Nothing about a picture changes: not its size, not its content.
//
// AND LETS GO OF THE REST (2026-12-28, after 3D went off in the owner's Chrome).
// A picture of 2,048 x 2,048 is 17 MB. His view needs 4 to 18 of them, his graphics
// chip shares 8 GB with the PC, and the pool only ever grew: after a tilted view it
// kept what that view had needed.
//   * A picture no tile in view uses is freed after LEFT_MS; at once when the pool is
//     over LIMIT.
//   * The pictures together stay within LIMIT. A view that needs more than fits gets
//     its nearest tiles in full and the farthest at half the size. From the owner's
//     window that is the 15th tile on, on the horizon, where a tile covers about as
//     many dots of the screen as the half size has.
//
// THE SPARE TILE TEXTURES TOO. MapLibre keeps up to 50 textures of each size for the
// next tile. While following a plane that was about 50 spare height tiles of 1 MB each
// and as many spare photos. SPARE bytes of each size are kept now, a few frames' worth.
//
// It reads MapLibre internals, pinned by the test against the installed source;
// if one is missing the map behaves as stock.

/** Ground pictures kept at most: twice MapLibre's 30. */
export const MOST = 60;
/** bytes of all pictures together, and how long one that is out of view may stay */
export const LIMIT = 256e6, LEFT_MS = 5000;
/** bytes of spare tile textures kept of each size */
export const SPARE = 8e6;

interface Picture { id: number; stamp: number; inUse: boolean; size?: number; last?: number; texture?: { destroy?(): void }; fbo?: { framebuffer?: unknown } }
interface GroundTile { rtt: { id: number; stamp: number }[]; rttFingerprint?: Record<string, unknown> }
interface PoolLike {
  _objects: Picture[]; _recentlyUsed: number[]; _size: number;
  _context?: { createRenderbuffer(...a: unknown[]): unknown; gl?: { deleteFramebuffer?(f: unknown): void } };
  _tileSize?: number;
  _createObject(id: number): Picture;
  /** `tile`: whom it is for; without it, the one MapLibre is about to draw */
  getOrCreateFreeObject(tile?: GroundTile): Picture;
  isFull(): boolean;
}
interface GroundLike { pool?: PoolLike; _renderableTiles?: GroundTile[]; _rttTiles?: GroundTile[]; prepareForRender?(...a: unknown[]): unknown }

const TIDY = new WeakMap<object, (now: number) => boolean>();
const bytes = (size: number) => size * size * 4;

/** How many of `count` pictures of `full` dots a side can be that size, the others
 *  half, and all stay within `limit`. All of them if they fit; one at least. */
export function howManyFull(count: number, full: number, limit = LIMIT): number {
  if (count * bytes(full) <= limit) return count;
  return Math.max(1, Math.min(count, Math.floor((limit - count * bytes(full / 2)) / (bytes(full) - bytes(full / 2)))));
}

/** Patch one pool. `inView` gives the ground tiles of the frame being drawn, nearest
 *  first; `drawing` the one whose picture is asked for. */
export function keepPicturesInView(pool: PoolLike | null | undefined, inView: () => readonly GroundTile[], most = MOST, drawing: () => GroundTile | undefined = () => undefined, limit = LIMIT): boolean {
  if (!pool || TIDY.has(pool)) return false;
  const { getOrCreateFreeObject: stock, isFull: stockFull, _createObject: create } = pool;
  if (typeof stock !== "function" || typeof stockFull !== "function" || typeof create !== "function"
    || !Array.isArray(pool._objects) || !Array.isArray(pool._recentlyUsed) || typeof pool._size !== "number") return false;

  const depth: Record<number, unknown> = {};
  let now = 0;
  const full = pool._tileSize ?? 0;
  pool._createObject = function (this: PoolLike, id: number) {
    const c = this._context, own = c?.createRenderbuffer, size = this._tileSize ?? 0;
    if (!c || typeof own !== "function") return Object.assign(create.call(this, id), { size, last: now });
    c.createRenderbuffer = (...a: unknown[]) => (depth[size] ??= own.apply(c, a));
    try { return Object.assign(create.call(this, id), { size, last: now }); } finally { c.createRenderbuffer = own; }
  };
  const gone = (o: Picture) => o.size === -1;
  const make = (id: number, size: number) => {
    pool._tileSize = size;
    try { return (pool._objects[id] = pool._createObject(id)); } finally { pool._tileSize = full; }
  };
  /** frees the picture and keeps its number, for a new one */
  const drop = (o: Picture) => {
    o.texture?.destroy?.();
    if (o.fbo?.framebuffer) pool._context?.gl?.deleteFramebuffer?.(o.fbo.framebuffer); // not fbo.destroy(): the depth buffer is everyone's
    pool._recentlyUsed = pool._recentlyUsed.filter((id) => id !== o.id);
    pool._objects[o.id] = { id: o.id, stamp: -1, inUse: false, size: -1, texture: { destroy() { /* it is gone */ } }, fbo: { destroy() { /* it is gone */ } } as Picture["fbo"] };
  };
  const held = () => pool._objects.reduce((n, o) => n + (gone(o) ? 0 : bytes(o.size ?? 0)), 0);
  const needed = () => {
    const ids = new Set<number>();
    for (const t of inView()) for (const r of t.rtt) if (r && pool._objects[r.id]?.stamp === r.stamp) ids.add(r.id);
    return ids;
  };
  /** the size for a tile: by its place in the line, nearest first */
  const sizeFor = (tile: GroundTile | undefined) => {
    const tiles = inView(), stacks = Math.max(1, ...tiles.map((t) => t.rtt.length)), i = tile ? tiles.indexOf(tile) : 0;
    return i < howManyFull(tiles.length * stacks, full, limit) / stacks ? full : full / 2;
  };

  // room for one more: up to `most`, and never less than MapLibre has
  const grow = () => {
    if (pool._objects.length < pool._size || pool._objects.some(gone)) return true;
    if (pool._size >= most) return false;
    pool._size++;
    return true;
  };
  pool.isFull = function (this: PoolLike) { return stockFull.call(this) && !grow(); };
  pool.getOrCreateFreeObject = function (this: PoolLike, tile = drawing()) {
    const keep = needed(), size = sizeFor(tile);
    const free = this._recentlyUsed.map((id) => this._objects[id]).filter((o) => !o.inUse && !keep.has(o.id));
    const fits = free.find((o) => o.size === size);
    if (fits) return fits;
    // over the limit: what nobody needs goes first
    for (const o of free) { if (held() + bytes(size) <= limit) break; drop(o); }
    const empty = this._objects.findIndex(gone);
    if (empty >= 0) return make(empty, size);
    if (grow()) return make(this._objects.length, size);
    return free[0] ?? stock.call(this);
  };
  TIDY.set(pool, (t: number) => {
    now = t;
    const keep = needed();
    let waits = false, over = held() - limit;
    for (const o of [...pool._objects]) {
      if (gone(o)) continue;
      if (keep.has(o.id) || o.inUse) { o.last = t; continue; }
      if (over > 0 || t - (o.last ?? t) >= LEFT_MS) { over -= bytes(o.size ?? 0); drop(o); } else waits = true;
    }
    // a tile whose place in the line changed is drawn again in its new size: larger when
    // it came nearer, smaller only when the limit asks for it
    for (const tile of inView()) {
      const has = pool._objects[tile.rtt[0]?.id];
      if (!has || !tile.rttFingerprint || has.stamp !== tile.rtt[0].stamp) continue;
      const wants = sizeFor(tile);
      if ((has.size ?? full) < wants || (over > 0 && (has.size ?? 0) > wants)) tile.rttFingerprint = {}; // MapLibre's own note of what is in it
    }
    return waits;
  });
  return true;
}

/** Attach to the class behind `painter.renderToTexture`: every switch of the
 *  terrain and of its quality makes a new object with a new pool. Returns undo. */
export function installGroundPictures(renderToTexture: object | null | undefined): () => void {
  if (!renderToTexture) return () => {};
  const proto = Object.getPrototypeOf(renderToTexture) as GroundLike;
  const stock = proto.prepareForRender;
  if (typeof stock !== "function") return () => {};
  let timer: ReturnType<typeof setTimeout> | undefined;
  const prepare = function (this: GroundLike, ...a: unknown[]) {
    keepPicturesInView(this.pool, () => this._renderableTiles ?? [], MOST, () => this._rttTiles?.at(-1));
    // before MapLibre looks which pictures are out of date; a map at rest draws no
    // frames, so what is left over is looked at once more by the clock
    const tidy = () => (this.pool && TIDY.get(this.pool)?.(performance.now())) || false;
    if (tidy()) timer ??= setTimeout(() => { timer = undefined; tidy(); }, LEFT_MS + 100);
    return stock.apply(this, a);
  };
  proto.prepareForRender = prepare;
  return () => { clearTimeout(timer); if (proto.prepareForRender === prepare) proto.prepareForRender = stock; };
}

interface TileTexture { size?: [number, number]; destroy?(): void }
interface PainterLike { _tileTextures?: Record<number, unknown[]>; saveTileTexture?(texture: TileTexture): void }

/** Keep no more spare tile textures of a size than `most` bytes. Returns undo. */
export function fewerSpareTextures(painter: unknown, most = SPARE): () => void {
  const p = painter as PainterLike | null, stock = p?.saveTileTexture;
  if (!p || typeof stock !== "function" || !p._tileTextures) return () => {};
  const own = Object.prototype.hasOwnProperty.call(p, "saveTileTexture");
  const save = function (this: PainterLike, texture: TileTexture): void {
    const side = texture.size?.[0] ?? 0, spare = this._tileTextures?.[side]?.length ?? 0;
    if (spare > 0 && (spare + 1) * bytes(side) > most && typeof texture.destroy === "function") texture.destroy();
    else stock.call(this, texture);
  };
  p.saveTileTexture = save;
  return () => { if (p.saveTileTexture !== save) return; if (own) p.saveTileTexture = stock; else delete p.saveTileTexture; };
}
