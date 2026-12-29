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
// It reads MapLibre internals, pinned by the test against the installed source;
// if one is missing the map behaves as stock.

/** Ground pictures kept at most: twice MapLibre's 30, in the same memory. */
export const MOST = 60;

interface Picture { id: number; stamp: number; inUse: boolean }
interface GroundTile { rtt: { id: number; stamp: number }[] }
interface PoolLike {
  _objects: Picture[]; _recentlyUsed: number[]; _size: number;
  _context?: { createRenderbuffer(...a: unknown[]): unknown };
  _createObject(id: number): Picture;
  getOrCreateFreeObject(): Picture;
  isFull(): boolean;
}
interface GroundLike { pool?: PoolLike; _renderableTiles?: GroundTile[]; prepareForRender?(...a: unknown[]): unknown }

const DONE = new WeakSet<object>();

/** Patch one pool. `inView` gives the ground tiles of the frame being drawn. */
export function keepPicturesInView(pool: PoolLike | null | undefined, inView: () => readonly GroundTile[], most = MOST): boolean {
  if (!pool || DONE.has(pool)) return false;
  const { getOrCreateFreeObject: stock, isFull: stockFull, _createObject: create } = pool;
  if (typeof stock !== "function" || typeof stockFull !== "function" || typeof create !== "function"
    || !Array.isArray(pool._objects) || !Array.isArray(pool._recentlyUsed) || typeof pool._size !== "number") return false;
  DONE.add(pool);

  let depth: unknown = null;
  pool._createObject = function (this: PoolLike, id: number) {
    const c = this._context, own = c?.createRenderbuffer;
    if (!c || typeof own !== "function") return create.call(this, id);
    c.createRenderbuffer = (...a: unknown[]) => (depth ??= own.apply(c, a));
    try { return create.call(this, id); } finally { c.createRenderbuffer = own; }
  };

  // room for one more: up to `most`, and never less than MapLibre has
  const grow = () => {
    if (pool._objects.length < pool._size) return true;
    if (pool._size >= most) return false;
    pool._size++;
    return true;
  };
  pool.isFull = function (this: PoolLike) { return stockFull.call(this) && !grow(); };
  pool.getOrCreateFreeObject = function (this: PoolLike) {
    const needed = new Set<number>();
    for (const t of inView()) for (const r of t.rtt) if (r && this._objects[r.id]?.stamp === r.stamp) needed.add(r.id);
    for (const id of this._recentlyUsed) if (!this._objects[id].inUse && !needed.has(id)) return this._objects[id];
    if (grow()) {
      const made = this._createObject(this._objects.length);
      this._objects.push(made);
      return made;
    }
    return stock.call(this);
  };
  return true;
}

/** Attach to the class behind `painter.renderToTexture`: every switch of the
 *  terrain and of its quality makes a new object with a new pool. Returns undo. */
export function installGroundPictures(renderToTexture: object | null | undefined): () => void {
  if (!renderToTexture) return () => {};
  const proto = Object.getPrototypeOf(renderToTexture) as GroundLike;
  const stock = proto.prepareForRender;
  if (typeof stock !== "function") return () => {};
  const prepare = function (this: GroundLike, ...a: unknown[]) {
    keepPicturesInView(this.pool, () => this._renderableTiles ?? []);
    return stock.apply(this, a);
  };
  proto.prepareForRender = prepare;
  return () => { if (proto.prepareForRender === prepare) proto.prepareForRender = stock; };
}
