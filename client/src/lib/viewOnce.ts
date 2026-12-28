// viewOnce — which ground is in view is worked out once per frame, not once per layer.
//
// WHY. On every frame that the camera moves, each source walks the tile tree
// from the top to find its tiles in view (MapLibre's coveringTiles). For each
// tile on the way it makes a box as high as the ground there, looks the ground's
// height up in the terrain, and tests the box against the camera. The sources
// walk the same tiles: 1,000 to 1,500 height look-ups a frame with 20 layers
// over uptown Charlotte, and 38 to 50 ms of a frame on the owner's laptop
// (2026-12-28), the largest single cost there, before any layer is drawn.
//
// WHAT THIS DOES. While the sources are updated (`style._updateSources`, one go,
// one camera) a tile's box, its answer to the camera and its distance are kept,
// and the next source is given the same answer. Nothing outlives the call.
//
// The answers are MapLibre's own. One thing can differ: a height that arrives in
// the terrain's own update, between two sources, is used from the next frame on.
//
// It reads MapLibre internals, pinned by viewOnce.test.ts; if one is missing the
// map behaves as stock.

type Tile = { x: number; y: number; z: number };
interface Box { intersectsFrustum(f: unknown): number; intersectsPlane(p: unknown): number }
interface Provider {
  distanceToTile2d(x: number, y: number, t: Tile, box: Box): number;
  getWrap(center: unknown, t: Tile, wrap: number): number;
  allowVariableZoom(tr: unknown, o: unknown): boolean;
  allowWorldCopies(): boolean;
  getTileBoundingVolume(t: Tile, wrap: number, elevation: number, o: { terrain?: unknown }): Box;
  prepareNextFrame(): void;
}
interface TransformLike { getCameraFrustum?(): unknown; getClippingPlane?(): unknown; getCoveringTilesDetailsProvider?(): Provider; elevation?: number }

/** One tile's box with its answers. `d` is its distance from the camera. */
class KeptBox implements Box {
  private inFrustum = -1; private inPlane = -1; d = -1;
  constructor(readonly box: Box) {}
  intersectsFrustum(f: unknown): number { return this.inFrustum < 0 ? (this.inFrustum = this.box.intersectsFrustum(f)) : this.inFrustum; }
  intersectsPlane(p: unknown): number { return this.inPlane < 0 ? (this.inPlane = this.box.intersectsPlane(p)) : this.inPlane; }
}

/** Run `work` with the answers about this transform kept. */
export function keepingView<T>(transform: unknown, work: () => T): T {
  const tr = transform as TransformLike | null;
  if (!tr || typeof tr.getCameraFrustum !== "function" || typeof tr.getClippingPlane !== "function" || typeof tr.getCoveringTilesDetailsProvider !== "function"
    || Object.prototype.hasOwnProperty.call(tr, "getCoveringTilesDetailsProvider")) return work();
  const real = tr.getCoveringTilesDetailsProvider();
  const frustum = tr.getCameraFrustum(), plane = tr.getClippingPlane();
  // by wrap and zoom, then x and y in one number (at most 2 x 25 bits); with and without terrain apart
  const flat = new Map<number, Map<number, KeptBox>>(), high = new Map<number, Map<number, KeptBox>>();
  let terrain: unknown = null;
  const kept: Provider = {
    allowVariableZoom: (t, o) => real.allowVariableZoom(t, o),
    allowWorldCopies: () => real.allowWorldCopies(),
    getWrap: (c, t, w) => real.getWrap(c, t, w),
    prepareNextFrame: () => real.prepareNextFrame(),
    getTileBoundingVolume(t, wrap, elevation, o) {
      const ground = o?.terrain;
      if (ground && ground !== terrain) { high.clear(); terrain = ground; }
      const all = ground ? high : flat, level = t.z * 64 + wrap;
      let at = all.get(level);
      if (!at) all.set(level, at = new Map());
      const key = t.x * 33554432 + t.y;
      let box = at.get(key);
      if (!box) at.set(key, box = new KeptBox(real.getTileBoundingVolume(t, wrap, elevation, o)));
      return box;
    },
    distanceToTile2d(x, y, t, box) {
      const b = box as KeptBox;
      return b.d < 0 ? (b.d = real.distanceToTile2d(x, y, t, b.box)) : b.d;
    },
  };
  tr.getCameraFrustum = () => frustum;
  tr.getClippingPlane = () => plane;
  tr.getCoveringTilesDetailsProvider = () => kept;
  try { return work(); } finally {
    delete tr.getCameraFrustum; delete tr.getClippingPlane; delete tr.getCoveringTilesDetailsProvider;
  }
}

/** Around `style._updateSources`, over whatever is there. Returns undo. */
export function installViewOnce(map: unknown): () => void {
  const style = (map as { style?: { _updateSources?: (transform: unknown) => unknown } } | null)?.style;
  const before = style?._updateSources;
  if (!style || typeof before !== "function") return () => {};
  const own = Object.prototype.hasOwnProperty.call(style, "_updateSources");
  const update = function (this: unknown, transform: unknown) { return keepingView(transform, () => before.call(this, transform)); };
  style._updateSources = update;
  return () => {
    if (style._updateSources !== update) return;
    if (own) style._updateSources = before; else delete style._updateSources;
  };
}
