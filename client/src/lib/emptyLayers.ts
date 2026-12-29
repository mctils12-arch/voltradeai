// LAYERS WITH NOTHING IN THE PIECE OF MAP BEING DRAWN (2026-12-28).
//
// MEASURED on the live site with 294 layers on, 3D ground, map moving, Chrome,
// Intel Iris Xe laptop: 13 of 36 ms of drawing go into the pictures of the
// ground, 2.8 ms of a frame into tile masks. A picture of the ground is drawn
// from every fill, line and photo layer whose SOURCE has a tile there. Most
// have a tile and nothing in it: a set of data about one region still has a
// (blank) tile in every other region, and a file with five kinds of line has
// all five layers where one of them runs. For each of those MapLibre drew the
// outline of the source's tiles as a mask, worked out the layer's settings and
// then found, tile by tile, that there was nothing to draw.
//
// Now the tiles are asked first. A layer of a kind that is drawn from prepared
// pieces ("buckets") and has none in the tiles at hand is passed over, mask
// and all. So is the mask of a layer that is hidden at this zoom or fully
// see-through. The mask is drawn for the source's next layer that does need it.
//
// NOTHING VISIBLE CHANGES: each of these draw functions passes over a tile
// without a bucket before it draws (emptyLayers.test.ts pins that against the
// installed MapLibre).

type Restore = () => void;
interface Paint { get(name: string): { constantOr?(other: number): number } | undefined }
export interface EmptyLayer { id: string; type: string; source?: string; paint?: Paint; isHidden?(zoom: number): boolean; isTileClipped?(): boolean }
interface Coord { key: string }
interface Manager { getTile?(coord: Coord): { buckets?: Record<string, unknown> } | undefined }
interface PainterLike {
  style?: { tileManagers?: Record<string, Manager> };
  transform?: { zoom: number };
  _renderTileClippingMasks?(layer: EmptyLayer, coords: Coord[] | undefined, toTexture: boolean): void;
  renderLayer?(painter: unknown, manager: Manager, layer: EmptyLayer, coords: Coord[] | undefined, options: unknown): unknown;
}

/** the kinds that draw a tile's bucket and nothing without one */
export const BUCKET_TYPES: ReadonlySet<string> = new Set(["fill", "line", "circle", "symbol", "fill-extrusion"]);

/** True when none of these tiles holds anything of this layer. Unknown counts as something. */
export function nothingIn(manager: Manager | undefined, layer: EmptyLayer, coords: Coord[] | undefined): boolean {
  if (!BUCKET_TYPES.has(layer.type) || !coords || typeof manager?.getTile !== "function") return false;
  for (const c of coords) {
    const buckets = manager.getTile(c)?.buckets;
    if (!buckets || buckets[layer.id]) return false;
  }
  return true;
}

const zero = (layer: EmptyLayer, name: string) => layer.paint?.get(name)?.constantOr?.(1) === 0;
/** MapLibre's own first check in drawFill and drawLine */
const seeThrough = (l: EmptyLayer) => l.type === "fill" ? zero(l, "fill-opacity") : l.type === "line" && (zero(l, "line-opacity") || zero(l, "line-width"));

export function skipEmptyLayers(painter: unknown): Restore {
  const p = painter as PainterLike | null;
  const mask = p?._renderTileClippingMasks, render = p?.renderLayer;
  if (!p || typeof mask !== "function" || typeof render !== "function") return () => undefined;
  const own = [Object.prototype.hasOwnProperty.call(p, "_renderTileClippingMasks"), Object.prototype.hasOwnProperty.call(p, "renderLayer")];
  const masks = function (this: PainterLike, layer: EmptyLayer, coords: Coord[] | undefined, toTexture: boolean): void {
    if (coords?.length && layer.source && layer.isTileClipped?.()
      && ((this.transform && layer.isHidden?.(this.transform.zoom)) || seeThrough(layer) || nothingIn(this.style?.tileManagers?.[layer.source], layer, coords))) return;
    mask.call(this, layer, coords, toTexture);
  };
  const drawing = function (this: PainterLike, painter_: unknown, manager: Manager, layer: EmptyLayer, coords: Coord[] | undefined, options: unknown): unknown {
    if (coords?.length && nothingIn(manager, layer, coords)) return undefined;
    return render.call(this, painter_, manager, layer, coords, options);
  };
  p._renderTileClippingMasks = masks;
  p.renderLayer = drawing;
  return () => {
    if (p._renderTileClippingMasks === masks) { if (own[0]) p._renderTileClippingMasks = mask; else delete p._renderTileClippingMasks; }
    if (p.renderLayer === drawing) { if (own[1]) p.renderLayer = render; else delete p.renderLayer; }
  };
}
