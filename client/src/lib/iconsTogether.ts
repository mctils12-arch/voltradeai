// iconsTogether — icons with a draw order are drawn a tile at a time, not one by one.
//
// WHY. When icons may overlap and the layer has a `symbol-sort-key`, MapLibre
// cuts each tile's icons into one piece per different key, so that it can draw
// the pieces of all tiles in key order, and draws every piece twice (outline,
// then fill). River gauges (ranked by flow) and cell towers (by height) have
// nearly as many keys as icons: 172 and 672 draws a frame over uptown Charlotte
// (2026-12-28), where a layer without a key takes two per tile.
//
// WHAT THIS DOES. Before a tile's icons go to the graphics card its pieces are
// joined, in key order, into one; and outline and fill are drawn together, icon
// by icon (MapLibre's own way for outlines up to 1 px, and the same colors: the
// shader mixes the two exactly as the two draws would).
//
// SAME PICTURE, with two exceptions, both where icons cover each other: across
// the edge of two tiles the order goes by tile, and icons with the very same key
// each keep their outline. Which icons are shown, and where, is not touched.
//
// It reads MapLibre internals, pinned by iconsTogether.test.ts; if one is
// missing the map behaves as stock.

interface Segment { sortKey?: number; vertexOffset: number; primitiveOffset: number; vertexLength: number; primitiveLength: number; vaos: object }
interface Buffers { indexArray?: { uint16?: Uint16Array; length: number }; segments?: { segments: Segment[] } }
interface BucketLike { uploaded?: boolean; sortFeaturesByKey?: boolean; canOverlap?: boolean; icon?: Buffers; layers?: object[] }
interface TileLike { buckets?: Record<string, BucketLike>; upload?(context: unknown): void }
interface LayerLike { type: string; paint?: { get(name: string): unknown } }
interface PainterLike { renderLayer?(painter: unknown, manager: unknown, layer: LayerLike, ...rest: unknown[]): unknown }

/** the most vertices one piece can point at (16-bit indices) */
const ROOM = 65535;

/** Join the pieces of one tile's icons, in the order they have. Returns whether anything was joined. */
export function joinPieces(b: Buffers | undefined): boolean {
  const all = b?.segments?.segments, idx = b?.indexArray?.uint16;
  if (!all || !idx || all.length < 2) return false;
  const out: Segment[] = [];
  let last: Segment | null = null;
  for (const s of all) {
    const follows = last && s.vertexOffset === last.vertexOffset + last.vertexLength && s.primitiveOffset === last.primitiveOffset + last.primitiveLength;
    if (last && follows && last.vertexLength + s.vertexLength <= ROOM) {
      const by = last.vertexLength;
      for (let i = s.primitiveOffset * 3, end = i + s.primitiveLength * 3; i < end; i++) idx[i] += by;
      last.vertexLength += s.vertexLength;
      last.primitiveLength += s.primitiveLength;
    } else out.push(last = { ...s, vaos: {} });
  }
  if (out.length === all.length) return false;
  b!.segments!.segments = out;
  return true;
}

/** Outline and fill in one draw: the draw code asks for the outline's width with `constantOr(null)` to choose. */
export function outlineWithFill(layer: LayerLike): void {
  const v = layer.paint?.get("icon-halo-width") as { constantOr?: (d: unknown) => unknown } | undefined;
  if (!v || typeof v.constantOr !== "function" || Object.prototype.hasOwnProperty.call(v, "constantOr")) return;
  const own = v.constantOr;
  v.constantOr = function (this: unknown, d: unknown) { return d === null ? 1 : own.call(this, d); };
}

/** `tile` is any tile of the map: the patch goes on its class. Returns undo. */
export function installIconsTogether(painter: unknown, tile: object | null | undefined): () => void {
  const p = painter as PainterLike | null;
  const proto = tile ? Object.getPrototypeOf(tile) as TileLike : null;
  const upload = proto?.upload, render = p?.renderLayer;
  if (!p || !proto || typeof upload !== "function" || typeof render !== "function") return () => {};
  const joined = new WeakSet<object>();
  const uploading = function (this: TileLike, context: unknown): void {
    for (const id in this.buckets) {
      const b = this.buckets[id];
      if (b.uploaded || !b.sortFeaturesByKey || !b.canOverlap) continue;
      joinPieces(b.icon);
      for (const l of b.layers ?? []) joined.add(l);
    }
    return upload.call(this, context);
  };
  const own = Object.prototype.hasOwnProperty.call(p, "renderLayer");
  const drawing = function (this: unknown, a: unknown, m: unknown, layer: LayerLike, ...rest: unknown[]): unknown {
    if (layer.type === "symbol" && joined.has(layer)) outlineWithFill(layer);
    return render.call(this, a, m, layer, ...rest);
  };
  proto.upload = uploading;
  p.renderLayer = drawing;
  return () => {
    if (proto.upload === uploading) proto.upload = upload;
    if (p.renderLayer === drawing) { if (own) p.renderLayer = render; else delete p.renderLayer; }
  };
}
