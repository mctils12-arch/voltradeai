// dateLine — a tilted globe at the 180° line asks for the tiles in view, not for thousands.
//
// WHY (found 2026-12-28 while flying two test maps over it). To choose how fine
// the ground must be, MapLibre 5.24 measures how far the camera is from the middle
// of the view on the flat world map. On the globe the camera's own place is always
// given between -180° and 180°. When the middle of the view lies just past the
// 180° line and the camera, further back, still before it, that distance comes out
// as the whole way round the world. The map then takes the ground for very close
// and asks every source for its finest tiles: 1,150 to 5,509 instead of about ten,
// per source (Fiji, the Aleutians, a ship or a plane followed across it).
//
// WHAT THIS DOES. While the tiles in view are worked out, the camera's place is
// given on the same side as the middle of the view. Only that one question is
// answered differently: it is recognised by the point it is asked about.
//
// It reads MapLibre internals, pinned by dateLine.test.ts; if one is missing the
// map behaves as stock.

interface Coord { x: number }
interface TransformLike { center?: { lng: number }; getCameraPoint(): object; screenPointToMercatorCoordinate(p: object, terrain?: unknown): Coord; getCoveringTilesDetailsProvider?(): { allowWorldCopies(): boolean } }

/** Call once the map has its transform. Returns undo. */
export function installDateLine(map: unknown): () => void {
  const tr = (map as { transform?: TransformLike } | null)?.transform;
  const proto = tr && (Object.getPrototypeOf(tr) as TransformLike);
  if (!proto || !Object.prototype.hasOwnProperty.call(proto, "getCameraPoint") || !Object.prototype.hasOwnProperty.call(proto, "screenPointToMercatorCoordinate")) return () => undefined;
  const point = proto.getCameraPoint, at = proto.screenPointToMercatorCoordinate;
  let camera: object | null = null;
  const ourPoint = function (this: TransformLike) { return (camera = point.call(this)); };
  const ourAt = function (this: TransformLike, p: object, terrain?: unknown) {
    const c = at.call(this, p, terrain);
    if (p !== camera || !this.center || this.getCoveringTilesDetailsProvider?.().allowWorldCopies() !== false) return c; // a flat map gives it right
    c.x -= Math.round(c.x - (this.center.lng + 180) / 360);
    return c;
  };
  proto.getCameraPoint = ourPoint; proto.screenPointToMercatorCoordinate = ourAt;
  return () => {
    if (proto.getCameraPoint === ourPoint) proto.getCameraPoint = point;
    if (proto.screenPointToMercatorCoordinate === ourAt) proto.screenPointToMercatorCoordinate = at;
  };
}
