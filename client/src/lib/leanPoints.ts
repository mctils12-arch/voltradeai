// leanPoints — a list of points that never changes, held once (leanShapes.ts does the same for lines and areas).
//
// WHY. MapLibre's helper keeps such a list as objects and, for every zoom level on the way down to the view, a copy of
// it cut into tiles, all of which stay: 4,900 data centers took 11 MB there. Here a point is its place (16 bytes) and
// its tags by number, and a map tile is made when the map asks for it. Order, places and tags are those of MapLibre.

import { EXTENT, LeanShapes, lineShapes, MARGIN, projectX, projectY, shapesSource, TagList, TileLayer, Bytes, type LeanParts, type ShapeProps, type TileCutter, type Value } from "./leanShapes.ts";

export interface PointParts { places: Float64Array; tags: Uint32Array; tagAt: Uint32Array; names: Uint8Array[]; values: Value[] }

export class LeanPoints implements TileCutter<PointParts> {
  private constructor(private readonly held: PointParts) {}
  static from(parts: PointParts): LeanPoints { return new LeanPoints(parts); }
  static of(points: ReadonlyArray<{ lon: number; lat: number; props: ShapeProps }>): LeanPoints {
    const places = new Float64Array(points.length * 2), tagAt = new Uint32Array(points.length + 1), list = new TagList();
    points.forEach((p, i) => { places[i * 2] = projectX(p.lon); places[i * 2 + 1] = projectY(p.lat); tagAt[i] = list.add(p.props); });
    tagAt[points.length] = list.length;
    return new LeanPoints({ places, tagAt, tags: list.tags, names: list.names, values: list.values });
  }
  get count(): number { return this.held.places.length / 2; }
  parts(): PointParts { return this.held; }

  tile(z: number, x: number, y: number): Uint8Array {
    const { places, tags, tagAt, names, values } = this.held, z2 = 2 ** z, m = MARGIN / EXTENT, layer = new TileLayer(names, values), geo = new Bytes();
    const x0 = (x - m) / z2, x1 = (x + 1 + m) / z2, y0 = (y - m) / z2, y1 = (y + 1 + m) / z2;
    for (const shift of [1, 0, -1]) for (let i = 0; i < places.length; i += 2) { // the world's copies beside it, in MapLibre's order
      const px = places[i] + shift, py = places[i + 1];
      if (px < x0 || px >= x1 || py < y0 || py >= y1) continue;
      geo.at = 0;
      geo.int((1 << 3) | 1); geo.zig(Math.round(EXTENT * (px * z2 - x))); geo.zig(Math.round(EXTENT * (py * z2 - y)));
      layer.add(tags, tagAt[i / 2], tagAt[i / 2 + 1], 1, geo);
    }
    return layer.done();
  }
}

type Feature = { properties?: unknown; geometry?: { type?: string; coordinates?: unknown } | null };
/** A map source for a GeoJSON list that is set once, all points or all lines. Its style layers need "source-layer":
 *  SHAPES_LAYER, and dropShapes(name) goes with removeSource(name). */
export function fixedSource(name: string, data: unknown): ReturnType<typeof shapesSource> {
  const features = ((data as { features?: Feature[] } | null)?.features ?? []);
  if (!features.some((f) => f.geometry?.type === "Point")) return shapesSource(name, new LeanShapes(lineShapes(features), false));
  return shapesSource(name, LeanPoints.of(features.filter((f) => f.geometry?.type === "Point").map((f) => {
    const [lon, lat] = f.geometry!.coordinates as number[];
    return { lon, lat, props: (f.properties ?? {}) as ShapeProps };
  })));
}

/** what the helper makes of the parts it is sent */
export const cutterOf = (parts: object): TileCutter => ("places" in parts ? LeanPoints.from(parts as PointParts) : LeanShapes.from(parts as LeanParts));
