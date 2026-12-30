// The view cones of the cameras, close up. A cone follows from three numbers, the camera's place and heading, so the
// layer keeps only those (24 bytes a camera) and draws the cones of a map tile when the map asks for it. As a list of
// shapes the cones of 45,000 cameras were held in the page and in MapLibre's helper, though they show from zoom 13 on.

import { LeanShapes, MARGIN, EXTENT, type Shape } from "./leanShapes.ts";

/** Display-only wedge for the close-zoom view cone. The cone's AXIS is the
 *  published heading; its WIDTH and LENGTH are a drawing convention (no
 *  source publishes field of view) and the legend says so. */
export const CONE_HALF_DEG = 25;
export const CONE_LEN_M = 120;

export function viewCone(lat: number, lon: number, headingDeg: number, halfDeg = CONE_HALF_DEG, lenM = CONE_LEN_M, steps = 8): number[][] {
  const mPerDegLat = 111_320;
  const mPerDegLon = 111_320 * Math.cos((lat * Math.PI) / 180) || 1e-9;
  const ring: number[][] = [[lon, lat]];
  for (let i = 0; i <= steps; i++) {
    const a = ((headingDeg - halfDeg + (2 * halfDeg * i) / steps) * Math.PI) / 180;
    ring.push([lon + (Math.sin(a) * lenM) / mPerDegLon, lat + (Math.cos(a) * lenM) / mPerDegLat]);
  }
  ring.push([lon, lat]);
  return ring;
}

/** A cone's length as a share of the flat world, up to 81 degrees north. */
const REACH = 2e-5;

/** The cones by themselves: a tile with nothing but their outlines, for a tap goes to the camera's icon. */
export class CameraCones {
  /** lon, lat, heading of each camera that has one */
  constructor(private readonly at: Float64Array) {}
  static of(cams: ReadonlyArray<{ lat: number; lon: number; heading_deg: number | null }>): CameraCones {
    const at: number[] = [];
    for (const c of cams) if (c.heading_deg != null && Number.isFinite(c.heading_deg)) at.push(c.lon, c.lat, c.heading_deg);
    return new CameraCones(Float64Array.from(at));
  }
  get count(): number { return this.at.length / 3; }
  parts(): { cones: Float64Array } { return { cones: this.at }; }
  /** The same tile as LeanShapes cuts from the list of all cones. */
  tile(z: number, x: number, y: number): Uint8Array {
    const n = 2 ** z, m = MARGIN / EXTENT / n + REACH, near: Shape[] = [], { at } = this;
    const lonOf = (v: number) => (v - 0.5) * 360, latOf = (v: number) => (Math.atan(Math.sinh(Math.PI * (1 - 2 * v))) * 180) / Math.PI;
    const west = lonOf(x / n - m), east = lonOf((x + 1) / n + m), north = latOf(y / n - m), south = latOf((y + 1) / n + m);
    for (let i = 0; i < at.length; i += 3) {
      if (at[i + 1] < south || at[i + 1] > north) continue;
      const lon = at[i]; // at the edge of the world a tile shows the cones from the other side too
      if ((lon >= west && lon <= east) || (lon + 360 >= west && lon + 360 <= east) || (lon - 360 >= west && lon - 360 <= east))
        near.push({ props: {}, rings: [viewCone(at[i + 1], lon, at[i + 2])] });
    }
    return new LeanShapes(near).tile(z, x, y);
  }
}
