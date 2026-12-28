// groundRay — which spot of the 3D ground is under a screen point, worked out
// from the heights in memory instead of read back from the graphics chip.
//
// WHY (owner, 2026-12-28, following a plane: "It need to run smoothly"). With
// 3D terrain on MapLibre answers that question by drawing the whole ground two
// more times (depths, then coordinates) and reading one pixel back, which makes
// the page wait until the chip has finished everything it was given. It asks on
// EVERY mouse move, to fill in the event's `lngLat`, and again for the name under
// the mouse. Measured on the owner's PC while a plane is followed: 36 ms a mouse
// move and 124 ms (up to 179) a name, so a moving mouse took the map from 20 to 5
// frames a second.
//
// WHAT THIS DOES. The pixel's line of sight is walked down to the first place
// where it meets the ground, with MapLibre's own heights (`getElevationForLngLat`,
// height setting included) and matrices. The spot is then projected forward the
// way the ground is drawn, the blend between globe and flat included, and moved
// until it lands on the pixel. If it doesn't land within half a pixel, or anything
// is out of the ordinary, MapLibre reads the chip as before.
//
// It reads MapLibre internals, pinned by groundRay.test.ts.

import { MAPLIBRE_WORLD_CIRCUMFERENCE_M } from "./glElev.ts";
import { GLOBE_RADIUS_M } from "./orbital/occlusion.ts";

interface Pt { x: number; y: number }
interface Coord { x: number; y: number; z: number }
interface Projection { mainMatrix: ArrayLike<number>; fallbackMatrix: ArrayLike<number>; projectionTransition: number }
export interface RayTransform {
  width: number; height: number;
  center: { lng: number; lat: number };
  getProjectionDataForCustomLayer(applyGlobeMatrix?: boolean): Projection;
  screenPointToMercatorCoordinate(p: Pt): Coord;
}
type Vec = [number, number, number];

const D = Math.PI / 180;
/** no ground is higher, before the height setting */
const TOP_M = 9000;
/** a spot this near its pixel is the answer, px */
export const LANDS_PX = 0.5;
/** the walk's shortest stride, as a share of the distance from the eye: about two pixels of a full screen */
const STRIDE = 0.001;
/** the share of the height still to fall that is safe to go at once: no ground rises to meet it unless steeper than this sight and 45 degrees together */
const SAFE = 0.5;
const MOST_STEPS = 3000;

const latOf = (y: number): number => 2 * Math.atan(Math.exp(Math.PI * (1 - 2 * y))) - Math.PI / 2;
const yOf = (lat: number): number => 0.5 - Math.log(Math.tan(Math.PI / 4 + lat / 2)) / (2 * Math.PI);

function inverse(m: ArrayLike<number>): number[] | null {
  // Gauss-Jordan on the column-major 4x4, in doubles
  const a = Array.from({ length: 4 }, (_, r) => [m[r], m[4 + r], m[8 + r], m[12 + r], r === 0 ? 1 : 0, r === 1 ? 1 : 0, r === 2 ? 1 : 0, r === 3 ? 1 : 0]);
  for (let c = 0; c < 4; c++) {
    let best = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[best][c])) best = r;
    if (!(Math.abs(a[best][c]) > 0)) return null;
    [a[c], a[best]] = [a[best], a[c]];
    const k = 1 / a[c][c];
    for (let q = 0; q < 8; q++) a[c][q] *= k;
    for (let r = 0; r < 4; r++) if (r !== c && a[r][c]) { const f = a[r][c]; for (let q = 0; q < 8; q++) a[r][q] -= f * a[c][q]; }
  }
  const out: number[] = [];
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) out.push(a[r][4 + c]);
  return out;
}
const through = (m: ArrayLike<number>, x: number, y: number, z: number): [number, number, number, number] =>
  [0, 1, 2, 3].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]) as [number, number, number, number];

/** One camera's lines of sight; made once per view, asked for many pixels. */
export class GroundRay {
  private readonly t: number;
  private readonly main: ArrayLike<number>;
  private readonly flat: ArrayLike<number>;
  private readonly back: number[] | null;
  /** mercator units per metre up, as MapLibre lifts its flat ground */
  private readonly up: number;
  private readonly top: number;
  constructor(private readonly tr: RayTransform, transition: number | null, exaggeration: number) {
    const pd = tr.getProjectionDataForCustomLayer(true);
    this.t = pd.projectionTransition > 0 ? Math.min(1, Math.max(0, transition ?? pd.projectionTransition)) : 0;
    this.main = pd.mainMatrix;
    this.flat = pd.projectionTransition > 0 ? pd.fallbackMatrix : pd.mainMatrix;
    this.back = inverse(this.t > 0 ? this.main : this.flat);
    this.up = 1 / (MAPLIBRE_WORLD_CIRCUMFERENCE_M * Math.cos(tr.center.lat * D));
    this.top = TOP_M * Math.max(1, exaggeration);
  }

  /** where a spot of the ground is drawn, px; null behind the eye */
  project(x: number, y: number, h: number): Pt | null {
    let c = this.t < 1 ? through(this.flat, x, y, h * this.up) : null;
    if (this.t > 0) {
      const lng = x * 2 * Math.PI + Math.PI, lat = latOf(y), k = Math.cos(lat), r = 1 + h / GLOBE_RADIUS_M;
      const g = through(this.main, Math.sin(lng) * k * r, Math.sin(lat) * r, Math.cos(lng) * k * r);
      c = c ? (c.map((v, i) => v + (g[i] - v) * this.t) as typeof c) : g;
    }
    if (!c || !(c[3] > 0)) return null;
    return { x: (c[0] / c[3] * 0.5 + 0.5) * this.tr.width, y: (0.5 - c[1] / c[3] * 0.5) * this.tr.height };
  }

  /** a point of space as mercator place and height */
  private place(q: Vec): Vec {
    if (this.t <= 0) return [q[0], q[1], q[2] / this.up];
    const r = Math.hypot(q[0], q[1], q[2]);
    // the map's own sphere: x and z around, y north; x 0 to 1 from the date line
    return [((Math.atan2(q[0], q[2]) / (2 * Math.PI) + 1.5) % 1), yOf(Math.asin(q[1] / r)), (r - 1) * GLOBE_RADIUS_M];
  }

  /**
   * The first ground under the pixel, as mercator x, y and height; null where
   * the pixel shows sky; undefined when it can't be told: ask MapLibre.
   */
  at(p: Pt, heightAt: (x: number, y: number) => number): Vec | null | undefined {
    if (!this.back) return undefined;
    const cx = p.x / this.tr.width * 2 - 1, cy = 1 - p.y / this.tr.height * 2;
    const ends = [-1, 1].map((z) => { const v = [0, 1, 2, 3].map((r) => this.back![r] * cx + this.back![4 + r] * cy + this.back![8 + r] * z + this.back![12 + r]); return [v[0] / v[3], v[1] / v[3], v[2] / v[3]] as Vec; });
    // the unit is metres (almost: mercator metres when flat), the way points into the view
    const metre = this.t > 0 ? 1 / GLOBE_RADIUS_M : this.up, way = ends[1].map((v, i) => v - ends[0][i]) as Vec, len = Math.hypot(...way);
    if (!(len > 0) || !Number.isFinite(len)) return undefined;
    const dir = way.map((v) => v / len * metre) as Vec, from = ends[0];
    const on = (s: number): Vec => this.settle(this.place([from[0] + dir[0] * s, from[1] + dir[1] * s, from[2] + dir[2] * s]), p);
    // from where the sight comes below the highest ground, to where it leaves it again or meets the sea floor
    const span = this.span(from, dir);
    if (span === undefined) return undefined;
    if (span === null) return null;
    let [s, last] = span;
    const eye = Math.max(1, this.eyeDistance(from));
    const gap = (at: number): number => { const q = on(at); return q[2] - heightAt(q[0], q[1]); };
    let above = gap(s), before = s;
    if (!(above > 0)) return undefined; // (NaN too) the eye, or the near edge of the view, is inside the ground
    let steps = 0;
    while (above > 0) {
      if (s >= last) return null;
      if (++steps > MOST_STEPS) return undefined;
      before = s;
      s = Math.min(last, s + Math.max((eye + s) * STRIDE, above * SAFE));
      above = gap(s);
      if (Number.isNaN(above)) return undefined;
    }
    for (let i = 0; i < 24; i++) { const mid = (before + s) / 2; if (gap(mid) > 0) before = mid; else s = mid; }
    let [x, y] = on(s), h = heightAt(x, y);
    // onto the pixel exactly, with the ground as it is drawn
    for (let i = 0; i < 12; i++) {
      const at = this.project(x, y, h);
      if (!at) return undefined;
      const ex = p.x - at.x, ey = p.y - at.y;
      if (Math.hypot(ex, ey) < 0.02) return [x, y, h];
      const step = this.toward(x, y, at, ex, ey, heightAt);
      if (!step) break;
      const nx = x + step[0], ny = y + step[1], nh = heightAt(nx, ny), next = this.project(nx, ny, nh);
      // a crest or a cliff can throw the step off: then the walk's own spot is the nearer one
      if (!next || Math.hypot(p.x - next.x, p.y - next.y) >= Math.hypot(ex, ey)) break;
      x = nx; y = ny; h = nh;
    }
    const at = this.project(x, y, h);
    return at && Math.hypot(p.x - at.x, p.y - at.y) <= LANDS_PX ? [x, y, h] : undefined;
  }

  /** the step on the map that moves a drawn spot by ex, ey px */
  private toward(x: number, y: number, at: Pt, ex: number, ey: number, heightAt: (x: number, y: number) => number): [number, number] | null {
    const e = 1e-7, a = this.project(x + e, y, heightAt(x + e, y)), b = this.project(x, y + e, heightAt(x, y + e));
    if (!a || !b) return null;
    const ax = (a.x - at.x) / e, ay = (a.y - at.y) / e, bx = (b.x - at.x) / e, by = (b.y - at.y) / e, det = ax * by - ay * bx;
    return Math.abs(det) > 0 ? [(ex * by - ey * bx) / det, (ax * ey - ay * ex) / det] : null;
  }

  /** While the globe flattens into the map, lines of sight are bent: the place at this height that is drawn on the pixel. */
  private settle(q: Vec, p: Pt): Vec {
    if (this.t <= 0 || this.t >= 1) return q;
    let [x, y] = q;
    const level = () => q[2];
    for (let i = 0; i < 6; i++) {
      const at = this.project(x, y, q[2]);
      if (!at) return [NaN, NaN, NaN];
      const ex = p.x - at.x, ey = p.y - at.y;
      if (Math.hypot(ex, ey) < 0.02) break;
      const step = this.toward(x, y, at, ex, ey, level);
      if (!step) break;
      x += step[0]; y += step[1];
    }
    return [x, y, q[2]];
  }

  /** metres from the eye to the near end of the sight */
  private eyeDistance(from: Vec): number {
    const c = [0, 1, 2, 3].map((r) => this.back![8 + r]); // the eye is where the matrix has no depth to give
    const eye = [c[0] / c[3], c[1] / c[3], c[2] / c[3]], unit = this.t > 0 ? GLOBE_RADIUS_M : 1 / this.up;
    const d = Math.hypot(eye[0] - from[0], eye[1] - from[1], eye[2] - from[2]) * unit;
    return Number.isFinite(d) ? d : 1;
  }

  private span(from: Vec, dir: Vec): [number, number] | null | undefined {
    const low = -12000 * this.top / TOP_M;
    if (this.t <= 0) {
      const drop = -dir[2] / this.up, h = from[2] / this.up; // metres down per metre along
      if (h < low) return undefined;
      if (drop <= 1e-9) return h > this.top ? null : [0, 2_000_000];
      return [Math.max(0, (h - this.top) / drop), Math.min((h - low) / drop, Math.max(0, (h - this.top) / drop) + 3_000_000)];
    }
    // a ball of the highest ground, and inside it one of the lowest
    const a = dir[0] ** 2 + dir[1] ** 2 + dir[2] ** 2, b = from[0] * dir[0] + from[1] * dir[1] + from[2] * dir[2], rr = from[0] ** 2 + from[1] ** 2 + from[2] ** 2;
    const meet = (h: number): [number, number] | null => { const c = rr - (1 + h / GLOBE_RADIUS_M) ** 2, q = b * b - a * c; return q <= 0 ? null : [(-b - Math.sqrt(q)) / a, (-b + Math.sqrt(q)) / a]; };
    const outer = meet(this.top);
    if (!outer || outer[1] <= 0) return null;
    const inner = meet(low);
    return [Math.max(0, outer[0]), inner && inner[0] > 0 ? Math.min(inner[0], outer[1]) : outer[1]];
  }
}

interface TerrainLike {
  exaggeration?: number;
  painter?: { transform?: RayTransform & { modelViewProjectionMatrix?: ArrayLike<number> }; style?: { projection?: { transitionState?: number } } };
  pointCoordinate?(p: Pt): Coord | null;
  getElevationForLngLat?(p: unknown, tr: unknown): number;
}

/** one question asks about the same few pixels once per map source: hundreds of times */
export const SPOT_MS = 50;

/** Answer the terrain's question about a pixel from memory. Returns the way back. */
export function groundWithoutTheChip(terrain: unknown, now: () => number = () => performance.now()): () => void {
  const proto = terrain ? (Object.getPrototypeOf(terrain) as TerrainLike) : null, stock = proto?.pointCoordinate;
  if (!proto || typeof stock !== "function" || typeof proto.getElevationForLngLat !== "function") return () => undefined;
  const seen = new Float64Array(20), look = new Float64Array(20);
  let owner: TerrainLike | null = null, ray: GroundRay | null = null, since = -Infinity;
  const spots = new Map<string, Coord | null>();
  /** the same camera over the same ground, a moment ago */
  const same = (terr: TerrainLike, tr: NonNullable<NonNullable<TerrainLike["painter"]>["transform"]>, transition: number | null): boolean => {
    const m = tr.modelViewProjectionMatrix;
    if (!m) return false;
    for (let i = 0; i < 16; i++) look[i] = m[i];
    look[16] = tr.width; look[17] = tr.height; look[18] = transition ?? -1; look[19] = terr.exaggeration ?? 1;
    let is = owner === terr && now() - since < SPOT_MS;
    for (let i = 0; i < 20; i++) { if (seen[i] !== look[i]) is = false; seen[i] = look[i]; }
    owner = terr;
    return is;
  };
  const answer = function (this: TerrainLike, p: Pt): Coord | null {
    try {
      const tr = this.painter?.transform;
      if (tr && typeof tr.getProjectionDataForCustomLayer === "function" && tr.width > 0 && tr.height > 0) {
        const transition = this.painter?.style?.projection?.transitionState ?? null;
        if (!same(this, tr, transition) || !ray) { ray = new GroundRay(tr, transition, this.exaggeration ?? 1); spots.clear(); since = now(); }
        const key = `${p.x},${p.y}`, kept = spots.get(key);
        if (kept !== undefined) return kept;
        const LngLat = tr.center.constructor as new (lng: number, lat: number) => object;
        const got = ray.at(p, (x, y) => {
          const lat = latOf(y) / D;
          return lat > -85.05 && lat < 85.05 ? this.getElevationForLngLat!(new LngLat(x * 360 - 180, lat), tr) : 0;
        });
        if (got !== undefined) {
          const Coordinate = got && (tr.screenPointToMercatorCoordinate(p).constructor as new (x: number, y: number, z: number) => Coord);
          const found = got && Coordinate ? new Coordinate(got[0], got[1], got[2]) : null;
          spots.set(key, found);
          return found;
        }
      }
    } catch { /* an internal has moved: the chip knows */ }
    return stock.call(this, p);
  };
  proto.pointCoordinate = answer;
  return () => { if (proto.pointCoordinate === answer) proto.pointCoordinate = stock; };
}
