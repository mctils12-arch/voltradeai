// GEODESIC — the ONE shared great-circle module (2026-12-16, "curved lines").
//
// Pure, dependency-free, no I/O, no Date.now(): importable by the client
// (`@shared/geodesic`), the server and node scripts alike. Everything that
// needs "the path between two points on the Earth" uses these functions; the
// flight-plan geometry (shared/flightPlanGeometry.ts) re-exports its
// normLon / interpolateGC / unwrapLons from here so there is one definition.
//
// WHY: a GeoJSON LineString is drawn by MapLibre as a straight line in WEB
// MERCATOR between consecutive vertices — a rhumb line — on both the flat map
// and the globe (the globe subdivides the mercator line, it does not follow
// the great circle). Two vertices 3,000 km apart across the North Atlantic
// therefore draw as a line that sags far south of the real (great-circle)
// path. densifyLineString inserts vertices ALONG THE GREAT CIRCLE between
// sparse vertices so the line curves the way a cable laid on the sphere or an
// aircraft's track does.
//
// HONESTY (do not invent routes): every input vertex is kept EXACTLY (same
// numbers, same order — including longitudes a source wrote outside ±180 to
// stay continuous). Only segments LONGER than `maxSegKm` get extra vertices,
// and those lie on the great circle between the two existing vertices — the
// shortest path on the sphere, i.e. the most neutral reading of "a straight
// gap between two charted points". A schematic route stays schematic (callers
// keep its "approximate route" labelling); densifying never adds detail the
// source did not have.
//
// ANTIMERIDIAN: a segment whose input longitudes already differ by ≤ 180° gets
// inserted vertices UNWRAPPED relative to their predecessor, so the line stays
// continuous (longitudes may leave ±180, which MapLibre draws correctly on the
// globe and across world copies on mercator — the same convention the
// submarine_cables_approx.json file already uses). A segment whose input
// longitudes jump by > 180° (179 → -179: the source wrapped) is SPLIT at the
// antimeridian into two parts meeting at lon ±180 (RFC 7946 §3.1.9), so the
// geometry becomes a MultiLineString.
//
// POLES: all interpolation runs on unit 3-vectors (slerp), so a great circle
// over or next to a pole is exact; longitude at the pole itself is arbitrary
// and the unwrap keeps the line continuous through it. An exactly antipodal
// pair has no unique great circle: that one segment is left straight and
// counted in `antipodalSkipped` (never guessed).
//
// LAW I / LAW IV: this runs ONCE per data load (or at bake time), never per
// frame and never on a map event. Added vertices are bounded per segment
// (`maxPerSegment`) and per collection (`maxAddedVertices`); stats report the
// before/after vertex counts so callers can surface/log the cost.

export const EARTH_RADIUS_KM = 6371.0088;
const D2R = Math.PI / 180;
const R2D = 180 / Math.PI;

export interface LatLon { lat: number; lon: number }
/** GeoJSON position: [lon, lat] or [lon, lat, z] */
export type Position = number[];
type V3 = [number, number, number];

/** Normalize a longitude to [-180, 180); in-range input passes through exactly. */
export function normLon(lon: number): number {
  if (!Number.isFinite(lon)) return lon;
  if (lon >= -180 && lon < 180) return lon; // exact passthrough: no float drift on in-range input
  return (((lon + 180) % 360) + 360) % 360 - 180;
}

function vec(lon: number, lat: number): V3 {
  const la = lat * D2R, lo = lon * D2R;
  const c = Math.cos(la);
  return [c * Math.cos(lo), c * Math.sin(lo), Math.sin(la)];
}
function toLatLon(v: V3): LatLon {
  return { lat: Math.atan2(v[2], Math.hypot(v[0], v[1])) * R2D, lon: normLon(Math.atan2(v[1], v[0]) * R2D) };
}
/** central angle (radians) between two unit vectors, stable at 0 and π */
function angleBetween(a: V3, b: V3): number {
  const cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2], cz = a[0] * b[1] - a[1] * b[0];
  return Math.atan2(Math.hypot(cx, cy, cz), a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}
function slerp(a: V3, b: V3, d: number, f: number): V3 {
  const s = Math.sin(d);
  const k1 = Math.sin((1 - f) * d) / s, k2 = Math.sin(f * d) / s;
  return [a[0] * k1 + b[0] * k2, a[1] * k1 + b[1] * k2, a[2] * k1 + b[2] * k2];
}

/** Great-circle (haversine) distance in km between two GeoJSON positions. Antimeridian-safe. */
export function gcDistanceKm(a: Position, b: Position): number {
  return angleBetween(vec(a[0], a[1]), vec(b[0], b[1])) * EARTH_RADIUS_KM;
}

/** Point at fraction f (0..1) along the great circle a → b (lon normalized to
 *  [-180, 180)). Antipodal pairs fall back to linear so the function is total. */
export function interpolateGC(a: LatLon, b: LatLon, f: number): LatLon {
  const va = vec(a.lon, a.lat), vb = vec(b.lon, b.lat);
  const d = angleBetween(va, vb);
  if (d < 1e-12) return { lat: a.lat, lon: normLon(a.lon) };
  if (Math.sin(d) < 1e-12) {
    // antipodal: the great circle is undefined — linear fallback keeps the function total
    return { lat: a.lat + (b.lat - a.lat) * f, lon: normLon(a.lon + (b.lon - a.lon) * f) };
  }
  return toLatLon(slerp(va, vb, d, f));
}

/** Make longitudes continuous (neighbor deltas < 180°) for rendering a line
 *  across the antimeridian. Returns copies; lats untouched. */
export function unwrapLons<T extends LatLon>(points: T[]): T[] {
  const out: T[] = [];
  let prev: number | null = null;
  for (const p of points) {
    let lon = p.lon;
    if (prev != null) {
      while (lon - prev > 180) lon -= 360;
      while (lon - prev < -180) lon += 360;
    }
    out.push({ ...p, lon });
    prev = lon;
  }
  return out;
}

const nearest = (lon: number, ref: number): number => {
  while (lon - ref > 180) lon -= 360;
  while (lon - ref < -180) lon += 360;
  return lon;
};

export interface DensifyOptions {
  /** Segments longer than this (great-circle km) get vertices inserted so no
   *  piece is longer than it. Default 100 km (rhumb-vs-great-circle offset of a
   *  100 km piece is < 0.5 km even at 60° latitude: invisible at any zoom the
   *  gap's own source supports). */
  maxSegKm?: number;
  /** Hard cap on vertices inserted into ONE segment (spacing then grows with
   *  the segment's length). Default 256 (a 20,000 km gap → ~78 km spacing). */
  maxPerSegment?: number;
}
export const DENSIFY_DEFAULTS: Required<DensifyOptions> = { maxSegKm: 100, maxPerSegment: 256 };

export interface DensifyLineResult {
  /** one part, or several when the line was split at the antimeridian */
  parts: Position[][];
  /** vertices inserted (great-circle points + antimeridian split vertices) */
  added: number;
  densifiedSegments: number;
  antimeridianSplits: number;
  antipodalSkipped: number;
}

/** ≥ km per degree of great-circle arc (π·R/180 = 111.195): an upper-bound
 *  constant for the no-trig fast path */
const KM_PER_DEG_BOUND = 111.2;

const finitePos = (p: unknown): p is Position =>
  Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Math.abs(p[1] as number) <= 90;

/**
 * Densify one line along great circles. Input vertices are kept exactly; a
 * segment longer than `maxSegKm` gets ceil(len / maxSegKm) − 1 inserted
 * vertices (≤ maxPerSegment), evenly spaced on the great circle. `budget`
 * (optional, shared across calls by densifyFeatureCollection) is the number of
 * vertices still allowed to be inserted; when it runs out the remaining long
 * segments stay straight (antimeridian splits still happen — they are
 * correctness, not decoration). Invalid positions are dropped.
 */
export function densifyLineString(
  coords: readonly Position[],
  opts: DensifyOptions = {},
  budget: { left: number } = { left: Infinity },
): DensifyLineResult {
  const maxSegKm = Math.max(1e-3, opts.maxSegKm ?? DENSIFY_DEFAULTS.maxSegKm);
  const maxPer = Math.max(0, Math.floor(opts.maxPerSegment ?? DENSIFY_DEFAULTS.maxPerSegment));
  const res: DensifyLineResult = { parts: [], added: 0, densifiedSegments: 0, antimeridianSplits: 0, antipodalSkipped: 0 };
  // fast path (most surveyed lines): every position valid and every segment
  // provably short — (|Δlat| + |Δlon|)·KM_PER_DEG bounds the great-circle
  // length from above — so no trig runs and the input array is returned as is
  const bound = maxSegKm / KM_PER_DEG_BOUND;
  let simple = coords.length > 0 && finitePos(coords[0]);
  for (let i = 1; simple && i < coords.length; i++) {
    const a = coords[i - 1], b = coords[i];
    const dLon = Math.abs(b[0] - a[0]);
    if (!finitePos(b) || dLon > 180 || Math.abs(b[1] - a[1]) + dLon > bound) simple = false;
  }
  if (simple) { res.parts.push(coords as Position[]); return res; }
  const pts = coords.filter(finitePos);
  if (!pts.length) return res;
  let cur: Position[] = [pts[0]];
  res.parts.push(cur);
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    const wrapped = Math.abs(b[0] - a[0]) > 180;
    // b expressed continuously from a (only differs from b[0] when the source wrapped)
    const bLon = wrapped ? nearest(b[0], a[0]) : b[0];
    const va = vec(a[0], a[1]), vb = vec(b[0], b[1]);
    const d = angleBetween(va, vb);
    const km = d * EARTH_RADIUS_KM;
    // inserted vertices for this segment, in continuous longitude from a[0]
    const mid: Position[] = [];
    if (km > maxSegKm && maxPer > 0) {
      if (Math.sin(d) < 1e-9) {
        res.antipodalSkipped++;
      } else {
        const want = Math.min(maxPer, Math.ceil(km / maxSegKm) - 1);
        const n = Math.max(0, Math.min(want, Math.floor(budget.left)));
        if (n > 0) {
          let prev = a[0];
          const za = a.length > 2 && Number.isFinite(a[2]) ? a[2] : null;
          const zb = b.length > 2 && Number.isFinite(b[2]) ? b[2] : null;
          for (let k = 1; k <= n; k++) {
            const f = k / (n + 1);
            const ll = toLatLon(slerp(va, vb, d, f));
            const lon = nearest(ll.lon, prev);
            prev = lon;
            mid.push(za != null && zb != null ? [lon, ll.lat, za + (zb - za) * f] : [lon, ll.lat]);
          }
          budget.left -= n;
          res.added += n;
          res.densifiedSegments++;
        }
      }
    }
    if (!wrapped) {
      for (const p of mid) cur.push(p);
      cur.push(b);
      continue;
    }
    // the source wrapped: walk [a, mid..., b(continuous)] and split where the
    // continuous longitude crosses the antimeridian (an odd multiple of 180)
    const seq: Position[] = [a, ...mid, [bLon, b[1]]];
    let shift = 0; // what to add to continuous lons to bring them back into the current part's range
    for (let k = 1; k < seq.length; k++) {
      const p = seq[k - 1], q = seq[k];
      const edge = Math.abs(q[0] + shift) > 180 && Math.abs(p[0] + shift) <= 180
        ? (q[0] + shift > 180 ? 180 : -180) : null;
      if (edge != null) {
        const f = (edge - (p[0] + shift)) / (q[0] - p[0]);
        const lat = p[1] + (q[1] - p[1]) * f;
        cur.push([edge, lat]);
        cur = [[-edge, lat]];
        res.parts.push(cur);
        res.added += 2;
        res.antimeridianSplits++;
        shift += edge > 0 ? -360 : 360;
      }
      if (k === seq.length - 1) cur.push(b); // the original vertex, exactly
      else cur.push([q[0] + shift, q[1], ...q.slice(2)]);
    }
  }
  return res;
}

export interface DensifyStats {
  features: number;
  lineFeatures: number;
  inputVertices: number;
  outputVertices: number;
  densifiedSegments: number;
  antimeridianSplits: number;
  antipodalSkipped: number;
  /** true when maxAddedVertices stopped densification early */
  capped: boolean;
}

type Geom = { type: string; coordinates?: unknown; geometries?: Geom[] } | null | undefined;

/** Densify a LineString / MultiLineString geometry (other types pass through
 *  untouched). A LineString split at the antimeridian becomes a MultiLineString. */
export function densifyGeometry<G extends Geom>(
  g: G, opts: DensifyOptions = {}, budget: { left: number } = { left: Infinity }, stats?: DensifyStats,
): G | { type: "LineString" | "MultiLineString"; coordinates: Position[] | Position[][] } {
  if (!g) return g;
  const lines: Position[][] | null =
    g.type === "LineString" && Array.isArray(g.coordinates) ? [g.coordinates as Position[]]
      : g.type === "MultiLineString" && Array.isArray(g.coordinates) ? (g.coordinates as Position[][]) : null;
  if (!lines) return g;
  const parts: Position[][] = [];
  let changed = false;
  for (const ln of lines) {
    if (!Array.isArray(ln)) { changed = true; continue; }
    const r = densifyLineString(ln, opts, budget);
    if (r.added > 0 || r.parts.length !== 1 || r.parts[0].length !== ln.length) changed = true;
    if (stats) {
      stats.inputVertices += ln.length;
      stats.densifiedSegments += r.densifiedSegments;
      stats.antimeridianSplits += r.antimeridianSplits;
      stats.antipodalSkipped += r.antipodalSkipped;
    }
    for (const p of r.parts) if (p.length) parts.push(p);
  }
  if (stats) for (const p of parts) stats.outputVertices += p.length;
  if (!changed) return g; // nothing to curve: the same object, no copy
  if (g.type === "LineString" && parts.length === 1) return { ...g, type: "LineString", coordinates: parts[0] };
  return { ...g, type: "MultiLineString", coordinates: parts };
}

/**
 * Densify every line feature of a FeatureCollection-like document. Returns a
 * NEW document (input untouched; all non-`features` keys carried over) plus
 * stats. `maxAddedVertices` bounds the total insertions for the collection
 * (Law IV memory budget); default 200,000.
 */
export function densifyFeatureCollection<T extends { features?: Array<{ geometry?: unknown }> }>(
  doc: T, opts: DensifyOptions & { maxAddedVertices?: number } = {},
): { doc: T; stats: DensifyStats } {
  const stats: DensifyStats = {
    features: 0, lineFeatures: 0, inputVertices: 0, outputVertices: 0,
    densifiedSegments: 0, antimeridianSplits: 0, antipodalSkipped: 0, capped: false,
  };
  if (!doc || !Array.isArray(doc.features)) return { doc, stats };
  const budget = { left: Math.max(0, opts.maxAddedVertices ?? 200_000) };
  const features = doc.features.map((f) => {
    stats.features++;
    const g = f?.geometry as Geom;
    if (!g || (g.type !== "LineString" && g.type !== "MultiLineString")) return f;
    stats.lineFeatures++;
    const ng = densifyGeometry(g, opts, budget, stats);
    return ng === g ? f : { ...f, geometry: ng };
  });
  stats.capped = budget.left <= 0;
  return { doc: { ...doc, features } as T, stats };
}
