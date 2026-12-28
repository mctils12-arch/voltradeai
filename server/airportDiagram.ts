// AIRPORT DIAGRAM PLACEMENT (2026-12-28, human request: "use a plate"): puts the FAA's airport
// diagram (d-TPP chart code APD) on the ground, so the landing runway and the planes can be drawn
// on the chart itself, in the airport card and on the map. The chart is the one the site already
// serves (procedures.ts), so it changes with the FAA's 28-day cycle by itself.
//
// HOW. Two ways, in this order:
//   1. the file's own GeoPDF corners (plateGeoref.ts embeddedGeoModel), when it has them;
//   2. the chart as drawn. The FAA's diagrams are printed north up with a latitude/longitude grid,
//      but the grid's labels are outlines, not text. So the drawn runways (long thin filled shapes)
//      are matched to the published runway ends, which says roughly where every line is, and the
//      grid lines are then read as the half minutes they must be and settle the exact place.
// Neither is taken on trust: every published runway end must fall on the page, every distance
// between two ends must have the same scale to MAX_SCALE_SPREAD, and in way 2 every published
// runway must lie on a drawn one to MAX_END_OFF_PT. A chart turned on its page, or failing a check,
// is NOT placed, and the reason is given; the card then keeps the field drawn from the FAA's runway
// file. Pure: no fetch, no clock.

import { embeddedGeoModel, firstPage, interpretContent, parsePdfObjects, type Bar, type LL, type PageContent } from "./plateGeoref";
import type { RunwayEnd } from "./runwayDetect";

export const MAX_SCALE_SPREAD = 0.02;
/** ground kept beside and beyond the runway ends, as shares of the field's longer side: ramps lie beside, print beyond */
export const CROP_BESIDE = 0.185, CROP_BEYOND = 0.065;
const KY = 110_540;
/** a published runway end may sit this far from the drawn one, page points (about 8 m each at KCLT) */
export const MAX_END_OFF_PT = 2;
/** the printed grid's step, minutes, and how far a line may be from it before the grid settles the fit */
const GRID_MIN = 0.5, GRID_NEAR_PT = 1.5, GRID_FIT_PT = 0.4;

export interface PlacedDiagram {
  placed: boolean; reason: string;
  page: { width: number; height: number } | null;
  /** the part of the page that holds the field, points, origin bottom left */
  crop: { x0: number; y0: number; x1: number; y1: number } | null;
  /** [lon, lat] of the crop's corners: top left, top right, bottom right, bottom left */
  corners: Array<[number, number]> | null;
  /** each runway end on the page, points */
  ends: Array<{ id: string; x: number; y: number }>;
  /** metres per page point */
  scale: number | null;
}

const no = (reason: string): PlacedDiagram => ({ placed: false, reason, page: null, crop: null, corners: null, ends: [], scale: null });

interface Drawn { toPage: (p: LL) => [number, number]; how: string }
/** page = o + k * minutes, for one direction */
interface Line { o: number; k: number }

const fitLine = (p: Array<[number, number]>): Line | null => {
  const n = p.length, mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const d = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0);
  if (!(d > 0)) return null;
  const k = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / d;
  return { o: my - k * mx, k };
};
/** The grid lines near where `seed` expects a half minute → the line they settle, or null (fewer than two). */
function gridLine(seed: Line, rules: number[]): Line | null {
  let use = rules.map((v): [number, number] => [Math.round((v - seed.o) / seed.k / GRID_MIN) * GRID_MIN, v]).filter(([m, v]) => Math.abs(seed.o + seed.k * m - v) <= GRID_NEAR_PT);
  for (;;) {
    if (new Set(use.map((q) => q[0])).size < 2) return null;
    const f = fitLine(use);
    if (!f) return null;
    const off = (q: [number, number]) => Math.abs(f.o + f.k * q[0] - q[1]);
    const worst = use.reduce((a, q) => (off(q) > off(a) ? q : a));
    if (off(worst) <= GRID_FIT_PT) return f;
    use = use.filter((q) => q !== worst);
  }
}

/** Way 2 of the header: the chart placed by its drawn runways and printed grid, or the reason it can't be. */
export function placeByDrawing(c: Pick<PageContent, "bars" | "segments">, ends: readonly RunwayEnd[]): Drawn | string {
  const c0: LL = { lat: ends.reduce((s, e) => s + e.lat, 0) / ends.length, lon: ends.reduce((s, e) => s + e.lon, 0) / ends.length };
  // minutes east and north of the field's middle; one minute east is `sq` of one minute north
  const phi = (c0.lat * Math.PI) / 180, sq = (111_412.84 * Math.cos(phi) - 93.5 * Math.cos(3 * phi)) / (111_132.92 - 559.82 * Math.cos(2 * phi));
  const mins = (p: LL): [number, number] => [(p.lon - c0.lon) * 60, (p.lat - c0.lat) * 60];
  const pairs = runwayPairs(ends).map(([a, b]) => [mins(a), mins(b)] as const);
  if (!pairs.length) return "no published runway has both its ends";
  if (!c.bars.length) return "no drawn runway was found on the chart";
  const bearing = (dx: number, dy: number) => Math.atan2(dx, dy);
  const near = (p: [number, number], f: { x: Line; y: Line }, b: Bar): number => {
    const X = f.x.o + f.x.k * p[0], Y = f.y.o + f.y.k * p[1];
    return Math.min(Math.hypot(X - b.x1, Y - b.y1), Math.hypot(X - b.x2, Y - b.y2));
  };
  const worstOff = (f: { x: Line; y: Line }): number => Math.max(...pairs.map(([a, b]) => Math.min(...c.bars.map((q) => Math.max(near(a, f, q), near(b, f, q))))));
  let best: { x: Line; y: Line } | null = null, off = Infinity;
  for (const [a, b] of pairs) for (const q of c.bars) for (const flip of [false, true]) {
    const [x1, y1, x2, y2] = flip ? [q.x2, q.y2, q.x1, q.y1] : [q.x1, q.y1, q.x2, q.y2];
    const ex = (b[0] - a[0]) * sq, ey = b[1] - a[1];
    const turn = bearing(x2 - x1, y2 - y1) - bearing(ex, ey);
    if (Math.abs(Math.atan2(Math.sin(turn), Math.cos(turn))) > 0.02) continue; // north up, or it is another strip
    const k = Math.hypot(x2 - x1, y2 - y1) / Math.hypot(ex, ey);
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const f = { x: { k: k * sq, o: (x1 + x2) / 2 - k * sq * mx }, y: { k, o: (y1 + y2) / 2 - k * my } };
    const w = worstOff(f);
    if (w < off) { off = w; best = f; }
  }
  if (!best || off > MAX_END_OFF_PT * 2) return "the drawn runways do not match the published ones";
  const whole = (deg: number) => (Math.round(deg * 60) - deg * 60); // minutes from the field's middle to a whole minute
  const dLon = whole(c0.lon), dLat = whole(c0.lat);
  const vert = c.segments.filter((s) => Math.abs(s.x1 - s.x2) < 0.5).map((s) => (s.x1 + s.x2) / 2);
  const flat = c.segments.filter((s) => Math.abs(s.y1 - s.y2) < 0.5).map((s) => (s.y1 + s.y2) / 2);
  const shift = (l: Line, d: number): Line => ({ k: l.k, o: l.o + l.k * d });
  const gx = gridLine(shift(best.x, dLon), vert), gy = gridLine(shift(best.y, dLat), flat);
  const grid = gx && gy ? { x: shift(gx, -dLon), y: shift(gy, -dLat) } : null;
  if (!grid && pairs.length < 2) return "one runway and no printed grid are too little to place the chart by";
  const f = grid ?? best, end = worstOff(f);
  if (end > MAX_END_OFF_PT) return "the drawn runways and the printed grid do not agree";
  return {
    toPage: (p) => { const [e, n] = mins(p); return [f.x.o + f.x.k * e, f.y.o + f.y.k * n]; },
    how: `${grid ? "the chart's printed latitude and longitude lines" : "the chart's drawn runways"}, the published runway ends within ${end.toFixed(1)} points of the drawn ones`,
  };
}

/** inside the frame printed round the chart (the edition runs up the margins outside it), or the whole page */
function frameOf(rules: PageContent["segments"], page: { width: number; height: number }): { x0: number; y0: number; x1: number; y1: number } {
  const xs = rules.filter((s) => Math.abs(s.x1 - s.x2) < 0.5 && Math.abs(s.y1 - s.y2) > page.height * 0.7).map((s) => s.x1);
  const ys = rules.filter((s) => Math.abs(s.y1 - s.y2) < 0.5 && Math.abs(s.x1 - s.x2) > page.width * 0.8).map((s) => s.y1);
  const side = (v: number[], size: number): [number, number] => {
    const lo = Math.min(...v), hi = Math.max(...v);
    return v.length > 1 && lo < size * 0.2 && hi > size * 0.8 ? [lo + 1, hi - 1] : [0, size];
  };
  const [x0, x1] = side(xs, page.width), [y0, y1] = side(ys, page.height);
  return { x0, y0, x1, y1 };
}

const RECIP: Record<string, string> = { L: "R", R: "L", C: "C", "": "" };
/** both ends of each runway: 01L with 19R */
function runwayPairs(ends: readonly RunwayEnd[]): Array<[RunwayEnd, RunwayEnd]> {
  const out: Array<[RunwayEnd, RunwayEnd]> = [];
  for (const a of ends) {
    const m = /(\d{1,2})([LRC]?)$/.exec(a.id);
    if (!m || Number(m[1]) > 18) continue;
    const other = `${Number(m[1]) + 18}${RECIP[m[2]]}`, b = ends.find((e) => e.id.replace(/^RW/, "") === other);
    if (b) out.push([a, b]);
  }
  return out;
}

export function placeDiagram(pdf: Buffer, ends: readonly RunwayEnd[]): PlacedDiagram {
  if (ends.length < 2) return no("no published runway ends for this airport");
  const page = firstPage(parsePdfObjects(pdf));
  if (!page) return no("the chart's page could not be read");
  if (page.rotate % 360 !== 0) return no("the chart is turned on its page");
  const content = interpretContent(page.contents);
  const own = page.geo[0] ? embeddedGeoModel(page.geo[0]) : null;
  const g = own ? { toPage: own.toPage, how: "the chart's own corners" } : placeByDrawing(content, ends);
  if (typeof g === "string") return no(g);
  const pts = ends.map((e) => { const [x, y] = g.toPage(e); return { id: e.id, x, y, e }; });
  if (pts.some((p) => !(p.x >= 0 && p.x <= page.width && p.y >= 0 && p.y <= page.height))) return no("a runway end falls off the chart");
  const c: LL = { lat: ends.reduce((s, e) => s + e.lat, 0) / ends.length, lon: ends.reduce((s, e) => s + e.lon, 0) / ends.length };
  const kx = 111_320 * Math.cos((c.lat * Math.PI) / 180);
  const ratios: number[] = [];
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
    const m = Math.hypot((pts[i].e.lat - pts[j].e.lat) * KY, (pts[i].e.lon - pts[j].e.lon) * kx);
    if (m > 300) ratios.push(m / Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y));
  }
  if (!ratios.length) return no("the runway ends are too close together to check the chart's scale");
  const lo = Math.min(...ratios), hi = Math.max(...ratios), scale = (lo + hi) / 2;
  if (!((hi - lo) / scale <= MAX_SCALE_SPREAD)) return no("the chart does not fit the published runways");
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const side = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const f = frameOf(content.segments, page);
  const crop = {
    x0: Math.max(f.x0, Math.min(...xs) - side * CROP_BESIDE), y0: Math.max(f.y0, Math.min(...ys) - side * CROP_BEYOND),
    x1: Math.min(f.x1, Math.max(...xs) + side * CROP_BESIDE), y1: Math.min(f.y1, Math.max(...ys) + side * CROP_BEYOND),
  };
  // ground <- page: the projection is a plane over one airport, so three points settle it
  const d = 0.01, [ox, oy] = g.toPage(c), [ex, ey] = g.toPage({ lat: c.lat, lon: c.lon + d }), [nx, ny] = g.toPage({ lat: c.lat + d, lon: c.lon });
  const a = (ex - ox) / d, b = (nx - ox) / d, p = (ey - oy) / d, q = (ny - oy) / d, det = a * q - b * p;
  if (!(Math.abs(det) > 0)) return no("the chart's corners do not span an area");
  const ground = (x: number, y: number): [number, number] => [c.lon + (q * (x - ox) - b * (y - oy)) / det, c.lat + (a * (y - oy) - p * (x - ox)) / det];
  const r1 = (v: number) => Math.round(v * 100) / 100;
  return {
    placed: true, reason: `placed by ${g.how}; ${ends.length} runway ends agree to ${((hi - lo) / scale * 100).toFixed(1)}%`,
    page: { width: page.width, height: page.height }, crop,
    corners: [ground(crop.x0, crop.y1), ground(crop.x1, crop.y1), ground(crop.x1, crop.y0), ground(crop.x0, crop.y0)],
    ends: pts.map(({ id, x, y }) => ({ id, x: r1(x), y: r1(y) })), scale: r1(scale),
  };
}
