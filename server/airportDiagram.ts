// AIRPORT DIAGRAM PLACEMENT (2026-12-28, human request: "use a plate"): puts the FAA's airport
// diagram (d-TPP chart code APD) on the ground, so the landing runway and the planes can be drawn
// on the chart itself, in the airport card and on the map. The chart is the one the site already
// serves (procedures.ts), so it changes with the FAA's 28-day cycle by itself.
//
// HOW. The file's own GeoPDF corners (plateGeoref.ts embeddedGeoModel) give page <- lat/lon. They
// are not taken on trust: every published runway end must fall on the page, and every distance
// between two ends must have the same scale to MAX_SCALE_SPREAD. A chart without corners, turned on
// its page, or failing that check is NOT placed, and the reason is given; the card then keeps the
// field drawn from the FAA's runway file. Pure: no fetch, no clock.

import { embeddedGeoModel, firstPage, parsePdfObjects, type LL } from "./plateGeoref";
import type { RunwayEnd } from "./runwayDetect";

export const MAX_SCALE_SPREAD = 0.02;
/** ground kept round the runway ends, as a share of the field's longer side */
export const CROP_MARGIN = 0.12;
const KY = 110_540;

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

export function placeDiagram(pdf: Buffer, ends: readonly RunwayEnd[]): PlacedDiagram {
  if (ends.length < 2) return no("no published runway ends for this airport");
  const page = firstPage(parsePdfObjects(pdf));
  if (!page) return no("the chart's page could not be read");
  if (page.rotate % 360 !== 0) return no("the chart is turned on its page");
  const g = page.geo[0] ? embeddedGeoModel(page.geo[0]) : null;
  if (!g) return no("the chart carries no map corners");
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
  if (!((hi - lo) / scale <= MAX_SCALE_SPREAD)) return no("the chart's corners do not fit the published runways");
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const pad = CROP_MARGIN * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const crop = {
    x0: Math.max(0, Math.min(...xs) - pad), y0: Math.max(0, Math.min(...ys) - pad),
    x1: Math.min(page.width, Math.max(...xs) + pad), y1: Math.min(page.height, Math.max(...ys) + pad),
  };
  // ground <- page: the projection is a plane over one airport, so three points settle it
  const d = 0.01, [ox, oy] = g.toPage(c), [ex, ey] = g.toPage({ lat: c.lat, lon: c.lon + d }), [nx, ny] = g.toPage({ lat: c.lat + d, lon: c.lon });
  const a = (ex - ox) / d, b = (nx - ox) / d, p = (ey - oy) / d, q = (ny - oy) / d, det = a * q - b * p;
  if (!(Math.abs(det) > 0)) return no("the chart's corners do not span an area");
  const ground = (x: number, y: number): [number, number] => [c.lon + (q * (x - ox) - b * (y - oy)) / det, c.lat + (a * (y - oy) - p * (x - ox)) / det];
  const r1 = (v: number) => Math.round(v * 100) / 100;
  return {
    placed: true, reason: `placed by the chart's own corners, ${ends.length} runway ends agree to ${((hi - lo) / scale * 100).toFixed(1)}%`,
    page: { width: page.width, height: page.height }, crop,
    corners: [ground(crop.x0, crop.y1), ground(crop.x1, crop.y1), ground(crop.x1, crop.y0), ground(crop.x0, crop.y0)],
    ends: pts.map(({ id, x, y }) => ({ id, x: r1(x), y: r1(y) })), scale: r1(scale),
  };
}
