/**
 * firePerimeters.ts — NIFC WFIGS current interagency wildland-fire perimeters
 * (RAW overlay, display-only; 2026-12-16).
 *
 * Source: WFIGS_Interagency_Perimeters_Current (ArcGIS FeatureServer, National
 * Interagency Fire Center, Wildland Fire Interagency Geospatial Services). US
 * interagency government data, keyless; the item's terms of use are a
 * liability/accuracy disclaimer with no use restriction (commercial_ok true,
 * datacore/attributions.json "nifc-wfigs"). "Current" = WF/RX incidents not yet
 * declared contained/controlled/out with fall-off rules (<10 ac idle 3 d,
 * 10-100 ac idle 8 d, >100 ac idle 14 d) — so December holds few perimeters,
 * and that honest count is what the layer shows. Upstream refreshes every 5
 * minutes; a perimeter edit can take up to 15 minutes to appear there.
 *
 * Paired with the `fires` layer (NASA FIRMS VIIRS hotspots): each perimeter
 * carries how many detections of the latest FIRMS poll fall inside it, or null
 * when FIRMS is off — a containment fact, never a claim that the fire is
 * still burning.
 *
 * One upstream call per SERVER: the route refreshes a shared cache at most
 * every PERIM_TTL_MS (single-flight), never per visitor. The upstream asks
 * clients not to hammer it with relative-date queries; we send none (1=1).
 * The last good set persists to disk so a cold boot can serve it at once
 * (Law V: never block first paint; the response says how old it is).
 *
 * Boundary: no imports from trading logic.
 */

import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";
import { parseBbox, type Bbox } from "./viewport";
import { latestFirms, type FireDetection } from "./nasaFirms";

export const WFIGS_CURRENT_URL =
  "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters_Current/FeatureServer/0/query";
export const WFIGS_ITEM_URL = "https://data-nifc.opendata.arcgis.com/datasets/nifc::wfigs-current-interagency-fire-perimeters/about";

/** Shared-cache lifetime. Upstream refreshes every 5 min; 10 min keeps us one
 *  call per server per 10 min at most. */
export const PERIM_TTL_MS = 10 * 60_000;
/** Geometry generalisation asked of the server, degrees (~10 m): a burn-scar
 *  edge stays on the imagery at z14 while the payload shrinks ~6x (37
 *  perimeters on 2026-12-16: 158k vertices raw, 28k at this offset). */
export const PERIM_MAX_OFFSET_DEG = 0.0001;
/** Law IV serve caps: features and vertices. Above either, the SMALLEST
 *  perimeters drop first and the response says how many (no silent cap). */
export const PERIM_SERVE_CAP = 3000;
export const PERIM_VERTEX_CAP = 400_000;
const PAGE = 1000;
const MAX_PAGES = 20;

const OUT_FIELDS = [
  "OBJECTID", "GlobalID", "poly_IncidentName", "attr_IncidentName", "poly_GISAcres", "attr_IncidentSize",
  "attr_PercentContained", "attr_FireDiscoveryDateTime", "poly_PolygonDateTime", "poly_DateCurrent",
  "attr_ModifiedOnDateTime_dt", "attr_POOProtectingAgency", "attr_POOProtectingUnit", "attr_POOState",
  "attr_IncidentTypeCategory", "attr_UniqueFireIdentifier", "attr_IrwinID", "poly_MapMethod",
  "attr_ContainmentDateTime", "attr_ControlDateTime", "attr_FireOutDateTime", "attr_IncidentShortDescription",
  "attr_TotalIncidentPersonnel", "attr_FireCause",
].join(",");

export function wfigsQueryUrl(offset: number): string {
  const q = new URLSearchParams({
    where: "1=1", outFields: OUT_FIELDS, outSR: "4326", geometryPrecision: "5",
    maxAllowableOffset: String(PERIM_MAX_OFFSET_DEG), orderByFields: "OBJECTID ASC",
    resultOffset: String(offset), resultRecordCount: String(PAGE), f: "geojson",
  });
  return `${WFIGS_CURRENT_URL}?${q.toString()}`;
}

type Ring = number[][];
type PolyCoords = Ring[];
export interface PerimeterGeometry { type: "Polygon" | "MultiPolygon"; coordinates: PolyCoords | PolyCoords[] }

export interface FirePerimeter {
  id: string;
  name: string;
  /** IRWIN incident type category as published: WF wildfire, RX prescribed fire, other codes verbatim. */
  type: string | null;
  gis_acres: number | null;        // area of the drawn polygon (poly_GISAcres)
  reported_acres: number | null;   // incident size as reported (attr_IncidentSize)
  pct_contained: number | null;    // null = not published
  discovered: string | null;       // ISO
  perimeter_at: string | null;     // when the polygon was mapped (poly_PolygonDateTime)
  updated_at: string | null;       // polygon record current as of (poly_DateCurrent)
  agency: string | null;
  unit: string | null;
  state: string | null;            // "US-CO" as published
  map_method: string | null;
  irwin_id: string | null;
  unique_id: string | null;
  contained_at: string | null;
  controlled_at: string | null;
  out_at: string | null;
  location: string | null;         // short description as published
  personnel: number | null;
  cause: string | null;
  bbox: [number, number, number, number];
  label: [number, number];         // a point inside the largest ring, for the symbol and the card
  vertices: number;
  firms_inside: number | null;     // FIRMS detections of the latest poll inside the perimeter; null = FIRMS off/no poll
  geometry: PerimeterGeometry;
}

const num = (v: unknown): number | null => {
  if (v == null || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};
const str = (v: unknown): string | null => (v == null || String(v).trim() === "" ? null : String(v).trim());
const iso = (v: unknown): string | null => {
  const n = num(v);
  if (n == null || n <= 0) return null;
  const d = new Date(n);
  return Number.isFinite(d.getTime()) ? d.toISOString() : null;
};

function polygonsOf(g: PerimeterGeometry): PolyCoords[] {
  return g.type === "Polygon" ? [g.coordinates as PolyCoords] : (g.coordinates as PolyCoords[]);
}

/** Shoelace area (deg², signed) and centroid of one ring. */
function ringAreaCentroid(r: Ring): { a: number; cx: number; cy: number } {
  let a = 0, cx = 0, cy = 0;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const f = r[j][0] * r[i][1] - r[i][0] * r[j][1];
    a += f; cx += (r[j][0] + r[i][0]) * f; cy += (r[j][1] + r[i][1]) * f;
  }
  a /= 2;
  if (a === 0) return { a: 0, cx: r[0]?.[0] ?? 0, cy: r[0]?.[1] ?? 0 };
  return { a, cx: cx / (6 * a), cy: cy / (6 * a) };
}

export function pointInRing(x: number, y: number, r: Ring): boolean {
  let inside = false;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const xi = r[i][0], yi = r[i][1], xj = r[j][0], yj = r[j][1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Inside the polygon set: inside an outer ring and outside its holes. */
export function pointInPerimeter(x: number, y: number, g: PerimeterGeometry): boolean {
  for (const poly of polygonsOf(g)) {
    if (!poly.length || !pointInRing(x, y, poly[0])) continue;
    let inHole = false;
    for (let h = 1; h < poly.length; h++) if (pointInRing(x, y, poly[h])) { inHole = true; break; }
    if (!inHole) return true;
  }
  return false;
}

/** A label point guaranteed inside the largest outer ring: its centroid when
 *  that lies inside, otherwise the midpoint of the widest horizontal chord
 *  through the ring's vertical middle (concave burn scars). */
export function labelPoint(g: PerimeterGeometry): [number, number] {
  let best: Ring | null = null, bestA = -1;
  for (const poly of polygonsOf(g)) {
    if (!poly[0]?.length) continue;
    const a = Math.abs(ringAreaCentroid(poly[0]).a);
    if (a > bestA) { bestA = a; best = poly[0]; }
  }
  if (!best) return [0, 0];
  const c = ringAreaCentroid(best);
  if (pointInPerimeter(c.cx, c.cy, g)) return [c.cx, c.cy];
  let minY = Infinity, maxY = -Infinity;
  for (const p of best) { minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); }
  const y = (minY + maxY) / 2;
  const xs: number[] = [];
  for (let i = 0, j = best.length - 1; i < best.length; j = i++) {
    const [xi, yi] = best[i], [xj, yj] = best[j];
    if ((yi > y) !== (yj > y)) xs.push(xi + ((y - yi) * (xj - xi)) / (yj - yi));
  }
  xs.sort((a, b) => a - b);
  let w = -1, mid: [number, number] = [best[0][0], best[0][1]];
  for (let k = 0; k + 1 < xs.length; k += 2) {
    if (xs[k + 1] - xs[k] > w) { w = xs[k + 1] - xs[k]; mid = [(xs[k] + xs[k + 1]) / 2, y]; }
  }
  return mid;
}

interface WfigsFeature { geometry?: { type?: unknown; coordinates?: unknown } | null; properties?: Record<string, unknown> | null }
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** One WFIGS GeoJSON feature -> FirePerimeter, or null when it carries no
 *  usable polygon (dropped and counted by the caller, never guessed). */
export function parseWfigsFeature(feature: unknown): FirePerimeter | null {
  const f = (feature && typeof feature === "object" ? feature : {}) as WfigsFeature;
  const g = f.geometry;
  if (!g || (g.type !== "Polygon" && g.type !== "MultiPolygon") || !Array.isArray(g.coordinates)) return null;
  const geometry: PerimeterGeometry = { type: g.type, coordinates: g.coordinates as PolyCoords | PolyCoords[] };
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, vertices = 0;
  for (const poly of polygonsOf(geometry)) for (const ring of poly) for (const p of ring) {
    if (!Array.isArray(p) || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return null;
    vertices++;
    if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
  }
  if (vertices < 4) return null;
  const a: Record<string, unknown> = f.properties || {};
  const pct = num(a.attr_PercentContained);
  return {
    id: str(a.GlobalID) || String(a.OBJECTID ?? `${minX},${minY}`),
    name: str(a.poly_IncidentName) || str(a.attr_IncidentName) || "Unnamed incident",
    type: str(a.attr_IncidentTypeCategory),
    gis_acres: num(a.poly_GISAcres),
    reported_acres: num(a.attr_IncidentSize),
    pct_contained: pct != null && pct >= 0 && pct <= 100 ? pct : null,
    discovered: iso(a.attr_FireDiscoveryDateTime),
    perimeter_at: iso(a.poly_PolygonDateTime),
    updated_at: iso(a.poly_DateCurrent) || iso(a.attr_ModifiedOnDateTime_dt),
    agency: str(a.attr_POOProtectingAgency),
    unit: str(a.attr_POOProtectingUnit),
    state: str(a.attr_POOState),
    map_method: str(a.poly_MapMethod),
    irwin_id: str(a.attr_IrwinID),
    unique_id: str(a.attr_UniqueFireIdentifier),
    contained_at: iso(a.attr_ContainmentDateTime),
    controlled_at: iso(a.attr_ControlDateTime),
    out_at: iso(a.attr_FireOutDateTime),
    location: str(a.attr_IncidentShortDescription),
    personnel: num(a.attr_TotalIncidentPersonnel),
    cause: str(a.attr_FireCause),
    bbox: [minX, minY, maxX, maxY],
    label: labelPoint(geometry),
    vertices,
    firms_inside: null,
    geometry,
  };
}

/** Count FIRMS detections inside each perimeter (bbox prefilter, then
 *  ring test). `dets` null = FIRMS off or not yet polled -> every count null. */
export function tieFirms(perims: FirePerimeter[], dets: FireDetection[] | null): FirePerimeter[] {
  return perims.map((p) => {
    if (!dets) return { ...p, firms_inside: null };
    const [x0, y0, x1, y1] = p.bbox;
    let n = 0;
    for (const d of dets) {
      if (d.lon < x0 || d.lon > x1 || d.lat < y0 || d.lat > y1) continue;
      if (pointInPerimeter(d.lon, d.lat, p.geometry)) n++;
    }
    return { ...p, firms_inside: n };
  });
}

// ── fetch ───────────────────────────────────────────────────────────────────

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

export interface FetchResult { perimeters: FirePerimeter[]; dropped: number }

export async function fetchPerimeters(fetchImpl: FetchFn = fetch): Promise<FetchResult> {
  const out: FirePerimeter[] = [];
  let dropped = 0;
  for (let page = 0; page < MAX_PAGES; page++) {
    const r = await fetchImpl(wfigsQueryUrl(page * PAGE), {
      headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
      signal: AbortSignal.timeout(30_000),
    });
    if (!r.ok) throw new Error(`WFIGS HTTP ${r.status}`);
    const d = JSON.parse(await r.text()) as { error?: { code?: unknown; message?: unknown }; features?: unknown; exceededTransferLimit?: unknown; properties?: { exceededTransferLimit?: unknown } } | null;
    if (d?.error) throw new Error(`WFIGS error ${String(d.error.code ?? "")} ${String(d.error.message ?? "")}`.trim());
    const feats: unknown[] = Array.isArray(d?.features) ? d.features : [];
    for (const f of feats) {
      const p = parseWfigsFeature(f);
      if (p) out.push(p); else dropped++;
    }
    const more = d?.exceededTransferLimit === true || d?.properties?.exceededTransferLimit === true;
    if (!more || feats.length === 0) break;
  }
  return { perimeters: out, dropped };
}

// ── cache (one upstream call per server) ─────────────────────────────────────

interface Cache { at: number; perimeters: FirePerimeter[]; dropped: number; from_disk?: boolean }
let cache: Cache | null = null;
let inflight: Promise<void> | null = null;
let lastError: { at: number; message: string } | null = null;

function snapshotPath(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "fireperimeters", "latest.json");
}

export function saveSnapshot(c: Cache, baseDir?: string): void {
  const fp = snapshotPath(baseDir);
  try {
    fs.mkdirSync(path.dirname(fp), { recursive: true });
    fs.writeFileSync(fp, JSON.stringify({ at: c.at, dropped: c.dropped, perimeters: c.perimeters }));
  } catch (e) {
    console.error("[datacore] fire perimeters snapshot write:", errMsg(e));
  }
}

export function loadSnapshot(baseDir?: string): Cache | null {
  try {
    const d = JSON.parse(fs.readFileSync(snapshotPath(baseDir), "utf8"));
    if (!d || !Array.isArray(d.perimeters) || !Number.isFinite(d.at)) return null;
    return { at: d.at, perimeters: d.perimeters, dropped: Number(d.dropped) || 0, from_disk: true };
  } catch {
    return null; // no snapshot yet (first boot) — the live fetch fills it
  }
}

export async function refreshPerimeters(fetchImpl: FetchFn = fetch, nowMs: number = Date.now(), baseDir?: string): Promise<void> {
  try {
    const { perimeters, dropped } = await fetchPerimeters(fetchImpl);
    cache = { at: nowMs, perimeters, dropped };
    lastError = null;
    saveSnapshot(cache, baseDir);
  } catch (e) {
    lastError = { at: nowMs, message: errMsg(e) };
    // LOUD (Law V): the layer keeps the last good set and says how old it is.
    console.error(`[datacore] fire perimeters: WFIGS fetch failed (${lastError.message}); serving ${cache ? "the last good set" : "nothing yet"}`);
    if (!cache) cache = loadSnapshot(baseDir);
  }
}

/** Returns the cache, refreshing it first when stale. Concurrent callers share
 *  one upstream request. A stale or disk-loaded set is served at once while the
 *  refresh runs (first paint never waits on upstream if we hold any set). */
export async function ensurePerimeters(fetchImpl: FetchFn = fetch, nowMs: number = Date.now(), baseDir?: string): Promise<Cache | null> {
  if (!cache) cache = loadSnapshot(baseDir);
  const stale = !cache || cache.from_disk || nowMs - cache.at > PERIM_TTL_MS;
  const recentlyFailed = lastError && nowMs - lastError.at < 60_000;
  if (stale && !inflight && !recentlyFailed) {
    inflight = refreshPerimeters(fetchImpl, nowMs, baseDir).finally(() => { inflight = null; });
  }
  // stale-while-revalidate: only a cold cache (no snapshot either) waits
  if (inflight && !cache) await inflight;
  return cache;
}

/** the freshness table's view (liveFeedSources.ts) */
export function perimetersFact(): { okMs: number | null; error: string | null; triedMs: number | null } {
  return { okMs: cache?.at ?? null, error: lastError?.message ?? null, triedMs: lastError?.at ?? cache?.at ?? null };
}

export function _resetPerimetersForTests(): void {
  cache = null; inflight = null; lastError = null;
}

// ── serve ───────────────────────────────────────────────────────────────────

function bboxIntersects(b: [number, number, number, number], v: Bbox): boolean {
  if (b[3] < v.minLat || b[1] > v.maxLat) return false;
  if (v.minLon <= v.maxLon) return !(b[2] < v.minLon || b[0] > v.maxLon);
  return b[2] >= v.minLon || b[0] <= v.maxLon; // antimeridian-wrapping view
}

const areaOf = (p: FirePerimeter) => p.gis_acres ?? p.reported_acres ?? 0;

export function buildPerimetersResponse(
  c: Cache | null, bboxStr: unknown, nowMs: number = Date.now(),
  dets: FireDetection[] | null = latestFirms()?.detections ?? null,
  cap = PERIM_SERVE_CAP, vertexCap = PERIM_VERTEX_CAP,
): Record<string, unknown> {
  const base = {
    kind: "raw",
    source: "NIFC WFIGS Interagency Fire Perimeters (current) — National Interagency Fire Center",
    source_url: WFIGS_ITEM_URL,
  };
  if (!c) {
    return { ...base, warming_up: !lastError, error: lastError?.message ?? null, count: 0, type: "FeatureCollection", features: [] };
  }
  const view = parseBbox(bboxStr);
  let rows = view ? c.perimeters.filter((p) => bboxIntersects(p.bbox, view)) : c.perimeters.slice();
  const inView = rows.length;
  rows.sort((a, b) => areaOf(b) - areaOf(a));
  const kept: FirePerimeter[] = [];
  let verts = 0;
  for (const p of rows) {
    if (kept.length >= cap || verts + p.vertices > vertexCap) break;
    kept.push(p); verts += p.vertices;
  }
  const tied = tieFirms(kept, dets);
  const byType: Record<string, number> = {};
  for (const p of c.perimeters) byType[p.type || "unknown"] = (byType[p.type || "unknown"] || 0) + 1;
  return {
    ...base,
    fetched_at: new Date(c.at).toISOString(),
    age_s: Math.max(0, Math.round((nowMs - c.at) / 1000)),
    stale: !!lastError || !!c.from_disk,
    error: lastError?.message ?? null,
    total: c.perimeters.length,
    by_type: byType,
    dropped_unreadable: c.dropped,
    count: tied.length,
    ...(view ? { count_in_view: inView } : {}),
    ...(tied.length < inView ? { capped: true, count_before_cap: inView } : {}),
    firms_tie: dets ? "detections from the latest NASA FIRMS poll inside each perimeter" : null,
    type: "FeatureCollection",
    features: tied.map(({ geometry, ...props }) => ({ type: "Feature", geometry, properties: props })),
  };
}

/** The route. One import + one call in routes.ts. */
interface RouteRes { set(k: string, v: string): unknown; json(body: unknown): unknown; status(code: number): RouteRes }
export function registerFirePerimeterRoutes(app: { get: (p: string, h: (req: { query?: Record<string, unknown> }, res: RouteRes) => void) => void }): void {
  app.get("/api/data/fire-perimeters", async (req, res) => {
    try {
      const c = await ensurePerimeters();
      res.set("Cache-Control", "public, max-age=120");
      res.json(buildPerimetersResponse(c, req.query?.bbox));
    } catch (e) {
      console.error("[datacore] fire perimeters route:", errMsg(e));
      res.status(500).json({ kind: "raw", error: "fire perimeters unavailable", count: 0, type: "FeatureCollection", features: [] });
    }
  });
}
