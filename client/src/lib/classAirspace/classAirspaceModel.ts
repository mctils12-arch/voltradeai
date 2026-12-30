// CONTROLLED AIRSPACE AT ITS PUBLISHED LIMITS — the pure half (Map Master
// Prompt Part 19.5 step 5, "move the remaining layers onto their bands, one
// family at a time": the low-airspace family; open_questions.md tc4, the
// Class B/C/D half).
//
// What it draws: every shelf of the US Class B, C and D airspace the FAA
// publishes (Aeronautical Information Services, "Class Airspace"; the file is
// client/public/airspace/class_airspace.json, built by
// scripts/class_airspace_build.py) as a translucent column standing on the
// shelf's outline from its published floor to its published ceiling. Tilt the
// globe over a Class B and the "upside-down wedding cake" stands as the FAA
// drew it: the surface core, then each outer ring starting higher.
//
// How a limit becomes a height, and nothing else:
//   SFC          the surface               -> the drawn ground (0 m), as the
//                                              flight-restriction columns do
//   MSL, ft      feet above mean sea level -> metres above sea level, exact
// The builder keeps only those two (a shelf whose limit is written any other
// way — one Class D floor "300 ft above the surface" on the first build — is
// left out of the file and counted in its summary). "Above, not including" and
// "to, not including" qualifiers are kept and said on the card; they do not
// move the drawn height.
//
// CLASS E (2026-12-25, open_questions ca2 first half): the Class E areas that
// start at the SURFACE (E2 surface areas, E3/E4 extensions). Their ceiling is
// almost always "to the overlying airspace" — the FAA states no number — so
// such an area is OUTLINED on the surface (dashed, the chart convention) and
// no column is raised; the card says why. The few E2 areas with a published
// ceiling in feet above sea level stand as columns like any other shelf.
//
// CLASS E TRANSITION AREAS (2026-12-26, open_questions ca2b): E5 areas whose
// floor is 700 or 1,200 ft above the GROUND (a few are written in feet above
// sea level). The builder read the ground under each area (its centre, an
// interior grid and its corners) from the same terrain model the map draws
// (AWS Terrain Tiles, z9) and stored the median with the lowest and highest,
// so the client fetches no tiles. Such an area is drawn as a SHEET: one thin
// band at its floor (the median ground + the published height), no walls —
// its ceiling is "the overlying airspace", which is not a height. The card says
// the floor is drawn level from the median ground and how far the ground under
// the area departs from it (the real floor follows the ground). DATA gate:
// scripts/class_e5_ground_check.py (drawn ground vs field elevation).
//
// What it never draws: a height the FAA did not publish (including the
// "overlying airspace" ceiling), an exclusion area as airspace (the builder
// leaves them out and counts them), an above-ground floor without its ground
// read, or E6 en-route Class E (one ground height cannot stand for an area
// the size of a state).
//
// Sizes are world metres, built once per landed file (Law I); the camera only
// transforms them.
//
// RAW, as published. No predictive claim. NOT FOR NAVIGATION: the file is a
// snapshot of one chart cycle and part-time airspace is drawn whether or not
// it is active.

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { M_PER_FT } from "../units.ts";
import { dropShapes, SHAPES_LAYER, type Shape } from "../leanShapes.ts";

export const CLASS_AIRSPACE_LAYER_ID = "class-airspace-columns";
export const CLASS_AIRSPACE_REGISTRY_ID = "class_airspace";
export const CLASS_AIRSPACE_URL = "/airspace/class_airspace.json";
export const CLASS_AIRSPACE_SOURCE_ID = "class-airspace";
/** surface outlines: Class B and C solid, Class D dashed (the FAA chart convention) */
export const CLASS_AIRSPACE_LINE_SOLID = "class-airspace-line-bc";
export const CLASS_AIRSPACE_LINE_DASHED = "class-airspace-line-d";
/** the outlines of Class E transition areas (E5): thin, solid, coloured by how the floor is written */
export const CLASS_AIRSPACE_LINE_TRANSITION = "class-airspace-line-e5";
export const CLASS_AIRSPACE_LINE_LAYERS = [CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_LINE_DASHED, CLASS_AIRSPACE_LINE_TRANSITION] as const;

/** The registry band (datacore/layers.json class_airspace.band; a test holds them equal):
 *  the top of the highest thing drawn. Since the E5 slice that is Port Heiden's (Alaska) transition
 *  area, published 1,200 to 14,500 ft above sea level (4,420 m); the highest sheet (Reno's E5 floor,
 *  13,100 ft + the band) is 4,023 m and the highest B/C/D ceiling 12,500 ft (3,810 m), both under it. */
export const CLASS_AIRSPACE_BAND_FLOOR_M = 0;
export const CLASS_AIRSPACE_BAND_CEIL_M = 4420;

/** floats per vertex: mercator x, y, height (m), r, g, b, a — the shared volume layout */
export const CLASS_AIRSPACE_STRIDE = 7;
const MAX_MERC_LAT = 85.0511;

export type AirspaceClass = "B" | "C" | "D" | "E";
export const AIRSPACE_CLASS_ORDER: readonly AirspaceClass[] = ["B", "C", "D", "E"];
/** FAA chart colours, kept apart on satellite imagery: B blue, C magenta, D a lighter blue drawn dashed,
 *  E (the chart's dashed magenta surface area) a pink kept apart from Class C's magenta, drawn dashed */
export const AIRSPACE_CLASS_COLOR: Readonly<Record<AirspaceClass, string>> = { B: "#3b82f6", C: "#d946ef", D: "#38bdf8", E: "#fb7185" };
export const AIRSPACE_CLASS_LABEL: Readonly<Record<AirspaceClass, string>> = {
  B: "Class B (the busiest airports)",
  C: "Class C",
  D: "Class D (towered airports)",
  E: "Class E to the surface (untowered airports)",
};
/** the classes whose surface outline is dashed (the FAA chart convention) — the legend reads this too */
export const AIRSPACE_CLASS_DASHED: ReadonlySet<AirspaceClass> = new Set<AirspaceClass>(["D", "E"]);
/** the FAA's Class E types, as the card names them */
export const CLASS_E_TYPE_LABEL: Readonly<Record<string, string>> = {
  E2: "surface area (E2)",
  E3: "extension to a Class C or D surface area (E3)",
  E4: "extension to a Class D or E surface area (E4)",
  E5: "transition area (E5): its floor is above the ground",
};

/** how a transition area's floor is written: 700 or 1,200 ft above the ground, or feet above sea level */
export type SheetKind = "700" | "1200" | "msl";
export const SHEET_KIND_ORDER: readonly SheetKind[] = ["700", "1200", "msl"];
/** the chart draws 700 ft areas in magenta and 1,200 ft areas in blue vignettes: kept, apart from B/C/D */
export const SHEET_COLOR: Readonly<Record<SheetKind, string>> = { "700": "#f472b6", "1200": "#818cf8", msl: "#a78bfa" };
export const SHEET_LABEL: Readonly<Record<SheetKind, string>> = {
  "700": "Class E from 700 ft above the ground (a sheet at its floor)",
  "1200": "Class E from 1,200 ft or more above the ground (a sheet at its floor)",
  msl: "Class E from a floor in feet above sea level (a sheet at its floor)",
};
/** a sheet's band: thin enough to read as a floor, thick enough to see edge-on when tilted */
export const SHEET_BAND_M = 30;

/** The camera-height envelope of the transition-area SHEETS only (open_questions e5a, 2026-12-29); Class B,
 *  C, D and every surface outline keep the layer's own envelope. What a sheet shows over its surface outline
 *  is its height above the ground, at least 700 ft (213 m). Top-down at a camera height H the map draws about
 *  H / 1,350 m per pixel in a 900 px tall window (cameraToCenterDistance = 0.5 x height / tan(fov / 2), fov
 *  36.87 deg), so from 400 km up 213 m is under 0.75 px and from 600 km under 0.5 px: there the sheet cannot be
 *  told from the outline drawn under it, and its 3,300 bands only cost the frame (the real file doubled the
 *  layer's frame p95). Hidden there, faded in over 200 km; the NYC regional view (zoom 7.2, pitch 60, about
 *  270 km up) keeps every sheet. A render choice, reversed by zooming in; the row says so. */
export const CLASS_AIRSPACE_SHEET_LOD = { camMaxKm: 600, fadeBandKm: 200 } as const;
/** The transition areas' surface OUTLINES start at this map zoom (about 1,300 km up at 40 deg N in a 900 px
 *  window; MapLibre's own layer zoom range, no camera handler). Measured 2026-12-29 on the harness (software
 *  GL, whole-CONUS view, sheets already hidden): the 3,344 outlines were the layer's largest single frame
 *  cost (p95 133 ms with them, 117 ms from this zoom; 50 ms with no layer), and at a whole-country view they
 *  are a faint pink haze, not a readable outline. B/C/D and Class E surface outlines keep every zoom. */
export const CLASS_AIRSPACE_TRANSITION_MINZOOM = 6;

/** Law IV: the most shelves drawn (equals the builder's MAX_FEATURES; test_class_airspace_build.py holds them equal). */
export const maxFeatures = 6000;
/** corners of one ring's walls; a longer ring is thinned evenly for the walls only */
export const MAX_WALL_CORNERS = 96;
/** all walls together: above this every ring is thinned in proportion (the row says so) */
export const MAX_TOTAL_CORNERS = 60_000;
/** transition-area sheets have their own budget (one quad per edge, no walls), so they never thin a B/C/D wall */
export const MAX_SHEET_RING_CORNERS = 64;
export const MAX_SHEET_CORNERS = 100_000;
const SHEET_VERTS_PER_EDGE = 4;
const SHEET_INDICES_PER_EDGE = 6;
/** per wall edge: the wall quad and the ceiling rim quad, plus a floor rim quad when the floor is raised */
const VERTS_PER_EDGE = 4 * 3;
const INDICES_PER_EDGE = 6 * 3;
export function worstCaseBytes(corners: number = MAX_TOTAL_CORNERS, sheetCorners: number = MAX_SHEET_CORNERS): number {
  return corners * (VERTS_PER_EDGE * CLASS_AIRSPACE_STRIDE * 4 + INDICES_PER_EDGE * 4)
    + sheetCorners * (SHEET_VERTS_PER_EDGE * CLASS_AIRSPACE_STRIDE * 4 + SHEET_INDICES_PER_EDGE * 4);
}
/** 60,000 wall corners (~24.5 MB) + 100,000 sheet corners (~13.6 MB) worst case -> 39 MB budget.
 *  The FAA's file of 2026-12-23 needs ~17.1 MB of walls and ~13.1 MB of sheets. */
export const vramBudget = 39;

/** ref OVL (Class E ceilings only) = "to the overlying airspace": the FAA states no height.
 *  ref AGL (E5 floors only) = ft above the GROUND; g = the median terrain-model ground under the area
 *  (m above sea level, read by the builder), gmin/gmax = the lowest/highest ground read, gn = points read. */
export interface CaLimit { ref: "SFC" | "MSL" | "OVL" | "AGL"; ft?: number; ani?: boolean; tni?: boolean; g?: number; gmin?: number; gmax?: number; gn?: number }
export interface CaRow {
  c: AirspaceClass; et?: string; id?: string; icao?: string; n?: string; s?: string; city?: string; st?: string;
  lo: CaLimit; hi: CaLimit; h?: string; hr?: string; oid?: number; mil?: boolean;
  /** rings [lon, lat], closed; a second ring is a hole */
  r: number[][][];
}
export interface CaSummary {
  count?: number; read?: number; by_class?: Partial<Record<AirspaceClass, number>>; raised_floor?: number;
  part_time?: number; to_overlying?: number; with_hole?: number; airports?: number; corners?: number; dropped?: Record<string, number>;
}
export interface CaDoc {
  built_at?: string; source_date?: string | null; source?: string; attribution?: string; licence?: string;
  summary?: CaSummary; rows?: CaRow[];
}

/** One published limit -> metres above sea level. null = not a height this layer draws
 *  (an "overlying airspace" ceiling is never a height). */
export function limitM(l: CaLimit | null | undefined): number | null {
  if (!l) return null;
  if (l.ref === "SFC") return 0;
  if (l.ref === "MSL" && typeof l.ft === "number" && Number.isFinite(l.ft) && l.ft > 0) return l.ft * M_PER_FT;
  // above the ground: only with the builder's ground read (never from sea level)
  if (l.ref === "AGL" && typeof l.ft === "number" && Number.isFinite(l.ft) && l.ft > 0 && typeof l.g === "number" && Number.isFinite(l.g)) return l.g + l.ft * M_PER_FT;
  return null;
}

/** a transition area's floor kind, or null for anything that is not a sheet */
export function sheetKindOf(row: Pick<CaRow, "c" | "lo" | "hi"> | null | undefined): SheetKind | null {
  if (!row || row.c !== "E" || row.hi?.ref !== "OVL") return null;
  // 700 ft, or 1,200 ft and above (one area on the 2026-12-23 file, Klamath, is 2,000 ft; the card gives the exact height)
  if (row.lo?.ref === "AGL" && typeof row.lo.ft === "number") return row.lo.ft === 700 ? "700" : row.lo.ft >= 1200 ? "1200" : null;
  if (row.lo?.ref === "MSL" && (row.lo.ft ?? 0) > 0) return "msl";
  return null;
}

export interface CaColumn {
  /** index of the shelf in the file's rows */
  i: number;
  cls: AirspaceClass;
  floorM: number;
  ceilM: number;
  /** wall rings, closed, each at most MAX_WALL_CORNERS + 1 points (thinned): lon, lat, lon, lat … */
  rings: Float64Array[];
  /** a Class E transition area: a band at its floor (floorM..ceilM = SHEET_BAND_M), no walls */
  sheet?: SheetKind;
}

export interface CaColumnsResult {
  columns: CaColumn[];
  /** rows in the file whose limits this layer could not draw (none expected: the builder already filters) */
  skipped: number;
  /** columns over maxFeatures, left flat */
  capped: number;
  /** wall corners drawn, and whether rings were thinned below MAX_WALL_CORNERS to stay under MAX_TOTAL_CORNERS */
  corners: number;
  thinnedForBudget: boolean;
  byClass: Record<AirspaceClass, number>;
  /** Class E areas whose ceiling is "to the overlying airspace": outlined on the surface, no column */
  outlinedOnly: number;
  /** Class E transition areas drawn as a sheet at their floor (counted in columns and byClass.E too) */
  sheets: number;
  sheetCorners: number;
  /** sheet rings thinned below MAX_SHEET_RING_CORNERS to stay under MAX_SHEET_CORNERS */
  sheetsThinned: boolean;
}

/** a row's ceiling is the FAA's "to the overlying airspace" (no height: outline only) */
export function isOverlyingCeiling(row: Pick<CaRow, "hi"> | null | undefined): boolean {
  return row?.hi?.ref === "OVL";
}

/** Evenly thin a closed ring to at most `max` corners (+ the closing point). */
export function thinRing(ring: ReadonlyArray<ReadonlyArray<number>>, max = MAX_WALL_CORNERS): Array<[number, number]> {
  const pts = ring.filter((p) => p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1])).map((p) => [p[0], p[1]] as [number, number]);
  const closed = pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1];
  const open = closed ? pts.slice(0, -1) : pts;
  let kept = open;
  if (open.length > max) {
    const step = open.length / max;
    kept = Array.from({ length: max }, (_, i) => open[Math.floor(i * step)]);
  }
  return kept.length >= 3 ? [...kept, kept[0]] : [];
}

/** thinned rings as plain numbers: 16 bytes a corner in place of about 60 */
const flatRings = (rings: ReadonlyArray<ReadonlyArray<readonly [number, number]>>): Float64Array[] => rings.map((r) => Float64Array.from(r.flat()));

/** The file's rows -> columns at the FAA's published limits. Pure. */
export function columnsOf(doc: CaDoc | null | undefined): CaColumnsResult {
  const rows = doc?.rows ?? [];
  const byClass: Record<AirspaceClass, number> = { B: 0, C: 0, D: 0, E: 0 };
  let skipped = 0, outlinedOnly = 0;
  const kept: Array<{ i: number; row: CaRow; floorM: number; ceilM: number }> = [];
  const sheetRows: Array<{ i: number; row: CaRow; floorM: number; kind: SheetKind }> = [];
  rows.forEach((row, i) => {
    const lo = limitM(row?.lo), hi = limitM(row?.hi);
    const kind = sheetKindOf(row);
    if (kind && lo != null && lo > 0 && Array.isArray(row.r) && row.r.length) { sheetRows.push({ i, row, floorM: lo, kind }); return; }
    if (row && row.c === "E" && isOverlyingCeiling(row) && lo === 0 && Array.isArray(row.r) && row.r.length) { outlinedOnly++; return; }
    if (!row || !AIRSPACE_CLASS_ORDER.includes(row.c) || lo == null || hi == null || !(hi > lo) || !Array.isArray(row.r) || !row.r.length) { skipped++; return; }
    kept.push({ i, row, floorM: lo, ceilM: hi });
  });
  const capped = Math.max(0, kept.length + sheetRows.length - maxFeatures);
  const use = kept.length > maxFeatures ? kept.slice(0, maxFeatures) : kept;
  const sheetUse = sheetRows.slice(0, Math.max(0, maxFeatures - use.length));
  const raw = use.reduce((n, k) => n + k.row.r.reduce((m, ring) => m + Math.min(MAX_WALL_CORNERS, Math.max(0, ring.length - 1)), 0), 0);
  const thinnedForBudget = raw > MAX_TOTAL_CORNERS;
  const scale = thinnedForBudget ? MAX_TOTAL_CORNERS / raw : 1;
  let corners = 0;
  const columns: CaColumn[] = [];
  for (const k of use) {
    const rings = k.row.r
      .map((ring) => thinRing(ring, Math.max(8, Math.floor(Math.min(MAX_WALL_CORNERS, ring.length - 1) * scale))))
      .filter((ring) => ring.length >= 4);
    if (!rings.length) { skipped++; continue; }
    for (const ring of rings) corners += ring.length - 1;
    byClass[k.row.c]++;
    columns.push({ i: k.i, cls: k.row.c, floorM: k.floorM, ceilM: k.ceilM, rings: flatRings(rings) });
  }
  // sheets: their own corner budget, so 3,300 transition areas never thin a B/C/D wall
  const rawSheet = sheetUse.reduce((n, k) => n + k.row.r.reduce((m, ring) => m + Math.min(MAX_SHEET_RING_CORNERS, Math.max(0, ring.length - 1)), 0), 0);
  const sheetsThinned = rawSheet > MAX_SHEET_CORNERS;
  const sScale = sheetsThinned ? MAX_SHEET_CORNERS / rawSheet : 1;
  let sheetCorners = 0, sheets = 0;
  for (const k of sheetUse) {
    const rings = k.row.r
      .map((ring) => thinRing(ring, Math.max(8, Math.floor(Math.min(MAX_SHEET_RING_CORNERS, ring.length - 1) * sScale))))
      .filter((ring) => ring.length >= 4);
    if (!rings.length) { skipped++; continue; }
    for (const ring of rings) sheetCorners += ring.length - 1;
    byClass.E++;
    sheets++;
    columns.push({ i: k.i, cls: "E", floorM: k.floorM, ceilM: k.floorM + SHEET_BAND_M, rings: flatRings(rings), sheet: k.kind });
  }
  return { columns, skipped, capped, corners, thinnedForBudget, byClass, outlinedOnly, sheets, sheetCorners, sheetsThinned };
}

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** the rim's height: a band at the ceiling (and a raised floor) that reads as an edge */
export function rimHeightM(c: Pick<CaColumn, "floorM" | "ceilM">): number {
  return Math.min(Math.max(45, (c.ceilM - c.floorM) * 0.04), (c.ceilM - c.floorM) / 3);
}

export interface ColumnGeometry { verts: Float32Array; indices: Uint32Array }

/**
 * World-space geometry, built ONCE per landed file (Law I). Per shelf, per ring
 * edge (a hole's ring too): a wall quad from the floor to the ceiling, faint at
 * the floor and stronger at the ceiling; a rim band at the ceiling; and, when
 * the shelf starts above the surface, a rim band at its floor — the raised
 * floor is the fact a pilot reads a Class B for. Fainter than the restriction
 * columns: shelves nest and overlap, and a dense metro must stay readable.
 */
export function buildColumnGeometry(columns: readonly CaColumn[]): ColumnGeometry {
  let edges = 0, sheetEdges = 0;
  for (const c of columns) for (const ring of c.rings) {
    if (c.sheet) sheetEdges += Math.max(0, ring.length / 2 - 1); else edges += Math.max(0, ring.length / 2 - 1);
  }
  const verts = new Float32Array((edges * VERTS_PER_EDGE + sheetEdges * SHEET_VERTS_PER_EDGE) * CLASS_AIRSPACE_STRIDE);
  const indices = new Uint32Array(edges * INDICES_PER_EDGE + sheetEdges * SHEET_INDICES_PER_EDGE);
  let v = 0, ix = 0;
  const put = (lon: number, lat: number, alt: number, rgb: readonly number[], a: number) => {
    const m = lonLatToMercator(lon, Math.max(-MAX_MERC_LAT, Math.min(MAX_MERC_LAT, lat)));
    const o = v * CLASS_AIRSPACE_STRIDE;
    verts[o] = m.x; verts[o + 1] = m.y; verts[o + 2] = alt;
    verts[o + 3] = rgb[0]; verts[o + 4] = rgb[1]; verts[o + 5] = rgb[2]; verts[o + 6] = a;
    return v++;
  };
  const quad = (p: readonly [number, number], q: readonly [number, number], z0: number, z1: number, rgb: readonly number[], a0: number, a1: number) => {
    const g0 = put(p[0], p[1], z0, rgb, a0), g1 = put(q[0], q[1], z0, rgb, a0);
    const t1 = put(q[0], q[1], z1, rgb, a1), t0 = put(p[0], p[1], z1, rgb, a1);
    indices.set([g0, g1, t1, g0, t1, t0], ix);
    ix += 6;
  };
  for (const c of columns) {
    if (c.sheet) {
      // a transition area: one band at its floor, no walls (its ceiling is not a height)
      const srgb = hexRgb(SHEET_COLOR[c.sheet]);
      for (const ring of c.rings) for (let e = 0; e + 3 < ring.length; e += 2) quad([ring[e], ring[e + 1]], [ring[e + 2], ring[e + 3]], c.floorM, c.ceilM, srgb, 0.5, 0.5);
      continue;
    }
    const rgb = hexRgb(AIRSPACE_CLASS_COLOR[c.cls]);
    const rim = rimHeightM(c);
    for (const ring of c.rings) {
      for (let e = 0; e + 3 < ring.length; e += 2) {
        const p = [ring[e], ring[e + 1]] as const, q = [ring[e + 2], ring[e + 3]] as const;
        quad(p, q, c.floorM, c.ceilM, rgb, 0.04, 0.17);
        quad(p, q, c.ceilM - rim, c.ceilM, rgb, 0.6, 0.6);
        if (c.floorM > 0) quad(p, q, c.floorM, c.floorM + rim, rgb, 0.45, 0.45);
      }
    }
  }
  return { verts: verts.subarray(0, v * CLASS_AIRSPACE_STRIDE), indices: indices.subarray(0, ix) };
}

type Project = (lon: number, lat: number, altM: number) => { x: number; y: number } | null;

/** even-odd over every ring: a point in a hole is outside the shelf */
function insideRings(px: number, py: number, polys: ReadonlyArray<ReadonlyArray<{ x: number; y: number }>>): boolean {
  let hit = false;
  for (const poly of polys) {
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const a = poly[i], b = poly[j];
      if ((a.y > py) !== (b.y > py) && px < ((b.x - a.x) * (py - a.y)) / (b.y - a.y) + a.x) hit = !hit;
    }
  }
  return hit;
}

function area2(poly: ReadonlyArray<{ x: number; y: number }>): number {
  let s = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) s += (poly[j].x + poly[i].x) * (poly[j].y - poly[i].y);
  return Math.abs(s);
}

/** The shelf whose CEILING outline, as the last frame projected it, holds the
 *  tap; several -> the smallest on screen (the most specific shelf). -1 = none.
 *  A ceiling with any corner behind the camera is not pickable. */
export function pickColumn(columns: readonly CaColumn[], project: Project, px: number, py: number): number {
  let best = -1, bestA = Infinity;
  for (let k = 0; k < columns.length; k++) {
    const c = columns[k];
    const polys: Array<Array<{ x: number; y: number }>> = [];
    let ok = true;
    for (const ring of c.rings) {
      const poly: Array<{ x: number; y: number }> = [];
      for (let i = 0; i + 3 < ring.length; i += 2) {
        const p = project(ring[i], ring[i + 1], c.ceilM);
        if (!p) { ok = false; break; }
        poly.push(p);
      }
      if (!ok) break;
      if (poly.length >= 3) polys.push(poly);
    }
    if (!ok || !polys.length || !insideRings(px, py, polys)) continue;
    const a = area2(polys[0]) - polys.slice(1).reduce((s, p) => s + area2(p), 0);
    if (a < bestA) { best = k; bestA = a; }
  }
  return best;
}

/** The surface outlines as the map's source takes them (leanShapes.ts), one shape per shelf. */
export function outlineShapes(doc: CaDoc | null | undefined): Shape[] {
  return (outlineFeatures(doc).features as { properties: Shape["props"]; geometry: { coordinates: Shape["rings"] } }[]).map((f) => ({ props: f.properties, rings: f.geometry.coordinates }));
}

const NO_RING: number[][] = [];
/** Lets go of the corners once columns and outlines are made of them; the card only asks whether a shelf has a hole. */
export function dropCorners(doc: CaDoc): void {
  for (const r of doc.rows ?? []) if (Array.isArray(r?.r)) r.r = r.r.map(() => NO_RING);
}

/** GeoJSON for the surface outlines: one Polygon per shelf (holes kept), properties = row index and class only;
 *  a transition area is class "T" with its floor kind `k`, so the B/C and D/E outline layers never draw it. */
export function outlineFeatures(doc: CaDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const features: unknown[] = [];
  (doc?.rows ?? []).forEach((r, i) => {
    if (!r || !AIRSPACE_CLASS_ORDER.includes(r.c) || !Array.isArray(r.r) || !r.r.length || features.length >= maxFeatures) return;
    const k = sheetKindOf(r);
    features.push({ type: "Feature", properties: k ? { i, c: "T", k } : { i, c: r.c }, geometry: { type: "Polygon", coordinates: r.r } });
  });
  return { type: "FeatureCollection", features };
}

/** the two outline layers (solid B/C, dashed D/E), coloured by class, heavier for the bigger class */
export function outlineLayerDefs(): Array<Record<string, unknown>> {
  const color = ["match", ["get", "c"], "B", AIRSPACE_CLASS_COLOR.B, "C", AIRSPACE_CLASS_COLOR.C, "E", AIRSPACE_CLASS_COLOR.E, AIRSPACE_CLASS_COLOR.D];
  const width = ["interpolate", ["linear"], ["zoom"], 3, ["match", ["get", "c"], "B", 1.0, "C", 0.8, 0.6], 8, ["match", ["get", "c"], "B", 1.8, "C", 1.5, 1.1], 12, ["match", ["get", "c"], "B", 2.6, "C", 2.2, 1.7]];
  const opacity = ["interpolate", ["linear"], ["zoom"], 3, 0.55, 7, 0.9];
  return [
    { id: CLASS_AIRSPACE_LINE_SOLID, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, "source-layer": SHAPES_LAYER, filter: ["in", ["get", "c"], ["literal", ["B", "C"]]],
      layout: { "line-join": "round" }, paint: { "line-color": color, "line-width": width, "line-opacity": opacity } },
    { id: CLASS_AIRSPACE_LINE_DASHED, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, "source-layer": SHAPES_LAYER, filter: ["in", ["get", "c"], ["literal", [...AIRSPACE_CLASS_DASHED]]],
      layout: { "line-join": "round" }, paint: { "line-color": color, "line-width": width, "line-opacity": opacity, "line-dasharray": [3, 2] } },
    // transition areas: thin and faint (the sheet at the floor carries the height), coloured by floor kind
    { id: CLASS_AIRSPACE_LINE_TRANSITION, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, "source-layer": SHAPES_LAYER, filter: ["==", ["get", "c"], "T"],
      minzoom: CLASS_AIRSPACE_TRANSITION_MINZOOM, layout: { "line-join": "round" },
      paint: { "line-color": ["match", ["get", "k"], "1200", SHEET_COLOR["1200"], "msl", SHEET_COLOR.msl, SHEET_COLOR["700"]],
        "line-width": ["interpolate", ["linear"], ["zoom"], 6, 0.7, 8, 0.9, 12, 1.4], "line-opacity": ["interpolate", ["linear"], ["zoom"], 6, 0.5, 7, 0.6] } },
  ];
}

/** the slice of a MapLibre map the outline teardown needs (a fake in tests) */
export interface OutlineMap {
  getLayer(id: string): unknown; removeLayer(id: string): void;
  getSource(id: string): unknown; removeSource(id: string): void;
}

/** Law IV teardown of the surface outlines: both line layers, then their source. Idempotent. */
export function removeClassAirspaceOutlines(map: OutlineMap | null | undefined): void {
  if (!map) return;
  try {
    for (const id of CLASS_AIRSPACE_LINE_LAYERS) if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(CLASS_AIRSPACE_SOURCE_ID)) map.removeSource(CLASS_AIRSPACE_SOURCE_ID);
    dropShapes(CLASS_AIRSPACE_SOURCE_ID);
  } catch (e) {
    console.warn("[VT] class airspace outlines not removed (map torn down first?):", e);
  }
}

/** the registry band note (datacore/layers.json class_airspace.band.note; a test holds them equal) */
export const CLASS_AIRSPACE_HEIGHT_NOTE =
  "every US Class B, C and D shelf drawn as a column from its published floor (the surface, or feet above sea level) to its published ceiling (feet above sea level); the highest B/C/D ceiling is 12,500 ft, the highest drawn anywhere 14,500 ft (a transition area at Port Heiden, Alaska, whose ceiling is published). Class E areas that start at the surface are outlined on it, with a column only where the FAA publishes a ceiling height (most rise 'to the overlying airspace', which is not a height). Class E transition areas are a thin sheet at their floor: 700 or 1,200 ft above the terrain model's median ground under the area, or a published floor in feet above sea level (the highest, 13,100 ft), with no walls";

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** Law V + honesty: the row's clause — what stands, from which FAA date, and what was left out and why. */
export function classAirspaceStatusNote(doc: CaDoc | null | undefined, r: CaColumnsResult): string {
  const s = doc?.summary ?? {};
  const parts = [`${plural(r.columns.length, "shelf", "shelves")} at their FAA limits${s.airports ? ` around ${plural(s.airports, "airport")}` : ""}`];
  if (r.outlinedOnly) parts.push(`${plural(r.outlinedOnly, "Class E surface area")} outlined, no column (ceiling "to the overlying airspace" is not a height)`);
  if (r.sheets) parts.push(`${plural(r.sheets, "transition area")} as a sheet at its floor (above the median ground under each; their outlines shown from a regional view in, the sheets only from close enough for that height to be seen)`);
  // B, C and D always (a 0 says the class is absent); E only when the file has any, counting its outlined areas too
  const eRows = r.byClass.E + r.outlinedOnly;
  parts.push(AIRSPACE_CLASS_ORDER.filter((c) => c !== "E" || eRows > 0)
    .map((c) => `${(c === "E" ? eRows : r.byClass[c]).toLocaleString("en-US")} ${c}`).join(" · "));
  const date = (doc?.source_date || "").slice(0, 10);
  parts.push(date ? `FAA data of ${date}` : "FAA data date not stated");
  const d = s.dropped ?? {};
  const out: string[] = [];
  if (d.exclusion_area) out.push(`${plural(d.exclusion_area, "exclusion area")} not drawn as airspace`);
  const notExact = (d.lower_not_stated_exactly ?? 0) + (d.upper_not_stated_exactly ?? 0);
  if (notExact) out.push(`${plural(notExact, "shelf", "shelves")} with a limit above the ground left out`);
  if (d.ground_not_read) out.push(`${plural(d.ground_not_read, "transition area")} left out: the ground under it could not be read`);
  const flat = r.skipped + r.capped;
  if (flat) out.push(`${plural(flat, "shelf", "shelves")} not drawable`);
  if (out.length) parts.push(out.join(", "));
  if (r.thinnedForBudget) parts.push("walls simplified to stay inside the memory budget");
  if (r.sheetsThinned) parts.push("transition-area sheets simplified to stay inside the memory budget");
  return parts.join(" · ");
}

export interface CaUnits { meters: (m: number) => string }

function titleCase(s: string): string {
  return s.toLowerCase().replace(/\b([a-z])/g, (m) => m.toUpperCase()).replace(/\bClass ([bcde])\b/gi, (_m, x: string) => `Class ${x.toUpperCase()}`);
}

/** one limit in words, through the unit formatter */
export function limitWords(l: CaLimit, u: CaUnits, which: "floor" | "ceiling"): string {
  if (l.ref === "OVL") return which === "ceiling"
    ? "up to the overlying airspace — the FAA states no height (usually the base of Class A at 18,000 ft above sea level, or of a Class B or C shelf above)"
    : "not stated";
  const m = limitM(l);
  if (l.ref === "AGL") {
    const h = typeof l.ft === "number" ? u.meters(l.ft * M_PER_FT) : "not stated";
    if (m == null || typeof l.g !== "number") return `${h} above the ground (not drawn: the ground under it was not read)`;
    const range = typeof l.gmin === "number" && typeof l.gmax === "number" && l.gmax > l.gmin
      ? `; the ground under it runs from ${u.meters(l.gmin)} to ${u.meters(l.gmax)} above sea level, so the real floor rises and falls with it`
      : "";
    return `${h} above the ground — drawn at ${u.meters(m)} above sea level: the terrain model's median ground under the area (${u.meters(l.g)}) + ${h}${range}`;
  }
  if (l.ref === "SFC" || m === 0) return "the surface";
  const base = `${m == null ? "not stated" : u.meters(m)} above sea level`;
  if (which === "floor" && l.ani) return `${base}, not including that height (the airspace begins just above it)`;
  if (which === "ceiling" && l.tni) return `${base}, not including that height (the airspace above belongs to another)`;
  return base;
}

export function hoursWords(r: Pick<CaRow, "h" | "hr">): string {
  if (r.h === "H24") return "continuous (24 hours)";
  if (r.h === "NOTAM") return "part-time: the hours are published by notice (NOTAM) and in the Chart Supplement; drawn whether or not it is active now";
  if (r.h === "RMK") return `as the FAA's remark says${r.hr ? `: "${r.hr}"` : ""}; drawn whether or not it is active now`;
  return "not stated in the FAA's file";
}

export interface CaCard {
  title: string; subtitle: string; body: string;
  stats: Array<{ label: string; value: string }>;
  facts: Array<{ label: string; value: string }>;
  sourceTag: string; sourceUrl: string;
}

/** The one shared card for a shelf. Every height goes through the unit formatter. */
export function classAirspaceCard(i: number, doc: CaDoc | null | undefined, u: CaUnits): CaCard | null {
  const r = doc?.rows?.[i];
  if (!r || !AIRSPACE_CLASS_ORDER.includes(r.c)) return null;
  const lo = limitM(r.lo), hi = limitM(r.hi);
  const overlying = r.c === "E" && isOverlyingCeiling(r);
  if (lo == null || (hi == null && !overlying)) return null;
  const name = titleCase(r.n || `Class ${r.c} airspace`);
  const sector = r.s ? titleCase(r.s) : null;
  const place = [r.city ? titleCase(r.city) : null, r.st].filter(Boolean).join(", ");
  const date = (doc?.source_date || "").slice(0, 10) || "an unstated date";
  const facts: Array<{ label: string; value: string }> = [];
  const sheet = sheetKindOf(r);
  facts.push({ label: "Class", value: (r.et === "E5" ? "Class E" : AIRSPACE_CLASS_LABEL[r.c]) + (r.et && CLASS_E_TYPE_LABEL[r.et] ? ` · ${CLASS_E_TYPE_LABEL[r.et]}` : "") + (r.mil ? " · military airport" : "") });
  if (sector) facts.push({ label: "Shelf", value: sector });
  facts.push({ label: "Floor", value: limitWords(r.lo, u, "floor") });
  facts.push({ label: "Ceiling", value: limitWords(r.hi, u, "ceiling") });
  facts.push({ label: "Hours", value: hoursWords(r) });
  const ids = [r.id, r.icao && r.icao !== r.id ? r.icao : null].filter(Boolean).join(" / ");
  if (ids) facts.push({ label: "Airport", value: ids + (place ? ` · ${place}` : "") });
  facts.push({ label: "Drawn in 3D", value: sheet
    ? `a thin sheet at its floor (${u.meters(lo)} above sea level), with no walls: the ceiling is the overlying airspace, which the FAA states as no height${r.lo.ref === "AGL" ? ". The floor is drawn level, from the median ground under the area" : ""}`
    : hi == null
    ? "its outline on the surface only: the FAA publishes no ceiling height for it, so no column is raised (a made-up height would read as a fact)"
    : `a column from ${lo === 0 ? "the surface" : u.meters(lo)} to ${u.meters(hi)}${r.r.length > 1 ? ", with the hole the FAA's outline leaves" : ""}${lo === 0 ? " (the surface is drawn at sea level, as every column on this map)" : ""}` });
  facts.push({ label: "Source", value: `FAA Aeronautical Information Services, Class Airspace (US government work); data of ${date}${r.oid != null ? `; feature ${r.oid}` : ""}` });
  return {
    title: sector ? `${name} — ${sector}` : name,
    subtitle: `Class ${r.c} airspace${place ? ` · ${place}` : ""}`,
    body: `A shelf of US controlled airspace as the FAA's Class Airspace file publishes it for the chart cycle of ${date}. NOT FOR NAVIGATION: airspace changes every 56 days and part-time airspace is drawn whether or not it is active; use current FAA charts and notices.`,
    stats: [
      { label: "Floor", value: lo === 0 ? "surface" : r.lo.ref === "AGL" && typeof r.lo.ft === "number" ? `${u.meters(r.lo.ft * M_PER_FT)} above ground` : u.meters(lo) },
      { label: "Ceiling", value: hi == null ? "overlying airspace" : u.meters(hi) },
      { label: "Class", value: r.c },
    ],
    facts,
    sourceTag: "FAA AIS",
    sourceUrl: "https://adds-faa.opendata.arcgis.com/",
  };
}
