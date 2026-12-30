// CONTROLLED AIRSPACE AT ITS PUBLISHED LIMITS — the pure half (Map Master
// Prompt Part 19.5 step 5, "move the remaining layers onto their bands, one
// family at a time": the low-airspace family; open_questions.md tc4, the
// Class B/C/D half).
//
// What it draws: every shelf of the US Class B, C and D airspace the FAA
// publishes (Aeronautical Information Services, "Class Airspace"; the file is
// client/public/airspace/class_airspace.json, built by
// scripts/class_airspace_build.py) as a filled, see-through volume on the
// shelf's outline from its published floor to its published ceiling
// (lib/airGas; it was a wall with nothing on top until 2026-12-29). Tilt the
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
// such an area is OPEN: outlined on the surface (dashed, the chart convention),
// filled from there, thinning out upward with no top edge; the card says why.
// The few E2 areas with a published ceiling in feet above sea level stand as
// closed volumes like any other shelf.
//
// CLASS E TRANSITION AREAS (2026-12-26, open_questions ca2b): E5 areas whose
// floor is 700 or 1,200 ft above the GROUND (a few are written in feet above
// sea level). The builder read the ground under each area (its centre, an
// interior grid and its corners) from the same terrain model the map draws
// (AWS Terrain Tiles, z9) and stored the median with the lowest and highest,
// so the client fetches no tiles. Such an area is a SHEET: its floor (the
// median ground + the published height) with an edge line, and faint gas
// thinning out above it — its ceiling is "the overlying airspace", which is not
// a height. The card says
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

import { gasMegabytes } from "../airGas/gasRenderer.ts";
import type { GasKind, GasShelf } from "../airGas/gasModel.ts";
import { M_PER_FT } from "../units.ts";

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
  "700": "Class E from 700 ft above the ground (thinning out above its floor)",
  "1200": "Class E from 1,200 ft or more above the ground (thinning out above its floor)",
  msl: "Class E from a floor in feet above sea level (thinning out above its floor)",
};
/** an area with no published ceiling is read by a tap this far above its floor (never drawn as its top) */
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
/** corners of one ring; a longer ring is thinned evenly. the FAA's longest is 218 for a closed shelf and 1,076 for an open one, so every corner of the file is drawn */
export const MAX_WALL_CORNERS = 512;
/** every closed shelf together: above this each ring is thinned in proportion (the row says so) */
export const MAX_TOTAL_CORNERS = 60_000;
/** areas with no published ceiling have their own budget, so they never thin a B/C/D shelf */
export const MAX_SHEET_RING_CORNERS = 4096;
export const MAX_SHEET_CORNERS = 160_000;
/** a corner is one vertex and three indices of top and bottom, and areas the size of a state are cut smaller: half as much again allows for it
 *  (the real file needs a quarter; a test holds it inside the budget). The rest is the see-through picture */
export function worstCaseBytes(corners: number = MAX_TOTAL_CORNERS, sheetCorners: number = MAX_SHEET_CORNERS): number {
  return gasMegabytes((corners + sheetCorners) * 1.5, (corners + sheetCorners) * 4.5) * 2 ** 20;
}
/** 220,000 corners (~10 MB) and the picture (~5 MB) worst case -> 16 MB budget; the walls were 39 MB.
 *  The FAA's file of 2026-12-23 has ~181,000 corners and needs ~12 MB with the picture. */
export const vramBudget = 16;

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
  /** wall rings [lon, lat], closed, each at most MAX_WALL_CORNERS + 1 points (thinned) */
  rings: Array<Array<[number, number]>>;
  /** a Class E transition area (drawn only from close enough) */
  sheet?: SheetKind;
  /** no published ceiling: thins out upward from thinM. ceilM is only the height a tap is read at (SHEET_BAND_M above its floor) */
  open?: boolean;
  thinM?: number;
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
  /** Class E surface areas whose ceiling is "to the overlying airspace": outlined, and open upward (counted in columns and byClass.E too) */
  openSurface: number;
  /** Class E transition areas, open upward from their floor (counted in columns and byClass.E too) */
  sheets: number;
  sheetCorners: number;
  /** sheet rings thinned below MAX_SHEET_RING_CORNERS to stay under MAX_SHEET_CORNERS */
  sheetsThinned: boolean;
}

/** a row's ceiling is the FAA's "to the overlying airspace" (no height) */
export function isOverlyingCeiling(row: Pick<CaRow, "hi"> | null | undefined): boolean {
  return row?.hi?.ref === "OVL";
}

/** Evenly thin a closed ring to at most `max` corners (+ the closing point). */
export function thinRing(ring: ReadonlyArray<ReadonlyArray<number>>, max = MAX_WALL_CORNERS): Array<[number, number]> {
  // nearly every ring: closed, short enough and sound, so it is used as it stands
  const n = ring.length - 1;
  if (n >= 3 && n <= max && ring[0][0] === ring[n][0] && ring[0][1] === ring[n][1] && ring.every((p) => p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]))) return ring as unknown as Array<[number, number]>;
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

/** The file's rows -> columns at the FAA's published limits. Pure. */
export function columnsOf(doc: CaDoc | null | undefined): CaColumnsResult {
  const rows = doc?.rows ?? [];
  const byClass: Record<AirspaceClass, number> = { B: 0, C: 0, D: 0, E: 0 };
  let skipped = 0;
  const kept: Array<{ i: number; row: CaRow; floorM: number; ceilM: number }> = [];
  const sheetRows: Array<{ i: number; row: CaRow; floorM: number; kind: SheetKind | null }> = [];
  rows.forEach((row, i) => {
    const lo = limitM(row?.lo), hi = limitM(row?.hi);
    const kind = sheetKindOf(row);
    if (kind && lo != null && lo > 0 && Array.isArray(row.r) && row.r.length) { sheetRows.push({ i, row, floorM: lo, kind }); return; }
    if (row && row.c === "E" && isOverlyingCeiling(row) && lo === 0 && Array.isArray(row.r) && row.r.length) { sheetRows.push({ i, row, floorM: 0, kind: null }); return; }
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
    columns.push({ i: k.i, cls: k.row.c, floorM: k.floorM, ceilM: k.ceilM, rings });
  }
  // sheets: their own corner budget, so 3,300 transition areas never thin a B/C/D wall
  const rawSheet = sheetUse.reduce((n, k) => n + k.row.r.reduce((m, ring) => m + Math.min(MAX_SHEET_RING_CORNERS, Math.max(0, ring.length - 1)), 0), 0);
  const sheetsThinned = rawSheet > MAX_SHEET_CORNERS;
  const sScale = sheetsThinned ? MAX_SHEET_CORNERS / rawSheet : 1;
  let sheetCorners = 0, sheets = 0, openSurface = 0;
  const grounds = groundsOf(sheetUse.map((k) => k.row));
  for (const k of sheetUse) {
    const rings = k.row.r
      .map((ring) => thinRing(ring, Math.max(8, Math.floor(Math.min(MAX_SHEET_RING_CORNERS, ring.length - 1) * sScale))))
      .filter((ring) => ring.length >= 4);
    if (!rings.length) { skipped++; continue; }
    for (const ring of rings) sheetCorners += ring.length - 1;
    byClass.E++;
    const at = { i: k.i, cls: "E" as const, floorM: k.floorM, ceilM: k.floorM + SHEET_BAND_M, rings, open: true };
    if (k.kind) { sheets++; columns.push({ ...at, thinM: k.floorM, sheet: k.kind }); }
    else { openSurface++; columns.push({ ...at, thinM: groundAt(grounds, rings[0]) }); }
  }
  return { columns, skipped, capped, corners, thinnedForBudget, byClass, openSurface, sheets, sheetCorners, sheetsThinned };
}

interface GroundUnder { box: [number, number, number, number]; g: number }
/** The ground the builder read, by area: a transition area nearly always lies round the airport a surface area belongs to. */
function groundsOf(rows: readonly CaRow[]): GroundUnder[] {
  return rows.flatMap((r) => (typeof r.lo.g === "number" && Number.isFinite(r.lo.g) ? [{ box: boxOf(r.r[0]), g: r.lo.g }] : []));
}
function boxOf(ring: ReadonlyArray<ReadonlyArray<number>>): [number, number, number, number] {
  const b: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of ring) { if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; }
  return b;
}
/** Where a surface area with no ceiling begins to thin out: the ground of the smallest area round it, or the sea. Only how the gas
 *  fades hangs on it, never an edge: the area starts at the surface, wherever that is. */
function groundAt(grounds: readonly GroundUnder[], ring: ReadonlyArray<ReadonlyArray<number>>): number {
  const b = boxOf(ring), x = (b[0] + b[2]) / 2, y = (b[1] + b[3]) / 2;
  let g = 0, size = Infinity;
  for (const u of grounds) {
    if (x < u.box[0] || x > u.box[2] || y < u.box[1] || y > u.box[3]) continue;
    const s = (u.box[2] - u.box[0]) * (u.box[3] - u.box[1]);
    if (s < size) { size = s; g = u.g; }
  }
  return Math.max(0, g);
}

/** the gas' kinds: the four classes, then the transition areas' three floor kinds. dense: what a km of it counts for. Class B, C and D
 *  count alike, so a darker place is a deeper one; a transition area is fainter, and one from 1,200 ft or a height above the sea fainter
 *  still, as those lie over whole states and must not veil the rest */
const SHEET_DENSE: Readonly<Record<SheetKind, number>> = { "700": 0.8, "1200": 0.16, msl: 0.16 };
export const GAS_KINDS: readonly GasKind[] = [
  ...AIRSPACE_CLASS_ORDER.map((c) => ({ color: AIRSPACE_CLASS_COLOR[c], dense: c === "E" ? 1.4 : 1, line: 1 })),
  ...SHEET_KIND_ORDER.map((k) => ({ color: SHEET_COLOR[k], dense: SHEET_DENSE[k], line: 0.7 })),
];
/** columns -> what the gas renderer draws: the published limits, exactly */
export function gasShelvesOf(columns: readonly CaColumn[]): GasShelf[] {
  return columns.map((c) => ({
    kind: c.sheet ? AIRSPACE_CLASS_ORDER.length + SHEET_KIND_ORDER.indexOf(c.sheet) : AIRSPACE_CLASS_ORDER.indexOf(c.cls),
    floorM: c.floorM, ceilM: c.open ? null : c.ceilM, thinM: c.thinM, faint: !!c.sheet, rings: c.rings,
  }));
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
      for (let i = 0; i + 1 < ring.length; i++) {
        const p = project(ring[i][0], ring[i][1], c.ceilM);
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
    { id: CLASS_AIRSPACE_LINE_SOLID, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, filter: ["in", ["get", "c"], ["literal", ["B", "C"]]],
      layout: { "line-join": "round" }, paint: { "line-color": color, "line-width": width, "line-opacity": opacity } },
    { id: CLASS_AIRSPACE_LINE_DASHED, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, filter: ["in", ["get", "c"], ["literal", [...AIRSPACE_CLASS_DASHED]]],
      layout: { "line-join": "round" }, paint: { "line-color": color, "line-width": width, "line-opacity": opacity, "line-dasharray": [3, 2] } },
    // transition areas: thin and faint (the sheet at the floor carries the height), coloured by floor kind
    { id: CLASS_AIRSPACE_LINE_TRANSITION, type: "line", source: CLASS_AIRSPACE_SOURCE_ID, filter: ["==", ["get", "c"], "T"],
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
  } catch (e) {
    console.warn("[VT] class airspace outlines not removed (map torn down first?):", e);
  }
}

/** the registry band note (datacore/layers.json class_airspace.band.note; a test holds them equal) */
export const CLASS_AIRSPACE_HEIGHT_NOTE =
  "every US Class B, C and D shelf drawn as a filled, see-through volume from its published floor (the surface, or feet above sea level) to its published ceiling (feet above sea level); the highest B/C/D ceiling is 12,500 ft, the highest drawn anywhere 14,500 ft (a transition area at Port Heiden, Alaska, whose ceiling is published). Class E areas that start at the surface are outlined on it and filled from it: up to the ceiling where the FAA publishes one, otherwise thinning out upward with no top edge (most rise 'to the overlying airspace', which is not a height). Class E transition areas thin out the same way from their floor: 700 or 1,200 ft above the terrain model's median ground under the area, or a published floor in feet above sea level (the highest, 13,100 ft)";

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** Law V + honesty: the row's clause — what stands, from which FAA date, and what was left out and why. */
export function classAirspaceStatusNote(doc: CaDoc | null | undefined, r: CaColumnsResult): string {
  const s = doc?.summary ?? {};
  const parts = [`${plural(r.columns.length, "shelf", "shelves")} at their FAA limits${s.airports ? ` around ${plural(s.airports, "airport")}` : ""}`];
  if (r.openSurface) parts.push(`${plural(r.openSurface, "Class E surface area")} thinning out upward with no top (ceiling "to the overlying airspace" is not a height)`);
  if (r.sheets) parts.push(`${plural(r.sheets, "transition area")} thinning out above ${r.sheets === 1 ? "its" : "their"} floor (from the median ground under each; outlines shown from a regional view in, the fill only from close enough for that height to be seen)`);
  // B, C and D always (a 0 says the class is absent); E only when the file has any
  const eRows = r.byClass.E;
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
  if (r.thinnedForBudget) parts.push("shelf outlines simplified to stay inside the memory budget");
  if (r.sheetsThinned) parts.push("Class E areas without a ceiling simplified to stay inside the memory budget");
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
    ? `see-through from its floor (${u.meters(lo)} above sea level) up, thinning out with no top edge: the ceiling is the overlying airspace, which the FAA states as no height${r.lo.ref === "AGL" ? ". The floor is drawn level, from the median ground under the area" : ""}`
    : hi == null
    ? "its outline on the surface, see-through from there up and thinning out with no top edge: the FAA publishes no ceiling height for it, so none is drawn (a made-up height would read as a fact)"
    : `a see-through volume from ${lo === 0 ? "the surface" : u.meters(lo)} to ${u.meters(hi)}${r.r.length > 1 ? ", with the hole the FAA's outline leaves" : ""}${lo === 0 ? " (from sea level up; what lies under the ground is hidden where 3D terrain is on)" : ""}` });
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
