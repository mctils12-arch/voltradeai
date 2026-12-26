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
// What it never draws: a height the FAA did not publish (including the
// "overlying airspace" ceiling), an exclusion area as airspace (the builder
// leaves them out and counts them), or Class E whose floor is above the GROUND
// (E5 700/1,200 ft transition areas: a later slice, it needs a ground read per
// shelf).
//
// Sizes are world metres, built once per landed file (Law I); the camera only
// transforms them.
//
// RAW, as published. No predictive claim. NOT FOR NAVIGATION: the file is a
// snapshot of one chart cycle and part-time airspace is drawn whether or not
// it is active.

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { M_PER_FT } from "../units.ts";

export const CLASS_AIRSPACE_LAYER_ID = "class-airspace-columns";
export const CLASS_AIRSPACE_REGISTRY_ID = "class_airspace";
export const CLASS_AIRSPACE_URL = "/airspace/class_airspace.json";
export const CLASS_AIRSPACE_SOURCE_ID = "class-airspace";
/** surface outlines: Class B and C solid, Class D dashed (the FAA chart convention) */
export const CLASS_AIRSPACE_LINE_SOLID = "class-airspace-line-bc";
export const CLASS_AIRSPACE_LINE_DASHED = "class-airspace-line-d";
export const CLASS_AIRSPACE_LINE_LAYERS = [CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_LINE_DASHED] as const;

/** The registry band (datacore/layers.json class_airspace.band; a test holds them equal):
 *  the highest published ceiling on the first build is 12,500 ft (3,810 m); the highest
 *  published Class E ceiling is 7,500 ft, under it. */
export const CLASS_AIRSPACE_BAND_FLOOR_M = 0;
export const CLASS_AIRSPACE_BAND_CEIL_M = 3810;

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
};

/** Law IV: the most shelves drawn (equals the builder's MAX_FEATURES; test_class_airspace_build.py holds them equal). */
export const maxFeatures = 3000;
/** corners of one ring's walls; a longer ring is thinned evenly for the walls only */
export const MAX_WALL_CORNERS = 96;
/** all walls together: above this every ring is thinned in proportion (the row says so) */
export const MAX_TOTAL_CORNERS = 60_000;
/** per wall edge: the wall quad and the ceiling rim quad, plus a floor rim quad when the floor is raised */
const VERTS_PER_EDGE = 4 * 3;
const INDICES_PER_EDGE = 6 * 3;
export function worstCaseBytes(corners: number = MAX_TOTAL_CORNERS): number {
  return corners * (VERTS_PER_EDGE * CLASS_AIRSPACE_STRIDE * 4 + INDICES_PER_EDGE * 4);
}
/** 60,000 wall corners: ~20.2 MB vertices + 4.3 MB indices worst case -> 25 MB budget.
 *  The FAA's file (2026-12-23: 1,281 shelves, 41,157 corners) needs ~16.8 MB. */
export const vramBudget = 25;

/** ref OVL (Class E ceilings only) = "to the overlying airspace": the FAA states no height */
export interface CaLimit { ref: "SFC" | "MSL" | "OVL"; ft?: number; ani?: boolean; tni?: boolean }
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

/** The file's rows -> columns at the FAA's published limits. Pure. */
export function columnsOf(doc: CaDoc | null | undefined): CaColumnsResult {
  const rows = doc?.rows ?? [];
  const byClass: Record<AirspaceClass, number> = { B: 0, C: 0, D: 0, E: 0 };
  let skipped = 0, outlinedOnly = 0;
  const kept: Array<{ i: number; row: CaRow; floorM: number; ceilM: number }> = [];
  rows.forEach((row, i) => {
    const lo = limitM(row?.lo), hi = limitM(row?.hi);
    if (row && row.c === "E" && isOverlyingCeiling(row) && lo != null && Array.isArray(row.r) && row.r.length) { outlinedOnly++; return; }
    if (!row || !AIRSPACE_CLASS_ORDER.includes(row.c) || lo == null || hi == null || !(hi > lo) || !Array.isArray(row.r) || !row.r.length) { skipped++; return; }
    kept.push({ i, row, floorM: lo, ceilM: hi });
  });
  const capped = Math.max(0, kept.length - maxFeatures);
  const use = capped ? kept.slice(0, maxFeatures) : kept;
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
  return { columns, skipped, capped, corners, thinnedForBudget, byClass, outlinedOnly };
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
  let edges = 0;
  for (const c of columns) for (const ring of c.rings) edges += Math.max(0, ring.length - 1);
  const verts = new Float32Array(edges * VERTS_PER_EDGE * CLASS_AIRSPACE_STRIDE);
  const indices = new Uint32Array(edges * INDICES_PER_EDGE);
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
    const rgb = hexRgb(AIRSPACE_CLASS_COLOR[c.cls]);
    const rim = rimHeightM(c);
    for (const ring of c.rings) {
      for (let e = 0; e + 1 < ring.length; e++) {
        const p = ring[e], q = ring[e + 1];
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

/** GeoJSON for the surface outlines: one Polygon per shelf (holes kept), properties = row index and class only. */
export function outlineFeatures(doc: CaDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const features: unknown[] = [];
  (doc?.rows ?? []).forEach((r, i) => {
    if (!r || !AIRSPACE_CLASS_ORDER.includes(r.c) || !Array.isArray(r.r) || !r.r.length || features.length >= maxFeatures) return;
    features.push({ type: "Feature", properties: { i, c: r.c }, geometry: { type: "Polygon", coordinates: r.r } });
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
  "every US Class B, C and D shelf drawn as a column from its published floor (the surface, or feet above sea level) to its published ceiling (feet above sea level); the highest ceiling is 12,500 ft. Class E areas that start at the surface are outlined on it, with a column only where the FAA publishes a ceiling height (most rise 'to the overlying airspace', which is not a height)";

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** Law V + honesty: the row's clause — what stands, from which FAA date, and what was left out and why. */
export function classAirspaceStatusNote(doc: CaDoc | null | undefined, r: CaColumnsResult): string {
  const s = doc?.summary ?? {};
  const parts = [`${plural(r.columns.length, "shelf", "shelves")} at their FAA limits${s.airports ? ` around ${plural(s.airports, "airport")}` : ""}`];
  if (r.outlinedOnly) parts.push(`${plural(r.outlinedOnly, "Class E surface area")} outlined, no column (ceiling "to the overlying airspace" is not a height)`);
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
  const flat = r.skipped + r.capped;
  if (flat) out.push(`${plural(flat, "shelf", "shelves")} not drawable`);
  if (out.length) parts.push(out.join(", "));
  if (r.thinnedForBudget) parts.push("walls simplified to stay inside the memory budget");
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
  facts.push({ label: "Class", value: AIRSPACE_CLASS_LABEL[r.c] + (r.et && CLASS_E_TYPE_LABEL[r.et] ? ` · ${CLASS_E_TYPE_LABEL[r.et]}` : "") + (r.mil ? " · military airport" : "") });
  if (sector) facts.push({ label: "Shelf", value: sector });
  facts.push({ label: "Floor", value: limitWords(r.lo, u, "floor") });
  facts.push({ label: "Ceiling", value: limitWords(r.hi, u, "ceiling") });
  facts.push({ label: "Hours", value: hoursWords(r) });
  const ids = [r.id, r.icao && r.icao !== r.id ? r.icao : null].filter(Boolean).join(" / ");
  if (ids) facts.push({ label: "Airport", value: ids + (place ? ` · ${place}` : "") });
  facts.push({ label: "Drawn in 3D", value: hi == null
    ? "its outline on the surface only: the FAA publishes no ceiling height for it, so no column is raised (a made-up height would read as a fact)"
    : `a column from ${lo === 0 ? "the surface" : u.meters(lo)} to ${u.meters(hi)}${r.r.length > 1 ? ", with the hole the FAA's outline leaves" : ""}${lo === 0 ? " (the surface is drawn at sea level, as every column on this map)" : ""}` });
  facts.push({ label: "Source", value: `FAA Aeronautical Information Services, Class Airspace (US government work); data of ${date}${r.oid != null ? `; feature ${r.oid}` : ""}` });
  return {
    title: sector ? `${name} — ${sector}` : name,
    subtitle: `Class ${r.c} airspace${place ? ` · ${place}` : ""}`,
    body: `RAW: a shelf of US controlled airspace exactly as the FAA's Class Airspace file publishes it for the chart cycle of ${date}. NOT FOR NAVIGATION: airspace changes every 56 days and part-time airspace is drawn whether or not it is active; use current FAA charts and notices.`,
    stats: [
      { label: "Floor", value: lo === 0 ? "surface" : u.meters(lo) },
      { label: "Ceiling", value: hi == null ? "overlying airspace" : u.meters(hi) },
      { label: "Class", value: r.c },
    ],
    facts,
    sourceTag: "FAA AIS",
    sourceUrl: "https://adds-faa.opendata.arcgis.com/",
  };
}
