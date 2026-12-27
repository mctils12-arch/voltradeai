// FLIGHT RESTRICTIONS AT THEIR PUBLISHED LIMITS — the pure half (Map Master
// Prompt Part 19.5 step 5, "move the remaining layers onto their bands, one
// family at a time": the low-airspace family; open_questions.md mb2).
//
// What it draws: for every restriction on the FAA's own public list
// (tfr.faa.gov, server/faaTfrList.ts; row shape "faa"), one translucent column
// per area, standing on that area's published outline from the area's lower
// limit to its upper limit, as the FAA's detail file writes them. Tilt the
// globe and a stadium's 3,000 ft dome reads differently from a security zone
// that runs to FL180 or a block of airspace that starts at 15,000 ft.
//
// How a limit becomes a height, and nothing else:
//   FT ALT   feet above sea level            -> metres above sea level, exact
//   FL       a flight level (hundreds of ft  -> drawn at its standard-pressure
//            at standard pressure)              height (value x 100 ft); the
//                                               true height moves with the
//                                               day's pressure
//   0        the surface                     -> the drawn ground (0 m)
//   FT HEI   feet above the GROUND           -> the measured ground at the
//            (non-zero)                         area's centre + the limit, so
//                                               it shares the sea-level frame
//                                               every FT ALT limit and every
//                                               aircraft altitude is drawn in
//                                               (open_questions tc1). The
//                                               ground is the terrain model
//                                               the map's 3D relief already
//                                               streams (lib/elevation.ts:
//                                               AWS Terrain Tiles, terrarium,
//                                               SRTM/ETOPO-class), one point
//                                               per area; ground below sea
//                                               level counts as 0 (over water
//                                               the ground is the sea). Until
//                                               that tile is read the limit is
//                                               drawn above SEA LEVEL, lower
//                                               than the real one by the
//                                               ground's height — counted on
//                                               the row and said on the card,
//                                               never hidden.
// What it never draws: a height the FAA did not publish. An area with a
// missing limit, a limit pair whose ceiling is not above its floor, or a
// notice whose areas cannot be matched one-to-one with its outlines (the
// server sends one outline per area that has one; a notice where some area
// has none cannot be paired, so it stays flat) stays on the surface and is
// counted. Notice-feed rows (other countries, and US notices not yet on the
// list) carry only index flight levels, which can be wider than the text's
// limits; they stay flat and are counted.
//
// Sizes are world metres, built once per landed answer (Law I); the camera
// only transforms them.
//
// RAW, as published. No predictive claim; not for flight planning or any
// operational use.

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { M_PER_FT } from "../units.ts";
import { RESTRICTION_KIND_COLOR, type FaaLimit, type FlightRestriction, type RestrictionKind, type UnitWords } from "../air/flightRestrictions.ts";

export const TFR_COLUMN_LAYER_ID = "flight-restrictions-columns";
export const TFR_REGISTRY_ID = "flight_restrictions";

/** The registry band (datacore/layers.json flight_restrictions.band; a test holds them equal). */
export const TFR_BAND_FLOOR_M = 0;
export const TFR_BAND_CEIL_M = 18_288;

/** floats per vertex: mercator x, y, height (m), r, g, b, a — the shared volume layout */
export const TFR_COLUMN_STRIDE = 7;

/** a flight level is hundreds of feet at standard pressure */
const FL_TO_M = 100 * M_PER_FT;
const MAX_MERC_LAT = 85.0511;

/** Law IV: the most columns drawn (one per area). The FAA lists 50 to 70
 *  restrictions with one to five areas each (2026-12-22: 44 areas); above the cap the areas in force
 *  are kept first and the row says how many were left flat. */
export const maxFeatures = 500;
/** corners of one column's walls; a longer outline is thinned evenly for the
 *  walls only (the surface outline keeps every corner) */
export const MAX_WALL_CORNERS = 96;

/** per wall edge: the wall quad and the ceiling rim quad, plus a floor rim
 *  quad when the column does not start at the surface */
const VERTS_PER_EDGE = 4 * 3;
const INDICES_PER_EDGE = 6 * 3;

export function worstCaseBytes(n: number = maxFeatures): number {
  return n * MAX_WALL_CORNERS * (VERTS_PER_EDGE * TFR_COLUMN_STRIDE * 4 + INDICES_PER_EDGE * 4);
}
/** 500 columns x 96 corners: ~16.1 MB vertices + 3.5 MB indices worst case ->
 *  20 MB budget. The FAA's real list (2026-12-22: 29 outlined notices, 44
 *  areas) needs well under 1 MB. */
export const vramBudget = 20;

/** a tap inside a column's projected ceiling outline picks it */
export interface TfrColumn {
  rowId: string;
  notice: string;
  /** index of the area in the FAA file's order */
  area: number;
  areaName: string | null;
  kind: RestrictionKind;
  inForce: boolean;
  /** wall outline [lon, lat], closed, at most MAX_WALL_CORNERS + 1 points */
  ring: Array<[number, number]>;
  floorM: number;
  ceilM: number;
  /** the limit is measured above the ground and is drawn above sea level */
  floorAboveGround: boolean;
  ceilAboveGround: boolean;
  /** a flight level, drawn at its standard-pressure height */
  floorFl: boolean;
  ceilFl: boolean;
  /** the published ceiling is above the band's top and was drawn at the top */
  ceilClamped: boolean;
  /** the measured ground (m above sea level, 0 if below) added to this
   *  column's above-ground limits; null = it has none, or the ground is not
   *  read yet (its above-ground limits are then drawn from sea level) */
  groundM: number | null;
}

/** Ground height (m above sea level) at a point, or null while it is not read. */
export type GroundLookup = (lon: number, lat: number) => number | null;

/** where the ground under an above-ground limit comes from (card + registry wording) */
export const TFR_GROUND_SOURCE = "the terrain model the map's 3D relief uses (AWS Terrain Tiles, SRTM/ETOPO-class), read at the area's centre";

export interface TfrColumnsResult {
  columns: TfrColumn[];
  /** FAA-list areas left flat: a limit missing or the pair not a column */
  flatAreas: number;
  /** FAA-list notices whose areas could not be paired with their outlines */
  unpairedRows: number;
  /** notice-feed rows: index levels only, drawn flat */
  feedRows: number;
  /** columns with a limit above the ground, drawn above sea level (ground not read) */
  aboveGround: number;
  /** columns with a limit above the ground, drawn on the measured ground */
  onGround: number;
  /** a ground lookup was given (the row then says the ground is not read yet) */
  groundAsked: boolean;
  /** [lon, lat] centres of FAA-list areas with an above-ground limit whose
   *  ground is not read yet — what the layer asks the terrain model for (an
   *  above-ground CEILING over a sea-level floor may only become a column
   *  once its ground is known, so this counts areas, not just columns) */
  groundNeeded: Array<[number, number]>;
  /** columns over maxFeatures, left flat */
  capped: number;
}

/** One FAA-file limit -> a drawn height. null = not published or not a height. */
export function limitHeight(l: FaaLimit | null): { m: number; aboveGround: boolean; fl: boolean } | null {
  if (!l || !Number.isFinite(l.value) || l.value < 0) return null;
  if (l.value === 0) return { m: 0, aboveGround: false, fl: false };
  if (l.uom === "FL") return { m: l.value * FL_TO_M, aboveGround: false, fl: true };
  if (l.uom !== "FT") return null;
  if (l.ref === "HEI") return { m: l.value * M_PER_FT, aboveGround: true, fl: false };
  if (l.ref === "ALT" || l.ref === "STD") return { m: l.value * M_PER_FT, aboveGround: false, fl: false };
  // the file gave feet with no reference: not drawn as a height
  return null;
}

/** Evenly thin a closed ring to at most `max` corners (+ the closing point). */
export function thinRing(ring: ReadonlyArray<readonly [number, number]>, max = MAX_WALL_CORNERS): Array<[number, number]> {
  const pts = ring.map((p) => [p[0], p[1]] as [number, number]);
  const closed = pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1];
  const open = closed ? pts.slice(0, -1) : pts;
  let kept = open;
  if (open.length > max) {
    const step = open.length / max;
    kept = Array.from({ length: max }, (_, i) => open[Math.floor(i * step)]);
  }
  return kept.length ? [...kept, kept[0]] : [];
}

/** The vertex mean of a closed outline: the one point per area the ground is read at. */
export function areaCentre(ring: ReadonlyArray<readonly [number, number]>): [number, number] | null {
  const closed = ring.length > 1 && ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1];
  const n = closed ? ring.length - 1 : ring.length;
  if (n < 1) return null;
  let lon = 0, lat = 0;
  for (let i = 0; i < n; i++) { lon += ring[i][0]; lat += ring[i][1]; }
  lon /= n; lat /= n;
  return Number.isFinite(lon) && Number.isFinite(lat) ? [lon, lat] : null;
}

/** The rows the layer drew -> columns at the FAA's published limits. Pure.
 *  `ground` (optional) gives the measured ground at an area's centre; an
 *  above-ground limit is drawn on it when it answers, from sea level when it
 *  does not (or when no lookup is given). */
export function columnsOf(rows: readonly FlightRestriction[], ground?: GroundLookup): TfrColumnsResult {
  const all: TfrColumn[] = [];
  const groundNeeded: Array<[number, number]> = [];
  let flatAreas = 0, unpairedRows = 0, feedRows = 0;
  for (const r of rows) {
    if (r.shape !== "faa" || !r.faa) { feedRows++; continue; }
    const areas = r.faa.areas;
    if (areas.length !== r.rings.length) { unpairedRows++; continue; }
    areas.forEach((a, i) => {
      const lo = limitHeight(a.lower), hi = limitHeight(a.upper);
      const ring = r.rings[i];
      if (!lo || !hi || !ring || ring.length < 4) { flatAreas++; return; }
      let groundM: number | null = null;
      if (lo.aboveGround || hi.aboveGround) {
        const c = areaCentre(ring);
        const g = c && ground ? ground(c[0], c[1]) : null;
        if (g != null && Number.isFinite(g)) {
          groundM = Math.max(0, g);
          if (lo.aboveGround) lo.m += groundM;
          if (hi.aboveGround) hi.m += groundM;
        } else if (c) groundNeeded.push(c);
      }
      const ceilClamped = hi.m > TFR_BAND_CEIL_M;
      const ceilM = Math.min(TFR_BAND_CEIL_M, hi.m);
      if (!(ceilM > lo.m)) { flatAreas++; return; }
      all.push({
        rowId: r.id, notice: r.notice, area: i, areaName: a.name, kind: r.kind, inForce: r.inForce,
        ring: thinRing(ring), floorM: lo.m, ceilM,
        floorAboveGround: lo.aboveGround, ceilAboveGround: hi.aboveGround, floorFl: lo.fl, ceilFl: hi.fl, ceilClamped, groundM,
      });
    });
  }
  let columns = all, capped = 0;
  if (all.length > maxFeatures) {
    columns = [...all].sort((a, b) => Number(b.inForce) - Number(a.inForce)).slice(0, maxFeatures);
    capped = all.length - maxFeatures;
  }
  const ag = columns.filter((c) => c.floorAboveGround || c.ceilAboveGround);
  const onGround = ag.filter((c) => c.groundM != null).length;
  return { columns, flatAreas, unpairedRows, feedRows, aboveGround: ag.length - onGround, onGround, groundAsked: !!ground, groundNeeded, capped };
}

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** the rim's height: a band at the ceiling (and a raised floor) that reads as an edge */
export function rimHeightM(c: Pick<TfrColumn, "floorM" | "ceilM">): number {
  return Math.min(Math.max(60, (c.ceilM - c.floorM) * 0.04), (c.ceilM - c.floorM) / 3);
}

export interface ColumnGeometry { verts: Float32Array; indices: Uint32Array }

/**
 * World-space geometry, built ONCE per landed answer (Law I). Per column, per
 * outline edge: a wall quad from the floor to the ceiling, faint at the floor
 * and stronger at the ceiling; a rim band at the ceiling; and, when the
 * column starts above the surface, a rim band at its floor (a raised floor is
 * the fact worth seeing). Coloured by the kind, the flat layer's legend
 * colours; a restriction not yet in force is drawn at half strength, as on
 * the surface.
 */
export function buildColumnGeometry(columns: readonly TfrColumn[]): ColumnGeometry {
  let edges = 0;
  for (const c of columns) edges += Math.max(0, c.ring.length - 1);
  const verts = new Float32Array(edges * VERTS_PER_EDGE * TFR_COLUMN_STRIDE);
  const indices = new Uint32Array(edges * INDICES_PER_EDGE);
  let v = 0, ix = 0;
  const put = (lon: number, lat: number, alt: number, rgb: readonly number[], a: number) => {
    const m = lonLatToMercator(lon, Math.max(-MAX_MERC_LAT, Math.min(MAX_MERC_LAT, lat)));
    const o = v * TFR_COLUMN_STRIDE;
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
    const rgb = hexRgb(RESTRICTION_KIND_COLOR[c.kind]);
    const k = c.inForce ? 1 : 0.5;
    const rim = rimHeightM(c);
    for (let e = 0; e + 1 < c.ring.length; e++) {
      const p = c.ring[e], q = c.ring[e + 1];
      quad(p, q, c.floorM, c.ceilM, rgb, 0.06 * k, 0.26 * k);
      quad(p, q, c.ceilM - rim, c.ceilM, rgb, 0.7 * k, 0.7 * k);
      if (c.floorM > 0) quad(p, q, c.floorM, c.floorM + rim, rgb, 0.55 * k, 0.55 * k);
    }
  }
  return { verts: verts.subarray(0, v * TFR_COLUMN_STRIDE), indices: indices.subarray(0, ix) };
}

type Project = (lon: number, lat: number, altM: number) => { x: number; y: number } | null;

function inside(px: number, py: number, poly: ReadonlyArray<{ x: number; y: number }>): boolean {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a.y > py) !== (b.y > py) && px < ((b.x - a.x) * (py - a.y)) / (b.y - a.y) + a.x) hit = !hit;
  }
  return hit;
}

function area2(poly: ReadonlyArray<{ x: number; y: number }>): number {
  let s = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) s += (poly[j].x + poly[i].x) * (poly[j].y - poly[i].y);
  return Math.abs(s);
}

/** The column whose CEILING outline, as the last frame projected it, holds the
 *  tap; several -> the smallest on screen (the most specific area). -1 = none.
 *  A ceiling with any corner behind the camera is not pickable. */
export function pickColumn(columns: readonly TfrColumn[], project: Project, px: number, py: number): number {
  let best = -1, bestA = Infinity;
  for (let k = 0; k < columns.length; k++) {
    const c = columns[k];
    const poly: Array<{ x: number; y: number }> = [];
    let ok = true;
    for (let i = 0; i + 1 < c.ring.length; i++) {
      const p = project(c.ring[i][0], c.ring[i][1], c.ceilM);
      if (!p) { ok = false; break; }
      poly.push(p);
    }
    if (!ok || poly.length < 3 || !inside(px, py, poly)) continue;
    const a = area2(poly);
    if (a < bestA) { best = k; bestA = a; }
  }
  return best;
}

/** the registry band note (datacore/layers.json flight_restrictions.band.note; a test holds them equal) */
export const TFR_HEIGHT_NOTE =
  "FAA-list areas drawn as columns from each area's published floor to its ceiling (a limit above the ground is drawn on the terrain model's ground at the area's centre, from sea level until that ground is read); notice-feed rows stay flat";

/** Law V + honesty: the row's height clause — what stands at its limits and what stays flat, never a silent drop. */
export function columnStatusNote(r: TfrColumnsResult): string {
  const parts = [`${r.columns.length} area${r.columns.length === 1 ? "" : "s"} at their FAA limits`];
  if (r.onGround > 0) parts.push(`${r.onGround} with an above-ground limit on the measured ground`);
  if (r.aboveGround > 0) parts.push(`${r.aboveGround} with an above-ground limit drawn from sea level${r.groundAsked ? " (ground not read yet)" : ""}`);
  const flat = r.flatAreas + r.capped;
  if (flat > 0) parts.push(`${flat} area${flat === 1 ? "" : "s"} flat (limits not drawable)`);
  if (r.unpairedRows > 0) parts.push(`${r.unpairedRows} notice${r.unpairedRows === 1 ? "" : "s"} flat (areas and outlines not paired)`);
  if (r.feedRows > 0) parts.push(`${r.feedRows} feed notice${r.feedRows === 1 ? "" : "s"} flat (index levels only)`);
  return parts.join(" · ");
}

/** The card's "Drawn in 3D" fact for one restriction: what its columns are,
 *  or why it is flat. Heights go through the unit formatter. */
export function columnFact(row: FlightRestriction, cols: readonly TfrColumn[], u: Pick<UnitWords, "meters">): { label: string; value: string } {
  const mine = cols.filter((c) => c.rowId === row.id);
  if (row.shape !== "faa") {
    return { label: "Drawn in 3D", value: "flat on the surface: a notice-feed row carries only its index levels, which can be wider than its text's limits" };
  }
  if (!mine.length) {
    return { label: "Drawn in 3D", value: "flat on the surface: the FAA's file gives no limit pair that can be drawn as a column for its outlines" };
  }
  const h = (m: number, ag: boolean, fl: boolean, g: number | null) => (m === 0 ? "the surface"
    : ag && g != null ? `${u.meters(m)} (${u.meters(m - g)} above a measured ground of ${u.meters(g)})`
    : `${u.meters(m)}${ag ? " (above the ground, drawn above sea level)" : fl ? " (flight level, at standard pressure)" : ""}`);
  const one = (c: TfrColumn) => `${h(c.floorM, c.floorAboveGround, c.floorFl, c.groundM)} to ${h(c.ceilM, c.ceilAboveGround, c.ceilFl, c.groundM)}${c.ceilClamped ? " (ceiling above the band's top, drawn at the top)" : ""}`;
  const body = mine.length === 1
    ? `a column from ${one(mine[0])}`
    : `${mine.length} columns: ${mine.map((c) => `${c.areaName ?? `area ${c.area + 1}`} ${one(c)}`).join("; ")}`;
  const hasAg = (c: TfrColumn) => c.floorAboveGround || c.ceilAboveGround;
  const placed = mine.some((c) => hasAg(c) && c.groundM != null);
  const ag = mine.some((c) => hasAg(c) && c.groundM == null)
    ? ". A limit above the ground is drawn above sea level: where the ground is high, the real limit is higher than drawn by the ground's height"
    : "";
  const onGround = placed
    ? `. A limit above the ground stands on the ground measured by ${TFR_GROUND_SOURCE}; across a large area the real ground varies`
    : "";
  return { label: "Drawn in 3D", value: body + ag + onGround };
}
