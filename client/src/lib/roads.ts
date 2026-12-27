// Major roads layer: line weight by class and lanes, one-way arrows, route
// labels, the click card, and the ROAD SEGMENT LOOKUP the cameras layer uses
// (RAW reference geography; no predictive claim).
//
// Data: client/public/tiles/roads_us.pmtiles (source-layer "roads") and
// roads_us.meta.json, built by scripts/roads_build.py from FHWA's Highway
// Performance Monitoring System (HPMS): each state DOT's own inventory of its
// arterial network (public domain, US federal work). Vector tiles, zoom-gated:
// Interstates from z4, other freeways/expressways and principal arterials from
// z6, minor arterials from z9, a divided road's opposite carriageway from z10;
// deepest tile z11 (~4 m vertex grid), overzoomed beyond.
//
// HONESTY: every attribute is the state DOT's own field. A section with no
// reported lane count reads "not reported" and is drawn at its class's base
// width (never widened or narrowed by a guess). ONE-WAY: HPMS codes a road
// one-way (facility type 1) but does NOT publish which way traffic runs: the
// inventory (milepoint) direction is statewide-cardinal, and a state's one-way
// street may run against it (Ohio's manual codes "one-way following the
// non-cardinal direction" separately; HPMS keeps no such field). So no
// direction-of-travel arrow is drawn from this source: a one-way section gets a
// dashed centre stripe at close zoom and the card says the direction is not
// published. Arrows wait for a source that states the direction (OSM oneway=*
// is digitised in the travel direction; queued with the non-US build).
//
// ── ROAD SEGMENT LOOKUP (for the cameras layer and anything else) ─────────
//   RoadSegment             one drawn section: id, cls, ref, name, lanes,
//                           oneway, speed (mph as published), geometry
//   roadSegmentFromFeature  a tile feature (map.queryRenderedFeatures /
//                           querySourceFeatures) -> RoadSegment
//   loadedRoadSegments(map) every segment in the loaded tiles, pieces split
//                           by tile boundaries rejoined by id
//   snapToRoad(segs, lngLat, maxM)
//                           nearest segment within maxM metres + the snapped
//                           point and the distance (null when none)
//   segmentsAlongRoad(segs, seg)
//                           every loaded segment of the same signed route
//                           (ref) or, unsigned, the same HPMS route id
// The `id` is stable across rebuilds of the same HPMS data year:
// "<state>:<HPMS route_id>:<begin mp>-<end mp>:<HPMS facility type 1|2|6>".
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/roads.test.ts`.

import { fmtKm, fmtKmh, getUnits, KM_PER_MI, type UnitSystem } from "./units.ts";
import { tokenColor } from "./designTokens.ts";

/** map-paint dark (the same near-black the places labels use for their halo) and the pale line/label colour */
const MAP_DARK = "rgba(3,7,13,1)";
const MAP_PALE = "rgba(226,232,240,1)";

export type RoadClass = "interstate" | "freeway" | "principal" | "minor";
export const ROAD_CLASS_ORDER: readonly RoadClass[] = ["interstate", "freeway", "principal", "minor"];
export const ROAD_CLASS_LABEL: Readonly<Record<RoadClass, string>> = {
  interstate: "Interstate",
  freeway: "Other freeway / expressway",
  principal: "Principal arterial",
  minor: "Minor arterial",
};

/**
 * THE line-weight spec (owner item 5 hierarchy): one plain object the layer
 * reads, so the shared line-hierarchy module can register it as-is.
 *  - color: by class (amber for limited-access from the site token
 *    --accent-orange, pale for surface arterials, --text-secondary for minor)
 *  - width: class base width at each zoom stop x a lane factor
 *    (laneFactor = laneBase + laneStep * min(lanes, laneCap)); a section with no
 *    reported lanes uses factor 1 (the class base, no guess)
 *  - casing: a dark outline so the line reads over satellite imagery
 */
/** short words for the always-visible chip (the long label is in the facts) */
export const ROAD_CLASS_SHORT: Readonly<Record<RoadClass, string>> = {
  interstate: "Interstate", freeway: "Freeway", principal: "Arterial", minor: "Minor art.",
};

export const ROAD_LINE_SPEC = {
  family: "road",
  classes: {
    interstate: { color: tokenColor("--accent-orange"), rank: 1, minzoom: 4, widths: { 4: 1.1, 8: 2.2, 12: 4.2, 16: 9 } },
    freeway: { color: "#fcd38a", rank: 2, minzoom: 6, widths: { 4: 0.8, 8: 1.7, 12: 3.4, 16: 7.5 } },
    principal: { color: MAP_PALE, rank: 3, minzoom: 6, widths: { 4: 0.5, 8: 1.1, 12: 2.4, 16: 5.5 } },
    minor: { color: tokenColor("--text-secondary"), rank: 4, minzoom: 9, widths: { 4: 0.3, 8: 0.7, 12: 1.6, 16: 4 } },
  } as Record<RoadClass, { color: string; rank: number; minzoom: number; widths: Record<number, number> }>,
  lanes: { base: 0.55, step: 0.15, cap: 8 },
  casing: { color: MAP_DARK, extra: 1.4, opacity: 0.55 },
  opacity: 0.92,
} as const;

/** Width multiplier for a reported lane count; 1 when lanes are not reported. */
export function laneFactor(lanes: unknown): number {
  const n = Number(lanes);
  if (lanes == null || !Number.isFinite(n) || n <= 0) return 1;
  const { base, step, cap } = ROAD_LINE_SPEC.lanes;
  return base + step * Math.min(n, cap);
}

const ZOOM_STOPS = [4, 8, 12, 16] as const;

/** line-width expression: zoom stops (top-level interpolate, style-spec rule) of class base x lane factor. */
export function roadWidthExpression(extra = 0): unknown[] {
  const { base, step, cap } = ROAD_LINE_SPEC.lanes;
  const lf = ["case", ["all", ["has", "lanes"], [">", ["to-number", ["get", "lanes"], 0], 0]],
    ["+", base, ["*", step, ["min", ["to-number", ["get", "lanes"], 0], cap]]], 1];
  const at = (z: number) => ["+", extra, ["*", lf,
    ["match", ["get", "cls"], ...ROAD_CLASS_ORDER.flatMap((c) => [c, ROAD_LINE_SPEC.classes[c].widths[z]]), ROAD_LINE_SPEC.classes.minor.widths[z]]]];
  return ["interpolate", ["exponential", 1.5], ["zoom"], ...ZOOM_STOPS.flatMap((z) => [z, at(z)])];
}

export function roadColorExpression(): unknown[] {
  return ["match", ["get", "cls"], ...ROAD_CLASS_ORDER.flatMap((c) => [c, ROAD_LINE_SPEC.classes[c].color]), ROAD_LINE_SPEC.classes.minor.color];
}

export const ROAD_SOURCE_ID = "roads";
export const ROAD_SOURCE_LAYER = "roads";
export const ROAD_CASING_LAYER_ID = "roads-casing";
export const ROAD_LAYER_ID = "roads-line";
export const ROAD_ONEWAY_LAYER_ID = "roads-oneway";
export const ROAD_LABEL_LAYER_ID = "roads-label";
export const ROAD_LAYER_IDS = [ROAD_CASING_LAYER_ID, ROAD_LAYER_ID, ROAD_ONEWAY_LAYER_ID, ROAD_LABEL_LAYER_ID] as const;
export const ROAD_TILES = "roads_us.pmtiles";
export const ROAD_META = "roads_us.meta.json";
export const ROAD_ATTRIBUTION = "FHWA HPMS (state DOTs)";
/** One-way stripe from this zoom (close zoom only); labels from ROAD_LABEL_MINZOOM. */
export const ROAD_ONEWAY_MINZOOM = 12;
export const ROAD_LABEL_MINZOOM = 8;
/** the one-way stripe: dashed, dark, a third of the line's width */
export const ROAD_ONEWAY_DASH = [1.2, 1.6];
export const ROAD_ONEWAY_COLOR = MAP_DARK;

export function roadLayerDefs(): Record<string, unknown>[] {
  const base = { source: ROAD_SOURCE_ID, "source-layer": ROAD_SOURCE_LAYER };
  return [
    { id: ROAD_CASING_LAYER_ID, type: "line", ...base,
      layout: { "line-cap": "round", "line-join": "round" },
      paint: { "line-color": ROAD_LINE_SPEC.casing.color, "line-opacity": ROAD_LINE_SPEC.casing.opacity, "line-width": roadWidthExpression(ROAD_LINE_SPEC.casing.extra) } },
    { id: ROAD_LAYER_ID, type: "line", ...base,
      layout: { "line-cap": "round", "line-join": "round", "line-sort-key": ["match", ["get", "cls"], "interstate", 4, "freeway", 3, "principal", 2, 1] },
      paint: { "line-color": roadColorExpression(), "line-opacity": ROAD_LINE_SPEC.opacity, "line-width": roadWidthExpression() } },
    { id: ROAD_ONEWAY_LAYER_ID, type: "line", ...base, minzoom: ROAD_ONEWAY_MINZOOM,
      filter: ["==", ["get", "oneway"], 1],
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: { "line-color": ROAD_ONEWAY_COLOR, "line-opacity": 0.8, "line-dasharray": ROAD_ONEWAY_DASH,
        "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 12, 0.8, 16, 2.2] } },
    { id: ROAD_LABEL_LAYER_ID, type: "symbol", ...base, minzoom: ROAD_LABEL_MINZOOM,
      filter: ["any", ["has", "ref"], ["has", "name"]],
      layout: { "symbol-placement": "line", "symbol-spacing": 420, "text-field": ["coalesce", ["get", "ref"], ["get", "name"]],
        "text-font": ["Open Sans Semibold"], "text-size": ["interpolate", ["linear"], ["zoom"], 8, 10, 14, 12.5],
        "text-max-angle": 30, "text-allow-overlap": false, "text-padding": 4,
        "symbol-sort-key": ["match", ["get", "cls"], "interstate", 1, "freeway", 2, "principal", 3, 4] },
      paint: { "text-color": MAP_PALE, "text-halo-color": "rgba(3,7,13,0.95)", "text-halo-width": 1.3 } },
  ];
}

export interface RoadMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
/** Feature cap: the build's segment count is checked against this (roads_build.py asserts it). */
export const ROAD_MAX_FEATURES = 1_500_000;
export const maxFeatures = ROAD_MAX_FEATURES;
/** VRAM budget in MB: line buckets of the tiles in view (largest z12 tile a few hundred KB) + label glyphs;
 *  MapLibre's tile cache holds the tiles, so this is the share this layer adds on screen. */
export const vramBudget = 32;
let attached: RoadMap | null = null;
/** Teardown on toggle-off: removes this layer's style layers and source. Idempotent. */
export function dispose(): void {
  if (attached) removeRoadLayer(attached);
  attached = null;
}

/** `tileUrl` is the page's absolute URL for the file (datamap.tsx tilePath()). */
export function addRoadLayer(map: RoadMap, tileUrl: string): void {
  attached = map;
  if (!map.getSource(ROAD_SOURCE_ID)) {
    map.addSource(ROAD_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: ROAD_ATTRIBUTION });
  }
  for (const def of roadLayerDefs()) if (!map.getLayer(def.id as string)) map.addLayer(def);
}

export function removeRoadLayer(map: RoadMap): boolean {
  try {
    for (const id of [...ROAD_LAYER_IDS].reverse()) if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(ROAD_SOURCE_ID)) map.removeSource(ROAD_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── segment lookup ──────────────────────────────────────────────────────────
export type LngLat = [number, number];
export interface RoadSegment {
  id: string;
  cls: RoadClass;
  ref: string | null;
  name: string | null;
  /** through lanes as the state DOT reports them; null = not reported */
  lanes: number | null;
  oneway: boolean;
  /** "one-way" | "two-way" | "opposite carriageway" (HPMS facility type) */
  facility: string | null;
  /** posted speed limit in mph as published; null = not reported */
  speedMph: number | null;
  state: string | null;
  routeId: string | null;
  /** one or more line parts ([lng, lat] vertices) */
  geometry: LngLat[][];
}

type Props = Record<string, unknown>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const num = (v: unknown): number | null => { const n = Number(v); return v == null || v === "" || !Number.isFinite(n) ? null : n; };
function isClass(v: unknown): v is RoadClass { return typeof v === "string" && (ROAD_CLASS_ORDER as readonly string[]).includes(v); }

function linesOf(g: { type?: string; coordinates?: unknown } | null | undefined): LngLat[][] {
  if (!g || !Array.isArray(g.coordinates)) return [];
  if (g.type === "LineString") return [g.coordinates as LngLat[]];
  if (g.type === "MultiLineString") return g.coordinates as LngLat[][];
  return [];
}

export function roadSegmentFromFeature(f: { properties?: Props | null; geometry?: { type?: string; coordinates?: unknown } | null }): RoadSegment | null {
  const p = f.properties || {};
  const id = str(p.id);
  if (!id || !isClass(p.cls)) return null;
  const lanes = num(p.lanes);
  return {
    id, cls: p.cls, ref: str(p.ref), name: str(p.name),
    lanes: lanes != null && lanes > 0 ? lanes : null,
    oneway: Number(p.oneway) === 1,
    facility: str(p.fac), speedMph: num(p.spd), state: str(p.st) ?? parseRoadId(id)?.state ?? null, routeId: str(p.rid) ?? parseRoadId(id)?.routeId ?? null,
    geometry: linesOf(f.geometry),
  };
}

/** Segments in the loaded tiles; a section split by tile edges comes back as one segment with several parts. */
export function loadedRoadSegments(map: { getSource(id: string): unknown; querySourceFeatures(id: string, o: { sourceLayer: string }): Array<{ properties?: Props | null; geometry?: { type?: string; coordinates?: unknown } | null }> }): RoadSegment[] {
  if (!map.getSource(ROAD_SOURCE_ID)) return [];
  return mergeSegments(map.querySourceFeatures(ROAD_SOURCE_ID, { sourceLayer: ROAD_SOURCE_LAYER }).map(roadSegmentFromFeature));
}

export function mergeSegments(list: Array<RoadSegment | null>): RoadSegment[] {
  const by = new Map<string, RoadSegment>();
  for (const s of list) {
    if (!s) continue;
    const have = by.get(s.id);
    if (!have) { by.set(s.id, { ...s, geometry: [...s.geometry] }); continue; }
    have.geometry.push(...s.geometry);
  }
  return [...by.values()];
}

const M_PER_DEG = 111_320;
/** Nearest point on a polyline (local equirectangular metres; fine at camera-snap distances). */
export function nearestOnLine(pt: LngLat, line: LngLat[]): { point: LngLat; distM: number } | null {
  if (line.length === 0) return null;
  const kx = Math.cos((pt[1] * Math.PI) / 180) * M_PER_DEG, ky = M_PER_DEG;
  let best: { point: LngLat; distM: number } | null = null;
  const consider = (q: LngLat) => {
    const d = Math.hypot((q[0] - pt[0]) * kx, (q[1] - pt[1]) * ky);
    if (!best || d < best.distM) best = { point: q, distM: d };
  };
  if (line.length === 1) consider(line[0]);
  for (let i = 1; i < line.length; i++) {
    const a = line[i - 1], b = line[i];
    const ax = (a[0] - pt[0]) * kx, ay = (a[1] - pt[1]) * ky, bx = (b[0] - pt[0]) * kx, by = (b[1] - pt[1]) * ky;
    const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
    const t = L2 > 0 ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / L2)) : 0;
    consider([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
  }
  return best;
}

/** The nearest segment within `maxM` metres, the snapped point on it and the distance; null when none is that close. */
export function snapToRoad(segs: RoadSegment[], pt: LngLat, maxM = 60): { segment: RoadSegment; point: LngLat; distM: number } | null {
  let best: { segment: RoadSegment; point: LngLat; distM: number } | null = null;
  for (const s of segs) {
    for (const part of s.geometry) {
      const n = nearestOnLine(pt, part);
      if (n && n.distM <= maxM && (!best || n.distM < best.distM)) best = { segment: s, ...n };
    }
  }
  return best;
}

/** Every segment of the same road: the same signed route (ref) in the same state, else the same HPMS route id. */
export function segmentsAlongRoad(segs: RoadSegment[], seg: RoadSegment): RoadSegment[] {
  if (seg.ref) return segs.filter((s) => s.ref === seg.ref && s.state === seg.state);
  if (seg.routeId) return segs.filter((s) => s.routeId === seg.routeId && s.state === seg.state);
  return segs.filter((s) => s.id === seg.id);
}

// ── card ────────────────────────────────────────────────────────────────────
export const NOT_REPORTED = "not reported by the state DOT";

export interface RoadCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
  /** the always-visible chips: lanes first (the owner's question), then speed limit and class */
  stats: { label: string; value: string }[];
}

export function lanesWords(lanes: unknown, facility: unknown): string {
  const n = num(lanes);
  if (n != null && n > 0) {
    const dir = facility === "one-way" ? " (one direction)" : facility === "two-way" ? " (both directions)" : "";
    return `${n} through lane${n === 1 ? "" : "s"}${dir}`;
  }
  if (facility === "opposite carriageway") return "counted on the other carriageway's record (HPMS reports a divided road's lanes once)";
  return NOT_REPORTED;
}

/** The parts of a segment id ("<state>:<HPMS route_id>:<begin>-<end>:<facility 1|2|6>"); the route id may itself hold ":". */
export function parseRoadId(id: unknown): { state: string; routeId: string; mp: string; facility: string } | null {
  const parts = String(id ?? "").split(":");
  if (parts.length < 4) return null;
  const facility = parts[parts.length - 1], mp = parts[parts.length - 2], state = parts[0];
  const routeId = parts.slice(1, -2).join(":");
  if (!/^[A-Z]{2}$/.test(state) || !/^[126]$/.test(facility) || !routeId) return null;
  return { state, routeId, mp, facility };
}

/** `dataYearByState` = roads_us.meta.json data_year_by_state (the tiles do not repeat it per feature). */
export function roadDetail(p: Props, units: UnitSystem = getUnits(), dataYearByState: Record<string, number> = {}): RoadCard {
  const cls: RoadClass = isClass(p.cls) ? p.cls : "minor";
  const pid = parseRoadId(p.id);
  const st = str(p.st) ?? pid?.state ?? null, rid = str(p.rid) ?? pid?.routeId ?? null, mp = str(p.mp) ?? pid?.mp ?? null;
  const yr = str(p.yr) ?? (st && dataYearByState[st] ? String(dataYearByState[st]) : null);
  const ref = str(p.ref), name = str(p.name), fac = str(p.fac);
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Class", `${ROAD_CLASS_LABEL[cls]} (HPMS functional system)`);
  add("Route", ref || "not signed as a numbered route");
  add("Name", name || NOT_REPORTED);
  add("Lanes", lanesWords(p.lanes, fac));
  add("Direction", fac === "one-way" ? "One-way (dashed centre stripe). Which way traffic runs is not published in HPMS"
    : fac === "opposite carriageway" ? "One carriageway of a divided road"
    : fac === "two-way" ? "Two-way" : NOT_REPORTED);
  const spd = num(p.spd);
  add("Speed limit", spd != null ? `${fmtKmh(spd * KM_PER_MI, units)}${units === "metric" ? ` (posted ${spd} mph)` : ""}` : NOT_REPORTED);
  const lo = num(p.aadt_min), hi = num(p.aadt_max);
  add("Traffic (AADT)", lo != null && hi != null ? (lo === hi ? `${lo.toLocaleString("en-US")} vehicles/day` : `${lo.toLocaleString("en-US")}–${hi.toLocaleString("en-US")} vehicles/day along this stretch`) + " (state DOT estimate)" : NOT_REPORTED);
  add("Access control", str(p.acc) ? `${str(p.acc)} (HPMS)` : null);
  add("National Highway System", Number(p.nhs) === 1 ? "Yes" : null);
  add("State", st);
  add("HPMS route / milepoints", rid ? `${rid}, mp ${mp ?? "?"}` : null);
  add("Data year", yr ? `${yr} (HPMS submission)` : null);
  // "I-95" + "I-95 N" -> "I-95"; "SR 7" + "RI-7 N" -> both (the name says something the ref does not)
  const squash = (x: string) => x.toUpperCase().replace(/[^A-Z0-9]/g, "");
  const title = ref && name && !squash(name).startsWith(squash(ref)) ? `${ref} · ${name}` : ref || name || ROAD_CLASS_LABEL[cls];
  const subtitle = [ROAD_CLASS_LABEL[cls], num(p.lanes) ? `${num(p.lanes)} lanes` : null, fac === "one-way" ? "one-way" : null].filter(Boolean).join(" · ");
  const body = [
    "Source: FHWA Highway Performance Monitoring System, the state DOT's own inventory of its arterial roads (public domain). Lane count, speed limit and traffic are the state's reported values; a blank field is shown as not reported, never estimated.",
    "Geometry is the state's linear-referencing centreline; a divided road may be drawn as one line or as two carriageways, as the state submitted it.",
  ].join("\n\n");
  const lanesN = num(p.lanes);
  const stats = [
    { label: "LANES", value: lanesN != null && lanesN > 0 ? String(lanesN) : "not reported" },
    { label: "LIMIT", value: spd != null ? fmtKmh(spd * KM_PER_MI, units) : "not reported" },
    { label: "CLASS", value: ROAD_CLASS_SHORT[cls] },
  ];
  return { title, subtitle, body, facts, stats, sourceTag: "FHWA HPMS", sourceUrl: "https://www.fhwa.dot.gov/policyinformation/hpms.cfm" };
}

export interface RoadMeta {
  segments?: number; km?: number; states?: string[]; data_year_by_state?: Record<string, number>; lanes_reported_share?: number; built_at?: string;
}

/** Status line (Law V: data year shown). */
export function roadStatusNote(meta: RoadMeta | null, units: UnitSystem = getUnits()): string {
  const years = Object.values(meta?.data_year_by_state || {}).filter((y) => Number.isFinite(y));
  const yr = years.length ? (Math.min(...years) === Math.max(...years) ? `${Math.max(...years)}` : `${Math.min(...years)}–${Math.max(...years)}`) : "n/a";
  const n = meta?.states?.length ?? 0;
  const km = meta?.km ? `, ${fmtKm(meta.km, 0, units)}` : "";
  const share = meta?.lanes_reported_share != null ? `; lanes reported on ${Math.round(meta.lanes_reported_share * 100)}% of sections` : "";
  return `Major roads, ${n} US state${n === 1 ? "" : "s"}/territories${km} (FHWA HPMS, data year ${yr})${share}. Width = class × lanes; Interstates from z4, arterials from z6, minor arterials from z9; one-way stripe from z${ROAD_ONEWAY_MINZOOM} (direction of travel not published).`;
}

/** Legend rows from the same spec the map draws. */
export function roadLegendRows(): { cls: RoadClass; label: string; color: string; width: number }[] {
  return ROAD_CLASS_ORDER.map((c) => ({ cls: c, label: ROAD_CLASS_LABEL[c], color: ROAD_LINE_SPEC.classes[c].color, width: Math.max(1.5, ROAD_LINE_SPEC.classes[c].widths[12]) }));
}
