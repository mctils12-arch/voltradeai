// 3D FAA AIRSPACE — Class B, C and D as translucent volumes at their
// published floors and ceilings (Mike's work order 2026-12-16, item 7: "the
// upside-down wedding cake"). Data: client/public/airspace/class_bcd.json,
// baked by scripts/airspace_build.py from the FAA's ADDS Class_Airspace layer
// (the NASR class-airspace shapes the FAA's sectional charts print). RAW: the
// FAA's own shapes and limits, no predictive claim, not for navigation.
//
// HOW IT IS DRAWN (all MapLibre, no new renderer):
//   1. VOLUMES — ONE fill-extrusion layer, base = the shelf's floor, height =
//      its ceiling, translucent; colour = the FAA chart colour of the class
//      (B blue, C magenta, D blue; D is the dashed one on charts). One layer,
//      not one per class: MapLibre draws a translucent extrusion layer in two
//      full passes (depth, then colour), so three layers cost three times the
//      fill (measured 2026-12-16 in the harness, SwiftShader).
//   2. FOOTPRINT — the shelf outline on the ground (a line layer, so it drapes
//      on 3D terrain): solid for B and C, DASHED for D, as the charts draw it.
//   3. RIMS — the outline at the floor and at the ceiling, at altitude, drawn
//      by the shared ribbon renderer (lib/orbital/arcLayer.ts ArcLayer, the
//      same constant-pixel ribbons the orbit tracks use). A shelf whose floor
//      is the surface gets only its ceiling rim (its floor is the footprint).
//
// HEIGHTS — two datums, chosen by whether 3D terrain is on:
//   * terrain OFF (flat map or globe, ground drawn at sea level): metres MSL
//     (base_m/top_m); a surface floor is 0, i.e. the drawn ground.
//   * terrain ON: MapLibre lifts every extrusion by the terrain under the
//     shape's centroid (fill_extrusion vertex shader, TERRAIN3D: base/height
//     += get_elevation(a_centroid)), so an MSL height would be counted twice.
//     The volumes then use metres above the airport's FIELD ELEVATION
//     (base_ag_m/top_ag_m, FAA ADDS US_Airport): exact at the airport, off by
//     the local relief elsewhere (a shelf 20 NM out over a ridge reads high by
//     the ridge's height above the field). The rims follow the same reference:
//     field elevation x exaggeration + height above the field.
//   Terrain exaggeration lifts the ground, never the airspace heights.
//
// LAW I: nothing here runs on a map event. The layer is (re)built when the
// layer is toggled or the terrain setting changes (a user setting, not a
// camera event); MapLibre and the ribbon shader do the per-frame work.
// LAW IV: maxFeatures / vramBudget / dispose() below.
// Pure parts pinned by airspace3d.test.ts.

import type { ExpressionSpecification } from "maplibre-gl";
import { ArcLayer, type Arc } from "./orbital/arcLayer.js";
import { fmtMeters, getUnits, type UnitSystem } from "./units.js";

export type AirspaceClass = "B" | "C" | "D";
export const AIRSPACE_CLASSES: readonly AirspaceClass[] = ["B", "C", "D"];

export interface AirspaceProps {
  oid: number | null;
  cls: AirspaceClass;
  name: string;
  sector: string | null;
  ident: string | null;
  icao: string | null;
  city: string | null;
  state: string | null;
  floor_ft: number;
  ceil_ft: number;
  floor_sfc: boolean;
  floor_basis: string;
  ceil_basis: string;
  ground_ft: number | null;
  lo_raw: string;
  hi_raw: string;
  hours: string | null;
  hours_rmk: string | null;
  base_m: number;
  top_m: number;
  base_ag_m: number;
  top_ag_m: number;
}

export interface AirspaceMeta {
  source?: string;
  source_url?: string;
  data_last_edit?: string | null;
  chart_cycle?: string | null;
  next_chart_cycle?: string | null;
  airac?: string | null;
  airac_effective?: string | null;
  fetched_at?: string | null;
  counts?: Partial<Record<AirspaceClass, number>>;
  left_out?: Record<string, number>;
  airports_with_elevation?: number;
  airports_referenced?: number;
}

export interface AirspaceDoc {
  type: "FeatureCollection";
  meta: AirspaceMeta;
  features: Array<{ type: "Feature"; properties: AirspaceProps; geometry: { type: "Polygon" | "MultiPolygon"; coordinates: number[][][] | number[][][][] } }>;
}

// ── look ──────────────────────────────────────────────────────────────────────
/** FAA chart convention: Class B solid blue, Class C solid magenta, Class D
 *  dashed blue (lighter here so B and D read apart in a translucent volume). */
export const AIRSPACE_CLASS_COLOR: Record<AirspaceClass, string> = { B: "#3b82f6", C: "#d946ef", D: "#7cb4ff" };
export const AIRSPACE_CLASS_LABEL: Record<AirspaceClass, string> = {
  B: "Class B (solid blue on FAA charts)",
  C: "Class C (solid magenta on FAA charts)",
  D: "Class D (dashed blue on FAA charts)",
};
/** layer-wide extrusion opacity (MapLibre's fill-extrusion-opacity is not data-driven) */
export const AIRSPACE_VOLUME_OPACITY = 0.2;
export const AIRSPACE_ICON = "vt-airspace";

export const AIRSPACE_SOURCE_ID = "faa-airspace-bcd";
export const AIRSPACE_VOLUME_LAYER = "faa-airspace-vol";
export const AIRSPACE_FOOT_LAYER = "faa-airspace-foot";
export const AIRSPACE_FOOT_D_LAYER = "faa-airspace-foot-d";
export const AIRSPACE_RIM_LAYER = "faa-airspace-rims";
/** below this zoom only the footprints draw (a 3D shelf is a few pixels wide) */
export const AIRSPACE_VOLUME_MINZOOM = 6;
export const AIRSPACE_FOOT_MINZOOM = 4;
/** rims: Douglas-Peucker tolerance in degrees (~300 m, about a pixel at z9). The ribbons are projected for
 *  every vertex every frame (no tiling), so their count is the cost: measured 2026-12-16 at 0.002 deg the rims
 *  added ~33 ms p50 per frame on the harness's software GL (a GPU does this in well under a millisecond). */
export const AIRSPACE_RIM_SIMPLIFY_DEG = 0.003;
export const AIRSPACE_RIM_WIDTH_PX = 1.5;

export const AIRSPACE_CLICK_LAYERS: string[] = [AIRSPACE_VOLUME_LAYER, AIRSPACE_FOOT_LAYER, AIRSPACE_FOOT_D_LAYER];
/** GeoJSON source options: shapes are drawn at NM scale, so tiles stop at z9 (overzoomed past it: a z9 tile's
 *  4096-unit grid is ~19 m, sub-pixel until z12) and the per-tile simplification is a little coarser than
 *  MapLibre's default 0.375 px. Measured 2026-12-16 (harness, SwiftShader, tilted New York): with the source and
 *  footprints alone the frame went 50 -> 100 ms p50 at maxzoom 11 — the zoom steps re-tile the 2 MB source on the
 *  worker, which shares the CPU with the main thread there. */
export const AIRSPACE_SOURCE_MAXZOOM = 9;
export const AIRSPACE_SOURCE_TOLERANCE = 0.75;

// ── Law IV ────────────────────────────────────────────────────────────────────
/** The bake holds 1,282 shelves (2026-10-29 cycle); the cap is a runaway guard:
 *  addAirspaceLayers draws the first maxFeatures (biggest shelves first) and
 *  the status line says how many were left out. */
export const maxFeatures = 4000;
/** MB: the extruded tiles MapLibre holds for the view (measured shape: 111k
 *  ring vertices nationally, a dense metro view holds a few thousand) plus the
 *  rim ribbons (~38k vertices x 13 floats x 4 B ~ 8 MB nationally). */
export const vramBudget = 48;

// ── pure helpers ──────────────────────────────────────────────────────────────

export function isAirspaceClass(v: unknown): v is AirspaceClass {
  return v === "B" || v === "C" || v === "D";
}

/** "7,000 ft MSL" | "Surface" — aviation convention: feet, always. */
export function fmtLimitFt(ft: number, surface = false): string {
  if (surface) return "Surface";
  return `${Math.round(ft).toLocaleString("en-US")} ft MSL`;
}

/** "7,000 ft" — the chip form (the reference, MSL, is in the chip's label). */
export function fmtFt(ft: number): string {
  return `${Math.round(ft).toLocaleString("en-US")} ft`;
}

/** The extrusion height expressions for a datum: MSL (no terrain) or above the field (terrain on). */
export function heightKeys(terrainOn: boolean): { base: "base_m" | "base_ag_m"; top: "top_m" | "top_ag_m" } {
  return terrainOn ? { base: "base_ag_m", top: "top_ag_m" } : { base: "base_m", top: "top_m" };
}

const CLASS_COLOR_EXPR = ["match", ["get", "cls"], "B", AIRSPACE_CLASS_COLOR.B, "C", AIRSPACE_CLASS_COLOR.C, AIRSPACE_CLASS_COLOR.D] as ExpressionSpecification;

export function volumeLayerDef(terrainOn: boolean): Record<string, unknown> {
  const k = heightKeys(terrainOn);
  return {
    id: AIRSPACE_VOLUME_LAYER,
    type: "fill-extrusion",
    source: AIRSPACE_SOURCE_ID,
    minzoom: AIRSPACE_VOLUME_MINZOOM,
    paint: {
      "fill-extrusion-color": CLASS_COLOR_EXPR,
      "fill-extrusion-opacity": AIRSPACE_VOLUME_OPACITY,
      "fill-extrusion-base": ["get", k.base] as ExpressionSpecification,
      "fill-extrusion-height": ["get", k.top] as ExpressionSpecification,
      // flat translucent walls: the gradient would darken the base of a tall
      // shelf into a band that reads like a second floor
      "fill-extrusion-vertical-gradient": false,
    },
  };
}

export function footprintLayerDefs(): Record<string, unknown>[] {
  const paint = {
    "line-color": CLASS_COLOR_EXPR,
    "line-opacity": 0.85,
    "line-width": ["interpolate", ["linear"], ["zoom"], 4, 0.6, 8, 1.2, 12, 2] as ExpressionSpecification,
  };
  return [
    { id: AIRSPACE_FOOT_LAYER, type: "line", source: AIRSPACE_SOURCE_ID, minzoom: AIRSPACE_FOOT_MINZOOM,
      filter: ["!=", ["get", "cls"], "D"] as ExpressionSpecification, paint },
    { id: AIRSPACE_FOOT_D_LAYER, type: "line", source: AIRSPACE_SOURCE_ID, minzoom: AIRSPACE_FOOT_MINZOOM,
      filter: ["==", ["get", "cls"], "D"] as ExpressionSpecification, paint: { ...paint, "line-dasharray": [3, 2] } },
  ];
}

/** Douglas-Peucker on a [lon, lat] ring (degrees), first/last kept. */
export function simplifyRing(ring: number[][], tol: number): number[][] {
  if (ring.length <= 3) return ring.slice();
  const keep = new Uint8Array(ring.length);
  keep[0] = 1; keep[ring.length - 1] = 1;
  const stack: Array<[number, number]> = [[0, ring.length - 1]];
  const t2 = tol * tol;
  while (stack.length) {
    const [a, b] = stack.pop()!;
    const [ax, ay] = ring[a], [bx, by] = ring[b];
    const dx = bx - ax, dy = by - ay;
    const len2 = dx * dx + dy * dy;
    let best = -1, bestD = t2;
    for (let i = a + 1; i < b; i++) {
      const [px, py] = ring[i];
      let d2: number;
      if (len2 === 0) d2 = (px - ax) ** 2 + (py - ay) ** 2;
      else {
        const u = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
        d2 = (ax + u * dx - px) ** 2 + (ay + u * dy - py) ** 2;
      }
      if (d2 > bestD) { bestD = d2; best = i; }
    }
    if (best > 0) { keep[best] = 1; stack.push([a, best], [best, b]); }
  }
  return ring.filter((_, i) => keep[i]);
}

export function lonLatToMerc(lon: number, lat: number): [number, number] {
  const x = (lon + 180) / 360;
  const s = Math.sin((Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI) / 180);
  const y = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
  return [x, y];
}

function hexRgba(hex: string, a: number): [number, number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, a];
}

/** Outer rings of a feature's geometry (holes are not rimmed). */
function outerRings(g: AirspaceDoc["features"][number]["geometry"]): number[][][] {
  if (g.type === "Polygon") return [(g.coordinates as number[][][])[0]].filter(Boolean);
  return (g.coordinates as number[][][][]).map((p) => p[0]).filter(Boolean);
}

/**
 * Rim ribbons at the floor and the ceiling of every shelf. `terrainExag` null
 * = no terrain (heights MSL); a number = terrain on with that exaggeration
 * (heights above the field, on the field's exaggerated elevation).
 */
export function rimArcs(doc: AirspaceDoc, terrainExag: number | null, tol = AIRSPACE_RIM_SIMPLIFY_DEG): Arc[] {
  const out: Arc[] = [];
  for (const f of doc.features.slice(0, maxFeatures)) {
    const p = f.properties;
    if (!isAirspaceClass(p.cls)) continue;
    const ground = terrainExag != null && p.ground_ft != null ? p.ground_ft * 0.3048 * terrainExag : 0;
    const base = terrainExag != null ? ground + p.base_ag_m : p.base_m;
    const top = terrainExag != null ? ground + p.top_ag_m : p.top_m;
    const color = hexRgba(AIRSPACE_CLASS_COLOR[p.cls], 0.9);
    for (const ring of outerRings(f.geometry)) {
      const s = simplifyRing(ring, tol);
      if (s.length < 3) continue;
      const levels = p.floor_sfc ? [top] : [base, top];
      for (const z of levels) {
        const pts = new Float32Array(s.length * 3);
        s.forEach(([lon, lat], i) => { const [x, y] = lonLatToMerc(lon, lat); pts[i * 3] = x; pts[i * 3 + 1] = y; pts[i * 3 + 2] = z; });
        out.push({ pts, color, widthPx: AIRSPACE_RIM_WIDTH_PX });
      }
    }
  }
  return out;
}

/** The chart cycle this bake holds and whether a newer FAA chart date has passed. */
export function cycleInfo(meta: AirspaceMeta, nowMs: number): { text: string; superseded: boolean } {
  const cyc = meta.chart_cycle;
  const next = meta.next_chart_cycle;
  const airac = meta.airac ? ` (AIRAC ${meta.airac})` : "";
  if (!cyc) return { text: "chart cycle not stated by the source", superseded: false };
  const superseded = !!next && nowMs >= Date.parse(`${next}T09:01:00Z`);
  const text = `FAA 56-day chart cycle effective ${cyc}${airac}; next chart date ${next ?? "not stated"}` +
    (superseded ? ` — that date has passed, so these shapes may be one cycle old until the next bake` : "");
  return { text, superseded };
}

/** Status line: counts, cycle and what was left out (Law V: says its own age). */
export function airspaceStatusNote(doc: AirspaceDoc, nowMs: number, drawn: number): string {
  const c = doc.meta.counts || {};
  const lo = doc.meta.left_out || {};
  const total = doc.features.length;
  const parts = [
    `FAA Class B ${c.B ?? 0} · C ${c.C ?? 0} · D ${c.D ?? 0} shelves (US)`,
    cycleInfo(doc.meta, nowMs).text,
  ];
  if (drawn < total) parts.push(`${total - drawn} shelves over the layer cap of ${maxFeatures} not drawn`);
  const skipped = [
    lo.not_us_class_bcd ? `${lo.not_us_class_bcd} foreign shapes the FAA layer also carries` : "",
    lo.exclusion_area ? `${lo.exclusion_area} VFR-corridor exclusions (not part of the airspace)` : "",
    lo.limit_unconvertible ? `${lo.limit_unconvertible} with a limit we could not convert` : "",
  ].filter(Boolean);
  if (skipped.length) parts.push(`left out: ${skipped.join(", ")}`);
  parts.push("tilt the map to see the shelves; not for navigation");
  return parts.join(" · ");
}

export interface AirspaceCard {
  title: string;
  subtitle: string;
  body: string;
  stats: { label: string; value: string }[];
  facts: { label: string; value: string }[];
  sourceTag: string;
  sourceUrl: string;
}

const BASIS_WORDS: Record<string, string> = {
  msl: "feet above mean sea level, as published",
  surface: "the surface (drawn from the ground)",
  "agl+field": "published above the surface; converted to MSL with the airport's field elevation",
  flight_level: "a flight level (pressure altitude), drawn as if MSL",
  below_class_a: "up to the floor of Class A (18,000 ft)",
};

/** The card for one shelf; `others` = the other shelves at the clicked point (the cake under the click). */
export function airspaceCard(p: AirspaceProps, meta: AirspaceMeta, opts: { nowMs: number; terrainOn: boolean; others?: AirspaceProps[]; units?: UnitSystem }): AirspaceCard {
  const units = opts.units ?? getUnits();
  const cls: AirspaceClass = isAirspaceClass(p.cls) ? p.cls : "D";
  // chips stay short enough for a 390 px phone (three chips, ~9 characters each): the unit sits in the label
  const stats = [
    { label: "Class", value: cls },
    { label: p.floor_sfc ? "Floor" : "Floor MSL", value: p.floor_sfc ? "Surface" : fmtFt(p.floor_ft) },
    { label: "Ceiling MSL", value: fmtFt(p.ceil_ft) },
  ];
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("Airspace", `${p.name}${p.sector ? ` · ${p.sector}` : ""}`);
  add("Airport", [p.ident, p.icao && p.icao !== p.ident ? p.icao : null, [p.city, p.state].filter(Boolean).join(", ")].filter(Boolean).join(" · ") || "not published");
  add("Floor (FAA)", p.lo_raw);
  add("Ceiling (FAA)", p.hi_raw);
  add("Floor means", BASIS_WORDS[p.floor_basis] || p.floor_basis);
  add("Ceiling means", BASIS_WORDS[p.ceil_basis] || p.ceil_basis);
  add("In your units", `${p.floor_sfc ? "surface" : fmtMeters(p.base_m, 0, units)} to ${fmtMeters(p.top_m, 0, units)} MSL`);
  add("Field elevation", p.ground_ft != null ? `${p.ground_ft.toLocaleString("en-US")} ft MSL (FAA ADDS airports)` : "not published for this airport");
  add("Drawn at", opts.terrainOn
    ? `3D terrain on: heights above the field elevation, set on the terrain (exact at the airport, off by the local relief away from it)`
    : `heights above mean sea level; the ground is drawn at sea level (a surface floor starts at the drawn ground)`);
  add("Hours", p.hours ? (p.hours === "H24" ? "Continuous (H24)" : p.hours === "NOTAM" ? "By NOTAM (part-time; the FAA's legal description references a NOTAM)" : p.hours) + (p.hours_rmk && p.hours !== "NOTAM" ? ` · ${p.hours_rmk}` : "") : "not published");
  const others = (opts.others || []).filter((o) => o.oid !== p.oid);
  if (others.length) {
    const seen = new Set<string>();
    const rows = others
      .map((o) => `${o.cls} ${fmtLimitFt(o.floor_ft, o.floor_sfc)} – ${fmtLimitFt(o.ceil_ft)}${o.sector ? ` (${o.sector})` : ""}`)
      .filter((r) => (seen.has(r) ? false : (seen.add(r), true)));
    add("Also at this point", rows.slice(0, 6).join(" · ") + (rows.length > 6 ? ` · ${rows.length - 6} more` : ""));
  }
  add("Cycle", cycleInfo(meta, opts.nowMs).text);
  add("Source data edited", meta.data_last_edit ? `${meta.data_last_edit} (the FAA layer's own last-edit date); read ${meta.fetched_at?.slice(0, 10) ?? "date not recorded"}` : null);
  add("Source", "FAA Aeronautical Data Delivery Service (ADDS), Class_Airspace — the NASR class airspace shapes the sectional charts print. US government work.");
  return {
    title: `${p.name}${p.sector ? ` — ${p.sector}` : ""}`,
    subtitle: `Class ${cls} airspace · ${fmtLimitFt(p.floor_ft, p.floor_sfc)} to ${fmtLimitFt(p.ceil_ft)} · FAA`,
    body: "One shelf of the airspace as the FAA publishes it: the shape, the floor and the ceiling. Drawn as a translucent volume between them; the FAA's own words for each limit are below. Not for navigation or flight planning.",
    stats, facts, sourceTag: "FAA NASR", sourceUrl: meta.source_url || "https://adds-faa.opendata.arcgis.com/",
  };
}

// ── map wiring (MapLike keeps this testable without maplibre) ────────────────

export interface AirspaceMapLike {
  getSource(id: string): unknown;
  addSource(id: string, src: Record<string, unknown>): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: object, before?: string): void;
  removeLayer(id: string): void;
}

let attached: { map: AirspaceMapLike; rims: ArcLayer | null; doc: AirspaceDoc } | null = null;

/** Add (or re-datum) the airspace layers. `terrainExag` null = no 3D terrain. Returns the shelf count drawn. */
export function addAirspaceLayers(map: AirspaceMapLike, doc: AirspaceDoc, terrainExag: number | null, beforeId?: string): number {
  removeAirspaceLayers(map);
  const feats = doc.features.slice(0, maxFeatures);
  map.addSource(AIRSPACE_SOURCE_ID, { type: "geojson", data: { type: "FeatureCollection", features: feats },
    maxzoom: AIRSPACE_SOURCE_MAXZOOM, tolerance: AIRSPACE_SOURCE_TOLERANCE, attribution: "FAA ADDS (Class_Airspace)" });
  map.addLayer(volumeLayerDef(terrainExag != null), beforeId);
  for (const d of footprintLayerDefs()) map.addLayer(d, beforeId);
  let rims: ArcLayer | null = null;
  try {
    rims = new ArcLayer({ id: AIRSPACE_RIM_LAYER, widthPx: AIRSPACE_RIM_WIDTH_PX });
    // MapLibre reads minzoom off a custom layer's implementation object
    (rims as unknown as { minzoom: number }).minzoom = AIRSPACE_VOLUME_MINZOOM;
    map.addLayer(rims, beforeId);
    rims.setArcs(rimArcs({ ...doc, features: feats }, terrainExag));
  } catch (e) {
    // the volumes and footprints stand on their own; say so loudly (Law V)
    console.error("faa_airspace: rim ribbons could not be added; volumes and footprints still drawn", e);
    rims = null;
  }
  attached = { map, rims, doc: { ...doc, features: feats } };
  return feats.length;
}

/** The document the drawn layer holds (null when nothing is drawn). */
export function drawnAirspaceDoc(): AirspaceDoc | null {
  return attached?.doc ?? null;
}

/**
 * Re-datum the drawn layer in place when 3D terrain or its exaggeration
 * changes: two paint properties per volume layer and the rim buffer, no new
 * source (the 3 MB file is not parsed again). Returns false when nothing of
 * this layer is drawn on `map`, so the caller loads it instead.
 */
export function redatumAirspace(map: AirspaceMapLike & { setPaintProperty(layer: string, name: string, value: unknown): void }, terrainExag: number | null): boolean {
  if (!attached || attached.map !== map || !map.getSource(AIRSPACE_SOURCE_ID)) return false;
  const k = heightKeys(terrainExag != null);
  if (!map.getLayer(AIRSPACE_VOLUME_LAYER)) return false;
  map.setPaintProperty(AIRSPACE_VOLUME_LAYER, "fill-extrusion-base", ["get", k.base]);
  map.setPaintProperty(AIRSPACE_VOLUME_LAYER, "fill-extrusion-height", ["get", k.top]);
  attached.rims?.setArcs(rimArcs(attached.doc, terrainExag));
  return true;
}

export function removeAirspaceLayers(map: AirspaceMapLike | null | undefined): void {
  if (!map) return;
  try {
    if (map.getLayer(AIRSPACE_RIM_LAYER)) map.removeLayer(AIRSPACE_RIM_LAYER);
    for (const id of [AIRSPACE_VOLUME_LAYER, AIRSPACE_FOOT_LAYER, AIRSPACE_FOOT_D_LAYER]) {
      if (map.getLayer(id)) map.removeLayer(id);
    }
    if (map.getSource(AIRSPACE_SOURCE_ID)) map.removeSource(AIRSPACE_SOURCE_ID);
  } catch (e) {
    console.error("faa_airspace: teardown failed", e);
  }
  if (attached?.map === map) {
    attached.rims?.dispose();
    attached = null;
  }
}

/** Law IV teardown on toggle-off: style layers, source and the rim GL buffers. Idempotent. */
export function dispose(): void {
  if (attached) removeAirspaceLayers(attached.map);
  attached = null;
}
