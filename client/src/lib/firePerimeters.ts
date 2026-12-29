// Wildfire perimeters (2026-12-16) — NIFC WFIGS current interagency perimeters,
// served by server/firePerimeters.ts at /api/data/fire-perimeters. RAW overlay,
// display-only, no predictive claim.
//
// A SIBLING of the `fires` layer (NASA FIRMS hotspots), not a sub-toggle of it:
// the layers panel has no sub-layer rows, and `fires` is key-gated
// (awaiting_key rows cannot be toggled — datamap `toggleable`), while WFIGS is
// keyless; folding perimeters into `fires` would hide them whenever the FIRMS
// key is missing and would make the two feeds share one status/count/age line.
// The pairing is kept where it is real: perimeters draw BELOW the hotspot
// symbols, sit beside them in the legend, and each card states how many FIRMS
// detections of the latest poll fall inside the polygon.
//
// Draw: translucent fill + outline (dashed for prescribed fire), and a symbol
// at a point inside the polygon so small perimeters stay findable at low zoom
// (SYMBOLS NOT DOTS: the symbol says "perimeter", the colour says the incident
// type). Law IV: maxFeatures/vramBudget/dispose below; the server caps by
// feature and vertex count and says so.

import { fmtAcres, getUnits, splitUnit, type UnitSystem } from "./units";
import { fmtDateTime, type ClockOpts } from "./timeDisplay";

export type PerimType = "WF" | "RX" | "other";
export const PERIM_TYPE_ORDER: readonly PerimType[] = ["WF", "RX", "other"];
export const PERIM_TYPE_LABEL: Readonly<Record<PerimType, string>> = {
  WF: "Wildfire perimeter",
  RX: "Prescribed fire perimeter",
  other: "Other incident type (code as published)",
};
export const PERIM_TYPE_COLOR: Readonly<Record<PerimType, string>> = {
  WF: "#ff5a36",
  RX: "#f5b041",
  other: "#a78bfa",
};
export const PERIM_ICON = "vt-fire-perimeter";

export const FIRE_PERIM_SOURCE_ID = "fire-perimeters";
export const FIRE_PERIM_LABEL_SOURCE_ID = "fire-perimeters-pt";
export const FIRE_PERIM_FILL_ID = "fire-perimeters-fill";
export const FIRE_PERIM_LINE_ID = "fire-perimeters-line";
export const FIRE_PERIM_SYM_ID = "fire-perimeters-sym";
/** The hotspot layer the perimeters draw beneath (datamap fires effect). */
export const FIRES_POINT_LAYER_ID = "fires-sym";
export const FIRE_PERIM_POLL_MS = 10 * 60_000;
export const FIRE_PERIM_ATTRIBUTION = "NIFC WFIGS Interagency Fire Perimeters";
export const FIRE_PERIM_SOURCE_URL = "https://data-nifc.opendata.arcgis.com/datasets/nifc::wfigs-current-interagency-fire-perimeters/about";

// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
/** Matches server PERIM_SERVE_CAP; the server drops the smallest first and says so. */
export const maxFeatures = 3000;
/** MB: GeoJSON fill/line tessellation for ≤400k vertices (server vertex cap)
 *  ~ 400k × (fill 3 idx + line ~6 verts × 16 B) ≈ 40 MB worst case, plus one icon. */
export const vramBudget = 40;

export interface PerimMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}
let attached: PerimMap | null = null;
/** Teardown on toggle-off: removes this layer's style layers and sources. Idempotent. */
export function dispose(): void {
  if (attached) removePerimeterLayers(attached);
  attached = null;
}

export interface PerimProps {
  id: string; name: string; type: string | null;
  gis_acres: number | null; reported_acres: number | null; pct_contained: number | null;
  discovered: string | null; perimeter_at: string | null; updated_at: string | null;
  agency: string | null; unit: string | null; state: string | null; map_method: string | null;
  irwin_id: string | null; unique_id: string | null;
  contained_at: string | null; controlled_at: string | null; out_at: string | null;
  location: string | null; personnel: number | null; cause: string | null;
  label: [number, number]; firms_inside: number | null;
}
export interface PerimResponse {
  kind?: string; source?: string; source_url?: string;
  fetched_at?: string; age_s?: number; stale?: boolean; error?: string | null; warming_up?: boolean;
  total?: number; by_type?: Record<string, number>; dropped_unreadable?: number;
  count?: number; count_in_view?: number; capped?: boolean; count_before_cap?: number; firms_tie?: string | null;
  type?: string; features?: Array<{ type: "Feature"; geometry: unknown; properties: PerimProps }>;
}

export function perimType(code: string | null | undefined): PerimType {
  return code === "WF" ? "WF" : code === "RX" ? "RX" : "other";
}

/** Polygons (properties trimmed to what the style reads + the index) and label points. */
export function perimeterSources(d: PerimResponse | null | undefined): { polys: { type: "FeatureCollection"; features: unknown[] }; points: { type: "FeatureCollection"; features: unknown[] } } {
  const feats = Array.isArray(d?.features) ? d!.features! : [];
  const polys = feats.map((f, i) => ({ type: "Feature", geometry: f.geometry, properties: { i, t: perimType(f.properties.type) } }));
  const points = feats
    .filter((f) => Array.isArray(f.properties.label) && Number.isFinite(f.properties.label[0]) && Number.isFinite(f.properties.label[1]))
    .map((f) => ({ type: "Feature", geometry: { type: "Point", coordinates: f.properties.label }, properties: { i: feats.indexOf(f), t: perimType(f.properties.type) } }));
  return { polys: { type: "FeatureCollection", features: polys }, points: { type: "FeatureCollection", features: points } };
}

const colorExpr = (): unknown[] => ["match", ["get", "t"], ...PERIM_TYPE_ORDER.flatMap((k) => [k, PERIM_TYPE_COLOR[k]]), PERIM_TYPE_COLOR.other];

export function perimeterLayerDefs(): Record<string, unknown>[] {
  return [
    {
      id: FIRE_PERIM_FILL_ID, type: "fill", source: FIRE_PERIM_SOURCE_ID,
      paint: { "fill-color": colorExpr(), "fill-opacity": ["interpolate", ["linear"], ["zoom"], 3, 0.32, 10, 0.2, 14, 0.12] },
    },
    {
      id: FIRE_PERIM_LINE_ID, type: "line", source: FIRE_PERIM_SOURCE_ID,
      layout: { "line-join": "round" },
      paint: {
        "line-color": colorExpr(),
        "line-width": ["interpolate", ["linear"], ["zoom"], 3, 0.8, 8, 1.4, 13, 2.2],
        "line-opacity": 0.95,
        // prescribed fire reads as a planned boundary: dashed
        "line-dasharray": ["match", ["get", "t"], "RX", ["literal", [3, 2]], ["literal", [1, 0]]],
      },
    },
    {
      id: FIRE_PERIM_SYM_ID, type: "symbol", source: FIRE_PERIM_LABEL_SOURCE_ID,
      layout: {
        "icon-image": PERIM_ICON,
        "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.4, 6, 0.55, 10, 0.62],
        "icon-allow-overlap": true, "icon-ignore-placement": true,
      },
      // the polygon itself is the readout up close: the symbol fades out by z11
      paint: { "icon-color": colorExpr(), "icon-halo-color": "#0b1220", "icon-halo-width": 1,
               "icon-opacity": ["interpolate", ["linear"], ["zoom"], 9, 0.95, 11, 0] },
    },
  ];
}

/** Adds or refreshes the perimeter sources and layers. Fill/outline go BELOW the
 *  FIRMS hotspot symbols when that layer is on (below points, item spec). */
export function addPerimeterLayers(map: PerimMap & { getSource(id: string): unknown }, d: PerimResponse): void {
  attached = map;
  const { polys, points } = perimeterSources(d);
  const src = map.getSource(FIRE_PERIM_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  const ptSrc = map.getSource(FIRE_PERIM_LABEL_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  if (src?.setData) src.setData(polys);
  else map.addSource(FIRE_PERIM_SOURCE_ID, { type: "geojson", data: polys, attribution: FIRE_PERIM_ATTRIBUTION });
  if (ptSrc?.setData) ptSrc.setData(points);
  else map.addSource(FIRE_PERIM_LABEL_SOURCE_ID, { type: "geojson", data: points });
  const before = map.getLayer(FIRES_POINT_LAYER_ID) ? FIRES_POINT_LAYER_ID : undefined;
  for (const def of perimeterLayerDefs()) {
    if (!map.getLayer(String(def.id))) map.addLayer(def, before);
  }
}

/** Teardown (Law IV): layers then sources; false when the style is already gone. */
export function removePerimeterLayers(map: PerimMap): boolean {
  try {
    for (const id of [FIRE_PERIM_SYM_ID, FIRE_PERIM_LINE_ID, FIRE_PERIM_FILL_ID]) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of [FIRE_PERIM_LABEL_SOURCE_ID, FIRE_PERIM_SOURCE_ID]) if (map.getSource(id)) map.removeSource(id);
    return true;
  } catch {
    return false;
  }
}

/** "3 h ago" / "4 d ago" (Law V data age). */
export function agoWords(iso: string | null | undefined, now: number = Date.now()): string | null {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const h = (now - t) / 3_600_000;
  if (h < 0) return "just now";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min ago`;
  if (h < 48) return `${Math.round(h)} h ago`;
  return `${Math.round(h / 24)} d ago`;
}
const day = (iso: string | null | undefined): string | null => (iso ? iso.slice(0, 10) : null);
const stamp = (iso: string | null | undefined, clock: ClockOpts): string | null =>
  iso ? fmtDateTime(Date.parse(iso), clock) : null;

export const NOT_PUBLISHED = "not published";

export interface PerimCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card for the perimeter at index `i` of the served response. */
export function perimeterDetail(i: number, d: PerimResponse | null | undefined, now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): PerimCard | null {
  const p = d?.features?.[i]?.properties;
  if (!p) return null;
  const t = perimType(p.type);
  const area = p.gis_acres ?? p.reported_acres;
  const age = agoWords(p.perimeter_at, now);
  const stats: { label: string; value: string }[] = [
    // stat chips carry the unit in the LABEL (satellite-UX convention, units.splitUnit): "AREA ACRES / 102,003"
    area != null
      ? (() => { const a = splitUnit(fmtAcres(area, units)); return { label: a.unit ? `Area ${a.unit}` : "Area", value: a.num }; })()
      : { label: "Area", value: NOT_PUBLISHED },
    { label: "Contained", value: p.pct_contained != null ? `${Math.round(p.pct_contained)}%` : NOT_PUBLISHED },
  ];
  if (age) stats.push({ label: "Mapped", value: age });
  if (p.firms_inside != null) stats.push({ label: "Hotspots in", value: String(p.firms_inside) });
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => facts.push({ label, value: value || NOT_PUBLISHED });
  add("Incident type", t === "other" ? `${PERIM_TYPE_LABEL.other}: ${p.type ?? "none"}` : PERIM_TYPE_LABEL[t].replace(" perimeter", ""));
  add("Mapped area (polygon)", p.gis_acres != null ? fmtAcres(p.gis_acres, units) : null);
  add("Reported incident size", p.reported_acres != null ? fmtAcres(p.reported_acres, units) : null);
  add("Percent contained", p.pct_contained != null ? `${p.pct_contained}%` : null);
  add("Discovered", stamp(p.discovered, clock));
  add("Perimeter mapped", p.perimeter_at ? `${stamp(p.perimeter_at, clock)}${age ? ` (${age})` : ""}` : null);
  add("Record current as of", stamp(p.updated_at, clock));
  add("Mapping method", p.map_method);
  add("Protecting agency", [p.agency, p.unit].filter(Boolean).join(" · ") || null);
  add("State", p.state ? p.state.replace(/^US-/, "") : null);
  if (p.location) add("Location", p.location);
  if (p.cause) add("Cause", p.cause);
  if (p.personnel != null) add("Personnel assigned", String(p.personnel));
  if (p.contained_at) add("Containment declared", day(p.contained_at));
  if (p.controlled_at) add("Control declared", day(p.controlled_at));
  if (p.out_at) add("Declared out", day(p.out_at));
  add("FIRMS hotspots inside", p.firms_inside != null
    ? `${p.firms_inside} from the latest NASA FIRMS poll (turn on Active fires to see them)`
    : "unknown: the FIRMS feed is off or has not polled");
  add("Incident ID", p.unique_id || p.irwin_id);
  const [lon, lat] = p.label;
  const links = [
    { label: "NIFC WFIGS dataset", href: FIRE_PERIM_SOURCE_URL },
    ...(Number.isFinite(lat) && Number.isFinite(lon)
      ? [{ label: "NASA FIRMS map here", href: `https://firms.modaps.eosdis.nasa.gov/map/#d:24hrs;@${lon.toFixed(3)},${lat.toFixed(3)},10z` }]
      : []),
  ];
  return {
    title: p.name,
    subtitle: `${PERIM_TYPE_LABEL[t]}${p.state ? ` · ${p.state.replace(/^US-/, "")}` : ""}`,
    body: "Best-available perimeter as published by the National Interagency Fire Center (WFIGS, interagency). The polygon is the mapped edge on its mapping date, not a live fire front. Not for safety-of-life use: follow local officials and InciWeb.",
    stats: stats.slice(0, 4), facts, links,
    sourceTag: "NIFC WFIGS",
    sourceUrl: FIRE_PERIM_SOURCE_URL,
  };
}

/** Layers-panel status line (Law V: says how old the set is and what was capped). */
export function perimeterStatusNote(d: PerimResponse | null | undefined, now: number = Date.now()): string {
  if (!d) return "no response";
  const by = d.by_type || {};
  const parts = [`${(by.WF || 0).toLocaleString("en-US")} wildfire`, `${(by.RX || 0).toLocaleString("en-US")} prescribed`];
  const other = Object.entries(by).filter(([k]) => k !== "WF" && k !== "RX").reduce((s, [, v]) => s + v, 0);
  if (other) parts.push(`${other} other`);
  const fetched = d.fetched_at ? agoWords(d.fetched_at, now) : null;
  return [
    `${(d.total ?? 0).toLocaleString("en-US")} current US perimeters (${parts.join(", ")})`,
    d.capped ? `showing the ${d.count?.toLocaleString("en-US")} largest of ${d.count_before_cap?.toLocaleString("en-US")} in view` : null,
    `NIFC WFIGS${fetched ? `, fetched ${fetched}` : ""}`,
    d.stale ? `upstream unreachable${d.error ? ` (${d.error})` : ""}: last good set` : null,
    "fires that stop being updated fall off; not for safety-of-life use",
  ].filter(Boolean).join(" · ");
}

/** A click on a polygon also lands on any point symbol drawn over it (a FIRMS
 *  hotspot, a plant, a gauge): the point is the more specific thing, so the
 *  perimeter card stands down when a non-perimeter symbol/circle is under the
 *  cursor. `rendered` = map.queryRenderedFeatures(point). */
export function pointFeatureOwnsClick(rendered: Array<{ layer?: { id?: string; type?: string } }> | null | undefined): boolean {
  const mine = new Set([FIRE_PERIM_FILL_ID, FIRE_PERIM_LINE_ID, FIRE_PERIM_SYM_ID]);
  return (rendered || []).some((f) => {
    const id = f.layer?.id || "";
    const t = f.layer?.type;
    return !mine.has(id) && (t === "symbol" || t === "circle");
  });
}

/** Does the perimeter answer this tap? Yes when the tap picker already chose it (lib/tapPick.ts measured every symbol
 *  near the finger first); without a decision, only when no point feature is under the tap. */
export function perimeterAnswers(e: { vtChosen?: boolean }, rendered: () => Parameters<typeof pointFeatureOwnsClick>[0]): boolean {
  return e.vtChosen === true || !pointFeatureOwnsClick(rendered());
}
