// TAP-TO-TRACE (Mike 2026-12-16, item 5): "tapping a line brings it to the
// top and lights it up end to end (following it across oceans/continents),
// dims everything else, and highlights what it connects to".
//
// How, and what is real:
//   • WHOLE LINE — the tapped feature's identity comes from a catalogued field
//     the line family declares (lib/lineHierarchy.ts trace.keys: an OSM name /
//     ref, a pipeline's name or source id, a cable's TeleGeography id or OSM
//     system). One highlight layer per source of that family is added with a
//     FILTER on that field, so every segment in every tile — and in every
//     source of the family (a state grid AND the national grid) — lights up,
//     including tiles not loaded yet. No identity field → only the tapped
//     segment's own geometry is highlighted, and the card says so.
//   • ON TOP — the highlight layers are added last; lib/drapeOrder.ts keeps
//     them at the top of the line run (just under points and labels).
//   • DIM — every other line layer's line-opacity is scaled ONCE on tap and
//     restored ONCE on clear (RENDERING & MOTION LAW I: no per-event rebuild);
//     the fade is MapLibre's own paint transition, interpolated by the
//     renderer's frame loop, never a per-frame setPaintProperty.
//   • CONNECTIONS — real topology only: the traced line's TRUE ends (segment
//     ends that touch no other piece of the same line, so tile-clip seams are
//     not ends) are matched against registered node layers (substations,
//     plants, cable landing stations) drawn at that spot, and against other
//     line features whose own END lies within a small tolerance of it (lines
//     into the same hub). Computed once, from the tiles loaded on screen;
//     the card says "in view" because ends off-screen are not loaded.
//     Nothing is inferred: a line ending near nothing reads "no mapped
//     substation or line end within N m".
//
// Hermetic (no React, no maplibre import):
//   npx tsx --test client/src/lib/lineTrace.test.ts

import { lineSpecFor, scaleOpacity, type LineStyleSpec } from "./lineHierarchy.ts";
import type { LinePickFeature } from "./linePick.ts";
import { metersPerPixel as lodMetersPerPixel } from "./lod.ts";
import { GLOBE_RADIUS_M } from "./orbital/occlusion.ts";

export const TRACE_PREFIX = "vt-trace";
export const TRACE_ENDS_SOURCE = `${TRACE_PREFIX}-ends`;
export const TRACE_ENDS_LAYER = `${TRACE_PREFIX}-ends`;
export const TRACE_GEOM_SOURCE = `${TRACE_PREFIX}-geom`;
/** other line layers drop to this fraction of their own opacity while a trace is on */
export const TRACE_DIM = 0.22;
/** the dim fades in/out over this long (MapLibre paint transition) */
export const TRACE_FADE_MS = 240;
export const TRACE_COLOR = "#fde047";
/** caps (RENDERING & MOTION LAW IV): highlight sources, ends examined, rows on the card */
export const TRACE_MAX_SOURCES = 64;
export const TRACE_MAX_ENDS = 24;
export const TRACE_MAX_ROWS = 8;

export interface TraceStyleLayer { id: string; type: string; source?: string; "source-layer"?: string }

/** Structural slice of maplibregl.Map (unit-testable fake). */
export interface TraceMap {
  getStyle(): { layers?: TraceStyleLayer[] } | undefined;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getPaintProperty(id: string, prop: string): unknown;
  setPaintProperty(id: string, prop: string, v: unknown): void;
  querySourceFeatures(id: string, opts?: { sourceLayer?: string; filter?: unknown }): LinePickFeature[];
  queryRenderedFeatures(geom: [[number, number], [number, number]], opts?: { layers?: string[] }): LinePickFeature[];
  project(ll: [number, number]): { x: number; y: number };
  getZoom(): number;
}

export interface TraceFilterTarget { source: string; sourceLayer?: string; filter: unknown }
export interface TraceTarget {
  /** what is traced, for the card ("Limestone – Watermill") */
  label: string;
  /** how segments were joined, in words ("every segment whose OSM name tag is …") */
  basis: string;
  filters: TraceFilterTarget[];
  /** fallback: the tapped segment's own geometry, when no identity field exists */
  geometry?: Array<Array<[number, number]>>;
}

export interface TraceEnd { lng: number; lat: number; nodes: string[]; lines: string[] }
export interface TraceState {
  label: string;
  basis: string;
  family: string;
  segmentsInView: number;
  ends: TraceEnd[];
  tolM: number;
  /** extra connections a family resolver knows from its own catalogued data (cable landing lists) */
  catalogued?: string[];
}

// ── identity ─────────────────────────────────────────────────────────────────

const str = (v: unknown): string | null => {
  if (v == null || typeof v === "object") return null;
  const s = String(v).trim();
  return s && s !== "null" && s !== "undefined" ? s : null;
};

/** first trace key the feature carries a value for */
export function traceIdentity(spec: LineStyleSpec | null, props: Record<string, unknown> | null | undefined): { key: string; value: string } | null {
  const keys = spec?.trace?.keys ?? ["name"];
  for (const k of keys) {
    const v = str(props?.[k]);
    if (v) return { key: k, value: v };
  }
  return null;
}

export type TraceResolver = (hit: { layerId: string; feature: LinePickFeature; layers: TraceStyleLayer[] }) => (TraceTarget & { catalogued?: string[] }) | null;
const RESOLVERS = new Map<string, TraceResolver>();
/** a family-specific identity (e.g. cables joined across OSM / EMODnet / TeleGeography by the merge's own join table) */
export function registerTraceResolver(family: string, fn: TraceResolver): () => void {
  RESOLVERS.set(family, fn);
  return () => { if (RESOLVERS.get(family) === fn) RESOLVERS.delete(family); };
}

/** the line layers of the same family as `layerId` (or just its own layer when unregistered), one per source+source-layer */
export function familySources(layers: TraceStyleLayer[], layerId: string): TraceFilterTarget[] {
  const me = layers.find((l) => l.id === layerId);
  if (!me?.source) return [];
  const spec = lineSpecFor(layerId);
  const out = new Map<string, TraceFilterTarget>();
  for (const l of layers) {
    if (l.type !== "line" || !l.source || l.id.startsWith(TRACE_PREFIX)) continue;
    const same = spec ? lineSpecFor(l.id) === spec : l.id === layerId;
    if (!same) continue;
    if ((l["source-layer"] ?? null) !== (me["source-layer"] ?? null)) continue;
    const k = `${l.source}|${l["source-layer"] ?? ""}`;
    if (!out.has(k)) out.set(k, { source: l.source, sourceLayer: l["source-layer"], filter: null });
    if (out.size >= TRACE_MAX_SOURCES) break;
  }
  return [...out.values()];
}

export function lineGeometries(g: LinePickFeature["geometry"]): Array<Array<[number, number]>> {
  if (!g) return [];
  const c = g.coordinates as unknown;
  if (g.type === "LineString" && Array.isArray(c)) return [c as Array<[number, number]>];
  if (g.type === "MultiLineString" && Array.isArray(c)) return c as Array<Array<[number, number]>>;
  return [];
}

/** the default target: the family's identity field, filtered on every source of the family */
export function resolveTarget(layers: TraceStyleLayer[], layerId: string, feature: LinePickFeature): (TraceTarget & { catalogued?: string[] }) | null {
  const spec = lineSpecFor(layerId);
  const custom = spec ? RESOLVERS.get(spec.family) : undefined;
  if (custom) {
    const t = custom({ layerId, feature, layers });
    if (t) return t;
  }
  const props = (feature.properties || {}) as Record<string, unknown>;
  const id = traceIdentity(spec, props);
  const fam = spec?.label || "Line";
  if (id) {
    const filter = ["==", ["to-string", ["get", id.key]], id.value];
    const filters = familySources(layers, layerId).map((t) => ({ ...t, filter }));
    if (filters.length) {
      return {
        label: str(props.name) || str(props.n) || id.value,
        basis: `every ${fam.toLowerCase()} segment whose "${id.key}" field is "${id.value}" (the source's own field)`,
        filters,
      };
    }
  }
  const geometry = lineGeometries(feature.geometry);
  if (!geometry.length) return null;
  return {
    label: str(props.name) || str(props.n) || fam,
    basis: "this mapped segment only: the source gives no name or id that joins it to other segments",
    filters: [],
    geometry,
  };
}

// ── geometry (metres; small distances, equirectangular is exact enough) ────────

const R = GLOBE_RADIUS_M; // mean radius, as MapLibre's own distance maths
const rad = Math.PI / 180;
function toXY(p: [number, number], lat0: number): [number, number] {
  return [p[0] * rad * R * Math.cos(lat0 * rad), p[1] * rad * R];
}
export function distM(a: [number, number], b: [number, number]): number {
  const lat0 = (a[1] + b[1]) / 2;
  const A = toXY(a, lat0), B = toXY(b, lat0);
  return Math.hypot(A[0] - B[0], A[1] - B[1]);
}
/** distance (m) from point p to segment ab */
export function segDistM(p: [number, number], a: [number, number], b: [number, number]): number {
  const lat0 = p[1];
  const P = toXY(p, lat0), A = toXY(a, lat0), B = toXY(b, lat0);
  const dx = B[0] - A[0], dy = B[1] - A[1];
  const L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, ((P[0] - A[0]) * dx + (P[1] - A[1]) * dy) / L)) : 0;
  return Math.hypot(P[0] - (A[0] + t * dx), P[1] - (A[1] + t * dy));
}
function polyDistM(p: [number, number], line: Array<[number, number]>): number {
  let d = Infinity;
  for (let i = 1; i < line.length; i++) d = Math.min(d, segDistM(p, line[i - 1], line[i]));
  return line.length === 1 ? distM(p, line[0]) : d;
}

/**
 * TRUE ends of a line drawn as many pieces: a piece's end is a true end only
 * when no OTHER piece passes within tolM of it (tile clipping and way splits
 * leave piece ends that sit on a neighbouring piece). Deduped within tolM.
 */
export function trueEnds(pieces: Array<Array<[number, number]>>, tolM: number): Array<[number, number]> {
  const ends: Array<[number, number]> = [];
  pieces.forEach((pc, i) => {
    if (pc.length < 2) return;
    for (const e of [pc[0], pc[pc.length - 1]]) {
      let joined = false;
      for (let j = 0; j < pieces.length && !joined; j++) {
        if (j === i) continue;
        if (polyDistM(e, pieces[j]) <= tolM) joined = true;
      }
      if (!joined && !ends.some((x) => distM(x, e) <= tolM)) ends.push(e);
    }
  });
  return ends;
}

/** metres per screen pixel at this zoom/latitude (512px tiles; lib/lod.ts, the one definition) */
export function metersPerPixel(zoom: number, lat: number): number {
  return lodMetersPerPixel(lat, zoom);
}

// ── node + meeting-line descriptions ─────────────────────────────────────────

interface NodeRule { pattern: RegExp; describe: (p: Record<string, unknown>) => string }
const NODE_RULES: NodeRule[] = [];
/** register a point/area layer as a connection node (substations, plants, landing stations, cameras on a road, …) */
export function registerTraceNodes(pattern: RegExp, describe: (p: Record<string, unknown>) => string): void {
  const i = NODE_RULES.findIndex((r) => String(r.pattern) === String(pattern));
  if (i >= 0) NODE_RULES[i] = { pattern, describe }; else NODE_RULES.push({ pattern, describe });
}
export function nodeRuleFor(layerId: string): NodeRule | null {
  return NODE_RULES.find((r) => r.pattern.test(layerId)) ?? null;
}

const kv = (v: unknown): string | null => {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? `${Math.round(n >= 1000 ? n / 1000 : n)} kV` : null;
};
registerTraceNodes(/^powergrid_hifld_sub-pt$/, (p) => `Substation ${str(p.name) || "(unnamed)"}${p.maxvolt ? ` · ${p.maxvolt} kV max` : ""} (HIFLD)`);
registerTraceNodes(/^powergrid_.+-substation$/, (p) => `Substation ${str(p.name) || "(unnamed in OSM)"}${kv(p.voltage) ? ` · ${kv(p.voltage)}` : ""} (OSM)`);
registerTraceNodes(/^powergrid_.+-plant$/, (p) => `Power plant ${str(p.name) || "(unnamed in OSM)"} (OSM)`);
registerTraceNodes(/^powergrid_hifld_plants/, (p) => `Power plant ${str(p.name) || "(unnamed)"} (HIFLD)`);
registerTraceNodes(/^submarine-cable-landings$/, (p) => `Landing station ${(str(p.name) || str(p.lid) || "").replace(/-/g, " ")} (TeleGeography 2022)`);

/** one line, in words, for the "lines meeting here" row */
export function describeMeetingLine(layerId: string, p: Record<string, unknown>): string {
  const spec = lineSpecFor(layerId);
  const fam = spec?.label || layerId.replace(/[-_]+/g, " ");
  const v = kv(p.voltage) || (p.v ? kv(p.v) : null);
  const name = str(p.name) || str(p.n);
  return [fam, v, name ? `"${name}"` : null].filter(Boolean).join(" · ");
}

// ── the tracer ───────────────────────────────────────────────────────────────

/** a style call that failed mid-swap: said once on the console (Law V: never silent), never thrown */
function soft(what: string, e: unknown): void {
  console.warn(`[VT] line trace: ${what} skipped:`, e);
}

export interface LineTracer {
  /** trace the line under a pick (layer id + its features); returns the state (also sent to onChange) */
  trace(layerId: string, features: LinePickFeature[]): TraceState | null;
  clear(): void;
  active(): boolean;
  dispose(): void;
}

export function createLineTracer(map: TraceMap, onChange: (s: TraceState | null) => void): LineTracer {
  let added: Array<{ kind: "layer" | "source"; id: string }> = [];
  const dimmed = new Map<string, unknown>();
  let state: TraceState | null = null;

  const restore = () => {
    for (const [id, orig] of dimmed) {
      try { if (map.getLayer(id)) map.setPaintProperty(id, "line-opacity", orig); } catch (e) { soft(`restore ${id}`, e); }
    }
    dimmed.clear();
    for (const a of [...added].reverse()) {
      try {
        if (a.kind === "layer" && map.getLayer(a.id)) map.removeLayer(a.id);
        if (a.kind === "source" && map.getSource(a.id)) map.removeSource(a.id);
      } catch (e) { soft(`remove ${a.id}`, e); }
    }
    added = [];
  };

  const highlightPaint = (casing: boolean) => ({
    "line-color": casing ? "rgba(5,10,19,0.85)" : TRACE_COLOR,
    "line-width": ["interpolate", ["linear"], ["zoom"], 2, casing ? 4.5 : 2.2, 8, casing ? 6.5 : 3.4, 14, casing ? 9 : 5.2],
    "line-opacity": casing ? 0.8 : 1,
  });

  const clear = () => {
    if (!state && !added.length && !dimmed.size) return;
    restore();
    state = null;
    onChange(null);
  };

  const trace = (layerId: string, features: LinePickFeature[]): TraceState | null => {
    restore();
    const layers = map.getStyle()?.layers || [];
    const f = features[0];
    if (!f) { clear(); return null; }
    const target = resolveTarget(layers, layerId, f);
    if (!target) { clear(); return null; }
    const spec = lineSpecFor(layerId);

    // 1. DIM every other line layer (set once; renderer-driven fade)
    for (const l of layers) {
      if (l.type !== "line" || l.id.startsWith(TRACE_PREFIX)) continue;
      try {
        const orig = map.getPaintProperty(l.id, "line-opacity");
        map.setPaintProperty(l.id, "line-opacity-transition", { duration: TRACE_FADE_MS, delay: 0 });
        map.setPaintProperty(l.id, "line-opacity", scaleOpacity(orig, TRACE_DIM));
        dimmed.set(l.id, orig);
      } catch (e) { soft(`dim ${l.id}`, e); } // that layer keeps its own opacity: never a broken style
    }

    // 2. HIGHLIGHT the whole line (filtered layers per source, or the tapped geometry)
    const pieces: Array<Array<[number, number]>> = [];
    target.filters.slice(0, TRACE_MAX_SOURCES).forEach((t, i) => {
      for (const casing of [true, false]) {
        const id = `${TRACE_PREFIX}-${i}${casing ? "-casing" : ""}`;
        const def: Record<string, unknown> = { id, type: "line", source: t.source, filter: t.filter,
          layout: { "line-cap": "round", "line-join": "round" }, paint: highlightPaint(casing) };
        if (t.sourceLayer) def["source-layer"] = t.sourceLayer;
        try { map.addLayer(def); added.push({ kind: "layer", id }); } catch (e) { console.warn("[VT] trace highlight skipped:", e); }
      }
      try {
        for (const q of map.querySourceFeatures(t.source, { sourceLayer: t.sourceLayer, filter: t.filter })) pieces.push(...lineGeometries(q.geometry));
      } catch (e) { soft(`read ${t.source}`, e); } // the highlight still draws as tiles arrive
    });
    if (target.geometry?.length) {
      try {
        map.addSource(TRACE_GEOM_SOURCE, { type: "geojson", data: { type: "Feature", properties: {}, geometry: { type: "MultiLineString", coordinates: target.geometry } } });
        added.push({ kind: "source", id: TRACE_GEOM_SOURCE });
        for (const casing of [true, false]) {
          const id = `${TRACE_PREFIX}-geom${casing ? "-casing" : ""}`;
          map.addLayer({ id, type: "line", source: TRACE_GEOM_SOURCE, layout: { "line-cap": "round", "line-join": "round" }, paint: highlightPaint(casing) });
          added.push({ kind: "layer", id });
        }
      } catch (e) { console.warn("[VT] trace geometry skipped:", e); }
      pieces.push(...target.geometry);
    }

    // 3. CONNECTIONS at the true ends (loaded tiles; real topology only)
    const anyPt = pieces.find((p) => p.length)?.[0];
    const mpp = anyPt ? metersPerPixel(map.getZoom(), anyPt[1]) : 50;
    // a connection must END within this distance: ~2 px of the drawn geometry (tile precision), never under 150 m
    const tolM = Math.max(150, Math.round(mpp * 2));
    const ends = trueEnds(pieces, Math.max(5, mpp * 1.5)).slice(0, TRACE_MAX_ENDS);
    const traceLayerIds = new Set(target.filters.map((t) => t.source));
    const outEnds: TraceEnd[] = [];
    for (const e of ends) {
      const px = map.project(e);
      const r = Math.max(6, Math.ceil(tolM / mpp));
      let hits: LinePickFeature[] = [];
      try { hits = map.queryRenderedFeatures([[px.x - r, px.y - r], [px.x + r, px.y + r]]) || []; } catch { hits = []; }
      const nodes = new Set<string>(), lines = new Set<string>();
      for (const h of hits) {
        const lid = h.layer?.id; if (!lid || lid.startsWith(TRACE_PREFIX)) continue;
        const rule = nodeRuleFor(lid);
        if (rule) { nodes.add(rule.describe((h.properties || {}) as Record<string, unknown>)); continue; }
        if (h.layer?.type !== "line") continue;
        const src = layers.find((l) => l.id === lid)?.source;
        // the traced line's own pieces are not "another line"
        if (src && traceLayerIds.has(src) && target.filters.length && sameIdentity(spec, f, h)) continue;
        const touches = lineGeometries(h.geometry).some((g) => g.length > 1 && (distM(g[0], e) <= tolM || distM(g[g.length - 1], e) <= tolM));
        if (touches) lines.add(describeMeetingLine(lid, (h.properties || {}) as Record<string, unknown>));
      }
      outEnds.push({ lng: e[0], lat: e[1], nodes: [...nodes].slice(0, TRACE_MAX_ROWS), lines: [...lines].slice(0, TRACE_MAX_ROWS) });
    }
    try {
      map.addSource(TRACE_ENDS_SOURCE, { type: "geojson", data: { type: "FeatureCollection",
        features: outEnds.map((e) => ({ type: "Feature", properties: { linked: e.nodes.length + e.lines.length > 0 ? 1 : 0 }, geometry: { type: "Point", coordinates: [e.lng, e.lat] } })) } });
      added.push({ kind: "source", id: TRACE_ENDS_SOURCE });
      // selection highlight rings around the ends (a highlight of the traced line, not a data point layer)
      map.addLayer({ id: TRACE_ENDS_LAYER, type: "circle", source: TRACE_ENDS_SOURCE,
        paint: { "circle-radius": ["case", ["==", ["get", "linked"], 1], 9, 6], "circle-color": "rgba(0,0,0,0)",
          "circle-stroke-color": TRACE_COLOR, "circle-stroke-width": 2, "circle-pitch-alignment": "map" } });
      added.push({ kind: "layer", id: TRACE_ENDS_LAYER });
    } catch (e) { console.warn("[VT] trace ends skipped:", e); }

    state = { label: target.label, basis: target.basis, family: spec?.label || "Line", segmentsInView: pieces.length, ends: outEnds, tolM, catalogued: target.catalogued };
    onChange(state);
    return state;
  };

  return {
    trace,
    clear,
    active: () => state != null,
    dispose: () => { restore(); state = null; },
  };
}

function sameIdentity(spec: LineStyleSpec | null, a: LinePickFeature, b: LinePickFeature): boolean {
  const ia = traceIdentity(spec, a.properties as Record<string, unknown>);
  const ib = traceIdentity(spec, b.properties as Record<string, unknown>);
  return !!ia && !!ib && ia.key === ib.key && ia.value === ib.value;
}

/** "meets …" rows, compact: named lines by name (up to 3), the rest counted per family */
export function compactLines(lines: string[]): string[] {
  const named = lines.filter((l) => l.includes('"'));
  const out = named.slice(0, 3).map((l) => `meets ${l}`);
  const rest = [...named.slice(3), ...lines.filter((l) => !l.includes('"'))];
  const byFam = new Map<string, number>();
  for (const l of rest) { const fam = l.split(" · ")[0]; byFam.set(fam, (byFam.get(fam) || 0) + 1); }
  for (const [fam, n] of byFam) out.push(`meets ${n} more ${fam.toLowerCase()} end${n === 1 ? "" : "s"}`);
  return out;
}

/** the card rows traceFacts() writes (so a re-trace replaces them instead of stacking) */
export const TRACE_ROW_RE = /^(Traced|Pieces in view|End \d+|Connects to \(source list\))$/;

/** Card rows for a trace (appended to the line's own card). */
export function traceFacts(s: TraceState): Array<{ label: string; value: string }> {
  const rows: Array<{ label: string; value: string }> = [
    { label: "Traced", value: `${s.label}: ${s.basis}` },
    { label: "Pieces in view", value: `${s.segmentsInView}${s.ends.length ? ` · ${s.ends.length} end${s.ends.length === 1 ? "" : "s"} in view` : ""}` },
  ];
  s.ends.slice(0, TRACE_MAX_ROWS).forEach((e, i) => {
    const parts = [...e.nodes, ...compactLines(e.lines)];
    rows.push({ label: `End ${i + 1}`, value: parts.length ? parts.join("; ") : `no mapped substation, station or line end within ${s.tolM} m` });
  });
  if (s.catalogued?.length) rows.push({ label: "Connects to (source list)", value: s.catalogued.join("; ") });
  return rows;
}
