// LINE HIERARCHY — the one shared style system for every LINE layer on /data
// (Mike 2026-12-16, item 5: "around Texas, with power lines and pipelines and
// more all on, it makes things very difficult to see" — but every layer stays
// on, because seeing everything converge on one place IS the insight).
//
// What this module owns, so a new line layer (rail, roads, airspace, …) gets
// the same treatment the day it ships:
//
//   1. IMPORTANCE from catalogued fields only — transmission voltage,
//      pipeline diameter / the build's trunk class, cable voltage, road
//      class. A line whose field is missing is importance 0 (the lowest tier)
//      and is NEVER guessed upward. importanceExpression() turns a rule into
//      a MapLibre expression in [0, 1].
//   2. WEIGHT BY IMPORTANCE — lineWidthExpression(): a top-level zoom
//      interpolate whose every stop interpolates minor→major width by
//      importance, so trunks read first at every zoom.
//   3. LOD / ZOOM SIMPLIFICATION — lineOpacityExpression(): below `lod.full`
//      minor lines fade toward `lod.minorOpacity` (major lines stay at full
//      base opacity); by `lod.full` everything is at its base. Combined with
//      each layer's own minzoom gates (the tiles already drop local lines at
//      low zoom), the low-zoom view is the trunk network.
//   4. CONVENTIONS — per-family colour + dash rules in LINE_FAMILY_CONVENTIONS
//      (Part 15.1: oil near-black/dark brown and slightly thicker, gas
//      amber/orange, non-operational dashed/dotted in the type's own colour,
//      cables distinct from pipelines and dashed when non-operational, power
//      lines / borders / time zones visually separate, a thin light halo under
//      dark lines so they read over satellite imagery — haloLayerDef()).
//   5. LABELS — lineLabelLayerDef(): one line-placed symbol layer per source,
//      collision-culled (text-allow-overlap false) with symbol-sort-key by
//      importance so a trunk's name wins a collision against a minor line's.
//   6. REGISTRATION — registerLineStyle(): a layer-id pattern → its spec. The
//      tap-to-trace (lib/lineTrace.ts) reads the registry to know a line's
//      family, identity fields and connection nodes.
//
// Using it from a new line layer (the whole API):
//
//   import { registerLineStyle, lineWidthExpression, lineOpacityExpression,
//            haloLayerDef, lineLabelLayerDef } from "./lineHierarchy";
//   const RAIL = registerLineStyle(/^rail-/, {
//     family: "rail", label: "Railways",
//     importance: { kind: "match", field: "usage", values: { main: 1, branch: 0.5 }, fallback: 0 },
//     width: { zooms: [4, 8, 13], minor: [0.4, 0.8, 1.6], major: [1.0, 1.8, 3.0] },
//     lod: { from: 4, full: 9, minorOpacity: 0.15 },
//     trace: { keys: ["name", "ref"] },
//   });
//   map.addLayer({ id: "rail-line", type: "line", source, paint: {
//     "line-color": ..., "line-width": lineWidthExpression(RAIL),
//     "line-opacity": lineOpacityExpression(RAIL, 0.9) } });
//
// Style-spec rule honoured throughout: ["zoom"] may only drive a TOP-LEVEL
// interpolate/step, so importance always nests INSIDE the zoom stops.
//
// Hermetic (no React, no maplibre import):
//   npx tsx --test client/src/lib/lineHierarchy.test.ts

export type LineFamily = "power" | "pipeline" | "cable" | "road" | "rail" | "airspace" | "boundary" | "timezone" | (string & {});

/** How a line's importance (0..1) is read from its own catalogued fields. */
export type ImportanceRule =
  /** a number field (`scale` multiplies it first, e.g. kV→V); `stops` map value → importance; missing/≤0 → 0.
   *  `list`: the field may hold several numbers ("345000;138000", OSM's tag for towers carrying two circuits);
   *  the highest is read */
  | { kind: "numeric"; field: string; stops: ReadonlyArray<readonly [number, number]>; scale?: number; list?: boolean }
  /** a categorical field; values not listed (and a missing field) → `fallback` */
  | { kind: "match"; field: string; values: Readonly<Record<string, number>>; fallback: number }
  /** the first rule whose field is present on the feature wins; none present → 0 */
  | { kind: "first"; rules: readonly ImportanceRule[] }
  /** a fixed importance (a layer whose source has no ranking field) */
  | { kind: "const"; value: number };

export interface LineStyleSpec {
  family: LineFamily;
  /** human name, for the trace card ("Power line", "Pipeline", …) */
  label: string;
  importance: ImportanceRule;
  /** width stops: at zooms[i], importance 0 draws minor[i] px, importance 1 draws major[i] px */
  width: { zooms: readonly number[]; minor: readonly number[]; major: readonly number[] };
  /** zoom LOD: from `from` (and below) minor lines sit at `minorOpacity` × base; by `full` all lines at base */
  lod?: { from: number; full: number; minorOpacity: number };
  /** tap-to-trace identity: catalogued fields that name the SAME line across segments / tiles, in priority */
  trace?: { keys: readonly string[] };
  /** a categorical width multiplier from a catalogued field (Part 15.1: oil drawn slightly heavier) */
  widthScale?: { field: string; values: Readonly<Record<string, number>>; fallback?: number };
  /** a field to label the line with (smart collision: trunks win) */
  labelField?: string;
}

// ── importance ───────────────────────────────────────────────────────────────

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

function fieldNumber(field: string, scale = 1): unknown[] {
  const n = ["to-number", ["get", field], -1];
  return scale === 1 ? n : ["*", scale, n];
}

/** most values one tag is read for; OSM voltage lists run to four on a handful of corridors */
const LIST_MAX = 4;

/** The highest number in a ";"-separated tag, -1 when there is none ("345000;138000" → 345000, "yes" → -1). */
export function highestOfTag(v: unknown): number {
  if (v === undefined || v === null) return -1;
  let best = -1;
  for (const part of String(v).split(";").slice(0, LIST_MAX)) {
    const n = Number(part.trim());
    if (part.trim() !== "" && Number.isFinite(n)) best = Math.max(best, n);
  }
  return best;
}

/**
 * highestOfTag as a MapLibre expression. Before 2026-12-27 the grid read the
 * tag with a bare to-number, so every line tagged with two voltages came out
 * "untagged": hidden below z8, thin and dashed above it, in the middle of a
 * solid 345 kV corridor (a third of the ≥230 kV length around Dallas).
 */
export function highestOfTagExpression(field: string): unknown[] {
  const at = (i: number): unknown[] => {
    const s = `s${i}`, cut = ["index-of", ";", ["var", s]], num = (x: unknown) => ["to-number", x, -1];
    if (i === LIST_MAX - 1) return ["case", ["<", cut, 0], num(["var", s]), num(["slice", ["var", s], 0, cut])];
    return ["case", ["<", cut, 0], num(["var", s]),
      ["let", `s${i + 1}`, ["slice", ["var", s], ["+", cut, 1]], ["max", num(["slice", ["var", s], 0, cut]), at(i + 1)]]];
  };
  return ["case", ["has", field], ["let", "s0", ["to-string", ["get", field]], at(0)], -1];
}

/** MapLibre expression → importance in [0, 1]. Never uses ["zoom"] (safe inside a zoom stop). */
export function importanceExpression(rule: ImportanceRule): unknown {
  switch (rule.kind) {
    case "const":
      return clamp01(rule.value);
    case "numeric": {
      const stops = [...rule.stops].sort((a, b) => a[0] - b[0]);
      const v = rule.list ? highestOfTagExpression(rule.field) : fieldNumber(rule.field, rule.scale ?? 1);
      // ≤ 0 (missing, unparseable, "0") is untagged → the lowest tier, never guessed
      return ["case", ["<=", v, 0], 0,
        ["interpolate", ["linear"], v, ...stops.flatMap(([x, y]) => [x, clamp01(y)])]];
    }
    case "match": {
      const entries = Object.entries(rule.values);
      if (!entries.length) return clamp01(rule.fallback);
      return ["match", ["to-string", ["get", rule.field]], ...entries.flatMap(([k, v]) => [k, clamp01(v)]), clamp01(rule.fallback)];
    }
    case "first": {
      const out: unknown[] = ["case"];
      for (const r of rule.rules) {
        const f = ruleField(r);
        if (f) out.push(["has", f], importanceExpression(r));
      }
      if (out.length === 1) return 0;
      out.push(0);
      return out;
    }
  }
}

function ruleField(r: ImportanceRule): string | null {
  return r.kind === "numeric" || r.kind === "match" ? r.field : null;
}

/** The same rule evaluated in JS for one feature's properties (cards, tests, trace ordering). */
export function importanceOf(rule: ImportanceRule, props: Record<string, unknown> | null | undefined): number {
  const p = props || {};
  switch (rule.kind) {
    case "const":
      return clamp01(rule.value);
    case "numeric": {
      const raw = rule.list ? highestOfTag(p[rule.field]) : Number(p[rule.field]);
      const v = Number.isFinite(raw) ? raw * (rule.scale ?? 1) : -1;
      if (v <= 0) return 0;
      const stops = [...rule.stops].sort((a, b) => a[0] - b[0]);
      if (v <= stops[0][0]) return clamp01(stops[0][1]);
      for (let i = 1; i < stops.length; i++) {
        if (v <= stops[i][0]) {
          const [x0, y0] = stops[i - 1], [x1, y1] = stops[i];
          return clamp01(y0 + ((v - x0) / (x1 - x0)) * (y1 - y0));
        }
      }
      return clamp01(stops[stops.length - 1][1]);
    }
    case "match": {
      const k = p[rule.field];
      if (k == null) return clamp01(rule.fallback);
      const hit = rule.values[String(k)];
      return clamp01(hit ?? rule.fallback);
    }
    case "first":
      for (const r of rule.rules) {
        const f = ruleField(r);
        if (f && p[f] != null && p[f] !== "") return importanceOf(r, p);
      }
      return 0;
  }
}

// ── width + LOD opacity ──────────────────────────────────────────────────────

const r2 = (x: number) => Math.round(x * 100) / 100;

/** line-width: top-level zoom interpolate; each stop interpolates minor→major by importance. */
export function lineWidthExpression(spec: LineStyleSpec): unknown[] {
  const { zooms, minor, major } = spec.width;
  if (zooms.length !== minor.length || zooms.length !== major.length || zooms.length < 1) {
    throw new Error(`lineHierarchy: ${spec.family} width stops must be the same non-zero length`);
  }
  const imp = importanceExpression(spec.importance);
  const ws = spec.widthScale;
  const scaleExpr = ws ? ["match", ["to-string", ["get", ws.field]], ...Object.entries(ws.values).flatMap(([k, v]) => [k, v]), ws.fallback ?? 1] : null;
  const stop = (i: number) => {
    const w = minor[i] === major[i] ? minor[i] : ["interpolate", ["linear"], imp, 0, r2(minor[i]), 1, r2(major[i])];
    return scaleExpr ? ["*", scaleExpr, w] : w;
  };
  if (zooms.length === 1) return ["interpolate", ["linear"], ["zoom"], zooms[0], stop(0), zooms[0] + 1, stop(0)];
  return ["interpolate", ["linear"], ["zoom"], ...zooms.flatMap((z, i) => [z, stop(i)])];
}

/**
 * line-width for a layer that is ALREADY split by tier (one layer per voltage
 * class): the same stops at one fixed importance, zoom-only. A zoom-only width
 * is a per-frame uniform, not a per-vertex attribute — the cheapest form, so
 * class-split layers (the power grid) use this (all-line-layers bench
 * 2026-12-16: per-feature widths on ~250k grid vertices cost a frame tick in
 * software GL for a within-class nuance).
 */
export function tierWidthExpression(spec: LineStyleSpec, importance: number): unknown[] {
  const { zooms, minor, major } = spec.width;
  const k = clamp01(importance);
  const ws = zooms.map((_, i) => r2(minor[i] + (major[i] - minor[i]) * k));
  if (zooms.length === 1) return ["interpolate", ["linear"], ["zoom"], zooms[0], ws[0], zooms[0] + 1, ws[0]];
  return ["interpolate", ["linear"], ["zoom"], ...zooms.flatMap((z, i) => [z, ws[i]])];
}

/** The importance a voltage-class layer is drawn at (its class's lower bound, through the family's own rule). */
export const POWER_CLASS_IMPORTANCE = { hv: 0.8, mv: 0.45, low: 0.2, unknown: 0 } as const;

/**
 * line-opacity with the LOD fade. `base` is the layer's own opacity (a number
 * or a NON-zoom expression, e.g. a status match). Without `lod`, base as is.
 */
export function lineOpacityExpression(spec: LineStyleSpec, base: unknown = 1): unknown {
  const lod = spec.lod;
  if (!lod) return base;
  const imp = importanceExpression(spec.importance);
  // importance 0 → minorOpacity, importance ≥ 0.6 → 1 (a trunk never fades)
  const fade = ["interpolate", ["linear"], imp, 0, r2(lod.minorOpacity), 0.6, 1];
  const low = ["*", base, fade];
  return ["interpolate", ["linear"], ["zoom"], lod.from, low, Math.max(lod.full, lod.from + 0.01), base];
}

/**
 * Multiply an opacity value by k WITHOUT breaking the zoom rule: a top-level
 * zoom interpolate/step has each OUTPUT scaled; anything else is wrapped.
 * Used by the trace dim (set once on tap, restored on clear).
 */
export function scaleOpacity(expr: unknown, k: number): unknown {
  if (expr == null) return k;
  if (typeof expr === "number") return r2(expr * k);
  if (Array.isArray(expr) && (expr[0] === "interpolate" || expr[0] === "interpolate-hcl" || expr[0] === "interpolate-lab")
      && Array.isArray(expr[2]) && expr[2][0] === "zoom") {
    const out = expr.slice(0, 3);
    for (let i = 3; i < expr.length; i += 2) out.push(expr[i], scaleOpacity(expr[i + 1], k));
    return out;
  }
  if (Array.isArray(expr) && expr[0] === "step" && Array.isArray(expr[1]) && expr[1][0] === "zoom") {
    const out: unknown[] = [expr[0], expr[1], scaleOpacity(expr[2], k)];
    for (let i = 3; i < expr.length; i += 2) out.push(expr[i], scaleOpacity(expr[i + 1], k));
    return out;
  }
  return ["*", k, expr];
}

// ── halo + labels ────────────────────────────────────────────────────────────

/** Thin light casing for DARK lines (crude near-black, oil brown) so they read
 *  over satellite imagery. Returns a full layer def drawn UNDER `core`. */
export function haloLayerDef(core: { id: string; source: string; "source-layer"?: string; minzoom?: number; maxzoom?: number },
  spec: LineStyleSpec, opts: { filter?: unknown; color?: string; extraPx?: number; opacity?: number } = {}): Record<string, unknown> {
  const extra = opts.extraPx ?? 1.6;
  const grown: LineStyleSpec = { ...spec, width: { zooms: spec.width.zooms, minor: spec.width.minor.map((w) => w + extra), major: spec.width.major.map((w) => w + extra) } };
  const def: Record<string, unknown> = {
    id: `${core.id}-halo`, type: "line", source: core.source,
    layout: { "line-cap": "butt", "line-join": "round" },
    paint: {
      "line-color": opts.color ?? "rgba(241,245,249,0.9)",
      "line-width": lineWidthExpression(grown),
      "line-opacity": lineOpacityExpression(spec, opts.opacity ?? 0.45),
      "line-blur": 0.4,
    },
  };
  if (core["source-layer"]) def["source-layer"] = core["source-layer"];
  if (core.minzoom != null) def.minzoom = core.minzoom;
  if (core.maxzoom != null) def.maxzoom = core.maxzoom;
  if (opts.filter) def.filter = opts.filter;
  return def;
}

export const LINE_LABEL_FONT = ["Open Sans Semibold"];

/** Line-placed labels, collision-culled; trunks win collisions (sort key by importance). */
export function lineLabelLayerDef(id: string, source: string, spec: LineStyleSpec,
  opts: { sourceLayer?: string; minzoom?: number; minImportance?: number; color?: string; filter?: unknown } = {}): Record<string, unknown> | null {
  if (!spec.labelField) return null;
  const imp = importanceExpression(spec.importance);
  const f = spec.labelField;
  const minImp = opts.minImportance ?? 0.5;
  const base = ["all", ["has", f], [">=", imp, minImp]];
  const def: Record<string, unknown> = {
    id, type: "symbol", source,
    minzoom: opts.minzoom ?? 8,
    filter: opts.filter ? ["all", base, opts.filter] : base,
    layout: {
      "symbol-placement": "line",
      "symbol-spacing": 420,
      "symbol-sort-key": ["-", 1, imp], // lower key places first: the trunk's name wins
      "text-field": ["get", f],
      "text-font": LINE_LABEL_FONT,
      "text-size": ["interpolate", ["linear"], ["zoom"], 8, 9.5, 13, 11.5],
      "text-max-angle": 30,
      "text-padding": 6,
      "text-allow-overlap": false,
      "text-ignore-placement": false,
      "text-optional": false,
    },
    paint: {
      "text-color": opts.color ?? "#e2e8f0",
      "text-halo-color": "rgba(5,10,19,0.9)",
      "text-halo-width": 1.3,
    },
  };
  if (opts.sourceLayer) def["source-layer"] = opts.sourceLayer;
  return def;
}

// ── registry ─────────────────────────────────────────────────────────────────

interface Entry { pattern: RegExp | string; spec: LineStyleSpec }
const REGISTRY: Entry[] = [];

/** Register a line style for every style layer id matching `pattern`. Returns the spec (for chaining). */
export function registerLineStyle(pattern: RegExp | string, spec: LineStyleSpec): LineStyleSpec {
  const key = String(pattern);
  const i = REGISTRY.findIndex((e) => String(e.pattern) === key);
  if (i >= 0) REGISTRY[i] = { pattern, spec }; else REGISTRY.push({ pattern, spec });
  return spec;
}

/** The spec registered for a style layer id, or null (an unregistered line keeps its own style). */
export function lineSpecFor(layerId: string): LineStyleSpec | null {
  for (const e of REGISTRY) {
    if (typeof e.pattern === "string" ? e.pattern === layerId : e.pattern.test(layerId)) return e.spec;
  }
  return null;
}

/** Registered families, for the Legend / docs. */
export function registeredLineStyles(): ReadonlyArray<{ pattern: string; spec: LineStyleSpec }> {
  return REGISTRY.map((e) => ({ pattern: String(e.pattern), spec: e.spec }));
}

// ── the built-in families ───────────────────────────────────────────────────

/** Part 15.1 conventions, stated once (the Legend and new layers read these words). */
export const LINE_FAMILY_CONVENTIONS: Readonly<Record<string, string>> = {
  power: "Power lines: yellow ≥230 kV, sky 100–230 kV, light grey <100 kV; voltage untagged = violet dashed; a line tagged with two voltages is drawn at the higher; width grows with voltage.",
  pipeline: "Pipelines: colour = what it carries (crude near-black and oil dark brown, drawn slightly heavier with a light halo; gas orange); dashed/dotted = not operating, in the type's own colour; width grows with diameter / trunk class.",
  cable: "Submarine cables: cyan fibre, violet telephone, magenta telecom, amber power; dashed = disused, dotted = planned; thinner than pipelines and never solid-black.",
  boundary: "Borders: grey; time zones: violet; both stay thin reference lines under the infrastructure.",
};

const POWER_BASE: LineStyleSpec = {
  family: "power", label: "Power line",
  importance: { kind: "numeric", field: "voltage", stops: [[33000, 0.1], [69000, 0.25], [138000, 0.45], [230000, 0.62], [345000, 0.8], [500000, 0.95], [765000, 1]], list: true },
  width: { zooms: [3, 7, 12], minor: [0.5, 0.7, 1.0], major: [1.4, 2.4, 3.8] },
  lod: { from: 6, full: 9, minorOpacity: 0.35 },
  trace: { keys: ["name", "ref"] },
  labelField: "name",
};

/** HIFLD transmission (voltage normalised to volts at ingest, same thresholds). Registered
 *  BEFORE the OSM pattern, which would also match "powergrid_hifld-…". */
export const HIFLD_LINE_STYLE = registerLineStyle(/^powergrid_hifld-(hv|mv|low|unknown)$/, {
  ...POWER_BASE,
  trace: { keys: ["ID", "id", "name", "NAME"] },
  labelField: undefined,
});

/** OSM power lines (voltage tag, volts). Untagged → 0, never guessed. */
export const POWER_LINE_STYLE = registerLineStyle(/^powergrid_.+-(hv|mv|low|unknown)$/, POWER_BASE);

/** Pipelines: diameter (mm) where published, else the build's catalogued trunk class (tr: 2 major, 1 trunk, 0 local). */
export const PIPELINE_LINE_STYLE = registerLineStyle(/^pipelines-line$/, {
  family: "pipeline", label: "Pipeline",
  importance: { kind: "first", rules: [
    { kind: "numeric", field: "d", stops: [[100, 0.15], [300, 0.45], [700, 0.85], [1000, 1]] },
    { kind: "match", field: "tr", values: { "2": 0.85, "1": 0.55, "0": 0 }, fallback: 0 },
  ] },
  width: { zooms: [2, 7, 12], minor: [0.4, 0.9, 1.8], major: [1.3, 2.5, 3.8] },
  lod: { from: 5, full: 8, minorOpacity: 0.3 },
  widthScale: { field: "c", values: { crude: 1.25, oil: 1.2 }, fallback: 1 },
  trace: { keys: ["n", "sid", "id"] },
  labelField: "n",
});

/** Submarine cables: power cables by voltage; telecom has no numeric field → one tier; untagged/other lowest. */
export const CABLE_LINE_STYLE = registerLineStyle(/^submarine-cables-/, {
  family: "cable", label: "Submarine cable",
  importance: { kind: "first", rules: [
    { kind: "numeric", field: "v", stops: [[33000, 0.3], [150000, 0.6], [400000, 0.9], [525000, 1]] },
    { kind: "match", field: "t", values: { fibre: 0.6, telephone: 0.5, telecom: 0.6, power: 0.5, other: 0.1, untagged: 0 }, fallback: 0 },
  ] },
  width: { zooms: [2, 8, 14], minor: [0.5, 1.0, 1.6], major: [0.9, 1.8, 2.8] },
  trace: { keys: ["tg", "s", "n", "id"] },
  labelField: "n",
});

/** The one Legend line every line layer shares (the hierarchy and the tap-to-trace, in words). */
export const LINE_HIERARCHY_LEGEND_NOTE =
  "Line width = importance from the source's own field (voltage, pipe diameter or trunk class); untagged lines are drawn thinnest, never guessed. Minor lines fade when zoomed out. Tap any line to trace it end to end: the rest dims and its card lists what its ends connect to.";

/** Dark pipeline classes that get the imagery halo (Part 15.1). */
export const DARK_PIPE_CLASSES: readonly string[] = ["crude", "oil"];
