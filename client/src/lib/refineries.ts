// US petroleum refineries layer: symbol per KIND (what units EIA publishes for
// the plant), colour per published crude-distillation capacity class, the
// legend tables, the click card and the MapLibre add/remove for the
// `refineries` layer (RAW reference geography; no predictive claim).
//
// One source of truth: the map's icon-image and icon-color expressions, the
// legend rows and the card labels are all built from the tables below and the
// shared icon registry (lib/mapIcons.ts, SYMBOLS NOT DOTS).
//
// Data: client/public/refineries/refineries.json, built by
// scripts/refineries_build.py from EIA's Refinery Capacity Report (Form
// EIA-820, public domain) with locations from EIA's Energy Atlas refinery
// layer (2021 edition) and, where noted per refinery, EPA's GHGRP facility
// location. Every capacity on the card is a value EIA publishes for that
// refinery, in EIA's unit. Pipeline lines named on the card are the nearest
// EIA-mapped line of each class (by geometry distance); SO2 is offered only as
// "view the SO2 layer here", never as an emissions figure.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/refineries.test.ts`.

import { titleCaseName } from "./cardText.ts";
import { fmtKm, getUnits, type UnitSystem } from "./units.ts";

export type RefineryKind = "conversion" | "simple" | "downstream";
export type RefineryCapClass = "idle" | "lt50" | "50to150" | "150to300" | "ge300" | "none";

export const REFINERY_KIND_ORDER: readonly RefineryKind[] = ["conversion", "simple", "downstream"];
export const REFINERY_CAP_ORDER: readonly RefineryCapClass[] = ["ge300", "150to300", "50to150", "lt50", "idle", "none"];

export const REFINERY_KIND_LABEL: Readonly<Record<RefineryKind, string>> = {
  conversion: "Refinery with cracking or coking units (EIA)",
  simple: "Refinery, no cracking or coking units published",
  downstream: "Plant in EIA's refinery list, no crude distillation",
};
export const REFINERY_KIND_ICON: Readonly<Record<RefineryKind, string>> = {
  conversion: "vt-refinery", simple: "vt-refinery-simple", downstream: "vt-refinery-downstream",
};
export const REFINERY_CAP_LABEL: Readonly<Record<RefineryCapClass, string>> = {
  ge300: "Crude capacity 300,000+ barrels/day",
  "150to300": "Crude capacity 150,000-300,000 barrels/day",
  "50to150": "Crude capacity 50,000-150,000 barrels/day",
  lt50: "Crude capacity under 50,000 barrels/day",
  idle: "Idle: zero operating capacity on 1 January",
  none: "No crude distillation capacity",
};
/** Sequential warm ramp for capacity; slate for idle and for no crude unit. */
export const REFINERY_CAP_COLOR: Readonly<Record<RefineryCapClass, string>> = {
  ge300: "#ef4444", "150to300": "#f97316", "50to150": "#f59e0b", lt50: "#fde047", idle: "#94a3b8", none: "#a78bfa",
};
export const PIPE_CLASS_LABEL: Readonly<Record<string, string>> = {
  crude: "Crude oil trunk line", products: "Petroleum products line", hgl: "Hydrocarbon gas liquids line", gas: "Natural gas line",
};

/** Declared feature cap (RENDERING & MOTION LAW IV); equals the build's MAX_FEATURES. */
export const REFINERY_MAX_FEATURES = 400;
/** ~130 points of ~20 px icons: no GPU texture beyond the shared icon atlas; the GeoJSON is ~140 KB. */
export const REFINERY_VRAM_BUDGET_BYTES = 512 * 1024;
export const REFINERY_SOURCE_ID = "refineries";
export const REFINERY_LAYER_ID = "refineries";
export const REFINERY_DATA_URL = "/refineries/refineries.json";
export const REFINERY_ATTRIBUTION = "US EIA Refinery Capacity Report (Form EIA-820) · EIA Energy Atlas · EPA GHGRP";
export const REFINERY_SOURCE_URL = "https://www.eia.gov/petroleum/refinerycapacity/";
export const NOT_PUBLISHED_BY_EIA = "not published by EIA";
export const REFINERY_NOT_SHOWN_NOTE =
  "Throughput, outages and emissions are not shown: EIA publishes capacity, not what each plant runs.";

export function isKind(v: unknown): v is RefineryKind {
  return typeof v === "string" && (REFINERY_KIND_ORDER as readonly string[]).includes(v);
}
export function isCapClass(v: unknown): v is RefineryCapClass {
  return typeof v === "string" && (REFINERY_CAP_ORDER as readonly string[]).includes(v);
}

export function refineryIconExpression(): unknown[] {
  return ["match", ["get", "k"], ...REFINERY_KIND_ORDER.flatMap((k) => [k, REFINERY_KIND_ICON[k]]), REFINERY_KIND_ICON.simple];
}
export function refineryColorExpression(): unknown[] {
  return ["match", ["get", "cc"], ...REFINERY_CAP_ORDER.flatMap((c) => [c, REFINERY_CAP_COLOR[c]]), REFINERY_CAP_COLOR.none];
}

export function refineryLayerDef(): Record<string, unknown> {
  return {
    id: REFINERY_LAYER_ID, type: "symbol", source: REFINERY_SOURCE_ID,
    layout: {
      "icon-image": refineryIconExpression(),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.34, 6, 0.48, 10, 0.66, 14, 0.8],
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      // bigger plants draw on top where symbols touch (Gulf Coast clusters)
      // (half decades of capacity: MapLibre draws every distinct key separately)
      "symbol-sort-key": ["-", 0, ["round", ["*", 2, ["log10", ["+", 1, ["coalesce", ["get", "cd"], ["get", "sd"], 0]]]]]],
    },
    paint: { "icon-color": refineryColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface RefineryMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** A symbol layer: lib/drapeOrder.ts keeps it above every line and fill, so no beforeId. */
export function addRefineryLayer(map: RefineryMap, data: unknown): void {
  if (!map.getSource(REFINERY_SOURCE_ID)) map.addSource(REFINERY_SOURCE_ID, { type: "geojson", data, attribution: REFINERY_ATTRIBUTION });
  if (!map.getLayer(REFINERY_LAYER_ID)) map.addLayer(refineryLayerDef());
}

/** Teardown on toggle-off (Law IV); false when the style is already gone (page leaving). */
export function removeRefineryLayer(map: RefineryMap): boolean {
  try {
    if (map.getLayer(REFINERY_LAYER_ID)) map.removeLayer(REFINERY_LAYER_ID);
    if (map.getSource(REFINERY_SOURCE_ID)) map.removeSource(REFINERY_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────
export type RefineryProps = Record<string, unknown>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const num = (v: unknown): number | null => {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
};
/** MapLibre stringifies nested arrays/objects in feature properties; accept both forms. */
function arr(v: unknown): unknown[] {
  if (Array.isArray(v)) return v;
  if (typeof v === "string" && v.startsWith("[")) {
    try { const x = JSON.parse(v); return Array.isArray(x) ? x : []; } catch { return []; }
  }
  return [];
}
const bbl = (n: number) => `${Math.round(n).toLocaleString("en-US")}`;

/** EIA's process label in sentence case, its own words ("CAT CRACKING: FRESH FEED" -> "Cat cracking: fresh feed"). */
export function processLabel(p: string): string {
  const s = p.toLowerCase().replace(/\(mmcfd\)/, "(MMcfd)").replace(/\bincldng\b/, "including").replace(/petcoke,market/, "petroleum coke, marketable");
  return s.charAt(0).toUpperCase() + s.slice(1);
}
/** Production capacity unit as EIA publishes it: sulfur in short tons/day, hydrogen in MMcfd, the rest barrels per stream day. */
export function productionUnit(p: string): string {
  if (/SULFUR/.test(p)) return "short tons/day";
  if (/HYDROGEN/.test(p)) return "million cubic feet/day";
  return "barrels/stream day";
}

/** The five US petroleum districts by their names (EIA numbers them "PADD 1" to "PADD 5"). */
const PADD_NAME: Readonly<Record<string, string>> = { "1": "East Coast", "2": "Midwest", "3": "Gulf Coast", "4": "Rocky Mountain", "5": "West Coast" };

export interface RefineryCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; stats: { label: string; value: string }[];
  sourceTag: string; sourceUrl: string;
}

export function refineryDetail(p: RefineryProps, asOf: string | null, units: UnitSystem = getUnits()): RefineryCard {
  const kind: RefineryKind = isKind(p.k) ? p.k : "simple";
  const cc: RefineryCapClass = isCapClass(p.cc) ? p.cc : "none";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  const yr = asOf ? `as of ${asOf}` : "report date not stated";
  const cd = num(p.cd), sd = num(p.sd), oc = num(p.oc), ocsd = num(p.ocsd), ic = num(p.ic), nsd = num(p.nsd);

  add("What it is", REFINERY_KIND_LABEL[kind]);
  add("Operator", titleCaseName(str(p.co)) || NOT_PUBLISHED_BY_EIA);
  add("Parent company", titleCaseName(str(p.corp)) || NOT_PUBLISHED_BY_EIA);
  add("Site", [titleCaseName(str(p.site)), str(p.st)].filter(Boolean).join(", "));
  add("Region", [PADD_NAME[str(p.padd) ?? ""], str(p.rd)].filter((x, i, a) => x && a.indexOf(x) === i).join(" · ") || null);
  if (cd != null || sd != null) {
    add("Crude distillation, operable", [cd != null ? `${bbl(cd)} barrels/calendar day` : null, sd != null ? `${bbl(sd)} barrels/stream day` : null].filter(Boolean).join(" · ") + ` (${yr})`);
  } else {
    add("Crude distillation", `none published (${yr})`);
  }
  if (oc != null || ocsd != null) add("Operating on 1 January", [oc != null ? `${bbl(oc)} barrels/calendar day` : null, ocsd != null ? `${bbl(ocsd)} barrels/stream day` : null].filter(Boolean).join(" · "));
  if (ic != null && ic > 0) add("Idle on 1 January", `${bbl(ic)} barrels/calendar day`);
  if (nsd != null) add("Projected operable, next year", `${bbl(nsd)} barrels/stream day (the operator's own projection)`);
  add("Throughput / utilisation", NOT_PUBLISHED_BY_EIA + " per refinery");

  const unitRows = arr(p.u).map((r) => arr(r)).filter((r) => typeof r[0] === "string");
  const prodRows = arr(p.p).map((r) => arr(r)).filter((r) => typeof r[0] === "string");
  const pipes = arr(p.pipes).filter((x): x is Record<string, unknown> => !!x && typeof x === "object" && !Array.isArray(x));

  const unitLines = unitRows.map((r) => {
    const c = num(r[1]), s = num(r[2]);
    return `  ${processLabel(String(r[0]))}: ${[c != null ? `${bbl(c)} barrels/calendar day` : null, s != null ? `${bbl(s)} barrels/stream day` : null].filter(Boolean).join(" · ")}`;
  });
  const prodLines = prodRows.map((r) => {
    const q = num(r[1]);
    return q == null ? null : `  ${processLabel(String(r[0])).replace(/ \((short tons\/day|MMcfd)\)/i, "")}: ${bbl(q)} ${productionUnit(String(r[0]))}`;
  }).filter(Boolean);
  const pipeLines = pipes.map((t) => {
    const km = num(t.km);
    const cls = PIPE_CLASS_LABEL[String(t.c)] || String(t.c);
    const who = [str(t.nm), titleCaseName(str(t.op))].filter(Boolean).join(", ");
    return `  ${cls}${who ? ` (${who})` : ""}: ${km != null ? fmtKm(km, km < 10 ? 1 : 0, units) : "distance not computed"}`;
  });
  add("Process units published", unitRows.length ? `${unitRows.length} (listed below)` : "none beyond crude distillation");

  const locSrc = str(p.ls) === "epa_ghgrp" ? "EPA facility location" : "EIA Energy Atlas refinery layer (2021 edition)";
  add("Location from", locSrc + (str(p.lp) === "complex" ? ", complex-level point (the site holds several plants)" : ""));
  add("Source", `EIA Refinery Capacity Report, Form EIA-820 (${yr})`);

  const stats: { label: string; value: string }[] = [];
  if (cd != null || sd != null) stats.push({ label: "Barrels a day", value: bbl((cd ?? sd)!) });
  stats.push({ label: "Units", value: String(unitRows.length) });
  if (str(p.st)) stats.push({ label: "State", value: String(p.st) });

  const body = [
    unitLines.length ? `Capacity of its other units (${yr}):\n${unitLines.join("\n")}` : null,
    prodLines.length ? `Production capacity:\n${prodLines.join("\n")}` : null,
    pipeLines.length
      ? `Nearest EIA-mapped pipeline of each class within ${fmtKm(25, 0, units)}:\n${pipeLines.join("\n")}\nDistance is to EIA's generalised line, not a surveyed pipe; it does not say the line serves this refinery.`
      : `No EIA-mapped pipeline within ${fmtKm(25, 0, units)}.`,
    `SO2: turn on the Sulfur dioxide layer to see the satellite SO2 column over this site. No emissions figure is inferred here.`,
    REFINERY_NOT_SHOWN_NOTE,
    "Source: U.S. Energy Information Administration (public domain).",
  ].filter(Boolean).join("\n\n");

  const title = str(p.site) ? `${titleCaseName(str(p.site))} refinery` : "Refinery";
  const subtitle = [titleCaseName(str(p.co)), REFINERY_CAP_LABEL[cc].replace(/^Crude capacity /, "")].filter(Boolean).join(" · ");
  return { title, subtitle, body, facts, stats, sourceTag: "EIA-820", sourceUrl: REFINERY_SOURCE_URL };
}

/** Status line: count, report date and what was not placed (RENDERING & MOTION LAW V). */
export function refineryStatusNote(doc: { meta?: { as_of?: string | null; counts?: { placed?: number; refineries_in_report?: number; not_placed?: number } } } | null): string {
  const m = doc?.meta || {};
  const c = m.counts || {};
  const np = c.not_placed ? `; ${c.not_placed} in the report could not be placed` : "";
  return `US refineries: ${c.placed ?? 0} of ${c.refineries_in_report ?? 0} in EIA's Refinery Capacity Report (capacity as of ${m.as_of || "n/a"})${np}. Symbol = what units EIA lists, colour = crude capacity.`;
}
