// Events on oil and gas assets (Map Master Prompt Part 5): US PHMSA pipeline incident
// reports and status changes between two of our builds, from the `asset_events`
// tileset (scripts/asset_events_build.py; tileset contract v1.1), served with the site from
// client/public/tiles (about 6 MB, read a tile at a time, only while the layer is on) with a
// meta file of counts and dates beside it.
//
// RAW, NOT SIGNALS: every point is a dated record a regulator published, or a change
// between two of our dataset versions, shown as-is with its source and date. Nothing
// here says what an event means ("likely outage" would be a SIGNAL under the ROOT
// VALIDATION LADDER, labelled unvalidated until it passes gate 1; none is produced).
//
// One source of truth: icon and colour expressions, the Legend rows and the card come
// from the tables below, the icon registry and the shared status registry.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/assetEvents.test.ts`.

import { tokenColor } from "./designTokens.ts";
import { WELL_STATUS_COLOR, WELL_STATUS_LABEL, isWellStatus } from "./assetStatus.ts";

export const ASSET_EVENT_MAX_FEATURES = 100000;   // = MAX_FEATURES in scripts/asset_events_build.py
export const ASSET_EVENT_TILESET_ID = "asset_events";
export const ASSET_EVENT_TILES = "asset_events.pmtiles";
export const ASSET_EVENT_META = "asset_events.meta.json";
/** Zooms from which reports enter the tiles (scripts/asset_events_build.py): a death or injury, then every report. */
export const ASSET_EVENT_ZOOMS = { serious: 0, all: 4, max: 10 } as const;
export const ASSET_EVENT_SOURCE_ID = "asset-events";
export const INCIDENT_LAYER_ID = "asset-events-incidents";
export const CHANGE_LAYER_ID = "asset-events-changes";
export const ASSET_EVENT_ATTRIBUTION = "US PHMSA pipeline incident reports (public domain)";
export const RAW_NOTE = "Raw record as reported, not an interpretation. Shown with its source and date; no outage or impact is inferred.";

export type IncidentSystem = "hl" | "gt";
export const INCIDENT_ICON: Readonly<Record<IncidentSystem, string>> = { hl: "vt-incident-liquid", gt: "vt-incident-gas" };
export const INCIDENT_SYSTEM_LABEL: Readonly<Record<IncidentSystem, string>> = {
  hl: "Hazardous liquid pipeline accident (oil, products, NGL, CO₂)",
  gt: "Gas transmission or gathering pipeline incident",
};
/** Colour = the consequence the operator reported: a death or an in-patient injury (PHMSA's "serious"), or not. */
export const INCIDENT_COLOR = { serious: tokenColor("--accent-orange"), other: tokenColor("--text-secondary") } as const;
export const INCIDENT_COLOR_LABEL = { serious: "A death or an in-patient injury reported", other: "No death or in-patient injury reported" } as const;
export const CHANGE_ICON = "vt-status-change";

export function incidentLayerDef(): Record<string, unknown> {
  return {
    id: INCIDENT_LAYER_ID, type: "symbol", source: ASSET_EVENT_SOURCE_ID, "source-layer": "pipeline_incidents",
    layout: {
      "icon-image": ["match", ["get", "system"], "hl", INCIDENT_ICON.hl, "gt", INCIDENT_ICON.gt, INCIDENT_ICON.hl],
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.28, 8, 0.38, 14, 0.55],
      "icon-allow-overlap": ["step", ["zoom"], false, 8, true],
      "icon-ignore-placement": ["step", ["zoom"], false, 8, true],
      "symbol-sort-key": ["case", ["get", "serious"], 0, 1],
    },
    paint: { "icon-color": ["case", ["==", ["get", "serious"], true], INCIDENT_COLOR.serious, INCIDENT_COLOR.other],
      "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}
export function changeLayerDef(): Record<string, unknown> {
  return {
    id: CHANGE_LAYER_ID, type: "symbol", source: ASSET_EVENT_SOURCE_ID, "source-layer": "status_changes",
    layout: { "icon-image": CHANGE_ICON, "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.3, 14, 0.55], "icon-allow-overlap": true },
    paint: { "icon-color": ["match", ["coalesce", ["get", "to_status"], "unknown"],
      ...Object.entries(WELL_STATUS_COLOR).filter(([s]) => s !== "unknown").flatMap(([s, c]) => [s, c]), WELL_STATUS_COLOR.unknown],
    "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface EventMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}
// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
export const maxFeatures = ASSET_EVENT_MAX_FEATURES;
/** MB: point tiles in view (largest tile 247 KB at z4) and three symbols. */
export const vramBudget = 8;
let attached: EventMap | null = null;
/** Teardown on toggle-off: removes this layer's style layers and source from the map it was added to. Idempotent. */
export function dispose(): void {
  if (attached) removeAssetEventLayers(attached);
  attached = null;
}

/** The served meta file (scripts/asset_events_build.py publish); only the fields read here. */
export interface AssetEventMeta {
  built_at: string; source_date?: string | null; summary?: { count: number; newest?: string };
  tileset: { sublayers: Array<{ id: string; feature_count: number }> };
}
export const assetEventCount = (m: AssetEventMeta | null | undefined, id: string): number =>
  (m?.tileset?.sublayers ?? []).filter((s) => s.id === id).reduce((n, s) => n + (s.feature_count || 0), 0);
/** Status line (Law V) from the served meta file. The page appends the data's date and age (lib/datasetAge.ts);
 *  that date is PHMSA's own file date, so a portal copy that lags is visible. */
export function assetEventStatusLine(m: AssetEventMeta | null | undefined): string {
  if (!m) return "Pipeline incidents: the counts file could not be read.";
  const inc = assetEventCount(m, "pipeline_incidents"), ch = assetEventCount(m, "status_changes");
  return [
    `Pipeline incidents: ${inc.toLocaleString("en-US")} PHMSA reports since 2010${ch ? `; ${ch.toLocaleString("en-US")} status changes between our builds` : ""}`,
    m.summary?.newest ? `newest report ${m.summary.newest}` : null,
    `below zoom ${ASSET_EVENT_ZOOMS.all}, only reports with a death or injury`,
    "raw records as filed, nothing inferred.",
  ].filter(Boolean).join(" · ");
}

/** The vector source for an archive at `url` (an absolute http address, without the pmtiles scheme). */
export function assetEventSource(url: string): Record<string, unknown> {
  return { type: "vector", url: `pmtiles://${url}`, minzoom: 0, maxzoom: ASSET_EVENT_ZOOMS.max };
}

/** `source` = assetEventSource(...); `withChanges` when the meta file lists the status_changes sublayer. */
export function addAssetEventLayers(map: EventMap, source: Record<string, unknown>, withChanges = false): void {
  attached = map;
  if (!map.getSource(ASSET_EVENT_SOURCE_ID)) map.addSource(ASSET_EVENT_SOURCE_ID, { ...source, attribution: ASSET_EVENT_ATTRIBUTION });
  if (!map.getLayer(INCIDENT_LAYER_ID)) map.addLayer(incidentLayerDef());
  if (withChanges && !map.getLayer(CHANGE_LAYER_ID)) map.addLayer(changeLayerDef());
}
export function removeAssetEventLayers(map: EventMap): boolean {
  try {
    for (const id of [CHANGE_LAYER_ID, INCIDENT_LAYER_ID]) if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(ASSET_EVENT_SOURCE_ID)) map.removeSource(ASSET_EVENT_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

export function assetEventLegendRows(withChanges = false): { icon: string; color: string; label: string; key: string }[] {
  return [
    { key: "hl", icon: INCIDENT_ICON.hl, color: INCIDENT_COLOR.other, label: INCIDENT_SYSTEM_LABEL.hl },
    { key: "gt", icon: INCIDENT_ICON.gt, color: INCIDENT_COLOR.other, label: INCIDENT_SYSTEM_LABEL.gt },
    { key: "serious", icon: INCIDENT_ICON.hl, color: INCIDENT_COLOR.serious, label: INCIDENT_COLOR_LABEL.serious },
    ...(withChanges ? [{ key: "change", icon: CHANGE_ICON, color: WELL_STATUS_COLOR.unknown, label: "Status changed between two of our builds (colour = new status)" }] : []),
  ];
}

// ── card ────────────────────────────────────────────────────────────────────
export type EventProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const n0 = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : str(v) != null && Number.isFinite(Number(v)) ? Number(v) : null);
export interface EventCard { title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string }

export function incidentDetail(p: EventProps): EventCard {
  const sys: IncidentSystem = p.system === "gt" ? "gt" : "hl";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("What was reported", INCIDENT_SYSTEM_LABEL[sys]);
  add("When (local, as reported)", str(p.when));
  add("Operator", str(p.op));
  add("Pipeline / facility", str(p.fac));
  add("Where", [str(p.place), str(p.shore)?.toLowerCase()].filter(Boolean).join(" · ") || null);
  add("Commodity", str(p.commodity));
  const rel = n0(p.release);
  add("Released (unintentional)", rel != null ? `${rel.toLocaleString("en-US")} ${p.unit === "mcf" ? "thousand cubic feet (mcf)" : "barrels"}` : null);
  add("Cause (as reported)", [str(p.cause), str(p.cause_detail)].filter(Boolean).join(": ") || null);
  add("System part", str(p.part));
  const fatal = n0(p.fatal), injure = n0(p.injure);
  add("Deaths / injuries", fatal != null || injure != null ? `${fatal ?? 0} / ${injure ?? 0}` : null);
  const usd = n0(p.prop_usd);
  add("Property damage (reported estimate)", usd != null ? `US$${Math.round(usd).toLocaleString("en-US")} (nominal)` : null);
  add("NRC report", str(p.nrc));
  add("PHMSA report", str(p.sid));
  add("Source", "US PHMSA operator report (public domain)");
  return {
    title: `${sys === "hl" ? "Pipeline accident" : "Pipeline incident"}${str(p.when) ? `, ${str(p.when)!.slice(0, 10)}` : ""}`,
    subtitle: [INCIDENT_SYSTEM_LABEL[sys].split(" (")[0], p.serious === true ? INCIDENT_COLOR_LABEL.serious : null].filter(Boolean).join(" · "),
    body: [RAW_NOTE, p.lonfix === true ? "The report's longitude was filed without its minus sign, which would put it in Asia; we restored the sign." : null,
      "Personal names on the report forms are not shown."].filter(Boolean).join("\n\n"),
    facts, sourceTag: "PHMSA", sourceUrl: "https://data.transportation.gov/d/27nc-rsge",
  };
}

export function changeDetail(p: EventProps): EventCard {
  const from = isWellStatus(p.from_status) ? WELL_STATUS_LABEL[p.from_status] : null;
  const to = isWellStatus(p.to_status) ? WELL_STATUS_LABEL[p.to_status] : null;
  const what = p.change === "added" ? "Newly listed by the source" : p.change === "removed" ? "No longer listed by the source" : "Status changed";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("What changed", what);
  add("Layer", str(p.layer));
  add("Asset", str(p.n));
  add("Before", from);
  add("After", to);
  add("Between our builds", str(p.prev_build) && str(p.this_build) ? `${str(p.prev_build)} and ${str(p.this_build)}` : null);
  add("Source id", str(p.asset_source));
  return {
    title: `${what}${str(p.n) ? `: ${str(p.n)}` : ""}`, subtitle: `Detected between two dataset versions · ${str(p.layer) || "assets"}`,
    body: [RAW_NOTE, "The change happened at some time between the two build dates; the source does not give a closer date.",
      p.change === "removed" ? "A record leaving the source is not a claim about the asset itself." : null].filter(Boolean).join("\n\n"),
    facts, sourceTag: "OUR BUILDS", sourceUrl: "https://github.com/mctils12-arch/voltradeai",
  };
}
