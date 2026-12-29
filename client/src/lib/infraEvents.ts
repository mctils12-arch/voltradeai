// Historic infrastructure events on the /data map (map work order Part 5, first
// shipped form, 2026-12-28). Data: client/public/infra/infra_events.json, built
// by scripts/infra_events_build.py from datacore/infra_events.json.
//
// Each event (Nord Stream 2022, Balticconnector 2023, the 2024 Red Sea cuts, the
// Nov 2024 Baltic cuts, Estlink 2) is what NAMED SOURCES reported, each claim
// citing the page it was read at. Nothing here is detected by us.
//
// POSITIONS. A filled burst is a position an authority published (the Nord
// Stream leaks, from the Danish and Swedish navigational warnings). An outlined
// burst is the Wikidata point of the place or sea area the reports name — NOT
// the damage position — and its card says so. An event whose sources name no
// place has no marker.
//
// ATTRIBUTION. Who did it is never stated as fact: the card shows the record's
// attribution text, which says who reported, alleged or found what (the builder
// refuses a record whose text does not). Only a court finding is stated plainly.
//
// TIME. The layer follows the global time axis (lib/timeAxis): scrubbing the
// Time Machine to a date shows only events up to it, and events of the last 30
// days before it draw larger, so moving across an event's date makes it appear.
// LIVE shows them all.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/infraEvents.test.ts`.

import type { TimeAxisState } from "./timeAxis.js";

export type InfraAsset = "gas_pipeline" | "oil_pipeline" | "telecom_cable" | "power_cable";
export type InfraState = "operational" | "planned" | "idle" | "abandoned" | "damaged";
export type InfraKind = "sabotage" | "anchor_damage" | "cable_cut" | "rupture" | "spill";

export interface InfraSource { publisher: string; title?: string; url: string; published?: string | null; read_at: string; note?: string }
export interface InfraEvent {
  id: string; name: string; kind: InfraKind; date: string; t: number; where: string; what: string;
  attribution: string; primary_asset: InfraAsset;
  assets: { name: string; type: InfraAsset; state_after: InfraState; note?: string; source: string }[];
  timeline: { date: string; text: string; source: string }[];
  sites: { label: string; basis: "official" | "named_area"; notice?: string; as_written?: string; wd?: string }[];
  sources: Record<string, InfraSource>;
}
export interface InfraDoc {
  compiled?: string; reviewed?: string; count?: number; with_site?: number; site_count?: number; official_sites?: number;
  events: InfraEvent[];
  sites: { type: "FeatureCollection"; features: unknown[] };
}

export const INFRA_SOURCE_ID = "infra-events";
export const INFRA_LAYER_ID = "infra-events-pt";
export const INFRA_ICON_OFFICIAL = "vt-infra-event";
export const INFRA_ICON_AREA = "vt-infra-event-area";
/** Law IV: a curated record of a few dozen events; the cap only guards a bad file. */
export const INFRA_MAX_FEATURES = 2000;
/** Law IV: one GeoJSON point source and one symbol layer; no textures of its own (icons are in the shared atlas). */
export const INFRA_VRAM_BUDGET_BYTES = 256 * 1024;
/** Events this close before the axis instant draw larger ("it just happened"). */
export const INFRA_RECENT_MS = 30 * 86_400_000;

/** Colour = what was hit (the symbol already says "an event"). Not the DESIGN.md palette: data colours. */
export const INFRA_ASSET_COLOR: Record<InfraAsset, string> = {
  gas_pipeline: "#f97316",
  oil_pipeline: "#a3a3a3",
  telecom_cable: "#22d3ee",
  power_cable: "#facc15",
};
export const INFRA_ASSET_LABEL: Record<InfraAsset, string> = {
  gas_pipeline: "Gas pipeline", oil_pipeline: "Oil pipeline", telecom_cable: "Telecom cable", power_cable: "Power cable",
};
export const INFRA_KIND_LABEL: Record<InfraKind, string> = {
  sabotage: "Explosion (reported sabotage)", anchor_damage: "Anchor damage (reported)", cable_cut: "Cable cut",
  rupture: "Rupture", spill: "Spill",
};
/** Part 4.2's five status buckets, in words. */
export const INFRA_STATE_LABEL: Record<InfraState, string> = {
  operational: "operational", planned: "planned", idle: "idle / out of service", abandoned: "abandoned", damaged: "damaged",
};
export const INFRA_LEGEND_OFFICIAL = "Filled: a position an authority published";
export const INFRA_LEGEND_AREA = "Outlined: the place or sea area the reports name, not the damage position";
export const NOT_DETECTED = "reported by the sources on the card; not detected by us";

// ── time axis ───────────────────────────────────────────────────────────────

/** The layer's filter for the axis: everything when LIVE, events up to the instant when HISTORICAL. */
export function infraEventFilter(axis: TimeAxisState): unknown[] | null {
  return axis.mode === "historical" ? ["<=", ["get", "t"], axis.atMs] : null;
}

/** Icon size: events of the last 30 days before a historical instant draw larger. */
export function infraEventSize(axis: TimeAxisState): unknown[] {
  const stops: [number, number, number][] = [[2, 0.5, 0.8], [6, 0.65, 0.95], [10, 0.8, 1.1]]; // zoom, normal, recent
  const out: unknown[] = ["interpolate", ["linear"], ["zoom"]];
  // MapLibre allows one zoom interpolate per expression, so the "recent" choice sits inside each stop
  const recent = axis.mode === "historical" ? [">=", ["get", "t"], axis.atMs - INFRA_RECENT_MS] : null;
  for (const [z, n, r] of stops) out.push(z, recent ? ["case", recent, r, n] : n);
  return out;
}

/** How many events the axis shows (for the status line). */
export function infraEventsVisible(doc: InfraDoc | null | undefined, axis: TimeAxisState): number {
  const ev = doc?.events || [];
  return axis.mode === "historical" ? ev.filter((e) => e.t <= axis.atMs).length : ev.length;
}

// ── card ────────────────────────────────────────────────────────────────────

export interface InfraCard {
  title: string; subtitle: string; body: string; peek: string;
  stats: { label: string; value: string }[];
  facts: { label: string; value: string }[];
  links: { label: string; href: string }[];
  sourceTag: string; sourceUrl: string;
}

const pub = (s: InfraSource | undefined): string => (s ? s.publisher : "source not listed");

/** The card of an event; `siteLabel` names the tapped marker's site (its basis decides the position line). */
export function infraEventCard(eid: unknown, doc: InfraDoc | null | undefined, siteLabel?: unknown, others: string[] = []): InfraCard | null {
  const e = (doc?.events || []).find((x) => x.id === String(eid));
  if (!e) return null;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("What happened", e.what);
  add("Where (reports' words)", e.where);
  add("Who did it", e.attribution);
  // what the sources say was damaged is numbered as hit; a line that came through is listed apart ("intact")
  const hit = e.assets.filter((a) => a.state_after === "damaged" || /\brepaired\b/i.test(a.note ?? "")); // repaired: it was hit first
  e.assets.forEach((a) => add(!hit.includes(a) ? (hit.length ? "Not hit" : "Asset") : hit.length > 1 ? `Hit ${hit.indexOf(a) + 1}` : "Hit",
    `${a.name} (${INFRA_ASSET_LABEL[a.type]}): ${INFRA_STATE_LABEL[a.state_after]} after the event${a.note ? `, ${a.note}` : ""} (${pub(e.sources[a.source])})`));
  const site = e.sites.find((s) => s.label === String(siteLabel ?? "")) || e.sites[0];
  if (site) add("This marker", site.basis === "official"
    ? `${site.label}: the position published in ${site.notice}${site.as_written ? ` (${site.as_written})` : ""}.`
    : `${site.label}: the Wikidata point${site.wd ? ` (${site.wd})` : ""} of the place the reports name. The damage position is not published.`);
  for (const st of e.timeline) add(st.date, `${st.text} (${pub(e.sources[st.source])})`);
  if (others.length) add("Also at this point", others.join(" | "));
  add("Detected by us", "No. This is a record of what the sources reported.");
  const srcs = Object.values(e.sources);
  return {
    title: e.name,
    subtitle: `${e.date} · ${INFRA_KIND_LABEL[e.kind]}`,
    peek: [`${e.date}:`, hit.length ? `${hit.length} asset${hit.length === 1 ? "" : "s"} hit,` : null, INFRA_KIND_LABEL[e.kind].toLowerCase()].filter(Boolean).join(" "),
    body: `What the named sources reported, each line citing its source. Who did it is given as reported or alleged, never as fact. Not a measurement of ours.`,
    stats: [
      { label: "Date", value: e.date },
      ...(hit.length ? [{ label: "Assets hit", value: String(hit.length) }] : []),
      { label: "Position", value: site?.basis === "official" ? "published" : "named area" },
    ],
    facts,
    links: srcs.map((s) => ({ label: `${s.publisher}${s.published ? ` (${s.published})` : ""}`, href: s.url })),
    sourceTag: "REPORTED",
    sourceUrl: srcs[0]?.url || "",
  };
}

// ── map wiring (structural map type) ────────────────────────────────────────
export interface InfraMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
  setFilter?(id: string, f: unknown): void; setLayoutProperty?(id: string, k: string, v: unknown): void;
}

export function infraLayerDef(axis: TimeAxisState): Record<string, unknown> {
  const colors: unknown[] = ["match", ["get", "asset"]];
  for (const [k, c] of Object.entries(INFRA_ASSET_COLOR)) colors.push(k, c);
  colors.push(INFRA_ASSET_COLOR.gas_pipeline);
  const def: Record<string, unknown> = {
    id: INFRA_LAYER_ID, type: "symbol", source: INFRA_SOURCE_ID,
    layout: {
      "icon-image": ["case", ["==", ["get", "basis"], "official"], INFRA_ICON_OFFICIAL, INFRA_ICON_AREA],
      "icon-size": infraEventSize(axis),
      "icon-allow-overlap": true, "icon-ignore-placement": true,
    },
    paint: { "icon-color": colors, "icon-halo-color": "#0b1220", "icon-halo-width": 1.2 },
  };
  const f = infraEventFilter(axis);
  if (f) def.filter = f;
  return def;
}

export function addInfraLayer(map: InfraMap, doc: InfraDoc, axis: TimeAxisState, beforeId?: string): number {
  const feats = (doc?.sites?.features || []).slice(0, INFRA_MAX_FEATURES);
  if (!map.getSource(INFRA_SOURCE_ID)) {
    map.addSource(INFRA_SOURCE_ID, { type: "geojson", data: { type: "FeatureCollection", features: feats },
      attribution: "Reported infrastructure events: NATO Shipping Centre, Gasgrid, TeleGeography and others (see each card); Wikidata (CC0)" });
  }
  if (!map.getLayer(INFRA_LAYER_ID)) map.addLayer(infraLayerDef(axis), beforeId);
  return feats.length;
}

/** Re-apply the axis to a mounted layer (called from the axis subscription, never from a camera event). */
export function applyInfraAxis(map: InfraMap, axis: TimeAxisState): void {
  if (!map.getLayer(INFRA_LAYER_ID)) return;
  map.setFilter?.(INFRA_LAYER_ID, infraEventFilter(axis));
  map.setLayoutProperty?.(INFRA_LAYER_ID, "icon-size", infraEventSize(axis));
}

/** Law IV teardown: the layer and its source; true when nothing of ours is left. */
export function disposeInfraLayer(map: InfraMap): boolean {
  try {
    if (map.getLayer(INFRA_LAYER_ID)) map.removeLayer(INFRA_LAYER_ID);
    if (map.getSource(INFRA_SOURCE_ID)) map.removeSource(INFRA_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** One status-line sentence. */
export function infraStatusNote(doc: InfraDoc | null | undefined, axis: TimeAxisState): string {
  const n = doc?.events?.length || 0;
  if (!n) return "";
  const shown = infraEventsVisible(doc, axis);
  const first = doc!.events[0]?.date.slice(0, 4), last = doc!.events[n - 1]?.date.slice(0, 4);
  const when = axis.mode === "historical" ? `${shown} of ${n} by the Time Machine date` : `${n}`;
  return `${when} reported infrastructure events ${first}–${last} (${doc!.official_sites ?? 0} published positions; the rest at the place the reports name). Reported by named sources; not detected by us${doc!.reviewed ? ` (last reviewed ${doc!.reviewed})` : ""}.`;
}
