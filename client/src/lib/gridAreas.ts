// The substation and power plant areas of the OpenStreetMap power grid (every region file and continent master):
// their card, and how a tap reaches it. The lines have theirs in lib/linePick.ts; these are fills, drawn from zoom 9.
//
// Up to ~165 region files can be on at once, so an area only registers where a tap should go (mapInteractions'
// click-target registry, read by lib/tapPick.ts) and adds no map listener of its own.
//
// Honesty: every value is an OpenStreetMap tag as mapped; a missing tag is left out or named as not mapped.
//
// Hermetic: no React, no maplibre. `npx tsx --test client/src/lib/gridAreas.test.ts`.

import { plainDate, type KV } from "./cardText";
import { formatOsmVoltage, type LinePickFeature } from "./linePick";
import { registerClickTarget } from "./mapInteractions";

type Props = Record<string, unknown>;
const str = (v: unknown): string | null => { const s = v == null ? "" : String(v).trim(); return s && s !== "null" ? s : null; };
const words = (v: unknown): string | null => str(v)?.replace(/_/g, " ").split(/\s*;\s*/).join(", ") ?? null;

export const isGridArea = (layerId: string): boolean => /^powergrid_.+-(substation|plant)$/.test(layerId);
export const gridAreaLayerIds = (src: string): string[] => [`${src}-substation`, `${src}-plant`];

/** Its own name, else what it is and its voltage: "138 kV substation". */
export function gridAreaLabel(p: Props | null | undefined): string {
  const name = str(p?.["name:en"]) || str(p?.name) || str(p?.ref);
  if (name) return name;
  if (p?.power === "plant") return "Power plant";
  const v = formatOsmVoltage(p?.voltage);
  return v ? `${v} substation` : "Substation";
}

export interface GridAreaCard { kind: "substation" | "powerplant"; title: string; subtitle: string; stats?: KV[]; facts: KV[]; sourceTag: string; body: string }

export function gridAreaCard(p: Props): GridAreaCard {
  const plant = p.power === "plant";
  const volts = formatOsmVoltage(p.voltage), operator = str(p.operator), source = words(p["plant:source"]);
  const facts: KV[] = [], missing: string[] = [];
  const add = (label: string, value: string | null, ask?: string) => { if (value) facts.push({ label, value }); else if (ask) missing.push(ask); };
  const title = gridAreaLabel(p);
  if (str(p.name) !== title) add("Local name", str(p.name));
  add("Operator", operator, "operator");
  add("Owner", str(p.owner));
  if (plant) {
    add("Energy source", source, "energy source");
    add("Method", words(p["plant:method"]));
    add("Rated output", str(p["plant:output:electricity"]), "rated output");
  } else {
    add("Voltage", volts, "voltage");
    add("Substation type", words(p.substation));
    add("Frequency", str(p.frequency) ? `${str(p.frequency)} Hz` : null);
  }
  add("In service since", str(p.start_date) ? plainDate(p.start_date) : null);
  if (missing.length) facts.push({ label: "Not mapped", value: missing.join(", ") });
  return {
    kind: plant ? "powerplant" : "substation",
    title,
    subtitle: [plant ? (source ? `${source[0].toUpperCase()}${source.slice(1)} power plant` : "Power plant") : "Substation", plant ? null : volts, operator].filter(Boolean).join(" · "),
    ...(volts && !plant && volts.length <= 14 ? { stats: [{ label: "Voltage", value: volts }] } : {}),
    facts,
    sourceTag: "OSM",
    body: `The ${plant ? "site" : "substation"} as mapped in OpenStreetMap.\n\n© OpenStreetMap contributors, ODbL.`,
  };
}

/** Taps on these areas open `open`'s card; returns the undo. */
export function registerGridAreas(map: object, srcs: readonly string[], open: (card: GridAreaCard, e: { lngLat?: { lat: number; lng: number } }) => void): () => void {
  const handler = (e: unknown) => {
    const ev = e as { features?: LinePickFeature[]; lngLat?: { lat: number; lng: number }; originalEvent?: { __vtFeatClaim?: boolean } };
    const p = ev.features?.[0]?.properties;
    if (!p) return;
    if (ev.originalEvent) ev.originalEvent.__vtFeatClaim = true;
    open(gridAreaCard(p), ev);
  };
  const undo = srcs.flatMap(gridAreaLayerIds).map((id) => registerClickTarget(map, id, handler));
  return () => undo.forEach((u) => u());
}
