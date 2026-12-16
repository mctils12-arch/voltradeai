// layerContract.ts — every /data map layer carries a freshness verdict
// (owner directive 2026-12-15: "It can't get stale over time ... How are we
// checking that the data is still good?").
//
// WHY: the ONE freshness table (freshnessTable.ts) already judges 162 sources
// (archives, built datasets, FAA cycles, jobs), but only 16 of the 261 map
// layers were joined to it (layerFreshness.ts's hand-traced LAYER_TO_STREAM).
// A layer whose source went stale looked exactly like a healthy one in the
// layer panel: the table knew, the map did not say. That gap — not any single
// feed — is what let the FAA charts sit 47 days expired and the power-plant
// set 93 days old without a visible flag on the layer itself.
//
// THE CONTRACT is datacore/layer_sources.json: one entry per layer id, each a
// traced path to a freshness row, or an honest class for a layer the server
// cannot judge (browser-fetched, server-live with no row yet, static, base,
// planned). A ratchet test requires one entry per registered layer and every
// `row` to be a row the table can produce, so a new layer must declare where
// its freshness comes from.
//
// PURE: the join takes the table rows and returns new layer objects. Nothing
// here fetches, polls or reads disk beyond the bundled JSON.
import contractJson from "../datacore/layer_sources.json";
import type { FreshRow } from "./freshnessTable";

export type LayerSourceClass = "row" | "client" | "server-live" | "static" | "base" | "planned";
export interface LayerSourceDecl {
  source: LayerSourceClass;
  row?: string;
  provider?: string;
  cadence_min?: number | null;
  route?: string;
  file?: string;
  note?: string;
}

export const LAYER_SOURCE_CONTRACTS: Readonly<Record<string, LayerSourceDecl>> =
  (contractJson as unknown as { layers: Record<string, LayerSourceDecl> }).layers;

/** what the layer panel and the Data health list read */
export type LayerVerdict = FreshRow["status"] | "unjudged";
export interface LayerContract {
  source: LayerSourceClass;
  /** the freshness row judging this layer (source "row" only) */
  row: string | null;
  status: LayerVerdict;
  /** the layer's data looks wrong to trust as current: late, stale or no record */
  alarm: boolean;
  age_h: number | null;
  newest: string | null;
  /** one plain sentence: why this verdict */
  note: string;
}

const ALARM: ReadonlySet<LayerVerdict> = new Set(["late", "stale", "dead"]);

function unjudgedNote(d: LayerSourceDecl): string {
  switch (d.source) {
    case "client": return `fetched by the browser from ${d.provider ?? "the provider"}${d.cadence_min ? `, which updates about every ${d.cadence_min >= 60 ? `${Math.round(d.cadence_min / 60)} h` : `${d.cadence_min} min`}` : ""}; the server cannot see its age`;
    case "server-live": return `served live by ${d.route ?? "a server route"}; no freshness row covers it yet`;
    case "static": return "bundled reference data; its age is its build";
    case "base": return "basemap or computed in the browser";
    case "planned": return "not wired yet";
    default: return "not judged";
  }
}

/** One layer's verdict from the table. A `row` whose row is missing from this
 *  answer is "unjudged" with that said — never "fresh". */
export function layerContract(id: string, rowsById: ReadonlyMap<string, FreshRow>): LayerContract | null {
  const d = LAYER_SOURCE_CONTRACTS[id];
  if (!d) return null;
  if (d.source !== "row" || !d.row) {
    return { source: d.source, row: null, status: "unjudged", alarm: false, age_h: null, newest: null, note: unjudgedNote(d) };
  }
  const r = rowsById.get(d.row);
  if (!r) {
    return { source: "row", row: d.row, status: "unjudged", alarm: false, age_h: null, newest: null, note: `its source (${d.row}) is not in the freshness table yet` };
  }
  return {
    source: "row", row: d.row, status: r.status, alarm: ALARM.has(r.status), age_h: r.age_h, newest: r.newest,
    note: r.note ?? (r.status === "dead" ? `${r.label}: no record at all` : r.age_h != null ? `${r.label}: newest record ${r.age_h} h old` : `${r.label}: ${r.status}`),
  };
}

/** Attach `contract` to every layer. Never mutates the input. */
export function attachLayerContracts<T extends { id: string }>(layers: readonly T[], rows: readonly FreshRow[]): (T & { contract?: LayerContract })[] {
  const byId = new Map(rows.map((r) => [r.id, r]));
  return layers.map((l) => {
    const c = layerContract(l.id, byId);
    return c ? { ...l, contract: c } : l;
  });
}

export interface LayerHealthEntry extends LayerContract { id: string; name: string }
/** The per-layer list for the Data health view: alarms first, oldest first. */
export function layerHealthList(layers: readonly { id: string; name: string }[], rows: readonly FreshRow[]): LayerHealthEntry[] {
  const byId = new Map(rows.map((r) => [r.id, r]));
  const out: LayerHealthEntry[] = [];
  for (const l of layers) {
    const c = layerContract(l.id, byId);
    if (c) out.push({ id: l.id, name: l.name, ...c });
  }
  const rank = (e: LayerHealthEntry) => (e.status === "dead" ? 0 : e.status === "stale" ? 1 : e.status === "late" ? 2 : e.status === "unjudged" ? 4 : 3);
  return out.sort((a, b) => rank(a) - rank(b) || (b.age_h ?? -1) - (a.age_h ?? -1) || a.id.localeCompare(b.id));
}
