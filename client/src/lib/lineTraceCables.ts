// Tap-to-trace for submarine cables (lib/lineTrace.ts resolver): one cable is
// drawn by up to four sources — OSM ways, EMODnet charted routes,
// TeleGeography's 2022 schematic, and the approximate landing-to-landing
// paths. scripts/submarine_cables_merge.py already joined them to ONE
// TeleGeography cable id (the extra file's `joins` table, each join naming
// its basis: a Wikidata P13628 statement or geometry+name). Tracing a cable
// lights every piece joined to that id across all four sources — across
// oceans — and lists the landing stations TeleGeography publishes for it.
// No join → the generic resolver (OSM system / name / the segment itself).
//
// Hermetic: npx tsx --test client/src/lib/lineTrace.test.ts

import { SHAPES_LAYER } from "./leanShapes.ts";
import { TG_JOIN_WORDS, type CableExtraDoc } from "./submarineCables.ts";
import type { TraceResolver, TraceFilterTarget } from "./lineTrace.ts";

const CABLE_SOURCES = { osm: "submarine-cables", extra: "submarine-cables-extra", approx: "submarine-cables-approx" } as const;

function idsJoinedTo(table: Record<string, [string, string]> | undefined, tg: string): string[] {
  if (!table) return [];
  return Object.entries(table).filter(([, j]) => Array.isArray(j) && j[0] === tg).map(([k]) => k);
}

/** the TeleGeography id a cable feature is joined to, and the join's basis */
export function cableTgOf(props: Record<string, unknown>, extra: CableExtraDoc | null | undefined): { tg: string; basis: string } | null {
  if (typeof props.tg === "string" && props.tg) return { tg: props.tg, basis: "TeleGeography's own line" };
  const j = extra?.joins;
  const id = props.id == null ? null : String(props.id);
  const hit = (id && (j?.osm?.[id] || j?.emodnet?.[id] || j?.approx?.[id])) || (props.g != null ? j?.group?.[String(props.g)] : undefined);
  return hit ? { tg: hit[0], basis: hit[1] } : null;
}

export function cableTraceResolver(getExtra: () => CableExtraDoc | null | undefined): TraceResolver {
  return ({ feature, layers }) => {
    const extra = getExtra();
    const props = (feature.properties || {}) as Record<string, unknown>;
    const j = cableTgOf(props, extra);
    if (!j) return null;
    const present = new Set(layers.map((l) => l.source));
    const filters: TraceFilterTarget[] = [];
    const osmIds = idsJoinedTo(extra?.joins?.osm, j.tg);
    const groups = idsJoinedTo(extra?.joins?.group, j.tg).map(Number);
    if (present.has(CABLE_SOURCES.osm) && (osmIds.length || groups.length)) {
      filters.push({ sourceLayer: SHAPES_LAYER, source: CABLE_SOURCES.osm, filter: ["any",
        ["in", ["to-string", ["get", "id"]], ["literal", osmIds]],
        ["in", ["to-number", ["get", "g"], -1], ["literal", groups]]] });
    }
    if (present.has(CABLE_SOURCES.extra)) {
      filters.push({ sourceLayer: SHAPES_LAYER, source: CABLE_SOURCES.extra, filter: ["any", ["==", ["get", "tg"], j.tg],
        ["in", ["to-string", ["get", "id"]], ["literal", idsJoinedTo(extra?.joins?.emodnet, j.tg)]]] });
    }
    const approxIds = idsJoinedTo(extra?.joins?.approx, j.tg);
    if (present.has(CABLE_SOURCES.approx) && approxIds.length) {
      filters.push({ sourceLayer: SHAPES_LAYER, source: CABLE_SOURCES.approx, filter: ["in", ["to-string", ["get", "id"]], ["literal", approxIds]] });
    }
    if (!filters.length) return null;
    const rec = extra?.telegeography?.[j.tg];
    const landings = (extra?.landing || []).filter((r) => Array.isArray(r[4]) && r[4].includes(j.tg)).map((r) => r[3]);
    return {
      label: rec?.n || String(props.n || j.tg),
      basis: `every mapped piece joined to TeleGeography cable "${rec?.n || j.tg}" by ${TG_JOIN_WORDS[j.basis] || j.basis}, in OpenStreetMap, EMODnet and TeleGeography`,
      filters,
      catalogued: landings.length ? landings.slice(0, 24).map((n) => `${n} (TeleGeography 2022 landing list)`) : undefined,
    };
  };
}
