// Cable ships as a RAW overlay on the /data map (map work order Part 3 item 6, 2026-12-08).
//
// Data: GET /api/data/cable_ships (server/cableShips.ts): the server's existing
// vessel snapshot filtered to the MMSIs on datacore/cable_ships.json, which lists
// Wikidata's cable-layer items (Q348741) with one MMSI each. Matched on the MMSI
// number only: a vessel broadcasting a cable ship's name under another number is
// never drawn. Drawn through the page's generic live-points layer
// (wireLivePoints in datamap.tsx), which owns polling, back-off, the delta
// cursor (keyed by layer id) and teardown.
//
// What it is not: a repair claim. A cable ship stopped over a charted cable is a
// ship over a cable, nothing more; the card never says "repair". RAW overlay,
// position as received, no ladder gating, no interpretation.
//
// Hermetic: `npx tsx --test client/src/lib/cableShips.test.ts`.

import { fmtUtcStamp } from "./timeDisplay.js";

export const CABLE_SHIP_LAYER = "cable_ships";
export const CABLE_SHIP_ICON = "vt-cable-ship";
export const CABLE_SHIP_COLOR = "#38bdf8";
export const CABLE_SHIP_LABEL = "Cable ship (Wikidata cable-layer list, matched by MMSI), position as received";
/** polling pace for the generic layer: a few KB per ask */
export const CABLE_SHIP_POLL_MS = 60_000;

export interface CableShipRow {
  mmsi: string; name: string; ais_name?: string | null; lat: number; lon: number; sog: number | null; cog: number | null;
  received_at?: number; qid: string; imo?: string; identity?: string;
}

/** The generic layer's toFeatures: one symbol per ship, rotated to its course over ground. */
export function cableShipFeatures(d: { vessels?: CableShipRow[] } | null | undefined): unknown[] {
  return (d?.vessels || [])
    .filter((v) => /^\d{9}$/.test(String(v.mmsi)) && Number.isFinite(v.lat) && Number.isFinite(v.lon))
    .map((v) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [v.lon, v.lat] },
      properties: {
        icon: CABLE_SHIP_ICON, color: CABLE_SHIP_COLOR, heading: v.cog ?? 0,
        mmsi: String(v.mmsi), name: v.name, ais_name: v.ais_name ?? null, qid: v.qid, imo: v.imo ?? null,
        kts: v.sog == null ? null : Math.round(v.sog * 10) / 10, received_at: v.received_at ?? null,
        identity: v.identity ?? null, source: "ais", confidence: "source",
      },
    }));
}

export const CABLE_SHIP_ICON_LAYOUT = {
  "icon-image": ["get", "icon"],
  "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.42, 6, 0.55, 10, 0.75],
  "icon-rotate": ["get", "heading"],
  "icon-rotation-alignment": "map",
  "icon-allow-overlap": true,
  "icon-ignore-placement": true,
};
export const CABLE_SHIP_ICON_PAINT = { "icon-color": ["get", "color"], "icon-opacity": 0.95 };

const fmtUtc = (ms: unknown): string | null => {
  const n = Number(ms);
  return Number.isFinite(n) && n > 0 ? fmtUtcStamp(n) : null; // fixed UTC: the card's wording is pinned by cableShips.test.ts
};

/** The click card: who the ship is (by its numbers and where that identity comes from), where the feed saw it. */
export function cableShipDetail(p: Record<string, unknown>) {
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: unknown) => { if (value != null && value !== "") facts.push({ label, value: String(value) }); };
  add("What it is", "A cable ship: Wikidata lists it as a cable layer");
  add("Identity", p.identity || `MMSI ${p.mmsi}, from Wikidata ${p.qid}`);
  add("IMO", p.imo);
  add("Name in its AIS broadcast", p.ais_name);
  const kts = Number(p.kts);
  if (p.kts != null && Number.isFinite(kts)) add("Speed over ground", `${kts} kn`); // knots stay knots for vessels (UNITS rule)
  const at = fmtUtc(p.received_at);
  add("Position", at ? `as received at ${at} (AIS)` : "as received (AIS)");
  return {
    title: `Cable ship ${String(p.name || p.mmsi)}`,
    subtitle: "Position as received (AIS); no claim about what it is doing",
    body: "Shown because Wikidata lists the ship with this MMSI as a cable layer. A cable ship stopped near a charted cable is shown as that and nothing more: no repair or fault is inferred.",
    stats: [{ label: "Speed kt", value: p.kts != null && Number.isFinite(kts) ? String(kts) : "—" }],
    facts, sourceTag: "AIS · WIKIDATA", sourceUrl: `https://www.wikidata.org/wiki/${String(p.qid)}`,
  };
}
