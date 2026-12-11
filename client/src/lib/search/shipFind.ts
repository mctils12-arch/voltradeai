// shipFind.ts — the map search's "ship" kind (2026-12-11), answered by GET
// /api/data/vessels/find (server/vesselFind.ts: the vessel positions the
// server already holds; no upstream request).
//
// WHEN A REQUEST IS SENT (shipQueryOf): only for text that can be a ship
// query, and only after the text has been still for SHIP_DEBOUNCE_MS:
//   - 5 to 9 digits: an MMSI or its leading digits;
//   - otherwise 4 to 40 characters with at least one letter (letters,
//     digits, space, - . ' &). One to three letters never ask: those are
//     airline and airport codes, answered locally.
// A newer query aborts the older request.

import { VESSEL_CLASS_LABEL, VESSEL_ICON, classifyVessel } from "../mapIcons";

export const SHIP_DEBOUNCE_MS = 350;
const NAME_RE = /^(?=.*[A-Z])[A-Z0-9][A-Z0-9 .'&-]{3,39}$/;

export function shipQueryOf(text: string): string | null {
  const q = text.trim().toUpperCase().replace(/\s+/g, " ");
  if (/^\d+$/.test(q)) return q.length >= 5 && q.length <= 9 ? q : null;
  return NAME_RE.test(q) ? q : null;
}

export interface ShipFindAnswer {
  at: number;
  query: string;
  enabled: boolean;
  reason?: string;
  snapshot?: { held: number; fresh: number; newest_at: string | null; age_s: number | null; window_s: number };
  matched?: number;
  left_out_older_than_window?: number;
  returned?: number;
  cap?: number;
  recent_s?: number;
  rows: Array<[string, string, number, number, number | null, number]>;
}

export async function fetchShipFind(q: string, opts: { fetchImpl?: typeof fetch; signal?: AbortSignal } = {}): Promise<ShipFindAnswer | null> {
  const f = opts.fetchImpl ?? ((...a: Parameters<typeof fetch>) => fetch(...a));
  try {
    const r = await f(`/api/data/vessels/find?q=${encodeURIComponent(q)}`, { signal: opts.signal });
    if (!r.ok) return null;
    const d = (await r.json()) as ShipFindAnswer | null;
    return d && Array.isArray(d.rows) ? d : null;
  } catch (e) {
    if ((e as { name?: string })?.name !== "AbortError") console.warn("[ship-find] lookup failed:", e instanceof Error ? e.message : e);
    return null;
  }
}

export interface ShipHit {
  mmsi: string;
  name: string;
  lon: number;
  lat: number;
  shiptype: number | null;
  ageS: number;
  /** older than the server's recent limit: shown with its age */
  old: boolean;
}

export function shipHits(a: ShipFindAnswer | null): ShipHit[] {
  if (!a || !a.enabled) return [];
  const recent = a.recent_s ?? 300;
  return a.rows.map(([mmsi, name, lon, lat, shiptype, ageS]) => ({ mmsi, name, lon, lat, shiptype, ageS, old: ageS > recent }));
}

function ageWords(s: number): string {
  return s < 90 ? `${s} s` : `${Math.round(s / 60)} min`;
}

/** "MMSI 366999001 · cargo · position 7 min old" */
export function shipSubtitle(h: ShipHit): string {
  const cls = VESSEL_CLASS_LABEL[classifyVessel(h.shiptype)].toLowerCase();
  return `MMSI ${h.mmsi} · ${cls} · ${h.old ? `position ${ageWords(h.ageS)} old` : "live"}`;
}

/** the group's note: what the server can see, honestly */
export function shipNote(a: ShipFindAnswer | null): string | null {
  if (!a) return null;
  if (!a.enabled) return `Ships are not searchable: ${a.reason ?? "the vessel feed is off"}.`;
  const s = a.snapshot;
  const held = s ? `${s.fresh.toLocaleString("en-US")} ships with a position in the last ${Math.round(s.window_s / 60)} min` : "the ships the server holds";
  const older = a.left_out_older_than_window ? `; ${a.left_out_older_than_window} more with an older position not shown` : "";
  return `from ${held} (AIS, terrestrial receivers: not every ship)${older}`;
}

/** the ship's symbol in the map's icon registry (the same one the vessels layer draws) */
export function shipIcon(h: Pick<ShipHit, "shiptype">): string {
  return VESSEL_ICON[classifyVessel(h.shiptype)];
}
