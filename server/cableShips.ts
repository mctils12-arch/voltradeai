// cableShips.ts — GET /api/data/cable_ships (map work order Part 3 item 6, 2026-12-08).
//
// The RAW cable-ships overlay's data: the server's EXISTING vessel snapshot
// (the same positions/statics maps /api/data/vessels reads; no new upstream
// request) filtered to the MMSIs on a committed list, datacore/cable_ships.json.
// That list is Wikidata's cable-layer items (Q348741) with one MMSI each, built
// by scripts/cable_ships_build.py, every row carrying its source and confidence.
// Identity is by MMSI only: a vessel broadcasting a cable ship's NAME under
// another number is never returned.
//
// The answer has the vessels route's row shape (so the page's generic
// live-points layer reads it unchanged) plus each ship's Wikidata id, and it
// honours ?since= the same way (`unchanged`). A few KB: at most the list's length.
import { VESSEL_FRESH_MS, expandBbox1dp, sinceUnchanged, type VesselBbox } from "./liveDelta";
import committedList from "../datacore/cable_ships.json";

export interface CableShipEntry { qid: string; name: string; mmsi: string; imo?: string; source: string; confidence: string }
export interface CableShipList { built?: string; source?: string; ships: CableShipEntry[] }
interface Pos { lat: number; lon: number; sog: number | null; cog: number | null; name: string; at: number }
interface Static { name?: string | null; shiptype?: number | null; destination?: string | null }

/** The committed list (statically imported: the bundle carries it), keeping only well-formed rows. */
export function cableShipList(raw: unknown = committedList): CableShipList {
  const r = raw as { built?: string; source?: string; ships?: CableShipEntry[] };
  const ships = (Array.isArray(r?.ships) ? r.ships : []).filter((s) => /^\d{9}$/.test(String(s?.mmsi)) && /^Q\d+$/.test(String(s?.qid)));
  return { built: r?.built, source: r?.source, ships };
}

export function cableShipsSnapshot(positions: Map<string, Pos>, statics: Map<string, Static>, list: CableShipList,
                                   bbox: VesselBbox, now: number) {
  const cutoff = now - VESSEL_FRESH_MS;
  const vessels: Array<Record<string, unknown>> = [];
  let seen = 0;
  let newest = 0;
  for (const s of list.ships) {
    const v = positions.get(s.mmsi);
    if (!v || v.at < cutoff) continue;
    seen += 1;
    if (v.lat < bbox.lamin || v.lat > bbox.lamax || v.lon < bbox.lomin || v.lon > bbox.lomax) continue;
    newest = Math.max(newest, v.at);
    const st = statics.get(s.mmsi);
    vessels.push({
      mmsi: s.mmsi, name: s.name, ais_name: st?.name || v.name || null, lat: v.lat, lon: v.lon, sog: v.sog, cog: v.cog,
      shiptype: st?.shiptype ?? null, received_at: v.at, qid: s.qid, ...(s.imo ? { imo: s.imo } : {}),
      identity: `MMSI ${s.mmsi} from ${s.source === "wikidata" ? `Wikidata ${s.qid}` : s.source}`,
    });
  }
  vessels.sort((a, b) => String(a.mmsi).localeCompare(String(b.mmsi)));
  return {
    enabled: true, kind: "raw", time: String(newest || 0),
    count: vessels.length, listed: list.ships.length, seen_worldwide: seen,
    list_source: list.source ?? null, list_built: list.built ?? null,
    note: `${seen} of ${list.ships.length} listed cable ships are in our AIS feed now (matched by MMSI); positions as received.`,
    // the page's generic live-points layer shows `filter_note` on the layer's status line (the operator-filter
    // disclosure): how many listed ships are received now, and that a ship not received is not drawn
    filter_note: `${seen} of ${list.ships.length} listed cable ships received in the last ${Math.round(VESSEL_FRESH_MS / 60_000)} min; ` +
      "a listed ship we have not received is not drawn (no last-known position)",
    vessels,
  };
}


/** The route handler, built from the server's own vessel maps (no upstream request of its own):
 *  ?lamin&lamax&lomin&lomax narrow what is drawn; ?since=<time> answers {unchanged} exactly as
 *  /api/data/vessels does (server/liveDelta.ts sinceUnchanged). */
export function cableShipsHandler(deps: { enabled: () => boolean; positions: Map<string, Pos>; statics: Map<string, Static>;
                                          list?: () => CableShipList; now?: () => number }) {
  return (req: { query: Record<string, unknown> }, res: { set?: (k: string, v: string) => unknown; json: (b: unknown) => unknown }) => {
    if (!deps.enabled()) return res.json({ enabled: false, reason: "the vessel feed is not configured", vessels: [] });
    const n = (v: unknown, d: number) => { const x = parseFloat(String(v)); return Number.isFinite(x) ? x : d; };
    const bbox = expandBbox1dp(n(req.query.lamin, -85), n(req.query.lamax, 85), n(req.query.lomin, -180), n(req.query.lomax, 180));
    const data = cableShipsSnapshot(deps.positions, deps.statics, (deps.list || cableShipList)(), bbox, (deps.now || Date.now)());
    res.set?.("Cache-Control", "public, max-age=10");
    if (sinceUnchanged(data, req.query.since)) return res.json({ unchanged: true, time: data.time, count: data.count });
    return res.json(data);
  };
}
