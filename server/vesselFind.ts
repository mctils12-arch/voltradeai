// vesselFind.ts — GET /api/data/vessels/find?q=…: a ship by name or MMSI
// from the vessel positions the server already holds (the map's one search
// field, second slice, 2026-12-11). Registered from routes.ts with one line,
// beside /api/data/cable_ships, over the same in-memory maps.
//
// NO UPSTREAM, NO DEMAND: the handler reads the positions and statics maps
// the AIS feeds fill (aisstream.io over its socket; Fintraffic/Digitraffic,
// Finnish waters, CC BY 4.0) and nothing else. It does not open or redial
// the AIS socket (GET /api/data/vessels calls ensureVesselStream; this route
// does not) and asks no provider.
//
// SERVES NOTHING /api/data/vessels DOES NOT: the same two providers, the
// same 20-minute freshness window (VESSEL_FRESH_MS: a position older than
// that is not served by the layer either, so it is counted here, not
// returned), and fewer fields (mmsi, name, lon, lat, shiptype, age). A ship
// inside the window but older than VESSEL_RECENT_MS is returned with its age
// and marked "old" — a ship at anchor reports every few minutes, so an old
// position is not a missing ship.
//
// BOUNDED: q is a name fragment of 3-40 characters (letters, digits, space,
// - . ' &) or an MMSI (9 digits) or its leading 5-8 digits; at most
// VESSEL_FIND_CAP rows; one body per query cached VESSEL_FIND_CACHE_MS,
// Cache-Control max-age=10. /api/data/vessels already serves every fresh
// ship with more fields in one request, so this cannot get more out.

import { VESSEL_FRESH_MS } from "./liveDelta";

export const VESSEL_FIND_CAP = 50;
export const VESSEL_FIND_CACHE_MS = 5_000;
/** a position older than this (but inside VESSEL_FRESH_MS) is marked "old" */
export const VESSEL_RECENT_MS = 5 * 60_000;
const CACHE_MAX = 64;
const NAME_RE = /^[A-Z0-9][A-Z0-9 .'&-]{2,39}$/;

export interface FindPos { lat: number; lon: number; name: string; at: number }
export interface FindStatic { shiptype: number | null; name: string | null }

export type VesselQuery = { kind: "mmsi"; mmsi: string } | { kind: "mmsi_prefix"; prefix: string } | { kind: "name"; text: string };

export function parseVesselQuery(raw: unknown): VesselQuery | null {
  const q = String(raw ?? "").trim().toUpperCase().replace(/\s+/g, " ");
  if (/^\d+$/.test(q)) {
    if (q.length === 9) return { kind: "mmsi", mmsi: q };
    if (q.length >= 5 && q.length <= 8) return { kind: "mmsi_prefix", prefix: q };
    return null;
  }
  return NAME_RE.test(q) ? { kind: "name", text: q } : null;
}

export const VESSEL_FIND_FIELDS = ["mmsi", "name", "lon", "lat", "shiptype", "age_s"] as const;
export type VesselFindRow = [string, string, number, number, number | null, number];

export interface VesselFindAnswer {
  at: number;
  query: string;
  match: VesselQuery["kind"];
  enabled: true;
  /** what the server holds right now */
  snapshot: { held: number; fresh: number; newest_at: string | null; age_s: number | null; window_s: number };
  matched: number;
  /** matched, but older than the window /api/data/vessels serves: counted, not returned */
  left_out_older_than_window: number;
  returned: number;
  cap: number;
  recent_s: number;
  fields: readonly string[];
  /** best match first; age_s over recent_s = an old position, shown with its age */
  rows: VesselFindRow[];
  note: string;
}

function score(name: string, mmsi: string, q: VesselQuery): number {
  if (q.kind === "mmsi") return mmsi === q.mmsi ? 3 : 0;
  if (q.kind === "mmsi_prefix") return mmsi.startsWith(q.prefix) ? 2 : 0;
  const n = name.toUpperCase();
  if (n === q.text) return 3;
  if (n.startsWith(q.text)) return 2;
  if (n.split(/[\s.'&-]+/).some((w) => w.startsWith(q.text))) return 1.5;
  return n.includes(q.text) ? 1 : 0;
}

/** Pure: the answer for one query over the held maps. */
export function findVessels(
  positions: Map<string, FindPos>, statics: Map<string, FindStatic>, q: VesselQuery, queryText: string, nowMs: number,
): VesselFindAnswer {
  const cutoff = nowMs - VESSEL_FRESH_MS;
  let fresh = 0, newest = 0, matched = 0, older = 0;
  const hits: Array<{ s: number; row: VesselFindRow }> = [];
  positions.forEach((v, mmsi) => {
    if (v.at >= cutoff) fresh++;
    if (v.at > newest) newest = v.at;
    const st = statics.get(mmsi);
    const name = String(st?.name || v.name || "").trim();
    const s = score(name, mmsi, q);
    if (!s) return;
    matched++;
    if (v.at < cutoff) { older++; return; }
    hits.push({ s, row: [mmsi, name || mmsi, Math.round(v.lon * 1e4) / 1e4, Math.round(v.lat * 1e4) / 1e4, st?.shiptype ?? null, Math.max(0, Math.round((nowMs - v.at) / 1000))] });
  });
  hits.sort((a, b) => b.s - a.s || a.row[5] - b.row[5] || a.row[1].localeCompare(b.row[1]));
  const rows = hits.slice(0, VESSEL_FIND_CAP).map((h) => h.row);
  return {
    at: nowMs, query: queryText, match: q.kind, enabled: true,
    snapshot: {
      held: positions.size, fresh, newest_at: newest ? new Date(newest).toISOString() : null,
      age_s: newest ? Math.round((nowMs - newest) / 1000) : null, window_s: VESSEL_FRESH_MS / 1000,
    },
    matched, left_out_older_than_window: older, returned: rows.length, cap: VESSEL_FIND_CAP, recent_s: VESSEL_RECENT_MS / 1000,
    fields: VESSEL_FIND_FIELDS, rows,
    note: "Ships the server can see right now from AIS (aisstream.io terrestrial receivers, Fintraffic/Digitraffic in Finnish waters, CC BY 4.0, and BarentsWatch in Norwegian waters, NLOD 2.0), matched by broadcast name or MMSI. Not every ship: mid-ocean ships beyond receiver range, and ships with no position in the last 20 min, are not in it. Nothing is fetched for this request.",
  };
}

export function vesselFindHandler(deps: {
  enabled: () => boolean; positions: Map<string, FindPos>; statics: Map<string, FindStatic>; now?: () => number;
}) {
  const cache = new Map<string, { at: number; body: VesselFindAnswer }>();
  return (req: { query: Record<string, unknown> }, res: { status: (n: number) => { json: (b: unknown) => unknown }; set?: (k: string, v: string) => unknown; json: (b: unknown) => unknown }) => {
    if (!deps.enabled()) return res.json({ enabled: false, reason: "the vessel feed is not configured", rows: [] });
    const text = String(req.query.q ?? "").trim().toUpperCase().replace(/\s+/g, " ");
    const q = parseVesselQuery(text);
    if (!q) return res.status(400).json({ error: "q: a ship name fragment of 3-40 characters, a 9-digit MMSI, or its first 5-8 digits" });
    const t = (deps.now || Date.now)();
    res.set?.("Cache-Control", "public, max-age=10");
    const hit = cache.get(text);
    if (hit && t - hit.at <= VESSEL_FIND_CACHE_MS) return res.json(hit.body);
    const body = findVessels(deps.positions, deps.statics, q, text, t);
    cache.set(text, { at: t, body });
    if (cache.size > CACHE_MAX) {
      const oldest = cache.keys().next().value;
      if (oldest !== undefined) cache.delete(oldest);
    }
    return res.json(body);
  };
}
