// aircraftGroupFind.ts — GET /api/data/aircraft/group?prefix=AAL: where an
// airline's planes are, worldwide, from the snapshot the server already
// holds ("Take me there" on a group; GridVision overhaul Workstream C item 4,
// 2026-12-10). Registered from globalAircraft.ts with one line.
//
// WHY: the map's airline filter (client/src/lib/air/airFilter.ts) filters
// only the rows already loaded in the viewport, so picking "American" could
// not find American's planes over Europe or Asia. This route answers the same
// callsign-prefix question over the worldwide snapshot (globalSnapshot.ts)
// so the client can fly to where most of them are.
//
// NO UPSTREAM, EVER: the handler reads GlobalSnapshot.rows() and nothing
// else. It does not mark the worldwide feed as wanted (that is
// lastGlobalRequestAt in globalAircraft.ts, which drives the failover sweep),
// it notes no viewer interest, it asks no provider. One snapshot, shared by
// every viewer and every feature (the owner's "no double spending" rule).
// When the snapshot is empty or old, the answer says so with its age.
//
// HONEST COUNTS: the answer carries how many rows the snapshot holds, how
// many matched the prefix, how many of those were left out because their
// position is older than GROUP_MAX_POSITION_AGE_MS, which providers the
// matched rows came from, and the snapshot's age — so "14 American planes"
// reads as "14 of the American callsigns the server can see right now", never
// "all of American's fleet". The key is the BROADCAST CALLSIGN PREFIX (the
// operator's ICAO telephony code), the same rule as the client filter.
//
// BOUNDED: the prefix is 2-4 letters or digits; at most GROUP_ROW_CAP rows
// come back (a larger match is sampled evenly, and the answer says so);
// each row is only lon, lat (2 decimals), callsign and the fix's age; one
// body per prefix and snapshot version is cached GROUP_CACHE_MS and served
// with Cache-Control max-age=10. The public worldwide route already serves
// every row with every field in one request, so this one cannot get more of
// the snapshot out, or faster.

import type { Express } from "express";
import type { GlobalSnapshot, SnapRow } from "./globalSnapshot";
import { clearOnHiddenChange } from "./hiddenAircraft";

export const GROUP_PREFIX_RE = /^[A-Z0-9]{2,4}$/;
/** A matched plane whose position is older than this is left out (and counted). */
export const GROUP_MAX_POSITION_AGE_MS = 120_000;
/** Most rows one answer returns. */
export const GROUP_ROW_CAP = 1_500;
export const GROUP_CACHE_MS = 5_000;
/** The snapshot reads "old" when nothing has been ingested for this long. */
export const GROUP_SNAPSHOT_OLD_MS = 5 * 60_000;
const BODY_CACHE_MAX = 64;

export const GROUP_FIELDS = ["lon", "lat", "callsign", "age_s"] as const;

export const GROUP_HONESTY =
  "Matched by BROADCAST CALLSIGN PREFIX (the operator's ICAO telephony code: AAL123 is American Airlines 123) over the "
  + "worldwide snapshot this server already holds, assembled from community ADS-B receivers. It is what the server can see "
  + "right now, not the airline's whole fleet: planes beyond receiver range (open ocean, polar regions), planes on the ground "
  + "with no fix, flights under another callsign (charters, ferries) and positions older than the stated limit are not in it. "
  + "Nothing is fetched for this request.";

export function parseGroupPrefix(raw: unknown): string | null {
  const p = String(raw ?? "").trim().toUpperCase();
  return GROUP_PREFIX_RE.test(p) ? p : null;
}

export interface GroupSnapshotInfo {
  rows: number;
  /** server clock of the last row change, 0 when never */
  lastIngestAt: number;
}

export interface GroupAnswer {
  at: number;
  prefix: string;
  match: "callsign_prefix";
  snapshot: { rows: number; last_ingest_at: string | null; age_s: number | null; state: "live" | "old" | "empty"; note: string | null };
  /** rows whose callsign starts with the prefix, any age */
  matched: number;
  /** of those, left out: position older than max_position_age_s */
  left_out_stale: number;
  max_position_age_s: number;
  /** matched rows with a fresh position */
  matched_fresh: number;
  /** rows in this answer (matched_fresh, or the cap) */
  returned: number;
  cap: number;
  /** matched_fresh > cap: the rows are an even sample */
  sampled: boolean;
  /** providers of the fresh matched rows */
  sources: Record<string, number>;
  fields: readonly string[];
  rows: Array<[number, number, string, number]>;
  honesty: string;
}

/** Pure: the answer for one prefix over the snapshot's rows. */
export function findGroup(rows: Iterable<SnapRow>, prefix: string, nowMs: number, info: GroupSnapshotInfo): GroupAnswer {
  let matched = 0;
  let stale = 0;
  const fresh: SnapRow[] = [];
  const sources: Record<string, number> = {};
  for (const r of rows) {
    const cs = r.callsign;
    if (!cs || !cs.toUpperCase().startsWith(prefix)) continue;
    matched++;
    if (nowMs - r.seenAt > GROUP_MAX_POSITION_AGE_MS) { stale++; continue; }
    fresh.push(r);
    sources[r.src] = (sources[r.src] || 0) + 1;
  }
  let pick = fresh;
  const sampled = fresh.length > GROUP_ROW_CAP;
  if (sampled) {
    // an EVEN sample (stable order by hex), never the first N: the densest
    // area stays the densest in what is returned
    const sorted = fresh.slice().sort((a, b) => (a.hex < b.hex ? -1 : a.hex > b.hex ? 1 : 0));
    const step = sorted.length / GROUP_ROW_CAP;
    pick = [];
    for (let i = 0; i < GROUP_ROW_CAP; i++) pick.push(sorted[Math.floor(i * step)]);
  }
  const age = info.lastIngestAt > 0 ? nowMs - info.lastIngestAt : null;
  const state: GroupAnswer["snapshot"]["state"] = info.rows === 0 || age === null ? "empty" : age > GROUP_SNAPSHOT_OLD_MS ? "old" : "live";
  const note = state === "empty"
    ? "The server holds no worldwide aircraft snapshot right now (it fills from the world sweep, and while the worldwide map feed is open). Nothing was fetched for this request."
    : state === "old"
      ? `The worldwide snapshot has not changed for ${Math.round((age as number) / 60_000)} min. Nothing was fetched for this request.`
      : null;
  return {
    at: nowMs,
    prefix,
    match: "callsign_prefix",
    snapshot: {
      rows: info.rows,
      last_ingest_at: info.lastIngestAt > 0 ? new Date(info.lastIngestAt).toISOString() : null,
      age_s: age === null ? null : Math.round(age / 1000),
      state, note,
    },
    matched,
    left_out_stale: stale,
    max_position_age_s: GROUP_MAX_POSITION_AGE_MS / 1000,
    matched_fresh: fresh.length,
    returned: pick.length,
    cap: GROUP_ROW_CAP,
    sampled,
    sources,
    fields: GROUP_FIELDS,
    rows: pick.map((r) => [
      Math.round(r.lon * 100) / 100, Math.round(r.lat * 100) / 100,
      String(r.callsign).trim(), Math.max(0, Math.round((nowMs - r.seenAt) / 1000)),
    ]),
    honesty: GROUP_HONESTY,
  };
}

export function registerAircraftGroupRoute(app: Express, deps: {
  snapshot: GlobalSnapshot; now?: () => number;
  /** runs on every request, valid or not: the worldwide route's provider
   *  compliance check (providerCompliance.complianceAuditTick). This route
   *  serves rows of the same providers, so it is audited the same way. */
  onRequest?: () => void;
}): void {
  const now = deps.now ?? Date.now;
  const cache = new Map<string, { at: number; body: string }>();
  clearOnHiddenChange(cache);
  app.get("/api/data/aircraft/group", (req, res) => {
    deps.onRequest?.();
    const prefix = parseGroupPrefix((req.query as Record<string, unknown>).prefix);
    if (!prefix) {
      return res.status(400).json({ error: "prefix: 2-4 letters or digits (an ICAO airline code, e.g. AAL)" });
    }
    const t = now();
    res.set("Cache-Control", "public, max-age=10");
    const key = `${prefix}|${deps.snapshot.version}`;
    const hit = cache.get(key);
    if (hit && t - hit.at <= GROUP_CACHE_MS) {
      res.type("application/json");
      return res.send(hit.body);
    }
    const body = JSON.stringify(findGroup(deps.snapshot.rows({}), prefix, t, { rows: deps.snapshot.size, lastIngestAt: deps.snapshot.lastIngestAt }));
    cache.set(key, { at: t, body });
    if (cache.size > BODY_CACHE_MAX) {
      const oldest = cache.keys().next().value;
      if (oldest !== undefined) cache.delete(oldest);
    }
    res.type("application/json");
    res.send(body);
  });
}
