// vesselTrackSanity.ts — server side of the track sanity filter (2026-12-16,
// owner report "SHIP TRACKS ZIGZAG"). The pure logic and the root cause are in
// shared/trackSanity.ts; this file shapes it for the two vessel track reads:
//   - GET /api/data/track/vessels/:mmsi (the ship card's trail and its
//     "Replay this voyage"): vesselTrackPayload;
//   - the Time Machine's vessel window (server/aircraftWindow.ts readWindow,
//     kind "vessels"): sanitizeWindowVesselPoints;
// and holds the store-side guard newerVesselFix (routes.ts, the Digitraffic
// poll) so an older fix never overwrites a newer one in the latest-position map.
//
// Display only: nothing here is read by the trading bot.
import { sanitizeTrack, trackSanityNote, vesselSpeedCapKn, type TrackFix } from "../shared/trackSanity";

/** One other transmitter's positions on the same MMSI, returned beside the main track, never joined to it. */
export interface OtherTransmitter<T> { points: T[]; count: number; from: number; to: number }

export interface VesselTrackSanity {
  cap_kn: number;
  dropped: { invalid: number; duplicate: number; jump: number };
  /** another transmitter reports this MMSI (its positions are in other_transmitters) */
  mmsi_collision: boolean;
  /** the other transmitter was heard during this ship's own track, not only before it */
  interleaved: boolean;
  /** the card's plain-words line; absent when the track needed no change */
  note?: string;
}

/**
 * The fields the vessel track route returns in place of its raw points:
 * `points` (the main transmitter, time-ordered, impossible jumps removed),
 * `other_transmitters` (each its own segment) and `sanity` (what was done).
 * `shiptype` is the AIS type code the server holds for this MMSI (null when
 * none was broadcast: the unknown-type cap applies).
 */
export function vesselTrackPayload<T extends TrackFix>(points: readonly T[], shiptype: number | null | undefined):
  { points: T[]; other_transmitters: Array<OtherTransmitter<T>>; sanity: VesselTrackSanity } {
  const r = sanitizeTrack(points, { capKn: vesselSpeedCapKn(shiptype) });
  const note = trackSanityNote(r);
  return {
    points: r.points,
    other_transmitters: r.others.map((s) => ({ points: s, count: s.length, from: s[0].t, to: s[s.length - 1].t })),
    sanity: { cap_kn: r.capKn, dropped: r.dropped, mmsi_collision: r.collision, interleaved: r.interleaved, ...(note ? { note } : {}) },
  };
}

/**
 * Window rows are tuples [t, la, lo, al]. Returns the main transmitter's rows
 * (input order kept: the caller has already time-sorted them) and how many
 * rows were left out as another transmitter or as impossible jumps.
 */
export function sanitizeWindowVesselPoints<R extends [number, number, number, number | null]>(rows: readonly R[], shiptype: number | null | undefined):
  { rows: R[]; otherTransmitterRows: number; jumpRows: number } {
  const fixes = rows.map((row, k) => ({ t: row[0], la: row[1], lo: row[2], k }));
  const r = sanitizeTrack(fixes, { capKn: vesselSpeedCapKn(shiptype) });
  return {
    rows: r.points.map((p) => rows[p.k]),
    otherTransmitterRows: r.others.reduce((s, o) => s + o.length, 0),
    jumpRows: r.dropped.jump + r.dropped.invalid,
  };
}

/**
 * Store-side guard for the latest-position map: a fix replaces the held one
 * only when it is not older. aisstream fixes carry their receive time and
 * Digitraffic fixes their own broadcast time, which at poll time is about
 * 80 s old for a moving ship (measured 2026-12-16: median 86 s over 261
 * moving vessels); before this guard the poll wrote that older position over
 * a newer aisstream one, and the archive tick could record it after the newer
 * one.
 */
export function newerVesselFix(heldAtMs: number | null | undefined, nextAtMs: number): boolean {
  return !(typeof heldAtMs === "number" && Number.isFinite(heldAtMs)) || nextAtMs >= heldAtMs;
}
