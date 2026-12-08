// FLIGHT REPLAY ASK (2026-12-08, "Replay this flight" on the plane card).
//
// The plane card already reads the flight it shows (GET
// /api/data/track/aircraft/:hex — server/aircraftFlightTrack.ts: the whole
// newest flight, or the trip the card's list picked, with
// `flight: { start_t, end_t, fixes, in_progress }` and the points). This turns
// THAT response into one openReplay request (lib/replay/openReplay.ts), so the
// card needs no second read:
//   - from = the flight's first fix; to = its last fix plus RECEIVE_PAD_SEC,
//     or now while it is still flying. The pad: the replay reads the
//     archive's RECEIVE stamps, which trail the fix times the card is given
//     by the feed's position age (the card route measured up to 51 s);
//     without it the newest fixes would fall just past the range;
//   - bbox = the box around the fixes the card holds (evenly thinned, takeoff
//     and the newest fix always kept), so the Time Machine frames the route;
//     omitted for a flight across the antimeridian (a [w,s,e,n] box cannot
//     hold it; the focus still flies to the plane);
//   - no flight (nothing archived for the plane in the card's range) is a
//     REASON, never a request — the card shows it on a disabled control.

import type { OpenReplayRequest } from "./openReplay.ts";

export const RECEIVE_PAD_SEC = 90;
/** a single-fix (or straight north-south / east-west) flight still gets a box */
const MIN_BOX_DEG = 0.05;

export interface CardFlight { start_t: number; end_t: number; fixes: number; in_progress: boolean }
export interface CardTrackResponse {
  flight?: CardFlight | null;
  points?: Array<{ la?: number; lo?: number }>;
}

/** what the card keeps from its track read: the flight and the box around
 *  its fixes (not the points themselves) */
export interface CardFlightSummary { flight: CardFlight | null; bbox: [number, number, number, number] | null }

export function summarizeCardTrack(resp: CardTrackResponse | null | undefined): CardFlightSummary {
  const fl = resp?.flight;
  return { flight: fl ? { start_t: fl.start_t, end_t: fl.end_t, fixes: fl.fixes, in_progress: !!fl.in_progress } : null, bbox: fixesBox(resp?.points ?? []) };
}

export type FlightReplayAsk =
  | { ok: true; ask: OpenReplayRequest; fixes: number; inProgress: boolean }
  | { ok: false; reason: string };

export function flightReplayAsk(hex: string, card: CardFlightSummary | null | undefined, nowSec: number): FlightReplayAsk {
  const fl = card?.flight;
  if (!fl || !(fl.fixes > 0) || !Number.isFinite(fl.start_t) || !Number.isFinite(fl.end_t) || fl.end_t < fl.start_t) {
    return { ok: false, reason: "No archived flight to replay" };
  }
  const from = Math.floor(fl.start_t);
  const to = fl.in_progress ? Math.floor(nowSec) : Math.min(Math.floor(nowSec), Math.ceil(fl.end_t) + RECEIVE_PAD_SEC);
  if (!(to > from)) return { ok: false, reason: "No archived flight to replay" };
  const ask: OpenReplayRequest = { kind: "aircraft", id: hex.toLowerCase(), from, to };
  if (card?.bbox) ask.bbox = card.bbox;
  return { ok: true, ask, fixes: fl.fixes, inProgress: !!fl.in_progress };
}

/** [w, s, e, n] around the fixes, or null (no fixes, or across the antimeridian) */
export function fixesBox(points: Array<{ la?: number; lo?: number }>): [number, number, number, number] | null {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  for (const p of points) {
    const la = p.la, lo = p.lo;
    if (typeof la !== "number" || typeof lo !== "number" || !Number.isFinite(la) || !Number.isFinite(lo)) continue;
    if (lo < w) w = lo;
    if (lo > e) e = lo;
    if (la < s) s = la;
    if (la > n) n = la;
  }
  if (!Number.isFinite(w)) return null;
  if (e - w > 180) return null;
  const grow = (lo: number, hi: number, min: number, max: number): [number, number] => {
    if (hi - lo >= MIN_BOX_DEG) return [lo, hi];
    const mid = (lo + hi) / 2;
    return [Math.max(min, mid - MIN_BOX_DEG / 2), Math.min(max, mid + MIN_BOX_DEG / 2)];
  };
  const [w2, e2] = grow(w, e, -180, 180);
  const [s2, n2] = grow(s, n, -90, 90);
  return [w2, s2, e2, n2];
}
