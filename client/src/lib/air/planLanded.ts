// THE FILED ROUTE ENDS WITH THE FLIGHT (seen on the owner's own picture, 2026-12-28: a plane rolling out in Charlotte
// with "KMCO → KCLT · FILED" still standing over it and its route line still drawn). Once a plane is on the ground at
// its plan's destination there is nothing left ahead of it: no line, no label, until it flies again or files the next leg.
import { distMeters } from './trackModel.js';
import type { FlightPlan } from './flightPlan.js';

/** a runway's far end lies up to 7 km from its airport's own point (Denver) */
export const LANDED_NEAR_M = 10_000;
/** a bounce, or one row that says "in the air", does not bring the route back; a go-around does */
export const LANDED_RELEASE_MS = 15_000;

export interface LandedState {
  landed: boolean;
  /** this plane was seen in the air while its card was open */
  flew: boolean;
  /** the destination it landed at */
  dest: string;
  lastGroundMs: number;
}
export const LANDED_START: LandedState = { landed: false, flew: false, dest: '', lastGroundMs: 0 };

/** Pure. `pos` null = not heard right now: what was last known stands. */
export function nextLanded(
  was: LandedState,
  plan: Pick<FlightPlan, 'origin' | 'destination'> | null,
  pos: { lat: number; lon: number; onGround: boolean } | null,
  nowMs: number,
): LandedState {
  const d = plan?.destination ?? null;
  const dest = d ? `${d.lat.toFixed(2)},${d.lon.toFixed(2)}` : '';
  const flew = was.flew || (!!pos && !pos.onGround);
  const held = was.landed && was.dest === dest;
  if (!d || !pos) return { ...was, landed: held, flew };
  if (!pos.onGround) return { ...was, flew, landed: held && nowMs - was.lastGroundMs < LANDED_RELEASE_MS };
  const toDest = distMeters(pos.lat, pos.lon, d.lat, d.lon);
  const o = plan?.origin ?? null;
  // out and back to one field, or two fields side by side: on the ground there is the start until it was seen flying
  const atStart = !was.flew && !!o && distMeters(pos.lat, pos.lon, o.lat, o.lon) <= toDest;
  return { landed: held || (toDest <= LANDED_NEAR_M && !atStart), flew, dest, lastGroundMs: nowMs };
}
