// aircraftFindFiled.ts — the FAA-filed plan of an aircraft that is NOT live
// (2026-12-04; which plan, by tail number, and its drawn route: 2026-12-27).
// aircraftFind.ts itself holds no FAA source: the reader below is injected
// from routes.ts and reads the SWIM SFDPS plan store. An FAA LADD aircraft (the
// owner asked the FAA to limit display) answers "ladd" and is never shown.
//
// WHICH PLAN: a tail can have several plans on file (CLT->TEB now, TEB->CLT
// tonight). pickFiledPlan takes the flight under way, else the next one to
// leave, else the last one that ended; never simply the last one updated.
// The Find answer and the drawn route use this one picker, so the words and
// the line on the map are always the same flight.
//
// BY TAIL NUMBER: a plan filed under an operator's flight number (EJA786) is
// also found by the tail the FAA message names, when it names one. LADD is
// checked for the query AND for the plan's own flight number and tail.

import type { StoredSwimPlan } from "./swimSfdps";
import { isScheduledAirlineFlight, ownerPlansOn, planHidden, type OwnerPlans, type PlanHold } from "./filedPlanPrivacy";
import type { FindFiledPlan } from "./aircraftFind";

export const FILED_SOURCE = "filed US flight plan, as filed and amended (times are air traffic control's estimates until reported actual)";

export type FiledPhase = "underway" | "upcoming" | "undated" | "landed" | "past";
/** a flight this long past its ETA with no landing report is over, not late */
export const FILED_ARRIVAL_GRACE_MS = 90 * 60_000;
/** a plan still only PROPOSED this long after its departure time did not go */
export const FILED_PROPOSED_GRACE_MS = 2 * 3600_000;

/** Where a filed plan stands now, from the plan's own times and status. */
export function filedPhase(p: Pick<StoredSwimPlan, "departureTime" | "arrivalTime" | "arrivalTimeActual" | "flightStatus">, now: number): FiledPhase {
  const arr = p.arrivalTime ?? null;
  if (p.arrivalTimeActual && arr != null && arr <= now) return "landed";
  if (arr != null && now - arr > FILED_ARRIVAL_GRACE_MS) return "past";
  const dep = p.departureTime;
  if (dep == null) return "undated";
  if (dep > now) return "upcoming";
  if (/PROPOSED|PLANNED|FILED/i.test(p.flightStatus || "")) return now - dep > FILED_PROPOSED_GRACE_MS ? "past" : "upcoming";
  return "underway";
}

const RANK: Record<FiledPhase, number> = { underway: 0, upcoming: 1, undated: 2, landed: 3, past: 4 };

/** The one plan to show for an aircraft with no signal, or null. */
export function pickFiledPlan(plans: readonly StoredSwimPlan[], now: number): StoredSwimPlan | null {
  const open = plans.filter((p) => p.callsign && !/CANCEL|COMPLETED/i.test(p.flightStatus || ""));
  const key = (p: StoredSwimPlan): [number, number] => {
    const ph = filedPhase(p, now);
    // under way: the latest departure; upcoming: the soonest; ended: the latest
    const t = ph === "upcoming" ? (p.departureTime ?? 0)
      : ph === "underway" ? -(p.departureTime ?? 0)
        : ph === "undated" ? -p.updatedAt : -(p.arrivalTime ?? p.departureTime ?? 0);
    return [RANK[ph], t];
  };
  let best: StoredSwimPlan | null = null;
  let bk: [number, number] = [Infinity, Infinity];
  for (const p of open) {
    const k = key(p);
    if (k[0] < bk[0] || (k[0] === bk[0] && (k[1] < bk[1] || (k[1] === bk[1] && best != null && p.updatedAt > best.updatedAt)))) { best = p; bk = k; }
  }
  return best;
}

export interface FiledPlanStore { plansFor(ident: string, now?: number): StoredSwimPlan[] }
export type LaddCheck = (hex: string | null, callsign: string) => boolean;

/** The plan for a callsign or tail; "ladd" when it must not be shown; "held" when it may not be shown until the FAA's
 *  own list is in place (filedPlanPrivacy.ts), said alike whether or not a plan exists; null = none on file. */
export function lookupFiledPlan(store: FiledPlanStore, isLadd: LaddCheck, ident: string, hex: string | null, now: number, hold?: PlanHold, own?: OwnerPlans | null): StoredSwimPlan | null | "ladd" | "held" {
  // the owner with the switch on (ownerPlaneView.ts): listed aircraft's plans too, from their own store
  if (own) return pickFiledPlan([...own.swim.plansFor(ident, now), ...store.plansFor(ident, now)], now);
  if (isLadd(hex, ident)) return "ladd";
  // a plan of an aircraft on the FAA's own list is as if nobody had filed it
  const p = pickFiledPlan(store.plansFor(ident, now).filter((x) => !planHidden({ hex, callsign: x.callsign, registration: x.registration })), now);
  if (!p || !p.callsign) return !isScheduledAirlineFlight(ident) && hold?.(ident) ? "held" : null;
  if (hold?.(p.callsign, p.registration)) return "held";
  if (isLadd(null, p.callsign) || (p.registration && isLadd(null, p.registration))) return "ladd";
  return p;
}

/** The Find route's filed-plan reader over the SWIM plan store. */
export function filedPlanFromSwim(
  store: () => FiledPlanStore,
  isLadd: LaddCheck,
  now: () => number = Date.now,
  hold?: PlanHold,
): (callsign: string, hex: string | null, all?: boolean) => FindFiledPlan | null | "ladd" | "held" {
  return (callsign, hex, all) => {
    const t = now();
    const p = lookupFiledPlan(store(), isLadd, callsign, hex, t, all ? undefined : hold, all ? ownerPlansOn() : null);
    if (p === null || p === "ladd" || p === "held") return p;
    return {
      callsign: p.callsign as string,
      departure: p.departure,
      arrival: p.arrival,
      departure_time: p.departureTime,
      arrival_time: p.arrivalTime ?? null,
      arrival_actual: !!p.arrivalTimeActual,
      cruise_alt_ft: p.cruiseAltFt,
      status: p.flightStatus,
      phase: filedPhase(p, t),
      updated_at: p.updatedAt,
      source: FILED_SOURCE,
    };
  };
}
