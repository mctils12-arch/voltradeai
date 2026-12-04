// aircraftFindFiled.ts — the Find route's FAA-filed-plan reader (2026-12-04).
// aircraftFind.ts itself holds no FAA source: this adapter is injected from
// routes.ts and reads the SWIM SFDPS plan store. An FAA LADD aircraft (the
// owner asked the FAA to limit display) answers "ladd" and is never shown.

import type { StoredSwimPlan } from "./swimSfdps";
import type { FindFiledPlan } from "./aircraftFind";

export const FILED_SOURCE = "FAA SWIM SFDPS filed flight plan (as filed/amended with the FAA; times are the FAA's estimates until reported actual)";

/** The Find route's filed-plan reader over the SWIM plan store: the FAA plan
 *  for a callsign, or "ladd" for an FAA LADD aircraft (never shown). */
export function filedPlanFromSwim(
  store: () => { lookup(callsign: string, now?: number): StoredSwimPlan | null },
  isLadd: (hex: string | null, callsign: string) => boolean,
  now: () => number = Date.now,
): (callsign: string, hex: string | null) => FindFiledPlan | null | "ladd" {
  return (callsign, hex) => {
    if (isLadd(hex, callsign)) return "ladd";
    const p = store().lookup(callsign, now());
    if (!p || !p.callsign) return null;
    if (/CANCEL|DROPPED|COMPLETED/i.test(p.flightStatus || "")) return null;
    return {
      callsign: p.callsign,
      departure: p.departure,
      arrival: p.arrival,
      departure_time: p.departureTime,
      arrival_time: p.arrivalTime ?? null,
      arrival_actual: !!p.arrivalTimeActual,
      cruise_alt_ft: p.cruiseAltFt,
      status: p.flightStatus,
      updated_at: p.updatedAt,
      source: FILED_SOURCE,
    };
  };
}
