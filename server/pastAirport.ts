// pastAirport.ts: the field a recorded flight's first or last position belongs to.
import { nearestAirport, type AirportMatch } from "./airportsIndex";
import { CUT_SEC, type DayFlight } from "./pastFlights";
import type { SkyAlt } from "./skyDay";

export interface PastAirport { id: string; name: string }
/** height above the field at which a position still counts as leaving or reaching it */
export const NEAR_FIELD_M = 900;
export function airportNear(f: { la: number; lo: number; alt: SkyAlt }): PastAirport | null {
  if (f.alt == null || (typeof f.alt === "number" && f.alt > 18_000)) return null;
  // on the ground the field is under it; low in the air it is a few km further on
  const a: AirportMatch | null = nearestAirport(f.la, f.lo, f.alt === "ground" ? 6 : 9, ["L", "M", "S", "W"]);
  if (!a || (typeof f.alt === "number" && a.el != null && f.alt * 0.3048 - a.el > NEAR_FIELD_M)) return null;
  return { id: a.id, name: a.n };
}
/** both fields of a flight in the day that began at t0 */
export function nameEnds(x: DayFlight, t0: number): void {
  x.from = !x.start_seen && x.takeoff_t - t0 < CUT_SEC ? "" : airportNear(x.start)?.id ?? "";
  x.to = !x.end_seen && t0 + 86_400 - x.landing_t < CUT_SEC ? "" : airportNear(x.end)?.id ?? "";
}
