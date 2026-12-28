// WHERE A PLANE IS BETWEEN TWO REPORTS (owner, 2026-12-28: "if you lose ADS-B data for a short period of time, you
// already know its altitude and its direction if it was descending or climbing, and you can just sort of calculate off
// of that"). One set of rules for the tapped plane (planeMotion) and for every other one (fleetMotion).
//
// MEASURED on adsb.lol's recorded flights of Dec 22, 2026 (ODbL): 28,091 gaps cut into 2,347 planes, then
// 1,300 to 1,800 landings per line (research/experiments.md has the tables):
//   along        last speed and track, straight on: half within 142 m after 30 s, 2.4 km after 2 min (standing still:
//                2.4 and 10 km). Cruise 50 and 258 m; a climb 179 m and 3.1 km. Past 2 min it is a guess: the limit.
//   up and down  the last climb rate: half within 144 ft after 30 s of climb (height held: 812), 940 after 2 min
//                (3,485). Under 300 fpm the rate is noise: the height holds.
//   landing      height ends at the field, and the plane slows evenly to a stop over 30 s from there. Half within 0.5 km
//                a minute after touchdown; flying on is 3.2 km off, stopping dead at touchdown 1.4.

/** m/s; a rate below this is noise around level flight (300 ft/min) */
export const CLIMB_MIN_MPS = 1.524;
/** m/s; a report above this is a fault, not a climb (6,000 ft/min) */
export const CLIMB_MAX_MPS = 30.48;
/** touchdown to standing */
export const ROLLOUT_SEC = 30;

/** The climb rate to carry on with, m/s up: 0 = hold the height. */
export function usableClimb(rateMs: number | null | undefined, onGround?: boolean | null): number {
  if (onGround || rateMs == null || !Number.isFinite(rateMs)) return 0;
  const a = Math.abs(rateMs);
  return a < CLIMB_MIN_MPS || a > CLIMB_MAX_MPS ? 0 : rateMs;
}

/** Seconds until a descent meets the field; Infinity = it does not, or the field is not known. */
export function secondsToField(altM: number | null, climbMs: number, fieldM: number | null | undefined): number {
  if (altM == null || !(climbMs < 0) || fieldM == null || !Number.isFinite(altM - fieldM)) return Infinity;
  return Math.max(0, (altM - fieldM) / -climbMs);
}

/** Seconds of flight at the last speed that cover the same ground, `t` seconds after the report. */
export function groundSeconds(t: number, touchSec: number): number {
  if (t <= touchSec) return t;
  const x = Math.min(t - touchSec, ROLLOUT_SEC);
  return touchSec + x - (x * x) / (2 * ROLLOUT_SEC);
}

/** Height `t` seconds after the report. A report already below the field's height stays where it is. */
export function heightAfter(altM: number, climbMs: number, t: number, touchSec: number): number {
  return altM + climbMs * Math.min(t, touchSec);
}
