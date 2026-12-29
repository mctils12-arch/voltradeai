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

/** m; a plane that has come down to less than this over the field is landing (100 ft) */
export const LANDING_BELOW_M = 30;
/** m/s; how it comes down the rest of the way (600 ft/min) */
export const LANDING_SINK_MPS = 3;

/** Is it on its way down? By the last two heights where they differ, by the rate before there are two. */
export function comingDown(was: boolean, wasAltM: number | null | undefined, altM: number | null, rateMs: number | null | undefined, onGround?: boolean | null): boolean {
  if (onGround || altM == null) return false;
  if (wasAltM != null && Math.abs(altM - wasAltM) > 5) return altM < wasAltM;
  return was || (wasAltM == null && rateMs != null && rateMs < -0.3);
}

/**
 * The climb rate of a plane that may be landing. Over the runway a plane levels off, so its last rate is noise and it
 * flew on: seen at Charlotte (Dec 28, 2026), where a jet whose reports stopped just before touchdown ran off the far
 * end at landing speed and came back with the next one. One that has come down to the field lands.
 */
export function landingClimb(climbMs: number, altM: number | null, fieldM: number | null | undefined, down: boolean): number {
  if (!down || altM == null || fieldM == null || climbMs > 0 || !(altM - fieldM < LANDING_BELOW_M)) return climbMs;
  return Math.min(climbMs, -LANDING_SINK_MPS);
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
