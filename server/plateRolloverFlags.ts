// plateRolloverFlags.ts — the switches and the night window of the d-TPP plate
// rollover (server/procCycleRollover.ts), in one small module so the store
// (server/dtpp.ts), the job and the heartbeat registry read the same rules.
//
//   VOLTRADE_PLATE_ROLLOVER  default ON. Off: no staging, no pre-warm, no
//                            proactive swap and no shrink guard: the d-TPP and
//                            CIFP stores behave exactly as before the rollover
//                            (lazy reload on the first request of a new cycle).
//   VOLTRADE_PLATE_EXPIRY    default OFF. Deleting superseded cycles' plates
//                            from the archive bucket is the owner's decision:
//                            those objects can be the only copy once the FAA
//                            stops hosting the cycle. Off: not one delete is
//                            issued; the status says what expiry WOULD remove.
//
// NIGHT WINDOW: staging and pre-warm start only between 00:00 and 04:00 ET,
// and a pre-warm run still going at 04:00 ET stops at its next loop check and
// resumes the next night. The swap at the cycle change (0901Z, 04:01 ET in
// winter, 05:01 in summer) is not windowed: it is the change itself.
import { zonedParts } from "./jobHeartbeat";

export const PLATE_ROLLOVER_ENV = "VOLTRADE_PLATE_ROLLOVER";
export const PLATE_EXPIRY_ENV = "VOLTRADE_PLATE_EXPIRY";
export const PLATE_WINDOW_START_MIN = 0;
export const PLATE_WINDOW_END_MIN = 4 * 60;
/** a next-cycle metafile with fewer plates than this share of the served one's is refused (NASR's MIN_SHARE) */
export const PLATE_MIN_SHARE = 0.9;
const ET = "America/New_York";

const truthy = (raw: string | undefined, dflt: boolean): boolean => {
  if (raw === undefined) return dflt;
  const v = raw.trim().toLowerCase();
  return v === "1" || v === "true" || v === "on" || v === "yes";
};

export function plateRolloverEnabled(env: Record<string, string | undefined> = process.env): boolean {
  return truthy(env[PLATE_ROLLOVER_ENV], true);
}

export function plateExpiryEnabled(env: Record<string, string | undefined> = process.env): boolean {
  return truthy(env[PLATE_EXPIRY_ENV], false);
}

export function inPlateNightWindow(nowMs: number): boolean {
  const m = zonedParts(nowMs, ET).minutes;
  return m >= PLATE_WINDOW_START_MIN && m < PLATE_WINDOW_END_MIN;
}

export interface PlateWorkDecision { swap: boolean; stage: boolean; prewarm: boolean; expiry: "delete" | "preview" | "none"; reason: string }

/** Pure: what one tick may do at `nowMs`. */
export function decidePlateWork(nowMs: number, env: Record<string, string | undefined> = process.env): PlateWorkDecision {
  if (!plateRolloverEnabled(env)) return { swap: false, stage: false, prewarm: false, expiry: "none", reason: `${PLATE_ROLLOVER_ENV} off` };
  const night = inPlateNightWindow(nowMs);
  return {
    swap: true,
    stage: night,
    prewarm: night,
    expiry: plateExpiryEnabled(env) ? "delete" : "preview",
    reason: night ? "inside the 00:00-04:00 ET window" : "outside the 00:00-04:00 ET window: swap check only",
  };
}
