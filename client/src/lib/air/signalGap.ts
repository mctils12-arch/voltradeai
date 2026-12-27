// A SIGNAL THAT DROPS OUT, AND COMES BACK (owner, 2026-12-27: "if the signal
// comes alive it needs to revert back to it … sometimes on any live signal you
// might lose it for a short time … if it's a few seconds and we know the speed
// and direction we just keep it going").
//
// The short gap is planeMotion's: up to 30 s the plane flies on at its last
// speed and track, to 120 s it still does and is drawn faded as an estimate,
// then it holds. This module decides the two things around that:
//   LOST  the reckoning has run out (the same 120 s, so the plane is never
//         called lost while it is still being flown on). Only then may the
//         filed plan take the live readouts' place, and only for a plane last
//         seen in the air: one that went quiet on the ground has most likely
//         parked, and its next plan is not where it is going now.
//   BACK  the first fresh fix, at once. A fix must be under 60 s old to count,
//         so one that arrives nearly spent cannot flip the card live and lost
//         again a few seconds later.
// Coming back from a hidden tab is no loss: nobody was listening. Nor is a card
// just opened from a feed row that is minutes old. The old state stands until
// the one-plane lookup has had RESUME_GRACE_MS to answer.
// Pure: no DOM, no clock of its own.

import { PLANE_HOLD_AFTER_SEC } from './planeMotion.js';

export type SignalState = 'live' | 'lost';
/** the last real fix may be this old before the signal counts as lost */
export const SIGNAL_LOST_AFTER_SEC = PLANE_HOLD_AFTER_SEC;
/** …and a new one must be this fresh to count as back */
export const SIGNAL_BACK_WITHIN_SEC = 60;
export const RESUME_GRACE_MS = 15_000;

/**
 * The next state. `ageSec` = age of the newest real fix, null = none held.
 * With no fix a card keeps what it was opened as.
 */
export function nextSignalState(prev: SignalState, ageSec: number | null, msSinceResume = Infinity): SignalState {
  if (ageSec == null || !Number.isFinite(ageSec)) return prev;
  if (prev === 'lost') return ageSec <= SIGNAL_BACK_WITHIN_SEC ? 'live' : 'lost';
  if (ageSec <= SIGNAL_LOST_AFTER_SEC) return 'live';
  return msSinceResume < RESUME_GRACE_MS ? 'live' : 'lost';
}

/**
 * Whose filed route to ask for, null = none (the live plan applies). A card
 * opened without a signal asks by what was searched; one that was live asks by
 * the callsign it was flying under, and only when it was last seen airborne.
 */
export function filedIdentFor(o: {
  state: SignalState; openedFor: string | null; callsign: string | null; onGround: boolean;
}): string | null {
  if (o.state === 'live') return null;
  if (o.openedFor) return o.openedFor;
  return o.onGround ? null : o.callsign?.trim() || null;
}
