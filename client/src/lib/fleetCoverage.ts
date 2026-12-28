// What the fleet-utilization page says about the archive's own coverage
// (2026-12-18, open_questions (fl1), HONESTY METRIC). The server
// (server/fleetCoverage.ts) serves `coverage`: an archive-wide index per
// week and the weeks where the feed chain changed the level of EVERY owner's
// hours (2026-11-16: about 2.8x). Raw hours either side of such a break do not
// compare; this says so in words and gives the hours since the latest break,
// which do. Pure: the page passes in the payload's `coverage` and an owner.

import { dayWords } from "./dayWords";

export interface CoverageBreak { first_week_after: string; ratio: number }

export interface FleetCoveragePayload {
  weeks?: string[];
  panel_n?: number;
  index?: Record<string, number>;
  breaks?: CoverageBreak[];
  comparable_from?: string | null;
  in_progress_week?: string | null;
  unavailable?: string;
}

const UNKNOWN = "We can't tell yet whether we see as many flights now as in earlier weeks, so weeks may not compare.";

/** What the page says above the table, in a visitor's words: since when our
 *  own view of the sky changed (ISO week starts, as served), or that it did
 *  not, or that we can't tell. */
export function breakLine(c: FleetCoveragePayload | null | undefined): { kind: "break" | "none" | "unknown"; text: string } {
  if (!c || c.unavailable) return { kind: "unknown", text: UNKNOWN };
  const bs = c.breaks ?? [];
  if (!bs.length) {
    const from = c.weeks?.[0];
    return { kind: "none", text: `We see about as many flights every week${from ? ` since ${dayWords(from)}` : ""}, so weeks compare with each other.` };
  }
  const last = bs[bs.length - 1];
  const since = last.first_week_after;
  const seen = bs.length > 1
    ? `How many flights we see changed on ${bs.map((b) => dayWords(b.first_week_after)).join(" and ")}, so hours before and after those dates don't compare.`
    : `We see ${last.ratio >= 1 ? "more" : "fewer"} flights since ${dayWords(since)}, so hours before and after don't compare.`;
  return { kind: "break", text: `${seen} To compare companies over time, use "Hours since ${dayWords(since)}".` };
}

/** Raw airborne hours in the weeks on or after `from` (null when no break). */
export function hoursSince(weekly: Record<string, { h: number }>, from: string | null | undefined): number | null {
  if (!from) return null;
  let h = 0;
  for (const [w, v] of Object.entries(weekly)) if (w >= from) h += v.h;
  return +h.toFixed(1);
}
