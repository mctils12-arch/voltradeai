// What the fleet-utilization page says about the archive's own coverage
// (2026-12-18, open_questions (fl1), HONESTY METRIC). The server
// (server/fleetCoverage.ts) serves `coverage`: an archive-wide index per
// week and the weeks where the feed chain changed the level of EVERY owner's
// hours (2026-11-16: about 2.8x). Raw hours either side of such a break do not
// compare; this says so in words and gives the hours since the latest break,
// which do. Pure: the page passes in the payload's `coverage` and an owner.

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

const fmtRatio = (r: number) => (r >= 1 ? `${r.toFixed(1)}×` : `${(1 / r).toFixed(1)}× lower`);

/** One sentence for the page: the breaks (ISO week starts, as served), or why there is no index. */
export function breakLine(c: FleetCoveragePayload | null | undefined): { kind: "break" | "none" | "unknown"; text: string } {
  if (!c) return { kind: "unknown", text: "Archive coverage index not served by this build: weeks may not compare." };
  if (c.unavailable) return { kind: "unknown", text: `Archive coverage index unavailable (${c.unavailable}): weeks may not compare.` };
  const bs = c.breaks ?? [];
  if (!bs.length) return { kind: "none", text: `No archive coverage break since ${c.weeks?.[0] ?? "the window start"} (panel of ${c.panel_n ?? 0} owners): weeks compare with each other.` };
  const parts = bs.map((b) => `week of ${b.first_week_after} (${fmtRatio(b.ratio)})`);
  const last = bs[bs.length - 1].first_week_after;
  return {
    kind: "break",
    text: `The archive's coverage changed at the ${parts.join(" and the ")}: every owner's hours moved together with the feed chain, whatever its own flying did, measured on a panel of ${c.panel_n ?? 0} owners. Hours before and after ${last} do not compare; totals mix both. The "since ${last}" column compares.`,
  };
}

/** Raw airborne hours in the weeks on or after `from` (null when no break). */
export function hoursSince(weekly: Record<string, { h: number }>, from: string | null | undefined): number | null {
  if (!from) return null;
  let h = 0;
  for (const [w, v] of Object.entries(weekly)) if (w >= from) h += v.h;
  return +h.toFixed(1);
}
