/**
 * fleetCoverage.ts — is a change in the fleet series the owners', or the
 * archive's? (open_questions.md 2026-12-17 (fl1), HONESTY METRIC.)
 *
 * The fleet-utilization series (fleetUtilization.ts) counts each owner's
 * weekly airborne hours from our own aircraft-position archive. Those hours
 * depend on how much of the sky the feed chain saw that week: when the chain
 * changes (a fallback provider added, a quota fixed) EVERY owner's hours move
 * together. On 2026-11-16 that happened: the archive-wide level roughly
 * tripled (research/fleet_coverage_2026-12-17.json). Served raw, an owner's
 * November read against its October measures the feed chain, not the owner.
 *
 * This module measures the common mode the same way
 * scripts/fleet_coverage_check.py does (its port; the arithmetic is pinned by
 * test_fleet_coverage_check.py and by fleetCoverage.test.ts):
 *
 *   index[w] = median over a CONTROL PANEL of hours[o][w] / mean_w(hours[o])
 *
 * The panel: every served owner (2+ airframes, any registrant type) with a
 * reading in every COMPLETE week of the window and a non-zero mean. A BREAK
 * is the split maximising |mean log index after - mean log index before|
 * with at least MIN_SIDE weeks each side, kept when the ratio of geometric
 * means is >= SHIFT_FLAG either way; segments either side are searched again
 * (binary segmentation), so a later feed-chain change is found too once it
 * has MIN_SIDE weeks behind it.
 *
 * Two deliberate differences from the script, both stated in the payload:
 *  - the week still in progress at as_of is left out of the fit (a partial
 *    week reads low for every owner and would pull the index down); it is
 *    named in `in_progress_week`;
 *  - the panel is every registrant type (the script's cross-check panel),
 *    because the route describes the archive, not one owner class.
 *
 * Nothing here corrects a number. The series keeps serving raw hours; this
 * reports the index and the breaks beside them so the reader (the /data page,
 * an API customer) can tell which weeks compare.
 */

export const COVERAGE = {
  /** first week clear of the v1.0.578 weekly-archive rollout (2026-09-03 finding) */
  START: "2026-08-10",
  MIN_SIDE: 4,
  /** a week the whole panel missed counts as 0.1% of normal, not -inf */
  LOG_FLOOR: 1e-3,
  /** a level shift at least this large (either way) is a break */
  SHIFT_FLAG: 1.5,
  /** fewer panel owners than this and no index is served */
  MIN_PANEL: 10,
} as const;

export interface WeeklyOwner {
  weekly: Record<string, { f: number; h: number }>;
}

export interface CoverageBreak {
  /** Monday of the first week after the break */
  first_week_after: string;
  /** geometric-mean index after / before, within its segment */
  ratio: number;
}

export interface FleetCoverage {
  method: string;
  start: string;
  /** complete weeks the index covers, sorted */
  weeks: string[];
  panel_n: number;
  /** week -> archive-wide coverage index (1 = a panel owner's average week) */
  index: Record<string, number>;
  breaks: CoverageBreak[];
  /** weeks on or after this compare with each other (the latest break); null = no break */
  comparable_from: string | null;
  /** the week containing as_of, left out of the fit */
  in_progress_week: string | null;
  note: string;
}

export interface CoverageUnavailable {
  unavailable: string;
}

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;

/** Monday (ISO date) of the week containing epoch-ms t. */
export function mondayOf(tMs: number): string {
  const d = new Date(tMs);
  d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
  return d.toISOString().slice(0, 10);
}

/** The largest single level shift in `weeks` (a slice of the index), or null. */
export function largestShift(index: Record<string, number>, weeks: string[], minSide: number = COVERAGE.MIN_SIDE): { k: number; ratio: number } | null {
  const logs = weeks.map((w) => Math.log(Math.max(index[w], COVERAGE.LOG_FLOOR)));
  let best: { k: number; ratio: number } | null = null;
  let bestSize = -1;
  for (let k = minSide; k <= weeks.length - minSide; k++) {
    const d = mean(logs.slice(k)) - mean(logs.slice(0, k));
    if (Math.abs(d) > bestSize + 1e-12) { best = { k, ratio: Math.exp(d) }; bestSize = Math.abs(d); }
  }
  return best;
}

/** Binary segmentation: every flagged break, sorted by week. */
export function findBreaks(index: Record<string, number>, weeks: string[]): CoverageBreak[] {
  const out: CoverageBreak[] = [];
  const walk = (seg: string[]) => {
    if (seg.length < 2 * COVERAGE.MIN_SIDE) return;
    const s = largestShift(index, seg);
    if (!s || Math.max(s.ratio, 1 / s.ratio) < COVERAGE.SHIFT_FLAG) return;
    out.push({ first_week_after: seg[s.k], ratio: +s.ratio.toFixed(3) });
    walk(seg.slice(0, s.k));
    walk(seg.slice(s.k));
  };
  walk(weeks);
  return out.sort((a, b) => a.first_week_after.localeCompare(b.first_week_after));
}

/** The archive-wide coverage index and its breaks for the served owners. */
export function fleetCoverage(owners: WeeklyOwner[], asOfMs: number, start: string = COVERAGE.START): FleetCoverage | CoverageUnavailable {
  const inProgress = mondayOf(asOfMs);
  const weekSet = new Set<string>();
  for (const o of owners) for (const w of Object.keys(o.weekly || {})) if (w >= start && w < inProgress) weekSet.add(w);
  const weeks = Array.from(weekSet).sort();
  if (weeks.length < 2 * COVERAGE.MIN_SIDE) return { unavailable: `only ${weeks.length} complete weeks since ${start}; ${2 * COVERAGE.MIN_SIDE} needed` };

  const panel: number[][] = [];
  for (const o of owners) {
    const hs = weeks.map((w) => o.weekly?.[w]?.h);
    if (hs.some((h) => typeof h !== "number" || !Number.isFinite(h))) continue;
    const m = mean(hs as number[]);
    if (m <= 0) continue;
    panel.push((hs as number[]).map((h) => h / m));
  }
  if (panel.length < COVERAGE.MIN_PANEL) return { unavailable: `control panel has ${panel.length} owners with a reading in every week since ${start}; ${COVERAGE.MIN_PANEL} needed` };

  const index: Record<string, number> = {};
  weeks.forEach((w, j) => { index[w] = +median(panel.map((row) => row[j])).toFixed(4); });
  const breaks = findBreaks(index, weeks);
  const last = breaks.length ? breaks[breaks.length - 1].first_week_after : null;
  return {
    method: "median over a panel of owners (a reading in every complete week, any registrant type) of each owner's week / its own mean week; breaks = level shifts >= 1.5x between geometric means, min 4 weeks each side (binary segmentation). Port of scripts/fleet_coverage_check.py.",
    start,
    weeks,
    panel_n: panel.length,
    index,
    breaks,
    comparable_from: last,
    in_progress_week: inProgress,
    note: last
      ? `the archive's coverage changed at the week of ${last} (archive-wide level ${breaks[breaks.length - 1].ratio}x): hours before and after that week measure the feed chain as much as the owner and do not compare; hours / index[week] is an ESTIMATE of an owner's level net of coverage`
      : "no coverage break in the window: weeks compare with each other",
  };
}
