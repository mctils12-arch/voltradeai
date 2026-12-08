// FIRST ROWS FIRST — how GET /api/data/aircraft answers a view it has no
// cached answer for (2026-12-06; Rendering & Motion Law V: "failover must
// never block first paint; render last-known cached state immediately, swap
// when live data lands").
//
// BEFORE. A view with no cache entry (every pan to a new box: the cache key
// is the box, rounded to 0.1 degree) waited for EVERY disc of its plan before
// it answered: about 0.4 s for one disc, 1.3 s for four, 2.0 s for eight at a
// 0.4 s provider. And when no provider could be asked at all it answered 502,
// whatever the worldwide snapshot held for the same ground (2026-12-04: 972
// such answers to one browser in 90 minutes). With each provider held to its
// published rate (one request budget per provider,
// providers/aircraft/budget.ts) eight discs take about 8 s, and a
// wait-for-all answer would take that long too.
//
// NOW. The discs still load in the background, in budget order, nearest the
// view centre first. The answer does not wait for them:
//   1. if the whole refresh has already settled, it is the answer (as before);
//   2. else, if the worldwide snapshot already holds aircraft inside the
//      plan's footprint, they are the answer AT ONCE, each row carrying its
//      age (`seen_pos`) and `stale` when its fix is older than 2 minutes;
//   3. else the answer waits for the FIRST disc only (the view centre), not
//      for all of them.
// A partial answer says so: `partial: true`, `pending_discs`, `discs_total`,
// `held_rows`, and `retry_after_ms`. The next poll finds either more held
// rows (every disc that lands goes into the snapshot through the fix bus) or
// the finished, cached refresh. Nothing is invented: a held row is a real fix
// a provider gave us, at its own time, and it is never written to the archive
// a second time.
//
// BACKWARD COMPATIBLE. The rows are in the shape the map already draws for
// the worldwide feed (client/src/lib/air/globalFeed.ts AdaptedAircraft), which
// it dims when `stale`; the envelope keeps `source`, `kind`, `time`, `count`,
// `coverage`, `coverage_note`, `tiling` and `aircraft`. A client that does not
// know `partial` simply draws the held rows and gets the rest on its next
// poll. `time` is never a whole number of seconds on a partial answer, so it
// can never equal a finished refresh's `time` and trip the `since=` shortcut.
//
// Pure: no fetch, no timer of its own beyond the injected sleep.

import { haversineNm } from "./globalDiscPlan";
import type { SnapRow } from "./globalSnapshot";
import type { DiscPlan } from "./aircraftTiling";

/** a held row older than this is flagged `stale` (the map dims it); mirrors
 *  client/src/lib/air/globalFeed.ts STALE_ROW_MS */
export const HELD_STALE_MS = 120_000;
/** what a partial answer suggests as the wait before asking again */
export const PARTIAL_RETRY_AFTER_MS = 1_500;
const FT_TO_M = 0.3048;
const KT_TO_MS = 0.514444;

/** One held aircraft, in the row shape the map's renderers read. */
export interface HeldAircraft {
  icao24: string;
  callsign: string;
  registration: string;
  lon: number;
  lat: number;
  altitude_m: number | null;
  on_ground: boolean;
  velocity_ms: number | null;
  heading: number | null;
  type: string | null;
  category: string | null;
  /** the provider that gave this fix */
  provider: string;
  /** age of the fix in seconds at the answer's `time` */
  seen_pos: number;
  /** fix older than HELD_STALE_MS */
  stale: boolean;
}

/** Snapshot rows -> held rows, restricted to the plan's footprint (inside one
 *  of its discs), so the first answer never covers more ground than the
 *  finished refresh will. Freshest first. Pure. */
export function heldRowsForPlan(rows: SnapRow[], plan: Pick<DiscPlan, "centers" | "radiusNm">, nowMs: number): HeldAircraft[] {
  const out: HeldAircraft[] = [];
  for (const r of rows) {
    if (!Number.isFinite(r.lat) || !Number.isFinite(r.lon) || !r.hex) continue;
    let inside = false;
    for (const c of plan.centers) {
      if (haversineNm(c.lat, c.lon, r.lat, r.lon) <= plan.radiusNm) { inside = true; break; }
    }
    if (!inside) continue;
    const ageMs = Math.max(0, nowMs - r.seenAt);
    out.push({
      icao24: r.hex,
      callsign: r.callsign ?? "",
      registration: r.reg ?? "",
      lon: r.lon, lat: r.lat,
      altitude_m: r.altFt == null ? null : Math.round(r.altFt * FT_TO_M),
      on_ground: !!r.gnd,
      velocity_ms: r.gsKt == null ? null : Math.round(r.gsKt * KT_TO_MS),
      heading: r.trk ?? null,
      type: r.type ?? null,
      category: r.cat ?? null,
      provider: r.src,
      seen_pos: Math.round(ageMs / 100) / 10,
      stale: ageMs > HELD_STALE_MS,
    });
  }
  out.sort((a, b) => a.seen_pos - b.seen_pos);
  return out;
}

/** How far one view's background refresh has got. */
export class FillProgress {
  /** discs that have settled (answered or failed) */
  done = 0;
  /** ... of which answered */
  ok = 0;
  private resolveFirst!: () => void;
  /** resolves when the FIRST disc settles, whatever its outcome */
  readonly firstDisc: Promise<void>;
  constructor(readonly total: number) {
    this.firstDisc = new Promise<void>((resolve) => { this.resolveFirst = resolve; });
  }
  note(ok: boolean): void {
    this.done++;
    if (ok) this.ok++;
    if (this.done === 1) this.resolveFirst();
  }
  get pending(): number { return Math.max(0, this.total - this.done); }
}

export class ViewportDeadlineError extends Error {
  constructor(ms: number) { super(`aircraft: no first rows within ${ms}ms`); }
}

export type ColdAnswer<T> =
  | { kind: "full"; data: T }
  | { kind: "partial"; aircraft: HeldAircraft[]; pending: number; total: number; discsOk: number; refreshError: string | null };

/** one turn of the event loop: everything that can settle without waiting on a request or a timer has settled */
const eventLoopTurn = (): Promise<void> => new Promise<void>((resolve) => setImmediate(resolve));

/** Decide what a view with no cached answer is told (see the header). `full`
 *  is the whole refresh (already started, and cached by the caller when it
 *  lands); `held()` reads the snapshot's rows for the footprint NOW.
 *
 *  A 502 is only ever right when there is no row to show: this throws what
 *  `full` threw ONLY when `held()` is empty too (the 2026-12-04 outage: 972
 *  answers of "aircraft feed unavailable" while the worldwide snapshot held
 *  the very aircraft that were asked for), or a ViewportDeadlineError when
 *  nothing is held and not even a first disc settled in `deadlineMs`. */
export async function answerColdViewport<T>(o: {
  full: Promise<T>;
  held: () => HeldAircraft[];
  progress: FillProgress;
  deadlineMs: number;
  sleep: (ms: number) => Promise<void>;
  /** one event-loop turn (tests may inject) */
  turn?: () => Promise<void>;
}): Promise<ColdAnswer<T>> {
  type Settled = { ok: true; data: T } | { ok: false; error: unknown };
  let done: Settled | null = null;
  const settled: Promise<Settled> = o.full.then(
    (data): Settled => ({ ok: true, data }),
    (error): Settled => ({ ok: false, error }),
  ).then((x) => { done = x; return x; });
  const turn = o.turn ?? eventLoopTurn;
  const partial = (rows: HeldAircraft[], err: unknown): ColdAnswer<T> => ({
    kind: "partial", aircraft: rows, pending: err == null ? o.progress.pending : 0, total: o.progress.total, discsOk: o.progress.ok,
    refreshError: err == null ? null : err instanceof Error ? err.message : String(err),
  });
  const finish = (x: Settled): ColdAnswer<T> => {
    if (x.ok) return { kind: "full", data: x.data };
    // the refresh failed: last-known rows if there are any, else the failure itself
    const rows = o.held();
    if (rows.length) return partial(rows, x.error);
    throw x.error;
  };
  // 1. already settled? A refresh that cannot ask anyone (quota held, every
  //    other provider in backoff) fails without sending a request: one turn
  //    of the event loop is enough to see it, and costs no wait.
  await turn();
  if (done) return finish(done);
  // 2. something held for this footprint: the answer, at once
  const rows = o.held();
  if (rows.length) return partial(rows, null);
  // 3. nothing held: wait for the first disc only
  const deadline = o.sleep(o.deadlineMs).then(() => null);
  const first = await Promise.race([settled, o.progress.firstDisc.then(() => "disc" as const), deadline]);
  if (first === "disc") {
    // the disc's rows went into the snapshot through the fix bus before it
    // settled; a first disc that FAILED means the refresh is about to fail
    await turn();
    if (done) return finish(done);
    return partial(o.held(), null);
  }
  if (first == null) throw new ViewportDeadlineError(o.deadlineMs);
  return finish(first);
}

/** How long a client should wait before asking again while NO provider can
 *  be asked: until the first backoff ends, never under 5 s nor over 60 s;
 *  30 s when no backoff is running (a daily quota: nothing ends soon). */
export function outageRetryAfterS(backoffRemainingMs: number[]): number {
  const waits = backoffRemainingMs.filter((ms) => Number.isFinite(ms) && ms > 0);
  if (!waits.length) return 30;
  return Math.min(60, Math.max(5, Math.ceil(Math.min(...waits) / 1000)));
}

/** `time` for a partial answer: the server clock in seconds, never a whole
 *  number, so `since=<time>` can never match a finished refresh's `time`. */
export function partialTime(nowMs: number): number {
  const t = Math.round(nowMs) / 1000;
  return Number.isInteger(t) ? t + 0.001 : t;
}

/** The body of a partial answer. Same envelope keys as a finished refresh,
 *  plus the partial markers. */
export function partialPayload(
  answer: Extract<ColdAnswer<unknown>, { kind: "partial" }>,
  plan: DiscPlan,
  nowMs: number,
  /** what to wait before asking again after a FAILED refresh (ms); the route computes it from the providers' backoffs */
  outageRetryMs: number = 30_000,
): Record<string, unknown> {
  const rows = answer.aircraft;
  const fresh = rows.filter((r) => !r.stale).length;
  const oldest = rows.length ? rows[rows.length - 1].seen_pos : null;
  const providers = Array.from(new Set(rows.map((r) => r.provider))).sort();
  const note = answer.refreshError
    ? `last-known positions only: the live refresh failed (${answer.refreshError}). ${rows.length} held, ${fresh} with a fix under 2 min old.`
    : `first rows: ${rows.length} aircraft already held for this view (${fresh} with a fix under 2 min old); `
      + (answer.pending > 0
        ? `${answer.pending} of ${answer.total} coverage discs are still loading and arrive on the next poll.`
        : `all ${answer.total} coverage discs have answered and the finished refresh arrives on the next poll.`);
  return {
    source: providers.length ? `held positions (${providers.join(" + ")})` : "held positions (none yet)",
    kind: "raw",
    time: partialTime(nowMs),
    partial: true,
    pending_discs: answer.pending,
    discs_total: answer.total,
    held_rows: rows.length,
    held_fresh_rows: fresh,
    oldest_row_age_s: oldest,
    // these rows are the worldwide snapshot's: position, speed, track and
    // identity, without the integrity and vertical-rate fields of a live disc
    coarse: true,
    // a partial answer without an error means the refresh has not landed yet
    // (discs still loading, or the last of them being merged): always a hint
    retry_after_ms: answer.refreshError ? outageRetryMs : PARTIAL_RETRY_AFTER_MS,
    ...(answer.refreshError ? { refresh_error: answer.refreshError } : {}),
    coverage: "partial",
    coverage_note: note,
    tiling: { discs: answer.discsOk, needed: plan.needed, cappedAt: plan.cappedAt, bboxCovered: false },
    count: rows.length,
    aircraft: rows,
  };
}
