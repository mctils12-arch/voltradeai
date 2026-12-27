// pollBackoff — when a live feed's poll may ask again.
//
// [REPAIR 2026-12-06] Production, 2026-12-04: one browser session asked
// GET /api/data/aircraft every ~2 s for hours while it answered 502, about
// 8,800 requests. The map's live-points poll said "feed error — backing off,
// retrying" and then armed its next timer at the same interval as before
// (2 s while a plane's card is open). Nothing backed off.
//
// This module is the rule the poll now follows. It is pure (no DOM, no timers,
// no fetch): the caller reports how each ask ended and is told how long to
// wait; time and randomness are passed in, so tsx --test drives it.
//
//  · a failed ask (5xx, 429, a network error, a timeout) waits longer each
//    time: BASE_MS, then x FACTOR, up to CEILING_MS, each wait spread by
//    +/- JITTER so many open tabs do not retry in step. It never waits less
//    than the poll's normal cadence;
//  · a Retry-After (the header, or `retry_after_s` in the body) is honoured
//    whatever the normal cadence: no ask before it has passed. It is held to
//    RETRY_AFTER_MAX_MS so a wrong header cannot park a layer for hours;
//  · while a wait is running no ask goes out for the SAME view (the timer, a
//    tab coming back): mayPollNow();
//  · a settled camera move to a view the last good answer does not cover is a
//    new question. During a plain backoff it may ask once at once, at most
//    one such ask per NEW_VIEW_MIN_GAP_MS; during a server-named Retry-After
//    it may not: mayAskForNewView();
//  · the first success resets everything: the next wait is the normal cadence;
//  · a PARTIAL answer (the server is still filling the view) is not a failure:
//    its rows are drawn and the poll asks again after the server's own
//    `retry_after_ms`, held between PARTIAL_MIN_MS and PARTIAL_MAX_MS. A
//    partial answer that carries `refresh_error` is a failure with rows.
//
// The server contract for /api/data/aircraft these rules implement is in
// research/experiments.md (2026-12-06, aircraft poll backoff).

export const POLL_BACKOFF = {
  /** the first wait after a failure is at least this */
  BASE_MS: 5_000,
  /** each further failure multiplies the wait by this */
  FACTOR: 2,
  /** the longest wait between two asks, before jitter */
  CEILING_MS: 120_000,
  /** each backoff wait is spread by +/- this fraction */
  JITTER: 0.2,
  /** a Retry-After longer than this is held to it */
  RETRY_AFTER_MAX_MS: 10 * 60_000,
  /** a partial answer's re-ask is never sooner than this … */
  PARTIAL_MIN_MS: 500,
  /** … nor later than this */
  PARTIAL_MAX_MS: 15_000,
  /** the re-ask wait for a partial answer that names none */
  PARTIAL_DEFAULT_MS: 2_000,
  /** during a backoff, a camera move to an uncovered view may ask at most this often */
  NEW_VIEW_MIN_GAP_MS: 5_000,
} as const;

/** How one ask ended. */
export type PollOutcome =
  /** a full answer, or "unchanged" */
  | { kind: "ok" }
  /** rows drawn; the server is still filling the view and says when to ask again */
  | { kind: "partial"; retryAfterMs: number | null }
  /** no usable answer, or a partial one whose refresh failed; `retryAfterMs` when the server named a wait */
  | { kind: "failed"; retryAfterMs: number | null }
  /** nothing was asked (hidden tab, a gesture in progress, a wait still running, torn down) */
  | { kind: "skipped" };

export interface PollBackoffState {
  /** failures in a row since the last success */
  failures: number;
  /** no ask may go out before this wall time (ms); 0 = no wait running */
  notBeforeMs: number;
  /** the part of the wait the SERVER named (Retry-After); 0 = none in force */
  retryAfterUntilMs: number;
  /** when a camera move last asked from inside a backoff (ms); 0 = never */
  lastNewViewAskMs: number;
}

export function createPollBackoff(): PollBackoffState {
  return { failures: 0, notBeforeMs: 0, retryAfterUntilMs: 0, lastNewViewAskMs: 0 };
}

/** May an ask go out now? False while a backoff or Retry-After wait is running. */
export function mayPollNow(st: PollBackoffState, nowMs: number): boolean {
  return nowMs >= st.notBeforeMs;
}

/** Is a wait the server itself named (Retry-After) still running? */
export function retryAfterInForce(st: PollBackoffState, nowMs: number): boolean {
  return nowMs < st.retryAfterUntilMs;
}

/**
 * May a settled camera move to a view the last good answer does not cover ask
 * now? Outside any wait: yes. Inside a server-named Retry-After: no. Inside a
 * plain backoff: yes, at most once per NEW_VIEW_MIN_GAP_MS. When this returns
 * true from inside a wait it RECORDS the ask (mutates `st`), so the caller
 * asks exactly once.
 */
export function mayAskForNewView(st: PollBackoffState, nowMs: number): boolean {
  if (mayPollNow(st, nowMs)) return true;
  if (retryAfterInForce(st, nowMs)) return false;
  if (st.lastNewViewAskMs > 0 && nowMs - st.lastNewViewAskMs < POLL_BACKOFF.NEW_VIEW_MIN_GAP_MS) return false;
  st.lastNewViewAskMs = nowMs;
  return true;
}

const finitePos = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x) && x >= 0;

/**
 * The wait a server asked for, in ms, or null when it named none.
 * Reads the Retry-After header (delta-seconds, or an HTTP date) and, failing
 * that, `retry_after_s` / `retry_after_ms` in a JSON body. Held to
 * RETRY_AFTER_MAX_MS; a date in the past is 0.
 */
export function retryAfterMs(header: string | null | undefined, body: unknown, nowMs: number): number | null {
  let ms: number | null = null;
  const h = (header ?? "").trim();
  if (h) {
    if (/^\d+(\.\d+)?$/.test(h)) ms = Number(h) * 1000;
    else {
      const at = Date.parse(h);
      if (Number.isFinite(at)) ms = Math.max(0, at - nowMs);
    }
  }
  if (ms == null && body && typeof body === "object") {
    const b = body as Record<string, unknown>;
    if (finitePos(b.retry_after_s)) ms = b.retry_after_s * 1000;
    else if (finitePos(b.retry_after_ms)) ms = b.retry_after_ms;
  }
  if (ms == null || !Number.isFinite(ms)) return null;
  return Math.min(POLL_BACKOFF.RETRY_AFTER_MAX_MS, Math.max(0, Math.round(ms)));
}

/** The backoff wait after `failures` failures in a row, before jitter. */
export function backoffBaseMs(failures: number, normalMs: number): number {
  const n = Math.max(1, Math.floor(failures));
  // 2^(n-1) overflows nothing useful past the ceiling: stop multiplying there
  const grown = n > 30 ? POLL_BACKOFF.CEILING_MS : POLL_BACKOFF.BASE_MS * POLL_BACKOFF.FACTOR ** (n - 1);
  return Math.min(POLL_BACKOFF.CEILING_MS, Math.max(normalMs, grown));
}

/**
 * Record how an ask ended and return the wait before the next one (ms).
 * Mutates `st`. `normalMs` is the poll's cadence right now (it may differ from
 * call to call: 2 s with a card open, 15 s without). `rand` is in [0, 1).
 */
export function nextPollDelayMs(
  st: PollBackoffState,
  outcome: PollOutcome,
  normalMs: number,
  nowMs: number,
  rand: () => number = Math.random,
): number {
  const normal = Math.max(0, normalMs);
  switch (outcome.kind) {
    case "ok":
      st.failures = 0;
      st.notBeforeMs = 0;
      st.retryAfterUntilMs = 0;
      return normal;
    case "partial": {
      st.failures = 0;
      st.notBeforeMs = 0;
      st.retryAfterUntilMs = 0;
      const asked = finitePos(outcome.retryAfterMs) ? outcome.retryAfterMs : POLL_BACKOFF.PARTIAL_DEFAULT_MS;
      return Math.min(POLL_BACKOFF.PARTIAL_MAX_MS, Math.max(POLL_BACKOFF.PARTIAL_MIN_MS, asked));
    }
    case "failed": {
      st.failures += 1;
      const spread = 1 + POLL_BACKOFF.JITTER * (2 * Math.min(0.999999, Math.max(0, rand())) - 1);
      // never below the normal cadence, even after jitter
      let wait = Math.max(normal, Math.round(backoffBaseMs(st.failures, normal) * spread));
      if (finitePos(outcome.retryAfterMs)) {
        const told = Math.min(POLL_BACKOFF.RETRY_AFTER_MAX_MS, outcome.retryAfterMs);
        wait = Math.max(wait, told);
        // the server's own part of the wait: a camera move may not cut it short
        st.retryAfterUntilMs = Math.max(st.retryAfterUntilMs, nowMs + told);
      }
      st.notBeforeMs = nowMs + wait;
      return wait;
    }
    case "skipped":
    default:
      // nothing was asked: the normal cadence, or the rest of a running wait
      return Math.max(normal, st.notBeforeMs - nowMs);
  }
}

/**
 * THE DELTA CURSOR BELONGS TO ONE VIEW ([REPAIR] 2026-12-07, found by the feeds
 * agent). The server compares `since` by the snapshot's `time` only, not by
 * view, and two views whose refreshes started in the same second share a
 * `time`. A cursor carried from view A into an ask for view B could therefore
 * be answered `unchanged`, and the map would keep drawing A's aircraft over B.
 * So the cursor is sent only with an ask for the very view it was issued for;
 * any other view asks without one and gets its whole answer.
 */
export interface ViewCursor {
  /** the requested view the cursor was issued for (the ask's own bbox string) */
  view: string;
  /** the answer's `time`, as sent back in `since` */
  since: string;
}

/** The `since` to send with an ask for `view`: the cursor's, or "" for any other view. */
export function sinceForView(cur: ViewCursor | null | undefined, view: string): string {
  return cur && cur.since !== "" && cur.view === view ? cur.since : "";
}

/** A non-OK HTTP answer, with the wait the server asked for (if any). */
export class PollHttpError extends Error {
  constructor(public readonly status: number, public readonly retryAfterMs: number | null) {
    super(String(status));
    this.name = "PollHttpError";
  }
}

/** The shape of a live answer that matters to the poll (GET /api/data/aircraft). */
export interface PartialFields {
  partial?: unknown;
  pending_discs?: unknown;
  discs_total?: unknown;
  retry_after_ms?: unknown;
  retry_after_s?: unknown;
  refresh_error?: unknown;
}

/** How a 200 answer ended: ok, partial (ask again soon), or failed-with-rows. */
export function outcomeOfAnswer(d: PartialFields | null | undefined, nowMs: number): PollOutcome {
  if (!d || d.partial !== true) return { kind: "ok" };
  if (d.refresh_error) return { kind: "failed", retryAfterMs: retryAfterMs(null, d, nowMs) };
  return { kind: "partial", retryAfterMs: finitePos(d.retry_after_ms) ? d.retry_after_ms : null };
}

/** "3 of 8 areas of this view still loading", or null when the answer does not say. */
export function partialProgressNote(d: PartialFields | null | undefined): string | null {
  if (!d || d.partial !== true) return null;
  const pending = d.pending_discs, total = d.discs_total;
  if (finitePos(pending) && finitePos(total) && total > 0 && pending > 0) {
    return `${Math.min(pending, total)} of ${total} areas of this view still loading`;
  }
  return "part of this view is still loading";
}
