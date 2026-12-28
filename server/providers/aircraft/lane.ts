// ONE LANE PER PROVIDER: the last step before a request leaves (2026-12-27).
//
// WHY. budget.ts hands out TURNS 1,112 ms apart, and adsb.fi still answered 429
// to many requests on every day the zoomed-out map was in use (production logs
// of 2026-12-25 and 2026-12-27), at about half its published 1 request a
// second. Two causes, both read in those logs:
//
//   1. A turn is when a request is ALLOWED, not when it arrives. Setting up a
//      connection or a busy event loop (stalls of 0.5 to 5 s are logged) delays
//      one request and not the next, and 112 ms is all the room there was. The
//      refusals came within about a second of ANOTHER path's answered request.
//   2. Each path backed off alone, for 30, 60, 120, 240 s: whole multiples of
//      the tracked backup's own 30 s tick. So a refused path came back right
//      behind the backup's next request, was refused again, and doubled.
//
// WHAT. Every path that asks a provider with a per-second ceiling sends through
// the provider's one lane, after it has its turn:
//   - ONE AT A TIME, and the next leaves only `gapMs` after the ANSWER to the
//     one before. A request has arrived by the time it is answered, so two
//     arrivals are at least `gapMs` apart whatever the network or this process
//     did in between. The clock is read again at the moment of sending.
//   - ONE BACKOFF. An answer of 429 or 503 (Retry-After honoured in full), or
//     401/403, on any path stops every path; the first success ends the count.
//     The wait is made up to 20% longer at random, so that it cannot fall in
//     step with anyone's timer.
// A request that is never answered holds the lane for LANE_MAX_HOLD_MS at most.
//
// It decides nothing about WHO asks: turns, shares and the viewers-first rule
// stay in budget.ts. It never retries, and it changes nothing about how we
// identify ourselves: a refusal is waited out.

import { parseRetryAfter } from "../../adsbGovernor";
import { AIRCRAFT_PROVIDERS, aircraftProvider, declaredTier, legacyActive, type AircraftProviderSpec } from "./index";
import { failoverBackoffMs } from "./backoff";

/** added to the published interval: the smallest gap between an answer and the next request */
export const LANE_MARGIN_MS = 50;
/** a request with no answer yet stops holding the lane after this long */
export const LANE_MAX_HOLD_MS = 5_000;
/** a shared backoff is made up to this share longer, at random */
export const LANE_JITTER = 0.2;
/** the statuses that hold every path */
const HOLD_STATUSES = new Set([401, 403, 429, 503]);

/** what the lane reads from an answer (a fetch Response has all of it) */
export interface LaneAnswer { ok: boolean; status?: number; headers?: { get(name: string): string | null } | null }

export type LaneOutcome<T> =
  | { sent: true; res: T }
  /** nothing was sent. held: the provider asked us to wait; busy: the queue is longer than the caller's patience */
  | { sent: false; why: "held" | "busy" };

export interface LaneStats {
  /** smallest gap between an answer and the next request (ms) */
  gap_ms: number;
  sent: Record<string, number>;
  /** answers that made every path wait (429, 503, 401, 403), by the path that got them */
  refused: Record<string, number>;
  /** requests not sent because every path was waiting, or the queue was too long */
  not_sent: number;
  waiting: number;
  /** no path asks before this time (unix ms); null = nothing to wait for */
  held_until: number | null;
  refusals_in_a_row: number;
  last_refusal_at: number | null;
  last_refusal_status: number | null;
  /** usual time to an answer (ms, a moving average); null before the first */
  answer_ms: number | null;
}

export class ProviderLane {
  private readonly now: () => number;
  private readonly sleep: (ms: number) => Promise<void>;
  private readonly random: () => number;
  /** the end of the queue: settled when the request before has been answered */
  private tail: Promise<void> = Promise.resolve();
  /** callers in the lane: waiting for it, or sent and not yet answered */
  private inLane = 0;
  private freeAt = 0;
  private holdUntil = 0;
  private refusals = 0;
  private lastRefusalAt: number | null = null;
  private lastRefusalStatus: number | null = null;
  private answerMs: number | null = null;
  private sentBy: Record<string, number> = {};
  private refusedBy: Record<string, number> = {};
  private notSent = 0;

  constructor(readonly gapMs: number, deps: { now?: () => number; sleep?: (ms: number) => Promise<void>; random?: () => number } = {}) {
    this.now = deps.now ?? Date.now;
    this.random = deps.random ?? Math.random;
    this.sleep = deps.sleep ?? ((ms) => new Promise<void>((resolve) => {
      const tm = setTimeout(resolve, ms);
      (tm as { unref?: () => void }).unref?.();
    }));
  }

  /** when every path may ask again (0 = now) */
  heldUntil(t: number = this.now()): number {
    return this.holdUntil > t ? this.holdUntil : 0;
  }

  /** ms until a request entering the lane now would leave (an estimate while others are in it) */
  waitMs(t: number = this.now()): number {
    const queue = this.inLane * (this.gapMs + (this.answerMs ?? 500));
    return Math.max(0, this.holdUntil - t, queue || this.freeAt - t);
  }

  /** nobody is in the lane and a request may leave at once */
  idle(t: number = this.now()): boolean {
    return this.inLane === 0 && t >= this.freeAt && t >= this.holdUntil;
  }

  /** Send one request when the lane is free. `fetchIt` is called at most once,
   *  and not at all when the provider has asked us to wait or the queue is
   *  longer than `maxWaitMs`. A rejection of `fetchIt` is passed on. */
  async send<T extends LaneAnswer>(caller: string, fetchIt: () => Promise<T>, maxWaitMs: number): Promise<LaneOutcome<T>> {
    const none = (why: "held" | "busy"): LaneOutcome<T> => { this.notSent++; return { sent: false, why }; };
    if (this.heldUntil()) return none("held");
    if (this.waitMs() > maxWaitMs) return none("busy");
    const before = this.tail;
    let leave!: () => void;
    this.tail = new Promise<void>((resolve) => { leave = resolve; });
    this.inLane++;
    let left = false;
    const exit = () => {
      if (left) return;
      left = true;
      this.inLane--;
      leave();
    };
    await before;
    // read the clock again after every wait: a timer can fire early, and a
    // late answer to the request before moves `freeAt`
    for (let looks = 0; ; looks++) {
      const t = this.now();
      if (this.heldUntil(t)) { exit(); return none("held"); }
      if (t >= this.freeAt) break;
      if (looks >= 20) { exit(); return none("busy"); } // a clock that does not move: never send early
      await this.sleep(this.freeAt - t);
    }
    const sentAt = this.now();
    this.sentBy[caller] = (this.sentBy[caller] ?? 0) + 1;
    const answered = () => {
      this.freeAt = Math.max(this.freeAt, this.now() + this.gapMs);
      exit();
    };
    void this.sleep(LANE_MAX_HOLD_MS).then(() => { if (!left) answered(); });
    try {
      const res = await fetchIt();
      this.note(caller, res, sentAt);
      return { sent: true, res };
    } finally {
      answered();
    }
  }

  private note(caller: string, res: LaneAnswer, sentAt: number): void {
    const t = this.now();
    const took = Math.max(0, t - sentAt);
    this.answerMs = this.answerMs == null ? took : Math.round(this.answerMs * 0.8 + took * 0.2);
    if (res.ok) { this.refusals = 0; return; }
    const status = res.status ?? 0;
    if (!HOLD_STATUSES.has(status)) return; // a bad request or a server error is that path's own business
    this.refusals++;
    this.refusedBy[caller] = (this.refusedBy[caller] ?? 0) + 1;
    this.lastRefusalAt = t;
    this.lastRefusalStatus = status;
    const ra = parseRetryAfter(res.headers?.get?.("retry-after") ?? null, t); // SECONDS
    const wait = failoverBackoffMs(status, this.refusals, ra == null ? null : ra * 1000);
    this.holdUntil = Math.max(this.holdUntil, t + Math.ceil(wait * (1 + LANE_JITTER * this.random())));
  }

  stats(t: number = this.now()): LaneStats {
    return {
      gap_ms: this.gapMs,
      sent: { ...this.sentBy },
      refused: { ...this.refusedBy },
      not_sent: this.notSent,
      waiting: this.inLane,
      held_until: this.heldUntil(t) || null,
      refusals_in_a_row: this.refusals,
      last_refusal_at: this.lastRefusalAt,
      last_refusal_status: this.lastRefusalStatus,
      answer_ms: this.answerMs,
    };
  }
}

/** A lane from a provider's DECLARED tier; null when it publishes no
 *  per-second ceiling (a count over a minute needs no spacing). */
export function laneFromSpec(spec: AircraftProviderSpec, deps?: ConstructorParameters<typeof ProviderLane>[1]): ProviderLane | null {
  const perSecond = declaredTier(spec)?.ceilings.perSecond;
  return perSecond != null && perSecond > 0 ? new ProviderLane(Math.ceil(1000 / perSecond) + LANE_MARGIN_MS, deps) : null;
}

// ── the process-wide lanes (the same providers as budget.ts) ─────────────

const shared = new Map<string, ProviderLane | null>();

/** The process-wide lane of a provider, or null when it has none (unknown, or
 *  governed by adsbGovernor.ts, or no per-second ceiling). */
export function providerLane(key: string, specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS): ProviderLane | null {
  if (shared.has(key)) return shared.get(key) ?? null;
  const spec = aircraftProvider(key, specs);
  const lane = spec && !spec.governor ? laneFromSpec(spec) : null;
  shared.set(key, lane);
  return lane;
}

/** Stats of the lane of every provider a code path asks (for /api/health). */
export function providerLaneStats(now: number = Date.now(), env: NodeJS.ProcessEnv = process.env): Record<string, LaneStats> {
  const out: Record<string, LaneStats> = {};
  for (const spec of AIRCRAFT_PROVIDERS) {
    if (!legacyActive(spec, env)) continue;
    const lane = providerLane(spec.key);
    if (lane) out[spec.key] = lane.stats(now);
  }
  return out;
}

/** tests */
export function resetProviderLanes(): void {
  shared.clear();
}
