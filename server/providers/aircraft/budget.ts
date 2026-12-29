// ONE BUDGET PER PROVIDER (provider registry, 2026-12-06).
//
// WHY. adsb.fi publishes "1 request per second" for its public endpoints, and
// four of our code paths ask it: the viewport chain, the coverage gap-fill
// (which also answers the selected-plane lane), the sweep failover and the
// tracked-planes backup. Each paced ITSELF. Measured on production the same
// day: with the failover running at 0.5 requests a second, a wide viewport
// (several discs at once) on top of it left the viewport chain holding adsb.fi
// "in backoff", and the next five viewports were answered "aircraft feed
// unavailable". Nobody was over the limit alone; together they were.
//
// WHAT. A ProviderBudget is the one place a request to a provider takes its
// turn. It is built from the provider's published ceilings in the registry
// and runs at BUDGET_FRACTION (90%) of each, never over:
//   - per second: a smallest gap between two requests (1 a second at 90% is
//     one request per 1,112 ms);
//   - per minute / hour / day: a count over a sliding window, kept in coarse
//     buckets and always rounded AGAINST us (a bucket that overlaps the
//     window counts whole);
//   - per month (beside one of the above): 1/31 of it in any 24 hours, so
//     that no calendar month can be run out (2026-12-27, FlyItalyADSB). The
//     count is this process's: a restart begins a new one.
//
// TWO WAYS TO TAKE A TURN:
//   - WAIT IN LINE (`acquire`): the caller waits for a turn, up to its own
//     patience, so a burst of discs becomes a queue instead of a 429. The
//     viewport chain, the tracked-planes backup and the Charlotte ground watch
//     do this. The line is in order of WHO IS WAITING (TURN_ORDER below), not
//     of who came first (2026-12-28).
//     Why: a wide view asks for eight discs, 9 s of turns. Moving the map to a
//     new view put its discs BEHIND the ones of the view just left, which
//     nobody was looking at any more: replayed on the real paths, the first
//     planes of the new view came after 5.5 s (median). Taking a place in the
//     line moves those behind it back by one turn and never adds a request; one
//     whose turn is now later than its patience is told no, as before.
//     (`reserve` is the plain form: the turn after everybody, never moved.)
//   - TAKE IF FREE (`tryTake`): only a turn that is free NOW, never while a
//     reserved turn is ahead. The gap-fill does this ("fg": skipped, not
//     queued). The sweep failover does it as "bg": it is the one caller that
//     would use every turn there is, so it is also held to BACKGROUND_SHARE
//     of the rate and comes back later. That leaves the other half free for
//     a viewer who arrives.
// (A first version let the backup take-if-free as well: replayed against the
// failover it never got a turn, because the failover is always waiting and
// takes each one the instant it frees. Hence it reserves.)
//
// A turn is permission, not the sending: the request then goes through the
// provider's one lane (lane.ts), which keeps the ARRIVALS apart and holds every
// path when the provider refuses one (2026-12-27).
//
// It sends nothing, reads no secret and holds no provider name of its own:
// pure, clock-injectable (every method takes `now`), so tests never sleep.

import { AIRCRAFT_PROVIDERS, aircraftProvider, declaredTier, legacyActive, type AircraftProviderSpec, type RateCeilings } from "./index";

/** the share of each published ceiling a budget uses */
export const BUDGET_FRACTION = 0.9;
/** the share of the rate background callers may use between them */
export const BACKGROUND_SHARE = 0.5;

export type BudgetClass = "fg" | "bg";

/** Who goes first in the line for a turn (lowest first). Within a rank the
 *  latest to ask goes first: it is the view being looked at now. */
export const TURN_ORDER = {
  /** the middle of a view: its first planes; also a watched plane that was turned away last time */
  first: 0,
  /** the rest of a view */
  view: 1,
  /** the planes the owner watches */
  tracked: 2,
  /** the Charlotte ground watch */
  ground: 3,
} as const;

export interface TurnPlace {
  /** a TURN_ORDER rank */
  rank: number;
  /** when the question was asked (ms, the budget's clock): one time for all the discs of a view */
  asked: number;
}

interface Waiter extends TurnPlace {
  caller: string;
  /** its turn, on the budget's clock */
  at: number;
  /** the latest turn it will wait for */
  until: number;
  /** told no: its turn moved past `until` */
  dropped: boolean;
  /** its turn changed: look again */
  moved: () => void;
}

interface WindowSpec { name: "minute" | "hour" | "day" | "month_share"; windowMs: number; bucketMs: number; limit: number }

/** A count over a sliding window, in buckets. Conservative: every bucket that
 *  overlaps the window counts whole, so the true count is never over `limit`. */
class WindowCounter {
  private buckets = new Map<number, number>();
  constructor(readonly spec: WindowSpec) {}
  private prune(now: number): void {
    const oldest = Math.floor((now - this.spec.windowMs) / this.spec.bucketMs);
    for (const k of Array.from(this.buckets.keys())) if (k < oldest) this.buckets.delete(k);
  }
  count(now: number): number {
    this.prune(now);
    let n = 0;
    for (const v of this.buckets.values()) n += v;
    return n;
  }
  add(now: number, n = 1): void {
    const k = Math.floor(now / this.spec.bucketMs);
    this.buckets.set(k, (this.buckets.get(k) ?? 0) + n);
    this.prune(now);
  }
  /** ms until one more request fits (0 = now) */
  waitMs(now: number): number {
    if (this.count(now) < this.spec.limit) return 0;
    // the oldest bucket leaves the window when its END is windowMs old
    const oldest = Math.min(...Array.from(this.buckets.keys()));
    return Math.max(1, (oldest + 1) * this.spec.bucketMs + this.spec.windowMs - now);
  }
}

export interface BudgetStats {
  /** the published ceilings the budget was built from (null = none published) */
  published: { per_second: number | null; per_minute: number | null; per_hour: number | null; per_day: number | null };
  /** the share of them in force */
  fraction: number;
  /** smallest gap between two requests (ms); null when no per-second ceiling is published */
  min_gap_ms: number | null;
  /** requests granted in the last 60 s, and the most that can be in 60 s at this budget */
  last_minute: { used: number; ceiling: number | null };
  /** per window with a published ceiling: used and the ceiling in force */
  windows: Record<string, { used: number; ceiling: number }>;
  /** turns granted since boot, by caller */
  granted: Record<string, number>;
  /** turns NOT granted since boot, by caller (a background skip, or a viewer whose wait would be too long) */
  refused: Record<string, number>;
  /** callers that had a place in the line and gave it up, because others went ahead until their patience ran out:
   *  mostly the rest of a view that was left (not in `refused`) */
  gave_way: Record<string, number>;
  /** the longest a foreground caller has been made to wait (ms) */
  max_wait_ms: number;
  /** foreground turns reserved and not yet reached */
  queued_ms: number;
}

export class ProviderBudget {
  readonly gapMs: number | null;
  private readonly windows: WindowCounter[] = [];
  /** the last-minute readout (always kept, whatever is published) */
  private readonly minute: WindowCounter;
  /** the next free turn (the end of the queue of reserved turns) */
  private nextFreeAt = 0;
  /** the end of the last turn that is not in `line` and so cannot be moved */
  private fixedEnd = 0;
  /** the earliest next background turn */
  private bgNextAt = 0;
  private granted: Record<string, number> = {};
  private refused: Record<string, number> = {};
  private gaveWay: Record<string, number> = {};
  private maxWaitMs = 0;
  /** callers of `acquire` whose turn has not come, in the order of their turns */
  private line: Waiter[] = [];

  constructor(readonly ceilings: RateCeilings, readonly fraction: number = BUDGET_FRACTION, readonly bgShare: number = BACKGROUND_SHARE) {
    const f = Math.min(1, Math.max(0.01, fraction));
    this.gapMs = ceilings.perSecond != null && ceilings.perSecond > 0 ? Math.ceil(1000 / (ceilings.perSecond * f)) : null;
    const add = (name: WindowSpec["name"], published: number | null, windowMs: number, bucketMs: number) => {
      if (published == null || !(published > 0)) return;
      this.windows.push(new WindowCounter({ name, windowMs, bucketMs, limit: Math.max(1, Math.floor(published * f)) }));
    };
    add("minute", ceilings.perMinute, 60_000, 1_000);
    add("hour", ceilings.perHour, 3_600_000, 60_000);
    add("day", ceilings.perDay, 86_400_000, 900_000);
    add("month_share", ceilings.perMonth != null ? ceilings.perMonth / 31 : null, 86_400_000, 900_000);
    this.minute = new WindowCounter({ name: "minute", windowMs: 60_000, bucketMs: 1_000, limit: Number.MAX_SAFE_INTEGER });
  }

  /** ms until the windows (minute / hour / day) allow one more request */
  private windowWaitMs(now: number): number {
    let w = 0;
    for (const c of this.windows) w = Math.max(w, c.waitMs(now));
    return w;
  }

  private note(map: Record<string, number>, caller: string): void {
    map[caller] = (map[caller] ?? 0) + 1;
  }

  private record(at: number, caller: string): void {
    for (const c of this.windows) c.add(at);
    this.minute.add(at);
    this.note(this.granted, caller);
  }

  /** FOREGROUND: reserve the next free turn. Returns how long to wait for it
   *  (0 = go now), or null when that would be longer than `maxWaitMs`: then
   *  nothing is reserved and the caller goes elsewhere. */
  reserve(now: number, caller: string, maxWaitMs: number): number | null {
    const at = Math.max(now, this.nextFreeAt, now + this.windowWaitMs(now));
    const wait = at - now;
    if (wait > maxWaitMs) { this.note(this.refused, caller); return null; }
    this.nextFreeAt = this.fixedEnd = at + (this.gapMs ?? 0);
    this.maxWaitMs = Math.max(this.maxWaitMs, wait);
    this.record(at, caller);
    return wait;
  }

  /** FOREGROUND, awaited: take a place in the line and wait until the turn
   *  comes. false = no turn within `maxWaitMs` (do not send): at once when
   *  that is already so, or later when callers ahead of it moved it back. */
  async acquire(caller: string, maxWaitMs: number, sleep: (ms: number) => Promise<void>, now: () => number = Date.now, place?: TurnPlace): Promise<boolean> {
    const t = now();
    // a count over a minute or a day has no spaced turns to exchange: first come, first served
    if (!place || this.gapMs == null || this.windows.length) {
      const wait = this.reserve(t, caller, maxWaitMs);
      if (wait == null) return false;
      if (wait > 0) await sleep(wait);
      return true;
    }
    const me: Waiter = { ...place, caller, at: 0, until: t + maxWaitMs, dropped: false, moved: () => {} };
    this.join(me, t);
    if (me.dropped) return false;
    let clock = t;
    for (;;) {
      const at = me.at;
      const moved = new Promise<void>((resolve) => { me.moved = resolve; });
      if (at > clock) await Promise.race([sleep(at - clock), moved]);
      if (me.dropped) return false;
      if (me.at === at) break; // it was not moved while it waited: this is its turn
      clock = now();
    }
    const i = this.line.indexOf(me);
    if (i >= 0) this.line.splice(i, 1);
    this.maxWaitMs = Math.max(this.maxWaitMs, me.at - t);
    this.minute.add(me.at);
    this.note(this.granted, caller);
    return true;
  }

  /** Put a caller in the line and give out the turns again. The turns
   *  themselves do not change: there is one more, after the last. */
  private join(me: Waiter, now: number): void {
    // a turn that has come belongs to its caller, which may not have woken yet
    const come = this.line.filter((w) => w.at <= now), ahead = this.line.filter((w) => w.at > now);
    const turns = ahead.map((w) => w.at);
    turns.push(Math.max(now, this.nextFreeAt));
    const goes = (a: Waiter, b: Waiter) => a.rank - b.rank || b.asked - a.asked;
    let k = ahead.findIndex((w) => goes(me, w) < 0);
    if (k < 0) k = ahead.length;
    ahead.splice(k, 0, me);
    const kept: Waiter[] = [];
    for (const w of ahead) {
      const at = turns[kept.length];
      if (at > w.until) {
        w.dropped = true;
        this.note(w === me ? this.refused : this.gaveWay, w.caller);
        w.moved();
        continue;
      }
      kept.push(w);
      if (w.at === at) continue;
      w.at = at;
      w.moved();
    }
    this.line = [...come, ...kept];
    // a turn nobody holds is free again (never before one given by `reserve` or `tryTake`)
    this.nextFreeAt = kept.length < turns.length ? Math.max(turns[kept.length], this.fixedEnd) : turns[turns.length - 1] + (this.gapMs ?? 0);
  }

  /** BACKGROUND (or a foreground caller that will not wait): take a turn only
   *  if one is free now. A background caller is also refused while a viewer's
   *  turn is reserved ahead, and is held to its share of the rate. */
  tryTake(now: number, caller: string, cls: BudgetClass = "bg"): boolean {
    const free = now >= this.nextFreeAt && this.windowWaitMs(now) === 0 && (cls === "fg" || now >= this.bgNextAt);
    if (!free) { this.note(this.refused, caller); return false; }
    this.nextFreeAt = this.fixedEnd = now + (this.gapMs ?? 0);
    if (cls === "bg" && this.gapMs != null) this.bgNextAt = now + Math.ceil(this.gapMs / Math.min(1, Math.max(0.01, this.bgShare)));
    this.record(now, caller);
    return true;
  }

  /** ms until a background caller could take a turn (0 = now) */
  backgroundWaitMs(now: number): number {
    return Math.max(0, this.nextFreeAt - now, this.bgNextAt - now, this.windowWaitMs(now));
  }

  stats(now: number): BudgetStats {
    const windows: BudgetStats["windows"] = {};
    for (const c of this.windows) windows[c.spec.name] = { used: c.count(now), ceiling: c.spec.limit };
    const perMinuteFromGap = this.gapMs != null ? Math.floor(60_000 / this.gapMs) : null;
    const minuteCeilings = [perMinuteFromGap, windows.minute?.ceiling ?? null].filter((n): n is number => n != null);
    return {
      published: {
        per_second: this.ceilings.perSecond, per_minute: this.ceilings.perMinute,
        per_hour: this.ceilings.perHour, per_day: this.ceilings.perDay,
      },
      fraction: this.fraction,
      min_gap_ms: this.gapMs,
      last_minute: { used: this.minute.count(now), ceiling: minuteCeilings.length ? Math.min(...minuteCeilings) : null },
      windows,
      granted: { ...this.granted },
      refused: { ...this.refused },
      gave_way: { ...this.gaveWay },
      max_wait_ms: this.maxWaitMs,
      queued_ms: Math.max(0, this.nextFreeAt - now),
    };
  }
}

/** Does this provider's declared tier publish any ceiling a budget can hold? */
export function hasBudgetableCeiling(c: RateCeilings): boolean {
  return [c.perSecond, c.perMinute, c.perHour, c.perDay].some((n) => n != null && n > 0);
}

/** A budget from a provider's DECLARED tier; null when that tier publishes
 *  no per-second / minute / hour / day ceiling (nothing to hold it to). */
export function budgetFromSpec(spec: AircraftProviderSpec): ProviderBudget | null {
  const tier = declaredTier(spec);
  if (!tier || !hasBudgetableCeiling(tier.ceilings)) return null;
  // credits are not requests: OpenSky's meter is not this one
  if (tier.unit === "credits") return null;
  return new ProviderBudget(tier.ceilings);
}

// ── the process-wide budgets ─────────────────────────────────────────────
//
// One per provider that a legacy path asks and that publishes a ceiling.
// adsb.lol is NOT here: its requests are governed by adsbGovernor.ts, which
// reads the provider's own quota headers.

const shared = new Map<string, ProviderBudget | null>();

/** The process-wide budget of a provider, or null when it has none (unknown
 *  provider, a governed provider, or no published ceiling). */
export function providerBudget(key: string, specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS): ProviderBudget | null {
  if (shared.has(key)) return shared.get(key) ?? null;
  const spec = aircraftProvider(key, specs);
  const b = spec && !spec.governor ? budgetFromSpec(spec) : null;
  shared.set(key, b);
  return b;
}

/** Stats of the process-wide budget of every provider a code path asks (for
 *  /api/health). A provider that is only declared, or whose path waits for a
 *  key that is not set, has no row: nothing takes turns from it. */
export function providerBudgetStats(now: number = Date.now(), env: NodeJS.ProcessEnv = process.env): Record<string, BudgetStats> {
  const out: Record<string, BudgetStats> = {};
  for (const spec of AIRCRAFT_PROVIDERS) {
    if (!legacyActive(spec, env)) continue;
    const b = providerBudget(spec.key);
    if (b) out[spec.key] = b.stats(now);
  }
  return out;
}

/** tests */
export function resetProviderBudgets(): void {
  shared.clear();
}
