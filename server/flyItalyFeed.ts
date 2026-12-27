// flyItalyFeed.ts — FlyItalyADSB as the live-map provider for Europe and the
// Middle East (2026-12-27, owner: "Build the draft").
//
// WHY THIS PROVIDER. Its terms allow commercial use on every plan, the free
// one included. adsb.fi, which carries most of the live map today, forbids it,
// so the day billing is on that part of the map goes dark. Europe is also where
// FlyItalyADSB says about 45% of its receivers are. The registry entry
// (providers/aircraft/flyitalyadsb.ts) holds the licence, the limits, the
// request path and where each was read.
//
// OFF UNTIL A KEY IS SET. Without FLYITALYADSB_API_KEY nothing here is used:
// flyItalyDiscProvider() answers null, the sweep failover asks exactly the
// providers it asked before, and no payload changes.
//
// WHAT IT DOES WITH A KEY. The sweep failover (sweepFailover.ts) gives it the
// plan discs whose centre lies in (or within a degree of) FLYITALY_REGIONS and gives those discs
// to nobody else, so adsb.fi's turns go to the rest of the world. If it cannot
// be asked for a while (refused, or its share of the month is used) the other
// providers take the region back.
//
// THE FREE PLAN'S LIMITS: 30 requests a minute and 300,000 a month. Held three ways:
//   1. FLYITALY_GAP_MS between two requests (12 a minute);
//   2. the shared budget (providers/aircraft/budget.ts): 27 a minute, and in
//      any 24 hours at most 1/31 of 90% of the month, so an ordinary month
//      cannot run out;
//   3. the provider's own count: every answer states what the key has used
//      this month and its quota. Our count starts again at each deploy, theirs
//      does not. At FLYITALY_MONTH_HOLD_SHARE of the quota it is left alone
//      until the 1st, 00:00 UTC, when the provider's count starts again.
//
// LIVE MAP ONLY. Its terms forbid reselling the data as an API or feed without
// an agreement. Its rows are not written to the shared aircraft archive that
// /api/v1 sells from (globalAircraft.ts), and carry their provider key.
//
// CREDIT. CC BY-SA 4.0: the map's attribution control names it, with links,
// while any of its aircraft are drawn (client/src/lib/air/feedCredit.ts).

import type { DiscProvider } from "./aircraftTiling";
import { TRAFFIC_MASK, inBox } from "./globalDiscPlan";
import { FLYITALY_ADSB } from "./providers/aircraft/flyitalyadsb";

/** env var holding the API key (Railway; the value never goes in code, logs or a status) */
export const FLYITALY_KEY_ENV = "FLYITALYADSB_API_KEY";
export const FLYITALY_KEY_HEADER = "X-Api-Key";
/** the traffic-mask boxes it is asked for */
export const FLYITALY_REGIONS = ["europe", "iceland-faroe", "middle-east"] as const;
/** ... widened by this many degrees: the disc that covers Israel, Lebanon and
 *  Cyprus is centred at 33.99 E, just outside the Middle East box (34 E) */
export const FLYITALY_REGION_PAD_DEG = 1;
/** smallest gap between two requests: 12 a minute, under half its published 30 */
export const FLYITALY_GAP_MS = 5_000;
/** the share of the month's quota, by the provider's own count, at which it is left alone until the 1st */
export const FLYITALY_MONTH_HOLD_SHARE = 0.9;

/** What the provider's response headers say about the month. */
export interface MonthQuotaState {
  /** requests the key has used this month, by the provider's count; null until an answer stated it */
  used: number | null;
  /** the plan's monthly quota, as the provider states it */
  quota: number | null;
  /** not asked before this time (ms) because the month's share is used; null = not held */
  held_until: number | null;
}

/** A failover provider with rules of its own beyond the URL. */
export interface FailoverDiscProvider extends DiscProvider {
  /** the discs it is asked for, and nobody else while it can be asked; absent = the whole plan */
  region?: (lat: number, lon: number) => boolean;
  /** request headers beyond the User-Agent */
  headers?: Record<string, string>;
  /** smallest gap between two requests (ms), when longer than the failover's own */
  minGapMs?: number;
  /** the provider's own monthly count, when its answers state one */
  month?: MonthQuota;
}

type HeaderReader = { get?: (name: string) => string | null } | null | undefined;

const nextMonthUtc = (now: number): number => {
  const d = new Date(now);
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1);
};

/** Reads the provider's monthly count off its answers and says when to stop. */
export class MonthQuota {
  private used: number | null = null;
  private quota: number | null = null;
  private until: number | null = null;
  constructor(private readonly holdShare: number = FLYITALY_MONTH_HOLD_SHARE) {}

  note(h: HeaderReader, now: number): void {
    const num = (name: string): number | null => {
      const raw = h?.get?.(name);
      const n = raw == null || raw.trim() === "" ? NaN : Number(raw);
      return Number.isFinite(n) && n >= 0 ? n : null;
    };
    const used = num("x-fia-used-month");
    const quota = num("x-fia-quota-month");
    if (used != null) this.used = used;
    if (quota != null && quota > 0) this.quota = quota;
    if (used == null || this.quota == null) return;
    this.until = used >= this.quota * this.holdShare ? nextMonthUtc(now) : null;
  }

  /** ms timestamp before which nothing is sent; 0 = may be asked */
  heldUntil(now: number): number {
    if (this.until != null && now >= this.until) { this.until = null; this.used = null; } // a new month: the old count is over
    return this.until ?? 0;
  }

  state(now: number): MonthQuotaState {
    const held = this.heldUntil(now);
    return { used: this.used, quota: this.quota, held_until: held > 0 ? held : null };
  }
}

const REGION_BOXES = TRAFFIC_MASK.filter((b) => (FLYITALY_REGIONS as readonly string[]).includes(b.name)).map((b) => ({
  ...b,
  lat0: b.lat0 - FLYITALY_REGION_PAD_DEG, lat1: b.lat1 + FLYITALY_REGION_PAD_DEG,
  lon0: b.lon0 - FLYITALY_REGION_PAD_DEG, lon1: b.lon1 + FLYITALY_REGION_PAD_DEG,
}));

/** Is this disc centre one of FlyItalyADSB's? */
export function inFlyItalyRegion(lat: number, lon: number): boolean {
  return REGION_BOXES.some((b) => inBox(lat, lon, b));
}

let unsendableKeySaid = false;
/** The key, trimmed; null when unset, blank or not something a header can
 *  carry. The last case is refused HERE because fetch() would throw an error
 *  that quotes the value, and the failover shows its last error publicly. */
function flyItalyKey(env: NodeJS.ProcessEnv): string | null {
  const key = String(env[FLYITALY_KEY_ENV] ?? "").trim();
  if (!key) return null;
  if (/^[\x21-\x7e]+$/.test(key)) return key;
  if (!unsendableKeySaid) {
    unsendableKeySaid = true;
    console.error(`[flyitaly] ${FLYITALY_KEY_ENV} is set but holds a space or a character a request header cannot carry: FlyItalyADSB stays off. Paste the key again.`);
  }
  return null;
}

/** Is a key set? (a yes or no: the only thing about the key anything may show) */
export function flyItalyConfigured(env: NodeJS.ProcessEnv = process.env): boolean {
  return flyItalyKey(env) != null;
}

/** The provider as the sweep failover asks it; null without a key. */
export function flyItalyDiscProvider(env: NodeJS.ProcessEnv = process.env): FailoverDiscProvider | null {
  const key = flyItalyKey(env);
  const disc = FLYITALY_ADSB.endpoints.disc;
  if (!key || !disc) return null;
  return {
    key: FLYITALY_ADSB.key, label: FLYITALY_ADSB.label, arr: "ac",
    url: (la, lo, r) => disc(la, lo, r),
    region: inFlyItalyRegion,
    headers: { [FLYITALY_KEY_HEADER]: key },
    minGapMs: FLYITALY_GAP_MS,
    month: new MonthQuota(),
  };
}
