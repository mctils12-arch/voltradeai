// What the EU power page says about each figure's time (2026-12-27).
//
// Day-ahead prices are set a day early, so the newest price a zone has
// published is for tonight or tomorrow, not for now. The server sends the
// price in force when it answered (`current_*`, server/euDayAheadPrices.ts);
// this module checks it against the reader's own clock and otherwise names
// the hour the shown price is for. No fetch, no React.

const RES_MINUTES: Record<string, number> = { PT15M: 15, PT30M: 30, PT60M: 60, P1D: 1440 };
const RES_WORDS: Record<string, string> = { PT15M: "15 minutes", PT30M: "30 minutes", PT60M: "hour", P1D: "day" };

/** ENTSO-E's "2026-08-16T13:00" (UTC, no zone letter) as epoch ms; NaN when it is not one. */
export function entsoeMs(ts: string | null | undefined): number {
  return ts && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(ts) ? Date.parse(`${ts}:00Z`) : NaN;
}

/** "15 minutes" / "hour": how long one published point holds. */
export const spanWords = (res: string | null | undefined): string => RES_WORDS[res ?? ""] ?? "period";

export interface PriceTimes {
  latest_ts: string;
  latest_price: number | null;
  resolution: string;
  current_ts?: string | null;
  current_price?: number | null;
  current_resolution?: string | null;
}

export interface ShownPrice {
  price: number | null;
  /** start of the period the price is for, epoch ms (NaN when not stated) */
  startMs: number;
  /** "15 minutes" / "hour" / "day" */
  span: string;
  /** now: in force at the reader's clock · ahead: still to come · past: already over */
  when: "now" | "ahead" | "past" | "unknown";
}

/** The price to show large: the one in force now when it is known, else the
 *  last one published, always with the time it is for. */
export function shownPrice(s: PriceTimes, nowMs: number): ShownPrice {
  const curStart = entsoeMs(s.current_ts);
  const curLen = (RES_MINUTES[s.current_resolution ?? ""] ?? 0) * 60_000;
  if (s.current_price != null && Number.isFinite(curStart) && curStart <= nowMs && nowMs < curStart + curLen) {
    return { price: s.current_price, startMs: curStart, span: spanWords(s.current_resolution), when: "now" };
  }
  const startMs = entsoeMs(s.latest_ts);
  const len = (RES_MINUTES[s.resolution] ?? 0) * 60_000;
  const when = !Number.isFinite(startMs) ? "unknown" : startMs > nowMs ? "ahead" : nowMs < startMs + len ? "now" : "past";
  return { price: s.latest_price, startMs, span: spanWords(s.resolution), when };
}

/** Some grid operators publish the newest load point before it is complete and
 *  raise it later (the Netherlands once read 2.4 GW against a two-day average
 *  of 8.2). The feed has no flag for it; a figure under half the average is
 *  the one sign it gives, so the page says "may", never "is". */
export function loadMayBePartial(latest: number | null, mean: number | null): boolean {
  return latest != null && mean != null && mean > 0 && latest < mean / 2;
}

/** Said behind an average that covers fewer hours than the zone's other sources: ", in 29% of hours". */
export function hoursShare(points: number, all: readonly number[]): string {
  const most = Math.max(0, ...all);
  return most > 0 && points < most * 0.9 ? `, in ${Math.max(1, Math.round((points / most) * 100))}% of hours` : "";
}
