// What a few data pages say about their own answer: when a list was read,
// which rows are missing, and when a search shows only its first matches.
// Pure and tested; the pages only lay the sentences out. Each was missing or
// misleading on the site review of 2026-12-28.
import { fmtDateTime, type ClockOpts } from "./timeDisplay";
import { dayWords } from "./dayWords";

export const listWords = (w: readonly string[]): string =>
  w.length < 2 ? w.join("") : `${w.slice(0, -1).join(", ")} and ${w[w.length - 1]}`;

/** "List last read 2026-12-28 4:40 PM EST." The time is the moment our server
 *  read the source. "" when the answer carries no time. */
export function readAtLine(head: string, at: number | string | null | undefined, o: ClockOpts = {}): string {
  const ms = typeof at === "string" ? Date.parse(at) : at;
  return typeof ms === "number" && Number.isFinite(ms) && ms > 0 ? `${head} ${dayWords(fmtDateTime(ms, o))}.` : "";
}

/** Said in place of a time when the source did not answer after a restart and
 *  the server loaded the rows it had saved: that moment is not a reading. */
export const SAVED_ROWS_LINE = "The source didn't answer after our server restarted, so these are the rows we had saved.";

/** "No reading for: Iowa, Kansas." "" when every listed place has one. */
export const noReadingLine = (names: readonly string[]): string =>
  names.length ? `No reading for: ${names.join(", ")}.` : "";

/** The crops the page always shows, in this order; any other crop the answer holds follows. */
export const CROPS = ["CORN", "SOYBEANS"] as const;
export function cropsToShow(present: readonly string[]): { crop: string; hasRating: boolean }[] {
  const have = new Set(present);
  const extra = [...have].filter((c) => !(CROPS as readonly string[]).includes(c)).sort();
  return [...CROPS, ...extra].map((crop) => ({ crop, hasRating: have.has(crop) }));
}
/** The answer does not say why a crop is missing: early in the season the USDA
 *  rates one before the other, and a failed read looks the same. */
export const cropMissingLine = (name: string): string =>
  `We have no ${name.toLowerCase()} rating for this week. The USDA may not have published one yet, or it didn't load.`;

/** Days up to the newest day the server calls complete. Later days are still
 *  filling up and would read as a fall. No known day: the days as they came. */
export function throughCompleteDay<T extends { date: string }>(trend: readonly T[], completeDay: string | null | undefined): T[] {
  return completeDay ? trend.filter((t) => t.date <= completeDay) : [...trend];
}
/** The newest day with a total: one on which every tracked company reported. */
export function newestTotalDay(trend: readonly { date: string; total_views: number | null }[]): string | null {
  return trend.reduce<string | null>((d, t) => (t.total_views !== null && (d === null || t.date > d) ? t.date : d), null);
}
/** The complete day's total, or null when that day is not known or not saved. */
export function completeDayTotal(trend: readonly { date: string; total_views: number | null }[], completeDay: string | null | undefined): number | null {
  return (completeDay ? trend.find((t) => t.date === completeDay)?.total_views : null) ?? null;
}

/** The market search stops at this many (server/cftcCot.ts searchMarkets). */
export const MARKET_SEARCH_CAP = 20;
export function marketMatchesLine(n: number): string {
  return n >= MARKET_SEARCH_CAP
    ? `Showing the first ${n}. Use a longer word to narrow the list.`
    : `${n} match${n === 1 ? "" : "es"}`;
}

/** How much of an issuer a 13F line holds. The form counts shares (SH) or, for
 *  bonds, the amount owed at maturity (PRN), which is not a number of shares. */
export function heldAmountText(amount: number | null, type: string | null): string {
  if (amount == null) return "—";
  const n = amount.toLocaleString("en-US");
  const t = (type ?? "").trim().toUpperCase();
  if (!t || t === "SH") return n;
  return t === "PRN" ? `${n} face amount` : `${n} ${t}`;
}

/** What the air page says about readings that did not come. `issues` holds one
 *  key per site, or the single key "budget" when the day's readings are used up. */
export function airReadingLines(
  issues: Record<string, string> | null | undefined, siteCount: number, providerOff: boolean, siteName: (id: string) => string,
): { missing: string; empty: string } {
  // the provider's own line already says that nothing is coming
  if (providerOff) return { missing: "", empty: "" };
  const keys = Object.keys(issues ?? {});
  if (keys.includes("budget")) {
    return { missing: "We have used all of today's readings. New ones start again after midnight UTC.", empty: "" };
  }
  return {
    missing: keys.length ? `No new reading at the last check for: ${keys.map(siteName).join(", ")}.` : "",
    empty: siteCount === 0 ? "No site has a reading right now." : "",
  };
}

