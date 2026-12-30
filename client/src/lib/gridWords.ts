// Words and rules shared by the electric grid pages (demand, generation by
// fuel, grid stress). Pure, so each rule is tested.
import { fmtDateTime } from "./timeDisplay";
import { dayWords } from "./dayWords";

/** EIA's own names for its hourly fuel codes. A code that is not listed is
 *  shown as the code, never as a guess. */
export const FUEL_NAMES: Record<string, string> = {
  BAT: "battery storage", COL: "coal", GEO: "geothermal", NG: "natural gas",
  NUC: "nuclear", OES: "other energy storage", OIL: "oil", OTH: "other",
  PS: "pumped storage", SNB: "solar with battery storage", SUN: "solar",
  UES: "unknown energy storage", UNK: "unknown", WAT: "hydro",
  WNB: "wind with battery storage", WND: "wind",
};
const STORAGE = new Set(["BAT", "OES", "PS", "UES"]);

export const fuelName = (code: string): string => FUEL_NAMES[code] ?? code;

/** One fuel's hour in words: "wind 21,401 MWh (37%)". Storage that is
 *  charging has a negative figure and no share of the generation total. */
export function fuelPart(code: string, mwh: number | null, totalMwh: number | null): string {
  if (mwh == null) return `${fuelName(code)}, no figure`;
  const amount = `${fuelName(code)} ${Math.round(mwh).toLocaleString("en-US")} MWh`;
  if (mwh < 0) return STORAGE.has(code) ? `${amount} (charging)` : amount;
  if (!totalMwh || totalMwh <= 0) return amount;
  const share = (mwh / totalMwh) * 100;
  return `${amount} (${share > 0 && share < 0.5 ? "under 1" : share.toFixed(0)}%)`;
}

/** Why forecast strain is not shown, in plain words. The rule is the server's
 *  (server/gridStress.ts STRAIN_WITHHELD_REASON); this says it to a visitor.
 *  The grid demand and grid stress pages both use it. */
export const STRAIN_WITHHELD_WORDS =
  "The forecast we hold for an hour can be the first one published. For large regions that is only part of the total, "
  + "and sometimes just a copy of the demand figure, so a comparison would be wrong. "
  + "We will show it again once we hold complete forecasts.";

/** The server sends the reason while strain is withheld and null once it is
 *  not. No answer at all (an older server) counts as withheld. */
export const strainWithheld = (reason: string | null | undefined): boolean => reason !== null;

/** Demand above or below the day-ahead forecast for the same hour, in
 *  percent. Null while withheld, while either figure is missing, and where
 *  the forecast only repeats the demand figure. */
export function strainPct(demand: number | null, forecast: number | null, reason: string | null | undefined): number | null {
  if (strainWithheld(reason)) return null;
  if (demand == null || forecast == null || forecast === 0 || forecast === demand) return null;
  return ((demand - forecast) / forecast) * 100;
}

/** The demand as reported, or null where it is only the forecast. The EIA puts
 *  the forecast in the demand column while an operator's own figure is missing
 *  (its page on the data, "Imputation"), so two equal figures are one forecast. */
export const reportedDemand = (demand: number | null, forecast: number | null): number | null =>
  demand != null && demand === forecast ? null : demand;

/** Under the weather tile when the weather record does not reach the day shown. */
export const noWeatherLine = (date: string): string => `The weather figure for ${dayWords(date)} isn't out yet.`;

/** Said over figures that a failed refresh left on the page; "" otherwise. */
export function refreshFailedLine(feed: { data: unknown; error: boolean; loading: boolean }): string {
  return feed.data && feed.error && !feed.loading ? "The refresh didn't load. These are the figures from before it." : "";
}

const listWords = (w: readonly string[]): string => (w.length < 2 ? w.join("") : `${w.slice(0, -1).join(", ")} and ${w[w.length - 1]}`);

/** Which rows the server's last read could not get. `failed` is the route's
 *  `poll.first_failed`, a list of operator codes. When other rows were read the
 *  failed ones leave the table; when none was, the older table stays up. */
export function unreadLine(failed: readonly string[] | null | undefined, shown: readonly string[], name: (code: string) => string): string {
  const all = failed ?? [];
  const missing = all.filter((c) => !shown.includes(c)).map(name);
  const older = all.filter((c) => shown.includes(c)).map(name);
  const rows = (w: string[]) => `${w.length} ${w.length === 1 ? "row" : "rows"}`;
  const out: string[] = [];
  if (missing.length) out.push(`${rows(missing)} could not be read last time and ${missing.length === 1 ? "is" : "are"} missing here: ${listWords(missing)}.`);
  if (older.length) out.push(`${rows(older)} could not be read last time, so the figures are from an earlier read: ${listWords(older)}.`);
  return out.join(" ");
}

/** "2026-08-19T14" -> "2026-08-19 14:00" (the column says it is UTC). */
export const hourLabel = (period: string): string =>
  dayWords(/^\d{4}-\d{2}-\d{2}T\d{2}$/.test(period) ? `${period.replace("T", " ")}:00` : period);

/** The newest hour that the regions hold, for a page header. Regions are often
 *  hours apart, and all of them can be many hours behind the time we checked. */
export function newestHoursLine(periods: readonly string[]): string {
  const known = periods.filter((p) => Number.isFinite(hourMs(p))).sort();
  if (!known.length) return "";
  const first = known[0], last = known[known.length - 1];
  const newest = `The newest hour is ${dayWords(fmtDateTime(hourMs(last)))}`;
  return first === last
    ? `${newest}.`
    : `${newest}, but some regions stop earlier. The one furthest behind stops at ${dayWords(fmtDateTime(hourMs(first)))}.`;
}
/** "2026-12-27T06", a UTC hour as the EIA writes it, as a time. */
const hourMs = (period: string): number => Date.parse(`${period}:00:00Z`);
