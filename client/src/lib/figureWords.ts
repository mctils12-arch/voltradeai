// The sentences some data pages put beside a figure so that it is not read for
// more than it is: which part of a period is in, how many are counted. Pure,
// so each one is tested with its example (figureWords.test.ts).
import { dayWords, monthWords } from "./dayWords";
import { sumOrNull } from "./historySeries";

export interface QuarterCoverage { from: string | null; to: string | null; days: number; quarterDays: number }

/** "" when the quarter is all there. */
export function quarterPartLine(c: QuarterCoverage | undefined): string {
  if (!c || !c.from || !c.to || c.days >= c.quarterDays) return "";
  return ` So far ${c.days} of the quarter's ${c.quarterDays} days are in, from ${dayWords(c.from)} to ${dayWords(c.to)}.`;
}

/** The large-trade file can hold several rows for one venue. */
export function blockRowsLine(rows: number, venues: number | undefined): string {
  if (venues == null) return `${rows.toLocaleString()} rows.`;
  const n = `${venues.toLocaleString()} venue${venues === 1 ? "" : "s"} reported`;
  return rows <= venues ? `${n}.`
    : `${n}, in ${rows.toLocaleString()} rows. FINRA files one row for each size of trade, so a venue can appear more than once. The sizes overlap (K is thousands of shares or dollars), so don't add its rows together.`;
}

/** Under a chart whose points add up one figure per company. */
export const companiesTotalLine = (n: number | undefined, unit: "week" | "day"): string =>
  `${n ? `Added up over the ${n} companies we have figures for. ` : ""}A ${unit} with any company's figure missing is left as a gap.`;

/** A trial's date. One given only as a month is held as that month's first day,
 *  and an event says only that one of its two dates was: so of the two, the one
 *  on the first of a month. */
export function trialDateText(date: string | null, coarse: boolean): string {
  if (!date) return "—";
  return coarse && date.endsWith("-01") ? `~${monthWords(date.slice(0, 7))}` : dayWords(date);
}

const TRIAL_BACK_DAYS = 60; // server/clinicalTrials.ts WINDOW_BACK_DAYS
/** Why a trial is no longer in the daily search. The registry does not say. */
export function leftSearchLabel(prevDate: string | null, seen: string): string {
  const days = prevDate ? (Date.parse(seen) - Date.parse(prevDate)) / 86_400_000 : NaN;
  return days >= TRIAL_BACK_DAYS ? `finish date over ${TRIAL_BACK_DAYS} days ago` : "no longer in our search";
}

/** For a list cut to its largest rows; "" when nothing is left out. */
export const largestOfLine = (shown: number, total: number | null | undefined): string =>
  shown > 0 && total != null && total > shown ? ` Showing the ${shown.toLocaleString("en-US")} largest of ${total.toLocaleString("en-US")}.` : "";

/** The share rated good or excellent needs both classes. */
export function goodExcellentText(good: number | undefined, excellent: number | undefined): string {
  const sum = sumOrNull([good, excellent]);
  return sum === null ? "good or excellent: not available" : `${sum.toFixed(0)}% good or excellent`;
}
