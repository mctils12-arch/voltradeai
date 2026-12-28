// The federal contracts page's counts, in words. The server holds every
// contract action of the last few days and sends the largest ones
// (server/usaSpending.ts contractsForPage), so the page must say which part
// of the whole it shows.

export const PAGE_ROWS = 100;

const n = (x: number) => x.toLocaleString("en-US");

/** "6,432 contract actions from the last few days, 612 of them by listed companies." */
export const contractsHeldLine = (total: number, listed: number): string =>
  `${n(total)} contract action${total === 1 ? "" : "s"} from the last few days, ${n(listed)} of them by listed companies.`;

/** Which part of the whole the list and its search go through; "" when it is all of it. */
export function contractsLoadedLine(c: { total: number; sent: number; listedTotal: number; listedSent: number }, listedOnly: boolean): string {
  if (listedOnly ? c.listedSent >= c.listedTotal : c.sent >= c.total) return "";
  return listedOnly
    ? `This list and its search cover the ${n(c.listedSent)} largest of the ${n(c.listedTotal)} by listed companies.`
    : `This list and its search cover ${n(c.sent)} of the ${n(c.total)}: the largest, and the largest by listed companies.`;
}

/** For an answer without the listed companies' count. "The 500 largest of 6,432 contract actions from the last few days. 120 of these 500 match a listed company." */
export function contractsLine(total: number, sent: number, matched: number): string {
  const which = sent >= total
    ? `${n(total)} contract action${total === 1 ? "" : "s"} from the last few days.`
    : `The ${n(sent)} largest of ${n(total)} contract actions from the last few days.`;
  const of = sent >= total ? "" : ` of these ${n(sent)}`;
  return `${which} ${n(matched)}${of} match${matched === 1 ? "es" : ""} a listed company.`;
}

/** Why the list is empty. With the listed-companies box ticked, the awards that
 *  do match a search can be the ones it hides, so the line says how many. */
export function noAwardsLine(total: number, listedOnly: boolean, searching: boolean, matchingAll: number): string {
  if (total === 0) return "No contract actions are on file for the last few days.";
  if (!listedOnly) return "None of these awards match your search.";
  const what = searching ? "None of the listed companies' awards match your search." : "None of these awards went to a listed company.";
  if (matchingAll === 0) return "None of these awards match your search, from listed companies or any other.";
  return `${what} Uncheck "Listed companies only" to see ${matchingAll === 1 ? "the one other award" : `the ${n(matchingAll)} other awards`}${searching ? ` that ${matchingAll === 1 ? "does" : "do"}` : ""}.`;
}

/** "Showing the 100 largest of 412" | "Showing all 37" */
export function shownLine(shown: number, matching: number): string {
  return shown < matching ? `Showing the ${n(shown)} largest of ${n(matching)}` : `Showing all ${n(matching)}`;
}
