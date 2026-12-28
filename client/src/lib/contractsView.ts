// The federal contracts page's counts, in words. The server holds every
// contract action of the last few days and sends the largest ones
// (server/usaSpending.ts largestContracts), so the page must say which part
// of the whole it shows.

export const PAGE_ROWS = 100;

const n = (x: number) => x.toLocaleString("en-US");

/** "The 500 largest of 6,432 contract actions from the last few days. 120 of these 500 match a listed company." */
export function contractsLine(total: number, sent: number, matched: number): string {
  const which = sent >= total
    ? `${n(total)} contract action${total === 1 ? "" : "s"} from the last few days.`
    : `The ${n(sent)} largest of ${n(total)} contract actions from the last few days.`;
  const of = sent >= total ? "" : ` of these ${n(sent)}`;
  return `${which} ${n(matched)}${of} match${matched === 1 ? "es" : ""} a listed company.`;
}

/** "Showing the 100 largest of 412" | "Showing all 37" */
export function shownLine(shown: number, matching: number): string {
  return shown < matching ? `Showing the ${n(shown)} largest of ${n(matching)}` : `Showing all ${n(matching)}`;
}
