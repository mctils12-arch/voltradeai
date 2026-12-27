// What the options volume columns count (server/occVolume.ts).
//
// OCC reports each cleared contract once for its buyer and once for its
// seller, under the account that held that side. The page's total counts
// every contract once. The customer and market maker columns count sides, so
// they are on twice the basis of the total and are labelled that way.

export const OCC_BASIS =
  "The total counts each contract once. The customer and market maker columns count contracts bought plus contracts sold, "
  + "because every contract has a buyer and a seller. All groups together therefore add up to twice the total. "
  + "Trades by brokerage firms for themselves are in the total but have no column here.";

/** Share of the customer side that was calls, or a dash with no customer volume. */
export function customerCallShare(calls: number, puts: number): string {
  const total = calls + puts;
  return total > 0 ? `${((calls / total) * 100).toFixed(0)}%` : "—";
}
