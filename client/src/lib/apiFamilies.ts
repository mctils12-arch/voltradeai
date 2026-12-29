// Which of the API's data a customer may pass on to others, from the licence marks the
// server publishes (server/apiProduct.ts LICENSE_MARKS, served by /api/v1/meta).
export interface Mark { license: string; attribution?: string; resell: string }

/** The licence mark behind an endpoint, or null when it has none of its own (tracks, meta). */
export function markOf(path: string, marks: Record<string, Mark>): Mark | null {
  const key = path.replace(/^\/api\/v1\//, "");
  return marks[key] ?? marks[key.replace(/-history$/, "")] ?? null;
}

/** true: may be passed on, with its credit line. false: for the customer's own use. */
export function mayPassOn(path: string, marks: Record<string, Mark>): boolean {
  const m = markOf(path, marks);
  return m !== null && (m.resell === "ok" || m.resell === "share-alike");
}

/** The data the front page's API section names, and the marks it rests on. */
export const FRONT_PAGE_DATA: Record<string, readonly string[]> = {
  Energy: ["stats/nrc-reactor-status", "data/jodi-oil-stocks"],
  "Farming and freight": ["data/crop-conditions", "data/rail-traffic", "data/fmcsa-oos", "data/border-waits"],
  "Government and money": ["data/treasury-auctions", "data/dts", "data/contracts", "data/bank-failures"],
  Markets: ["data/cot", "data/tff", "stats/secftd", "data/fda-events", "data/clinical-trials"],
  Industry: ["data/iron-steel-plants", "data/iron-ore-mines", "data/coal-terminals", "data/chemicals"],
  Movement: ["tracks/trains", "data/flight-restrictions-history"],
};
