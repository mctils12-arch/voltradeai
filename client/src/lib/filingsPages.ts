// The Layers list holds what shows on the map (Mike, 2026-12-29: "can we just
// get rid of it if it doesn't do anything on the map?"). Nineteen rows of
// "Filings & flows" and the Everything Graph switched nothing on there: each
// was a count and a button to a page. The rows are gone, the pages are not:
// every one opens from the site's Data menu, which is built from this list.
//
// The server's registry (datacore/layers.json) still lists them, as sources
// with a freshness contract; mapRows() is where the page takes them out.

export interface FilingsPage {
  /** the source's id in the registry */
  id: string;
  /** its name in the menu, short enough for a phone's More sheet */
  label: string;
  /** what the page shows, in the menu's second line */
  description: string;
  hash: string;
  /** also a layer: it draws on the map and keeps its row in the Layers list */
  onMap?: true;
}

export const FILINGS_PAGES: readonly FilingsPage[] = [
  // companies
  { id: "insider", label: "Insider trades", description: "What company insiders buy and sell", hash: "#/data/filings" },
  { id: "earnings", label: "Earnings", description: "Results and guidance as filed", hash: "#/data/earnings" },
  { id: "contracts", label: "Federal contracts", description: "Awards by company, largest first", hash: "#/data/contracts" },
  { id: "attention", label: "Wikipedia views", description: "How often a company is looked up", hash: "#/data/attention" },
  { id: "fleet_utilization", label: "Company planes", description: "Hours flown, by registered owner", hash: "#/data/fleet-utilization" },
  { id: "vehicle_complaints", label: "Car complaints", description: "Safety complaints by car maker", hash: "#/data/vehicle-complaints" },
  { id: "fda_events", label: "FDA events", description: "Drug approvals and panel meetings", hash: "#/data/fda-events" },
  { id: "clinical_trials", label: "Drug trials", description: "Completion dates that moved", hash: "#/data/clinical-trials" },
  // trading
  { id: "shortvol", label: "Short sales", description: "Daily short volume by ticker", hash: "#/data/short-volume" },
  { id: "secftd", label: "Failed deliveries", description: "Shares sold but not delivered", hash: "#/data/ftd" },
  { id: "ats_summary", label: "Dark pools", description: "Off-exchange volume by venue", hash: "#/data/ats-summary" },
  { id: "midas", label: "Trading quality", description: "Hidden, odd-lot and canceled orders", hash: "#/data/midas" },
  { id: "occ_volume", label: "Options volume", description: "Cleared contracts, by who traded", hash: "#/data/occ-volume" },
  { id: "cot", label: "Commodity futures", description: "Who holds which futures, weekly", hash: "#/data/cot" },
  { id: "tff", label: "Financial futures", description: "Dealers, funds and managers, weekly", hash: "#/data/tff" },
  // money and ships
  { id: "treasury_auctions", label: "Treasury auctions", description: "Demand at each sale of US debt", hash: "#/data/treasury-auctions" },
  { id: "treasury_dts", label: "Treasury cash", description: "Federal deposits and payments, daily", hash: "#/data/treasury-dts" },
  { id: "bank_failures", label: "Bank failures", description: "Failures and rescues, from the FDIC", hash: "#/data/bank-failures" },
  { id: "shadowstats", label: "Dark ships", description: "Ships that go silent or loiter", hash: "#/data/dark-ships" },
  { id: "portdwell", label: "Port calls", description: "Ships in port and how long they stay", hash: "#/data/port-dwell", onMap: true },
];

/** Sources in the registry with nothing to draw on the map: no row in the Layers list. */
export const OFF_MAP: ReadonlySet<string> = new Set([
  ...FILINGS_PAGES.filter((p) => !p.onMap).map((p) => p.id),
  "graph", // Everything Graph: its page (#/data/graph) stays, with no link to it
]);

/** The registry's rows as the Layers list, its search and its counts use them:
 *  without the sources above, and with Port dwell right after the ships it is
 *  counted from (the registry files it under a group that has no rows left). */
export function mapRows<T extends { id: string; group?: string }>(rows: readonly T[]): T[] {
  const out = rows.filter((r) => !OFF_MAP.has(r.id) && r.id !== "portdwell");
  const dwell = rows.find((r) => r.id === "portdwell");
  if (!dwell) return out;
  const ships = out.map((r) => r.id === "vessels" || r.id === "cable_ships").lastIndexOf(true);
  out.splice(ships < 0 ? out.length : ships + 1, 0, { ...dwell, group: "live" });
  return out;
}

/** What the assistant says when it is asked to switch on a source that is a page. */
export function offMapNote(id: string): string | null {
  if (!OFF_MAP.has(id)) return null;
  const page = FILINGS_PAGES.find((p) => p.id === id);
  return page ? `${page.label} is a page, not a map layer. It opens from Data in the menu` : "that is not a map layer";
}
