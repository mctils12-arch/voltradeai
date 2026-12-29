// What the strategic-sites card says about a place. The data file's `relevance` text is written for the analysis code
// (it names tickers and future signals, and other modules read it), so the card has its own plain sentence per site.
//
// Hermetic. `npx tsx --test client/src/lib/siteCard.test.ts`.

import { titleCaseName } from "./cardText";

export const SITE_ABOUT: Readonly<Record<string, string>> = {
  cushing_hub: "Where West Texas Intermediate (WTI) oil futures are delivered. It holds about 10% of US crude storage.",
  cushing_enbridge: "The largest single operator at Cushing, with room for about 20 million barrels.",
  cushing_plains: "A major Cushing terminal, with room for about 10 million barrels.",
  stld_butler: "Steel Dynamics' original flat-rolled steel mill.",
  stld_columbus: "Flat-rolled steel for car and appliance makers in the South.",
  stld_sinton: "Steel Dynamics' newest flat-rolled steel mill, starting up from 2022.",
  stld_columbia_city: "Structural steel and rail.",
  port_la: "The number one US container port.",
  port_lb: "The number two US container port. It shares the San Pedro Bay anchorage with the Port of Los Angeles.",
  port_nynj: "The largest port on the East Coast.",
  port_savannah: "The fastest-growing container port on the East Coast.",
  port_houston: "The Gulf's gateway for containers and energy.",
  port_oakland: "Northern California's gateway, with farm exports.",
  port_seattle: "A Pacific Northwest gateway, with Tacoma.",
  port_charleston: "Car and tire imports for the Southeast.",
  port_norfolk: "The deepest channels on the East Coast.",
};
/** The site's sentence; a site added to the data before it has one shows its text without the analysis sentences. */
export function siteAbout(id: unknown, relevance: unknown): string {
  const known = SITE_ABOUT[String(id)];
  return known ?? String(relevance ?? "").split(/(?<=\.)\s+/).filter((x) => !/signal|exposure:|candidate|proxy|earnings/i.test(x)).join(" ");
}

/** One line of the card's past-week list: what kind of record it is, then what it says. */
export function siteEventText(kind: string, label: string): string {
  return kind === "alert" ? `Weather alert: ${label}` : kind === "gauge" ? `River gauge: ${titleCaseName(label)}` : label;
}
