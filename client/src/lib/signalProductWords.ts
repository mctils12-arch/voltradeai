// Plain words for the Signals page (client/src/pages/validatedSignals.tsx).
// The server's catalog (server/signalProducts.ts) also feeds the paid API and
// is written for that; this says the same things to a visitor. A product with
// no words here keeps the server's own text, so it is never left out.

export interface ProductWords { product: string; measures: string; found: string; refresh: string }

const WORDS: Record<string, ProductWords> = {
  gnss_integrity_adsb: {
    product: "GPS interference over the Baltic Sea",
    measures: "How often aircraft near Gdańsk, Bornholm and Gotland report that they have lost GPS accuracy, compared with aircraft near New York and Paris. It comes from the signals the aircraft themselves send.",
    found: "The rate is higher at cruising and middle heights, and not near the ground. A jammer on the ground would cause exactly that, and we wrote the expectation down before the test. A Danish monitoring station confirms interference in the area, though not day by day.",
    refresh: "Worked out again every 10 minutes from up to 21 days of flights.",
  },
  wikimedia_pageviews_attention: {
    product: "Wikipedia attention and trading volume",
    measures: "Days when far more people than usual read a company's Wikipedia page, for a chosen list of listed companies.",
    found: "For small and mid-size companies, trading volume was higher 1, 3 and 5 days later, also when the company had filed no news. It says nothing about the price. Two attempts to turn it into a trading rule failed.",
    refresh: "Uses daily page views and is worked out when the page opens.",
  },
};

export function productWords(p: { root_id: string; product: string; measures: string; validated_channel: string; cadence: string }): ProductWords {
  return WORDS[p.root_id] ?? { product: p.product, measures: p.measures, found: p.validated_channel, refresh: p.cadence };
}

/** The server's one-line reading, in plain words. An unknown shape is shown
 *  as it came: a reading is never dropped or guessed. */
export function readingWords(state: string, headline: string): string {
  if (state === "warming_up") return "The server is still working this out after a restart.";
  if (state === "unavailable") return "The newest reading isn't available right now.";
  const g = /^(PASS|FAIL|INCONCLUSIVE) — (\d+)\/(\d+) expected bands elevated.* over (\d+) archive days?$/.exec(headline);
  if (g) {
    const days = `${g[4]} day${g[4] === "1" ? "" : "s"}`;
    if (g[1] === "PASS") return `Interference shows at ${g[2]} of the ${g[3]} heights where we expect it, over the last ${days}.`;
    if (g[1] === "FAIL") return `The pattern does not show over the last ${days}.`;
    return `Too few flights to say, over the last ${days}.`;
  }
  const w = /^(\d+) of (\d+) scored tickers spiking \(z ≥ [\d.]+\)(?: · (\d+) without enough baseline)?$/.exec(headline);
  if (w) return `${w[1]} of ${w[2]} companies ${w[1] === "1" ? "is" : "are"} getting unusual attention.${w[3] ? ` ${w[3]} ${w[3] === "1" ? "has" : "have"} too short a record to judge.` : ""}`;
  return headline;
}

/** The promise at the top of the page. The facts in it are pinned by a test. */
export const HOW_TO_READ =
  "A signal is listed here only after its pattern held up on past data that was not used to find it. "
  + "None of them has passed the next stage, a trading rule that makes money after costs. "
  + "So nothing on this page is a recommendation to buy or sell, and our trading bot uses none of it. "
  + "Every signal links to its test record.";
