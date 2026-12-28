import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { filingWords, insightWords, tidyText } from "./insightWords";

test("figures come through as written, and nothing keeps a dash aside", () => {
  assert.equal(insightWords("35% of shares are held by insiders/restricted — smaller float means bigger price moves. Short interest 12.4% of float (moderate). Days to cover: 2.3."),
    "35% of shares are held by insiders or restricted. A smaller float means bigger price moves. Short interest is moderate, at 12.4% of the float.");
  assert.equal(insightWords("OBV shows ACCUMULATION — smart money buying on volume. MFI 84 — overbought (institutional distribution risk). Up-day volume is 1.6x down-day volume — buyers in control."),
    "On-balance volume is rising, a sign of buying. A money flow index of 84 is overbought: large holders may be selling. Volume on up days is 1.6x volume on down days, so buyers are ahead.");
  assert.equal(insightWords("Nearest resistance: POC (60d) at $512.40 (+1.2%). Nearest support: S1 at $498.10 (-1.6%). POC at $512.40 — price is at fair value (most-traded zone)."),
    "The price is within 2% of $512.40, its most traded price.");
});

test("sentences the rows already say drop out", () => {
  assert.equal(insightWords("Gamma pin at $500.00 (-1.2% from spot) — strike with most open interest, market makers pull price toward it on op-ex. Max pain $495.00 (-2.2%) — option writers' optimal pin. Put/Call ratio 1.62 — Extreme Fear."), "");
  assert.equal(insightWords(undefined), "");
});

test("a sentence it does not know is only tidied", () => {
  assert.equal(insightWords("Something new — with 3.5%."), "Something new, with 3.5%.");
  assert.equal(tidyText("IV rank 60 (rich) \u2192 sell premium below spot."), "IV rank 60 (rich): sell premium below spot.");
  assert.equal(filingWords("Heuristic scan of 5 filings: 3 positive vs 1 cautionary signals. Wire an LLM reader for true narrative analysis."),
    "A keyword scan of 5 filings found 3 positive and 1 cautionary terms. The filings were not read for meaning.");
});

test("insights.py still writes the sentences matched here", () => {
  const py = readFileSync(new URL("../../../insights.py", import.meta.url), "utf8");
  for (const s of ["OBV shows ACCUMULATION — smart money buying on volume.", "overbought (institutional distribution risk).", "that's a squeeze setup if a catalyst hits.",
    "price is at fair value (most-traded zone).", "market makers pull price toward it on op-ex.", "option writers' optimal pin.", "buyers in control.", "sellers in control."]) assert.ok(py.includes(s), s);
});
