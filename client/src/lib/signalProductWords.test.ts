import { test } from "node:test";
import assert from "node:assert/strict";
import { HOW_TO_READ, productWords, readingWords } from "./signalProductWords";
import { SIGNAL_PRODUCTS, gnssReading, wikiReading } from "../../../server/signalProducts";

test("every product in the server's catalog has plain words", () => {
  const jargon = /gate|nic==0|alpha|bonferroni|z ?≥|archive|poller|—|\.ts/i;
  for (const p of SIGNAL_PRODUCTS) {
    const w = productWords(p);
    assert.notEqual(w.product, p.product, `${p.root_id} has no words`);
    for (const t of Object.values(w)) assert.doesNotMatch(t, jargon, p.root_id);
  }
});

test("a product without words keeps the server's text", () => {
  assert.equal(productWords({ root_id: "new", product: "P", measures: "M", validated_channel: "V", cadence: "C" }).found, "V");
});

const band = (b: string, elevated: boolean, expected: boolean) => ({ band: b, elevated, expected_to_elevate: expected });

test("the server's own headlines read in plain words", () => {
  const g = (verdict: string, elevated: boolean, days: string[]) => gnssReading({ verdict, generated_at: "x",
    bands: [band("cruise", elevated, true), band("mid", elevated, true), band("low", false, false)], freshness: { candidate: { days_read: days } } } as never);
  assert.equal(readingWords("live", g("PASS", true, ["a", "b"]).headline), "Interference shows at 2 of the 2 heights where we expect it, over the last 2 days.");
  assert.equal(readingWords("live", g("FAIL", false, ["a"]).headline), "The pattern does not show over the last 1 day.");
  const w = wikiReading({ spike_count: 1, z_threshold: 2, generated_at: "x", tickers: [{ z_score: 3 }, { z_score: 0 }, { z_score: null }] } as never);
  assert.equal(readingWords("live", w.headline), "1 of 2 companies is getting unusual attention. 1 has too short a record to judge.");
  assert.equal(readingWords("live", "something new"), "something new");
  assert.match(readingWords("warming_up", ""), /after a restart/);
});

test("the page says that none of it is a trade recommendation and that the bot uses none", () => {
  assert.match(HOW_TO_READ, /None of them has passed the next stage, a trading rule/);
  assert.match(HOW_TO_READ, /nothing on this page is a recommendation to buy or sell/);
  assert.match(HOW_TO_READ, /our trading bot uses none of it/);
});
