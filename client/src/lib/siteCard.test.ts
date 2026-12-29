import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SITE_ABOUT, siteAbout, siteEventText } from "./siteCard.ts";

test("every strategic site has its plain sentence; the data file is untouched and a new site drops the analysis notes", () => {
  const sites = JSON.parse(readFileSync("datacore/sites/strategic_sites.json", "utf8")).sites as Array<{ id: string; relevance: string }>;
  assert.deepEqual(Object.keys(SITE_ABOUT).sort(), sites.map((s) => s.id).sort());
  for (const s of sites) assert.doesNotMatch(siteAbout(s.id, s.relevance), /signal|exposure|proxy|USO|XLE|XRT|candidate/i);
  assert.equal(siteAbout("new_one", "A big port. Ship counts here are a SIGNAL candidate. Exposure: XRT."), "A big port.");
});

test("the past week's list says what each record is, with no typed glyphs", () => {
  assert.equal(siteEventText("alert", "Flood Watch"), "Weather alert: Flood Watch");
  assert.equal(siteEventText("fire", "Fire detection (nominal confidence)"), "Fire detection (nominal confidence)");
  assert.equal(siteEventText("gauge", "MISSISSIPPI RIVER AT MEMPHIS, TN"), "River gauge: Mississippi River at Memphis, TN");
});
