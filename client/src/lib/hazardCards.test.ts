import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { alertCard, borderUpdatedText, borderUpdateMs, countyRateText, fireDetectedAt, laneStatusWords, magnitudeTypeWords, nuclearTestName, OCEAN_QUAKE_NOTE, quakeCard, TSUNAMI_GOV } from "./hazardCards.ts";

const Z = { mode: "zulu" } as const;
const Q = { id: "us1", mag: 6.3, place: "Offshore", depth: 22, time: Date.UTC(2026, 11, 28, 14, 5), status: "reviewed", type: "earthquake", magType: "mww", url: "https://earthquake.usgs.gov/x" };

test("a quake with USGS's flag set never says that a tsunami warning was issued", () => {
  for (const flag of [true, 1, "true"]) {
    const c = quakeCard({ ...Q, tsunami: flag }, "metric", Z);
    assert.doesNotMatch(JSON.stringify(c), /advisory|issued|tsunami"/i);
    assert.ok(c.body.startsWith(OCEAN_QUAKE_NOTE));
    assert.equal(c.links[0].href, TSUNAMI_GOV);
  }
  for (const flag of [false, 0, undefined]) assert.doesNotMatch(JSON.stringify(quakeCard({ ...Q, tsunami: flag }, "metric", Z)), /tsunami/i, "nothing when the flag is not set");
});

test("quake card: time by the setting, depth in the reader's units, the magnitude type in words", () => {
  const c = quakeCard(Q, "imperial", Z);
  assert.equal(c.title, "M6.3, Offshore");
  assert.equal(c.subtitle, "2026-12-28 14:05Z");
  assert.deepEqual(c.stats.map((s) => `${s.label}=${s.value}`), ["Mag=M6.3", "Depth mi=14", "Status=reviewed"]);
  assert.match(c.body, /Measured as: moment magnitude/);
  assert.equal(magnitudeTypeWords("mfa"), "mfa", "one we have no words for stays as written");
});

test("weather alert: plain title, the end time by the setting", () => {
  const c = alertCard({ event: "Flood Watch", severity: "Severe", area: "Gaston, NC", ends: "2026-12-28T19:00:00-05:00" }, Z);
  assert.equal(c.title, "Flood Watch");
  assert.match(c.body, /^Gaston, NC\nEnds 2026-12-29 00:00Z\n/);
  assert.doesNotMatch(alertCard({ event: "Gale Warning", ends: "null" }, Z).body, /Ends/);
});

test("a fire's UTC date and HHMM number read as one time", () => {
  assert.equal(fireDetectedAt("2026-12-16", 312, Z), "2026-12-16 03:12Z");
  assert.equal(fireDetectedAt("2026-12-16", "2350", { mode: "local", localZone: "America/New_York" }), "2026-12-16 6:50 PM EST");
  assert.equal(fireDetectedAt("2026-12-16", null, Z), "2026-12-16");
});

test("border waits: CBP's English and Spanish clocks become an instant; words it can't read stay", () => {
  const now = Date.UTC(2026, 11, 28, 20, 30); // 2:30 PM CST
  assert.equal(borderUpdateMs("At 2:00 pm CST", now), Date.UTC(2026, 11, 28, 20, 0));
  assert.equal(borderUpdateMs("En 11:00 pm CST", now), Date.UTC(2026, 11, 28, 5, 0), "11 PM has not come yet today: yesterday's");
  assert.equal(borderUpdateMs("At Noon EST", now), Date.UTC(2026, 11, 28, 17, 0));
  assert.equal(borderUpdateMs("At Midnight PST", now), Date.UTC(2026, 11, 28, 8, 0));
  assert.equal(borderUpdatedText("En 2:00 pm CST", now, Z), "updated 20:00Z");
  assert.equal(borderUpdatedText("At some point", now, Z), "updated some point");
  assert.equal(borderUpdatedText("", now), null);
  assert.equal(laneStatusWords("demora"), "delay");
  assert.equal(laneStatusWords("no delay"), "no delay");
});

test("county cancer rates: a withheld rate gives the source's own reason, and Kansas is not called too few cases", () => {
  assert.equal(countyRateText(459.8, "stable"), "459.8 per 100,000 (trend: stable)");
  assert.match(countyRateText(null, null), /fewer than 16/);
  const rows = JSON.parse(readFileSync("datacore/cdc_cancer/county_rates.json", "utf8")).counties as Array<{ fips: string; incidence_rate: number | null; incidence_trend: string | null }>;
  const ks = rows.filter((r) => r.fips.startsWith("20"));
  assert.equal(ks.length, 105);
  for (const r of ks) assert.equal(countyRateText(r.incidence_rate, r.incidence_trend), "not released for this county; the source gives a state rule as the reason");
  for (const r of rows) assert.doesNotMatch(countyRateText(r.incidence_rate, r.incidence_trend), /note|\[/);
});

test("nuclear tests: names in title case, the catalogue's NA is an unnamed test with its year", () => {
  assert.equal(nuclearTestName("TRINITY", "1945-07-16"), "Trinity");
  assert.equal(nuclearTestName("NA", "1962-09-02"), "Unnamed test, 1962");
  assert.equal(nuclearTestName(null, null), "Unnamed test");
});
