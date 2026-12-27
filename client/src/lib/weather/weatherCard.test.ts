// The words on the map, the row and the tap card. Run: npx tsx --test client/src/lib/weather/weatherCard.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { fromWords, tempLabel, weatherCard, weatherNote, windLabel, withSky } from "./weatherCard.ts";

const step = { runMs: Date.UTC(2026, 11, 27, 12), fhour: 9, validMs: Date.UTC(2026, 11, 27, 21) };
const clock = { mode: "local" as const, localZone: "America/New_York" };
const point = { lon: -80.84, lat: 35.23, windMs: 5.2, windFrom: 225.3, tempC: 2.2 };

test("a tap gives the value, units, direction, height and hour", () => {
  const c = weatherCard(point, step, "imperial", clock)!;
  assert.equal(c.title, "Wind from the southwest at 10 kt, 36°F");
  assert.match(c.subtitle, /^NOAA forecast for 4:00 PM/);
  const facts = Object.fromEntries(c.facts.map((f) => [f.label, f.value]));
  assert.equal(facts["Wind speed"], "10 kt (11.6 mph)");
  assert.equal(facts["Wind comes from"], "the southwest, 225° true");
  assert.equal(facts["Wind height"], "33 ft above the ground");
  assert.equal(facts["Temperature height"], "7 ft above the ground");
  assert.match(facts["Model run"], /^7:00 AM/);
  assert.equal(facts["Place"], "35.23°N 80.84°W");
  assert.match(c.body, /forecast.*not a reading/);
  assert.equal(c.stats.length, 3);
  assert.equal(c.peek, c.subtitle, "the folded bar on a phone adds the hour to the title");
});

test("metric keeps knots for wind and switches the rest", () => {
  const c = weatherCard(point, step, "metric", clock)!;
  assert.equal(c.title, "Wind from the southwest at 10 kt, 2°C");
  assert.equal(c.facts[0].value, "10 kt (5.2 m/s)");
});

test("only one layer on, calm air, and nothing at all", () => {
  assert.equal(weatherCard({ ...point, tempC: null }, step, "imperial", clock)!.title, "Wind from the southwest at 10 kt");
  assert.equal(weatherCard({ ...point, windMs: null, windFrom: null }, step, "imperial", clock)!.title, "Air temperature 36°F");
  const calm = weatherCard({ ...point, windMs: 0.4 }, step, "imperial", clock)!;
  assert.equal(calm.title, "Calm wind, 36°F");
  assert.ok(!JSON.stringify(calm).includes("southwest"), "no direction is claimed for calm air");
  assert.equal(weatherCard({ ...point, windMs: null, windFrom: null, tempC: null }, step, "imperial"), null);
});

test("labels and the row's note", () => {
  assert.equal(windLabel(10), "19 kt");
  assert.equal(tempLabel(-17.8, "imperial"), "0°F");
  assert.equal(tempLabel(-0.2, "metric"), "0°C");
  assert.equal(fromWords(359), "north");
  assert.equal(fromWords(180), "south");
  assert.match(weatherNote("wind", step, "imperial", clock), /^NOAA forecast for 4:00 PM E[SD]T, 33 ft above the ground$/);
});

test("3D clouds on too: one card for the tap, with the sky and the wind on it", () => {
  const w = weatherCard(point, step, "imperial", clock)!;
  const sky = (over: object) => ({
    kind: "weather" as const, title: "Cloud, 3,000 to 9,000 ft", subtitle: "Seen from space at 3:50 PM", peek: "Base estimated", body: "Clouds come from satellites.", sourceTag: "NOAA", sourceUrl: "https://x",
    stats: [{ label: "BASE", value: "3,000 ft" }], facts: [{ label: "Cloud base", value: "3,000 ft" }, { label: "Place", value: "there" }], ...over,
  });
  const both = withSky(w, sky({})), labels = both.facts.map((f) => f.label);
  assert.equal(both.title, "Cloud, 3,000 to 9,000 ft");
  assert.ok(labels.includes("Cloud base") && labels.includes("Wind comes from") && labels.includes("Air temperature") && labels.includes("Wind and temperature for"));
  assert.equal(labels.filter((l) => l === "Place").length, 1);
  assert.match(both.body, /satellites\.\nWind from the southwest at 10 kt, 36°F: a forecast from NOAA/);
  // a clear sky: the wind leads, and the sky has a line of its own
  const clear = withSky(w, sky({ title: "Little or no cloud here", stats: [], facts: [{ label: "Place", value: "there" }] }));
  assert.equal(clear.title, w.title);
  assert.equal(clear.facts.find((f) => f.label === "Clouds")!.value, "little or none. Seen from space at 3:50 PM");
  assert.equal(clear.facts.at(-1)!.label, "Place");
  // rain with no cloud seen above it is still the sky's card
  assert.equal(withSky(w, sky({ title: "Rain", stats: [], facts: [{ label: "Rain radar", value: "rain" }] })).title, "Rain");
});
