import test from "node:test";
import assert from "node:assert/strict";
import { LUNAR_SITES } from "./lunarMissions.ts";
import { bodyCard, GROUND_BODIES, moonSiteCard, SPACE_VIEWS } from "./spaceCards.ts";
import { bodyCardInfo } from "./spaceFrame.ts";

test("every landing site has a whole card: name, date, what happened, how well the place is known, a source", () => {
  for (const s of LUNAR_SITES) {
    const c = moonSiteCard(s.id)!;
    assert.equal(c.title, s.mission);
    assert.match(c.subtitle, /\b(19|20)\d\d\b/, s.id);
    assert.equal(c.stats!.length, 3);
    assert.ok(c.facts!.length >= 2, s.id);
    assert.ok(c.body.startsWith(s.note), s.id);
    assert.match(c.body, /found in pictures|Published by the mission|Reported from radio tracking|Only the area is known/, `${s.id}: certainty`);
    assert.match(c.body, /Our sharpest pictures here show [\d.]+ (ft|m) to a dot/, s.id);
    assert.equal(c.sourceUrl, s.source_url);
    assert.doesNotMatch(JSON.stringify(c), /undefined|NaN|null|no data/, s.id);
  }
  assert.equal(moonSiteCard("nowhere"), null);
});
test("what is not known is said: a day-only date gets no time, a doubtful site says so, a lost one is never 'found'", () => {
  for (const s of LUNAR_SITES) {
    const c = moonSiteCard(s.id)!;
    assert.equal(c.technical!.some((r) => r.label.startsWith("Time")), !s.date_is_day_only, s.id);
    if (s.attribution_certain === false) assert.match(c.body, /likely, not proven/);
    if (s.coord_confidence === "catalogued" || s.coord_confidence === "estimated") assert.doesNotMatch(c.body, /was found in pictures/);
  }
});
test("the date is the published UTC day, whatever the reader's own zone", () => {
  assert.match(moonSiteCard("apollo11")!.subtitle, /Jul 20, 1969/);
});
test("a body's card: its true figures, in plain words", () => {
  const c = bodyCard(bodyCardInfo("moon", Date.UTC(2026, 11, 29))!);
  assert.equal(c.title, "Moon");
  assert.equal(c.subtitle, "Moon · orbits Earth");
  assert.equal(c.stats![0].label, "From Earth");
  assert.match(c.stats![0].value, /^\d{6} (km|mi)$/);
  const sun = bodyCard(bodyCardInfo("sun", 0)!);
  assert.equal(sun.subtitle, "Star");
  assert.ok(!sun.stats!.some((r) => r.value === "—" && r.label !== "Day") && !sun.facts!.some((r) => r.value === "—"));
  for (const id of ["mercury", "venus", "mars", "jupiter", "io", "titan"]) assert.doesNotMatch(JSON.stringify(bodyCard(bodyCardInfo(id, 0)!)), /undefined|NaN/, id);
});
test("three views, and close up only where there is a ground to go to", () => {
  assert.deepEqual(SPACE_VIEWS.map((v) => v.label), ["Fly to", "Inspect", "Orbit", "Rover"]);
  assert.ok(GROUND_BODIES.has("moon") && !GROUND_BODIES.has("jupiter") && !GROUND_BODIES.has("sun"));
});
