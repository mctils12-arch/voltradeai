// npx tsx --test client/src/lib/celestial/marsMissions.test.ts
import assert from "node:assert/strict";
import test from "node:test";
import { LUNAR_SITES } from "./lunarMissions.ts";
import { COUNTRY_COLOR, KIND_LABEL, drawSiteGlyph } from "./lunarSymbols.ts";
import { MARS_SITES, marsSite } from "./marsMissions.ts";
import { marsSiteCard, surfaceSiteCard } from "./spaceCards.ts";

test("every mission has a place on Mars, a source, and an id no other landing site uses", () => {
  const ids = [...LUNAR_SITES, ...MARS_SITES].map((s) => s.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const s of MARS_SITES) {
    assert.ok(Math.abs(s.lat) <= 90 && s.lon > -180 && s.lon <= 180, s.id);
    assert.match(s.source_url, /^https:\/\//);
    assert.ok(!Number.isNaN(Date.parse(s.date_utc)) && s.region && s.status && s.note, s.id);
    assert.ok(COUNTRY_COLOR[s.country] && KIND_LABEL[s.kind], `${s.id}: a colour and a word for it`);
    assert.equal(s.coord_confidence === "estimated", s.about_km !== undefined, `${s.id}: how far off an area may be is said, and only there`);
  }
});

test("nobody's guess passes for a place: what was never found is drawn so and the card says it", () => {
  const lost = MARS_SITES.filter((s) => s.coord_confidence === "estimated").map((s) => s.id);
  assert.deepEqual(lost.sort(), ["mars2", "mars3", "mars6", "mpl"]);
  for (const id of lost) assert.match(marsSiteCard(id)!.body!, /Only the area is known, give or take .+ It has never been found/);
});

test("a rover that still drives says the day its place is from", () => {
  for (const s of MARS_SITES.filter((x) => x.active)) {
    assert.ok(s.asOf, s.id);
    const c = marsSiteCard(s.id)!;
    assert.match(c.body!, /last reported it, on Dec \d+, 2026, its Martian day [\d,]+\. It may have driven on since/);
    assert.equal(c.stats![2].value, "Working");
  }
  assert.ok(!marsSite("spirit")!.asOf);
});

test("the cards read in plain words, name the estimate behind the heights, and both bodies answer by one name", () => {
  for (const s of MARS_SITES) {
    const c = surfaceSiteCard(s.id)!, all = JSON.stringify([c.title, c.subtitle, c.body, c.facts, c.peek]);
    assert.ok(!/[\u2013\u2014]|undefined|NaN/.test(all), all);
    assert.ok(c.technical!.some((t) => /estimate/.test(t.value)));
  }
  assert.equal(surfaceSiteCard("apollo11")!.title, "Apollo 11");
  assert.equal(surfaceSiteCard("nowhere"), null);
});

test("the helicopter has a symbol of its own", () => {
  const seen: string[] = [], rec = new Proxy({}, { get: (_t, k) => (...a: unknown[]) => { if (k === "lineTo" || k === "moveTo") seen.push(`${String(k)}${a.map((x) => Math.round(Number(x)))}`); }, set: () => true });
  const shape = (kind: "helicopter" | "rover"): string => { seen.length = 0; drawSiteGlyph(rec as never, 0, 0, { kind, outcome: "landed", country: "USA" }); return seen.join(" "); };
  const h = shape("helicopter");
  assert.ok(h.length > 40 && h !== shape("rover"));
});
