// The ship card says only what the ship sends (lib/shipCard.ts). Run: npx tsx --test client/src/lib/shipCard.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ShipFeed, shipBearing, shipCardFace, type ShipRow, type ShipSeed } from "./shipCard.js";
import { setUnits } from "./units.js";

const SEED: ShipSeed = { mmsi: "366999001", name: "GULF VOYAGER", shiptype: 70, lat: 29.6, lon: -94.8 };
const ROW: ShipRow = { mmsi: "366999001", name: "GULF VOYAGER", shiptype: 70, lat: 29.7, lon: -94.7, sog: 11.2, cog: 56, hdg: 54, len: 180, beam: 30, destination: "HOUSTON" };
const stat = (f: { stats: { label: string; value: string }[] }, label: string) => f.stats.find((s) => s.label === label)?.value;

test("a ship opened from the search with no row yet claims nothing", () => {
  const f = shipCardFace(SEED, null);
  assert.equal(stat(f, "Speed kt"), "—");
  assert.equal(stat(f, "Heading"), "—");
  assert.match(f.body, /not known yet/);
  assert.doesNotMatch(f.body, /not broadcast|sends none/, "not knowing is not the ship saying nothing");
});

test("its row from the feed fills the card", () => {
  const f = shipCardFace(SEED, ROW);
  assert.equal(f.title, "GULF VOYAGER", "plain text: no anchor in front");
  assert.equal(f.subtitle, "Cargo · MMSI 366999001 · USA");
  assert.equal(stat(f, "Speed kt"), "11");
  assert.equal(stat(f, "Heading"), "54°");
  assert.match(f.body, /ship sends it: HOUSTON/);
  assert.match(shipCardFace(SEED, { ...ROW, destination: "" }).body, /the ship sends none/);
});

test("class and flag are in the line under the name, so the boxes do not repeat them", () => {
  assert.deepEqual(shipCardFace(SEED, ROW).stats.map((s) => s.label), ["Speed kt", "Heading"]);
});

test("no heading is a dash, never 0°; a course alone is called a course; AIS's own 'not available' codes are no reading", () => {
  assert.deepEqual(shipBearing({ hdg: 0, cog: 90 }), { label: "Heading", deg: 0 }, "due north is a heading");
  assert.deepEqual(shipBearing({ hdg: null, cog: 90 }), { label: "Course", deg: 90 });
  assert.deepEqual(shipBearing({ hdg: 511, cog: 360 }), { label: "Heading", deg: null });
  assert.equal(stat(shipCardFace(SEED, { ...ROW, hdg: null, cog: null }), "Heading"), "—");
  assert.equal(stat(shipCardFace(SEED, { ...ROW, sog: 102.3 }), "Speed kt"), "—");
  assert.equal(stat(shipCardFace(SEED, { ...ROW, sog: 0 }), "Speed kt"), "0");
  assert.equal(stat(shipCardFace(SEED, { ...ROW, hdg: 359.7 }), "Heading"), "0°");
});

test("the size is in the reader's units", () => {
  try {
    setUnits("metric");
    assert.match(shipCardFace(SEED, ROW).body, /180 m long, 30 m wide/);
    setUnits("imperial");
    const b = shipCardFace(SEED, ROW).body;
    assert.match(b, /591 ft long, 98 ft wide/);
    assert.doesNotMatch(b, /\d m\b/);
  } finally { setUnits("imperial"); }
});

test("the open ship follows the feed, and its last row stays when it leaves the view", () => {
  const feed = new ShipFeed();
  feed.take([ROW]);
  assert.equal(feed.row(ROW.mmsi), null, "nobody asked for it yet");
  feed.watch(ROW.mmsi);
  assert.equal(feed.row(ROW.mmsi)?.sog, 11.2);
  feed.take([{ ...ROW, sog: 4 }]);
  assert.equal(feed.row(ROW.mmsi)?.sog, 4);
  feed.take([{ ...ROW, mmsi: "1" }]);
  assert.equal(feed.row(ROW.mmsi)?.sog, 4, "another view: the last report stands");
  feed.watch("1");
  assert.equal(feed.row(ROW.mmsi), null);
  assert.equal(feed.row("1")?.mmsi, "1");
  feed.watch("2");
  assert.equal(feed.row("2"), null, "never another ship's row");
  // the feed may send the number as a number
  feed.take([{ ...ROW, mmsi: 366999001 as unknown as string }]);
  assert.equal(feed.find("366999001")?.sog, 11.2);
});

test("the page: the card is written by this module, from the feed's rows", () => {
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
  assert.match(page, /shipFeedRef\.current\.take\(d\.vessels \|\| \[\]\)/);
  assert.doesNotMatch(page, /kts: null, heading: 0, destination: ""/, "the search made these up");
});
