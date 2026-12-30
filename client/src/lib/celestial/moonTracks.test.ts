import test from "node:test";
import assert from "node:assert/strict";
import { fillIn, moonDistM, namePlaces, partLengthM, readTracks, screenGap, setMoonTracks, trackName, trackSpan, loadMoonTracks, moonTracks } from "./moonTracks.ts";
import { thinOut, trackQuads } from "./moonTrackLines.ts";
import { moonTrackCard, surfaceSiteCard } from "./spaceCards.ts";
import { LUNAR_SITES } from "./lunarMissions.ts";

// a made-up route for these checks only: out 0.01 degrees north and back in two parts with a gap
const file = { tracks: [{ id: "apollo15-out2", site: "apollo15", mission: "Apollo 15", outing: 2, by: "rover" as const, date: "1971-08-01", basis: "navigation" as const, gaps: "One stretch is not mapped.", source: "Test", sourceUrl: "https://example.org/",
  parts: [[3633900, 26132200, 0, 10000], [3643900, 26142200, 0, -5000, 0, -5000]] }] };

test("a route reads back in degrees, and its length is that of the mapped line alone", () => {
  const [t] = readTracks(file);
  assert.deepEqual(Array.from(t.parts[0]).map((v) => +v.toFixed(6)), [3.6339, 26.1322, 3.6339, 26.1422]);
  assert.ok(Math.abs(moonDistM(0, 0, 0, 1) - 30_323) < 2);
  assert.ok(Math.abs(t.lengthM - 2 * partLengthM(t.parts[0])) < 1e-3, "the gap between two parts is not counted");
  assert.ok(Math.abs(trackSpan(t).reachM - Math.hypot(151.6, 151.6 * Math.cos((26.137 * Math.PI) / 180))) < 1);
});

test("the line follows the ground between its corners, and thins out from afar with its ends kept", () => {
  const p = readTracks(file)[0].parts[0], near = fillIn(p, 15);
  assert.equal(near.length / 2, Math.ceil(partLengthM(p) / 15) + 1);
  const far = thinOut(near, 110);
  assert.ok(far.length < near.length / 4);
  assert.deepEqual(far.slice(0, 2), near.slice(0, 2)); assert.deepEqual(far.slice(-2), near.slice(-2));
  const q = trackQuads([near], { x: 0, y: 0, z: 0 }, () => 100);
  assert.equal(q.length, (near.length / 2 - 1) * 32);
  assert.ok(Math.abs(Math.hypot(q[0], q[1], q[2]) - 1_737_500.25) < 0.3, "it lies on the ground it was given");
});

test("a tap finds the nearest line and never the gap between two parts", () => {
  assert.equal(screenGap(5, 3, [0, 0, 10, 0]), 3);
  assert.equal(screenGap(20, 0, [0, 0, 10, 0, NaN, NaN, 30, 0, 40, 0]), 10);
  assert.equal(screenGap(0, 0, [NaN, NaN]), Infinity);
});

test("its name stands along the line, and its card says how the line is known", () => {
  const [t] = readTracks(file);
  assert.equal(namePlaces(t, 3).length, 3);
  assert.equal(trackName(t), "Drive 2");
  assert.equal(surfaceSiteCard("apollo15-out2"), null, "no card before the routes are here");
  setMoonTracks([t]);
  const c = moonTrackCard("apollo15-out2")!;
  assert.equal(c.title, "Apollo 15 · Drive 2");
  assert.equal(c.subtitle, "Driven Aug 1, 1971");
  assert.match(c.body!, /navigation/); assert.match(c.body!, /One stretch is not mapped/);
  assert.ok(c.stats.some((s) => s.label === "This line"));
  assert.ok(!LUNAR_SITES.some((s) => s.id === t.id));
  setMoonTracks([]);
});

test("the routes are asked for once, and again only a minute after a failure", async () => {
  let asked = 0;
  const bad = () => { asked++; return Promise.reject(new Error("503")); }, warn = console.warn;
  console.warn = () => {};
  loadMoonTracks(() => {}, bad); loadMoonTracks(() => {}, bad);
  await new Promise((r) => setTimeout(r, 5));
  loadMoonTracks(() => {}, bad);
  console.warn = warn;
  assert.equal(asked, 1);
  assert.equal(moonTracks().length, 0);
});
