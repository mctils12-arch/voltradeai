// client/src/lib/vesselTrail.ts — the ship card's trail draws each transmitter as its own line (2026-12-16).
import { test } from "node:test";
import assert from "node:assert/strict";
import { trailFeatures, otherTransmitterSegments, trackSanityCardNote, mmsiCollisionFlag, TRAIL_OTHER_COLOR, TRAIL_LINE_COLOR } from "./vesselTrail.ts";

test("trailFeatures: the main track and each other transmitter are separate LineStrings, never one joined line", () => {
  const main = [[25.19, 60.21], [25.2, 60.21], [25.21, 60.2]];
  const other = [{ t: 1, la: 54.36, lo: 9.85 }, { t: 2, la: 54.37, lo: 9.86 }];
  const fc = trailFeatures(main, [other]);
  assert.equal(fc.type, "FeatureCollection");
  assert.equal(fc.features.length, 2);
  assert.equal(fc.features[0].properties.other, false);
  assert.deepEqual(fc.features[0].geometry.coordinates, main);
  assert.equal(fc.features[1].properties.other, true);
  assert.deepEqual(fc.features[1].geometry.coordinates, [[9.85, 54.36], [9.86, 54.37]]);
  // no feature mixes the two
  assert.ok(!fc.features[0].geometry.coordinates.some((c) => c[0] < 15));
});

test("trailFeatures: no others = the one main line; a 1-point segment draws nothing", () => {
  assert.equal(trailFeatures([[1, 1], [2, 2]]).features.length, 1);
  assert.equal(trailFeatures([[1, 1]], [[{ la: 1, lo: 1 }]]).features.length, 0);
});

test("otherTransmitterSegments: reads the response, time-sorts, drops bad fixes and short segments", () => {
  const segs = otherTransmitterSegments({ other_transmitters: [
    { points: [{ t: 3, la: 1, lo: 1 }, { t: 1, la: 2, lo: 2 }, { t: 2, la: Number.NaN, lo: 2 }] },
    { points: [{ t: 1, la: 1, lo: 1 }] },
  ] });
  assert.equal(segs.length, 1);
  assert.deepEqual(segs[0].map((p) => p.t), [1, 3]);
  assert.deepEqual(otherTransmitterSegments(null), []);
  assert.deepEqual(otherTransmitterSegments({}), []);
});

test("trackSanityCardNote: the server's note, plus which line is the other transmitter", () => {
  assert.equal(trackSanityCardNote({}), null);
  assert.equal(trackSanityCardNote({ sanity: { note: "1 position dropped." } }), "1 position dropped.");
  assert.match(trackSanityCardNote({ sanity: { note: "Two transmitters report this MMSI.", mmsi_collision: true } }) || "", /orange line/);
});

test("TRAIL_LINE_COLOR colours the other transmitter orange", () => {
  assert.equal(TRAIL_LINE_COLOR[2], TRAIL_OTHER_COLOR);
});

test("mmsiCollisionFlag: the compact card's flag only when the server found another transmitter", () => {
  assert.match(mmsiCollisionFlag({ sanity: { mmsi_collision: true } }) || "", /Two transmitters report this MMSI/);
  assert.equal(mmsiCollisionFlag({ sanity: { mmsi_collision: false } }), null);
  assert.equal(mmsiCollisionFlag(null), null);
});
