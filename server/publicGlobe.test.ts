// The front page's Earth is open to everybody, so it carries a thinned picture and no identity.
// Run: npx tsx --test server/publicGlobe.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildPublicGlobe, thin, AIR_SAMPLE, SEA_SAMPLE } from "./publicGlobe";
import type { SnapRow } from "./globalSnapshot";

const plane = (i: number, gnd = false): SnapRow => ({ hex: `abc${i}`, lat: 10.12345, lon: -20.98765, altFt: 30000, gsKt: 400, trk: 91.4, callsign: "UAL1",
  type: "B738", cat: "A3", gnd, reg: "N12345", src: "x", via: "y", seenAt: 1 });
const ship = (i: number) => ({ mmsi: String(i), name: "SECRET NAME", lat: 60.1234, lon: 25.9876, sog: 10, cog: 180.2, shiptype: 70, destination: "HELSINKI" });

test("capped, rounded, and without tail numbers, flights, names or ids", () => {
  const g = buildPublicGlobe(Array.from({ length: 9000 }, (_, i) => plane(i, i % 3 === 0)), Array.from({ length: 5000 }, (_, i) => ship(i)), [{ lat: 1, lon: 2, category: "port" }], 5);
  assert.equal(g.aircraft.length, AIR_SAMPLE);
  assert.equal(g.vessels.length, SEA_SAMPLE);
  assert.deepEqual(g.aircraft[0], { lat: 10.1, lon: -21, heading: 91, type: "B738", category: "A3" });
  assert.deepEqual(g.vessels[0], { lat: 60.1, lon: 26, cog: 180, shiptype: 70 });
  for (const s of ["abc", "UAL1", "N12345", "SECRET", "HELSINKI", "mmsi"]) assert.ok(!JSON.stringify(g).includes(s), s);
});

test("the sample is spread over the list", () => {
  assert.deepEqual(thin([1, 2, 3], 5), [1, 2, 3]);
  assert.deepEqual(thin([0, 1, 2, 3, 4, 5, 6, 7], 4), [0, 2, 4, 6]);
});
