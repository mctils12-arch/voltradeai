// shared/geodesic.ts — the one great-circle module (curved long lines, 2026-12-16).
// Lives under server/ because the gated suite collects server/*.test.ts.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  densifyLineString, densifyGeometry, densifyFeatureCollection, gcDistanceKm, interpolateGC, normLon, unwrapLons,
  type Position,
} from "../shared/geodesic";
import * as fpg from "../shared/flightPlanGeometry";

const JFK: Position = [-73.7781, 40.6413];
const LHR: Position = [-0.4543, 51.47];

/** every input vertex appears in the output, exactly and in order */
function assertKeepsInput(input: Position[], parts: Position[][]) {
  const flat = parts.flat();
  let j = 0;
  for (const p of flat) if (j < input.length && p[0] === input[j][0] && p[1] === input[j][1]) j++;
  assert.equal(j, input.length, "every input vertex kept exactly, in order");
}

test("JFK–LHR curves north along the great circle (passes ~52°N+, not the ~46°N rhumb line)", () => {
  const r = densifyLineString([JFK, LHR], { maxSegKm: 50 });
  assert.equal(r.parts.length, 1);
  const line = r.parts[0];
  assert.ok(line.length > 100, `densified to ${line.length} vertices`);
  const maxLat = Math.max(...line.map((p) => p[1]));
  assert.ok(maxLat > 52 && maxLat < 55, `max latitude ${maxLat}`);
  // the path's middle vertex sits at the known great-circle midpoint (~52.2°N, ~41.3°W)
  const mid = interpolateGC({ lon: JFK[0], lat: JFK[1] }, { lon: LHR[0], lat: LHR[1] }, 0.5);
  assert.ok(Math.abs(mid.lat - 52.217) < 0.01 && Math.abs(mid.lon - -41.303) < 0.01, JSON.stringify(mid));
  // every piece is ≤ maxSegKm, every vertex is on the circle (distances add up to the GC length)
  let sum = 0;
  for (let i = 1; i < line.length; i++) {
    const d = gcDistanceKm(line[i - 1], line[i]);
    assert.ok(d <= 50 + 1e-6, `piece ${i} is ${d} km`);
    sum += d;
  }
  assert.ok(Math.abs(sum - gcDistanceKm(JFK, LHR)) < 0.01, `sum ${sum}`);
  assertKeepsInput([JFK, LHR], r.parts);
});

test("surveyed dense lines are returned unchanged (no segment longer than the threshold)", () => {
  const dense: Position[] = [[10, 54], [10.2, 54.1], [10.5, 54.15], [10.9, 54.3], [11.4, 54.31]];
  const r = densifyLineString(dense, { maxSegKm: 100 });
  assert.deepEqual(r.parts, [dense]);
  assert.equal(r.added, 0);
  const fc = { type: "FeatureCollection", features: [{ type: "Feature", properties: { id: 1 }, geometry: { type: "LineString", coordinates: dense } }] };
  const out = densifyFeatureCollection(fc, { maxSegKm: 100 });
  assert.deepEqual(out.doc, fc);
  assert.equal(out.stats.inputVertices, out.stats.outputVertices);
});

test("only the sparse gap is densified; charted vertices stay exactly where they were", () => {
  const line: Position[] = [[-5.0, 50.0], [-5.05, 50.02], [-5.1, 50.05], [-40, 55], [-52.7, 47.5], [-52.71, 47.51]];
  const r = densifyLineString(line, { maxSegKm: 100 });
  assertKeepsInput(line, r.parts);
  assert.equal(r.densifiedSegments, 2);
  // the first three (short, surveyed) vertices are the first three output vertices
  assert.deepEqual(r.parts[0].slice(0, 3), line.slice(0, 3));
  assert.deepEqual(r.parts[0].slice(-2), line.slice(-2));
});

test("antimeridian, source already continuous (lon > 180): stays ONE continuous LineString", () => {
  const line: Position[] = [[170, 10], [190, 20]];
  const g = densifyGeometry({ type: "LineString", coordinates: line }, { maxSegKm: 100 });
  assert.equal(g.type, "LineString");
  const c = g.coordinates as Position[];
  for (let i = 1; i < c.length; i++) assert.ok(Math.abs(c[i][0] - c[i - 1][0]) < 180);
  assert.deepEqual(c[0], line[0]);
  assert.deepEqual(c[c.length - 1], line[1]);
  assert.ok(c.length > 10);
});

test("antimeridian, source wrapped (179 → -179): split at ±180 into a MultiLineString, every lon in range", () => {
  const line: Position[] = [[170, 10], [-170, 20]];
  const g = densifyGeometry({ type: "LineString", coordinates: line }, { maxSegKm: 100 });
  assert.equal(g.type, "MultiLineString");
  const parts = g.coordinates as Position[][];
  assert.equal(parts.length, 2);
  const endA = parts[0][parts[0].length - 1], startB = parts[1][0];
  assert.equal(endA[0], 180);
  assert.equal(startB[0], -180);
  assert.equal(endA[1], startB[1]);
  // the crossing latitude is on the great circle (the circle's lon-180 point)
  assert.ok(endA[1] > 10 && endA[1] < 20);
  for (const p of parts.flat()) assert.ok(p[0] >= -180 && p[0] <= 180, `lon ${p[0]}`);
  for (const part of parts) for (let i = 1; i < part.length; i++) assert.ok(Math.abs(part[i][0] - part[i - 1][0]) < 180);
  assertKeepsInput(line, parts);
  // a short wrapped hop (no densification) still splits exactly once
  const short = densifyLineString([[179.9, 0], [-179.9, 0.1]], { maxSegKm: 100 });
  assert.equal(short.parts.length, 2);
  assert.equal(short.antimeridianSplits, 1);
  assert.ok(Math.abs(short.parts[0][1][1] - 0.05) < 1e-9);
});

test("pole-adjacent: a high-latitude great circle runs over the polar cap, finite and continuous", () => {
  const r = densifyLineString([[0, 80], [170, 80]], { maxSegKm: 100 });
  assert.equal(r.parts.length, 1);
  const c = r.parts[0];
  const maxLat = Math.max(...c.map((p) => p[1]));
  assert.ok(maxLat > 88.5 && maxLat <= 90, `max lat ${maxLat}`);
  for (const p of c) assert.ok(Number.isFinite(p[0]) && Number.isFinite(p[1]) && Math.abs(p[1]) <= 90);
  for (let i = 1; i < c.length; i++) assert.ok(Math.abs(c[i][0] - c[i - 1][0]) <= 180);
  // a segment THROUGH the pole (lon 0 → lon 180 at 80°N)
  const thru = densifyLineString([[0, 80], [180, 80]], { maxSegKm: 100 });
  for (const p of thru.parts.flat()) assert.ok(Number.isFinite(p[0]) && Number.isFinite(p[1]));
  assert.ok(Math.max(...thru.parts.flat().map((p) => p[1])) > 89);
});

test("antipodal pairs are left straight and counted, never guessed", () => {
  const r = densifyLineString([[0, 0], [180, 0]], { maxSegKm: 100 });
  assert.equal(r.antipodalSkipped, 1);
  assert.equal(r.added, 0);
});

test("budgets: per-segment cap grows spacing; the collection cap stops insertion and says so", () => {
  const r = densifyLineString([[0, 0], [90, 0]], { maxSegKm: 1, maxPerSegment: 10 });
  assert.equal(r.added, 10);
  const fc = {
    type: "FeatureCollection", meta: "kept",
    features: [
      { type: "Feature", properties: { a: 1 }, geometry: { type: "LineString", coordinates: [[0, 0], [40, 0]] } },
      { type: "Feature", properties: { b: 2 }, geometry: { type: "LineString", coordinates: [[0, 10], [40, 10]] } },
      { type: "Feature", properties: { c: 3 }, geometry: { type: "Point", coordinates: [1, 1] } },
    ],
  };
  const out = densifyFeatureCollection(fc, { maxSegKm: 100, maxAddedVertices: 50 });
  assert.equal(out.stats.capped, true);
  assert.equal(out.stats.outputVertices - out.stats.inputVertices, 50);
  assert.equal(out.doc.meta, "kept");
  assert.deepEqual(out.doc.features[2], fc.features[2]);
  assert.deepEqual(out.doc.features[1].properties, { b: 2 });
  // input untouched
  assert.deepEqual(fc.features[0].geometry.coordinates, [[0, 0], [40, 0]]);
});

test("z values on both ends interpolate; invalid positions are dropped", () => {
  const r = densifyLineString([[0, 0, 0], [NaN, 1], [10, 0, 100]], { maxSegKm: 500 });
  const c = r.parts[0];
  assert.equal(c.length, 4);
  assert.ok(Math.abs(c[1][2] - 100 / 3) < 1e-9);
});

test("flight-plan geometry re-exports the same primitives (one definition)", () => {
  assert.equal(fpg.normLon, normLon);
  assert.equal(fpg.interpolateGC, interpolateGC);
  assert.equal(fpg.unwrapLons, unwrapLons);
  assert.equal(normLon(190), -170);
});
