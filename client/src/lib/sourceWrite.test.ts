// Run: npx tsx --test client/src/lib/sourceWrite.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { noteSourceData, writeSourceData, SOURCE_WRITE_METRIC } from "./sourceWrite.js";
import { getCounter } from "../render/perfMetrics.js";

const source = () => {
  const s = { writes: [] as unknown[], setData(d: unknown) { s.writes.push(d); } };
  return s;
};
const fc = (...ids: string[]) => ({ type: "FeatureCollection", features: ids.map((id) => ({ type: "Feature", geometry: { type: "Point", coordinates: [1, 2] }, properties: { id } })) });

test("a payload equal to the last one is not written; any difference is written at once", () => {
  const s = source();
  const w0 = getCounter(SOURCE_WRITE_METRIC.written), k0 = getCounter(SOURCE_WRITE_METRIC.skipped);
  assert.equal(writeSourceData(s, fc("a", "b")), true, "the first write goes through");
  assert.equal(writeSourceData(s, fc("a", "b")), false, "an equal payload, built again as a new object, is skipped");
  assert.equal(writeSourceData(s, fc("a", "b")), false);
  assert.equal(s.writes.length, 1);
  assert.equal(writeSourceData(s, fc("a", "c")), true, "one property differs");
  assert.equal(writeSourceData(s, fc("a")), true, "one feature fewer");
  assert.equal(writeSourceData(s, fc()), true, "emptied");
  assert.equal(writeSourceData(s, fc()), false, "still empty");
  assert.equal(writeSourceData(s, fc("a", "b")), true, "back to an earlier payload is a change from the current one");
  assert.equal(s.writes.length, 5);
  assert.deepEqual(s.writes[4], fc("a", "b"), "what is written is the payload itself");
  // both outcomes are counted for the performance readout
  assert.equal(getCounter(SOURCE_WRITE_METRIC.written) - w0, 5);
  assert.equal(getCounter(SOURCE_WRITE_METRIC.skipped) - k0, 3);
});

test("the memory belongs to the source object: another source, or the same id added again, starts clean", () => {
  const a = source(), b = source();
  writeSourceData(a, fc("a"));
  assert.equal(writeSourceData(b, fc("a")), true, "a different source has not seen it");
  // a source removed and added again is a new object
  const again = source();
  assert.equal(writeSourceData(again, fc("a")), true);
});

test("noteSourceData: what a source was created with counts as its last payload", () => {
  const s = source();
  noteSourceData(s, fc("a"));
  assert.equal(writeSourceData(s, fc("a")), false, "the first refresh after addSource brought the same data");
  assert.equal(writeSourceData(s, fc("a", "b")), true);
  assert.equal(s.writes.length, 1);
  // a missing source (addSource refused) is ignored, not thrown
  noteSourceData(undefined, fc("a"));
  noteSourceData(null, fc("a"));
});

test("a failed write is not remembered: the next identical payload is tried again", () => {
  let fail = true;
  const s = { n: 0, setData() { if (fail) throw new Error("style mid-swap"); s.n++; } };
  assert.throws(() => writeSourceData(s, fc("a")));
  fail = false;
  assert.equal(writeSourceData(s, fc("a")), true);
  assert.equal(s.n, 1);
});
