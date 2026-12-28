import { test } from "node:test";
import assert from "node:assert/strict";
import { GRAPH_TRAIL_MAX, asGraph, nameLast, previousStop, stepBack, stepTo, type GraphStop } from "./graphTrail";

const stld: GraphStop = { entity: "company:STLD", label: "Steel Dynamics" };
const plant: GraphStop = { entity: "facility:7", label: "Sinton Mill" };

test("a step can be taken back, by the name it came from", () => {
  let t = stepTo([], { entity: "STLD", label: "STLD" });
  t = nameLast(t, stld); // the answer names what the ticker found
  assert.deepEqual(t, [stld]);
  assert.equal(previousStop(t), null, "nothing to go back to on the first name");
  t = stepTo(t, plant);
  assert.equal(previousStop(t)?.label, "Steel Dynamics");
  assert.deepEqual(stepBack(t), [stld]);
});

test("opening the open name again is not a step", () => {
  assert.deepEqual(stepTo([stld, plant], plant), [stld, plant]);
  const typed = stepTo([stld], { entity: "STLD", label: "STLD" });
  assert.deepEqual(nameLast(typed, stld), [stld], "typed again, it is still the same name");
});

test("a long walk keeps its newest steps", () => {
  let t: GraphStop[] = [];
  for (let i = 0; i < GRAPH_TRAIL_MAX + 5; i++) t = stepTo(t, { entity: `e${i}`, label: `n${i}` });
  assert.equal(t.length, GRAPH_TRAIL_MAX);
  assert.equal(t[t.length - 1].entity, `e${GRAPH_TRAIL_MAX + 4}`);
});

test("what was kept for the tab is checked before it is used", () => {
  assert.deepEqual(asGraph({ trail: [stld, { entity: 5 }, null], hops: 2 }), { trail: [stld], hops: 2 });
  assert.deepEqual(asGraph({ trail: [stld], hops: 9 }), { trail: [stld], hops: 1 });
  for (const v of [null, "x", {}, { trail: [] }, { trail: [{}] }]) assert.equal(asGraph(v), null);
});
