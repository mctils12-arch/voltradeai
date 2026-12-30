// Run: npx tsx --test client/src/lib/swipeAway.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { swipeGone, swipeWay } from "./swipeAway.ts";
import { LAYERS_PCT, layersRest } from "./cardSheet.ts";

test("only a finger that sets off to the right pushes the sheet; up, down, left and a slant are the list's", () => {
  assert.equal(swipeWay(5, 3), null);
  assert.equal(swipeWay(14, 3), "right");
  for (const [x, y] of [[-20, 0], [3, 20], [-2, -20], [14, 11]]) assert.equal(swipeWay(x, y), "other");
});

test("a third of the way or a flick and it is gone; less and it is back", () => {
  assert.equal(swipeGone(130, 360, 0), true);
  assert.equal(swipeGone(60, 360, 0.9), true);
  assert.equal(swipeGone(60, 360, 0.1), false);
  assert.equal(swipeGone(10, 360, 3), false, "a twitch is not a flick");
});

test("the layers sheet stops at the whole screen, at half, or away; a flick goes one stop", () => {
  const half = { at: "part", pct: LAYERS_PCT };
  assert.deepEqual(layersRest(90), { at: "page" });
  assert.deepEqual([layersRest(60), layersRest(40)], [half, half]);
  assert.deepEqual(layersRest(20), { at: "bar" });
  assert.deepEqual(layersRest(60, 300), { at: "page" });
  assert.deepEqual(layersRest(85, -300, 100), half);
  assert.deepEqual(layersRest(50, -300), { at: "bar" });
});

test("the layers sheet: a flick goes one stop on from where it was taken, a slow pull to the nearest stop", () => {
  assert.deepEqual(layersRest(55, -280, 100), { at: "part", pct: LAYERS_PCT }, "quickly down from the whole screen: the half");
  assert.deepEqual(layersRest(20, -280, 100), { at: "bar" }, "all the way down: away");
  assert.deepEqual(layersRest(48, -280, 56), { at: "bar" }, "quickly down from the half: away");
  assert.deepEqual(layersRest(62, 280, 56), { at: "page" });
  assert.deepEqual(layersRest(50, 0, 56), { at: "part", pct: LAYERS_PCT }, "a small slow pull springs back");
  assert.deepEqual(layersRest(90, 0, 100), { at: "page" });
});
