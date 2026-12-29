import test from "node:test";
import assert from "node:assert/strict";
import { spotAt, type NamedSpot } from "./spaceTargets.ts";

const a: NamedSpot = { id: "a", x: 100, y: 100, r: 11, label: { x: 112, y: 92, w: 60, h: 15 } };
const b: NamedSpot = { id: "b", x: 150, y: 104, r: 11 };            // its symbol stands on a's name
const c: NamedSpot = { id: "c", x: 106, y: 100, r: 11 };

test("a symbol and its name are one target", () => {
  assert.equal(spotAt([a], 100, 100)?.id, "a");
  assert.equal(spotAt([a], 170, 104)?.id, "a", "the end of the word");
  assert.equal(spotAt([a], 100, 130), null);
  assert.equal(spotAt([], 1, 1), null);
});
test("the nearest is meant, not the first in the list", () => {
  assert.equal(spotAt([a, c], 107, 100)?.id, "c");
  assert.equal(spotAt([c, a], 99, 100)?.id, "a");
  assert.equal(spotAt([a, b], 150, 104)?.id, "b", "dead on a symbol wins over the word behind it");
  assert.equal(spotAt([a, b], 143, 98)?.id, "a", "on the word, near another symbol: the word");
});
test("a finger may miss a word by its own half width, a mouse may not", () => {
  assert.equal(spotAt([a], 140, 117)?.id, undefined);
  assert.equal(spotAt([a], 140, 117, true)?.id, "a");
  assert.equal(spotAt([a], 140, 125, true), null);
});
