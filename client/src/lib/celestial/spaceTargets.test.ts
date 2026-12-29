import test from "node:test";
import assert from "node:assert/strict";
import { boxesMeet, placeName, spotAt, type NamedSpot } from "./spaceTargets.ts";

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

test("a name takes the first clear side of its symbol, keeps the side it had, and stays away where there is no room", () => {
  const s = { x: 100, y: 100 }, box = (x: number, y: number, w = 60, h = 16) => ({ x, y, w, h });
  assert.equal(placeName(s, 11, 50, [])!.side, "right");
  assert.equal(placeName(s, 11, 50, [box(112, 92)])!.side, "left");
  assert.equal(placeName(s, 11, 50, [], "below")!.side, "below", "it does not hop back while the view turns");
  assert.equal(placeName(s, 11, 50, [box(112, 92), box(30, 92), box(70, 110)])!.side, "above");
  assert.equal(placeName(s, 11, 50, [box(0, 0, 300, 300)]), null);
  for (const side of ["right", "left", "above", "below"] as const) {
    const b = placeName(s, 11, 50, [], side)!.box;
    assert.ok(!boxesMeet(b, { x: 92, y: 92, w: 16, h: 16 }), `${side} is clear of its own symbol`);
  }
});

test("a name the edge of the screen would cut goes to a side where it is whole, and is cut only where no other side is clear", () => {
  const phone = { w: 360, h: 780 }, at = (x: number, y: number) => ({ x, y });
  assert.equal(placeName(at(340, 300), 11, 60, [], undefined, phone)!.side, "left");
  assert.equal(placeName(at(340, 300), 11, 60, [], "right", phone)!.side, "left", "the side it had doesn't hold it at the edge");
  assert.equal(placeName(at(20, 300), 11, 60, [{ x: 32, y: 292, w: 60, h: 16 }], undefined, phone)!.side, "left", "nowhere whole: the first clear side");
  assert.equal(placeName(at(180, 300), 11, 60, [], undefined, phone)!.side, "right");
});
