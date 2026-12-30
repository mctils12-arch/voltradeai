import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { placePickMenu, type Rect } from "./pickMenuPlace.ts";

const size = { w: 260, h: 134 };
const room: Rect = { left: 8, top: 64, right: 1272, bottom: 513 };
const hits = (p: { left: number; top: number }, r: Rect) => p.left < r.right && p.left + size.w > r.left && p.top < r.bottom && p.top + size.h > r.top;

test("with nothing in the way the list opens under the finger", () => {
  assert.deepEqual(placePickMenu({ x: 600, y: 200 }, size, room, []), { left: 470, top: 218 });
  assert.deepEqual(placePickMenu({ x: 600, y: 480 }, size, room, []), { left: 470, top: 328 }, "above it near the bottom");
});

test("the open legend on a short window no longer lies on the list", () => {
  const legend: Rect = { left: 18, top: 250, right: 290, bottom: 520 };
  for (const at of [{ x: 330, y: 240 }, { x: 300, y: 300 }, { x: 310, y: 430 }, { x: 150, y: 235 }]) {
    assert.ok(!hits(placePickMenu(at, size, room, [legend]), legend), `${at.x},${at.y}`);
  }
});

test("it always stays in the part of the map that shows, whatever stands there", () => {
  const all: Rect = { left: 0, top: 0, right: 1280, bottom: 585 };
  for (const at of [{ x: 2, y: 66 }, { x: 1278, y: 511 }, { x: 640, y: 300 }]) {
    const p = placePickMenu(at, size, room, [all]);
    assert.ok(p.left >= room.left && p.left + size.w <= room.right && p.top >= room.top && p.top + size.h <= room.bottom);
  }
  const phone = placePickMenu({ x: 200, y: 400 }, { w: 260, h: 400 }, { left: 8, top: 64, right: 382, bottom: 464 }, []);
  assert.deepEqual(phone, { left: 70, top: 64 });
});

test("the picker asks for the place, and draws the list over the panels where none is free", () => {
  assert.match(readFileSync(new URL("../hooks/useTapPick.tsx", import.meta.url), "utf8"), /placePickMenu\(menu, \{ w: W, h: H \}/);
  assert.match(readFileSync(new URL("../mapClear.css", import.meta.url), "utf8"), /\.vt-tap-pick:has\(\.vt-pick-menu\) \{ z-index: 30; \}/);
});
