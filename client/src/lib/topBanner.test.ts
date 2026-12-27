// Run: npx tsx --test client/src/lib/topBanner.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { BANNER_CLOSED, BANNER_INTRO_MS, BANNER_KEEP_PX, BANNER_LINGER_MS, BANNER_STILL_ATTR, bannerNext, isMapInFront, isRealMove, type BannerEvent, type BannerState } from "./topBanner.ts";

const run = (evs: Array<[number, BannerEvent]>, s: BannerState = BANNER_CLOSED) => evs.reduce((st, [t, e]) => bannerNext(st, e, t), s);
const mouse = (y: number, inBar = false): BannerEvent => ({ kind: "mouse", y, barHeight: 56, inBar });
const tick = (held = false): BannerEvent => ({ kind: "tick", held });

test("only the live map hides the bar: a data view over it and every other page keep theirs", () => {
  for (const h of ["", "#/", "#/data", "#/data/"]) assert.equal(isMapInFront("data", h), true, h);
  for (const h of ["#/data/filings", "#/data/earnings"]) assert.equal(isMapInFront("data", h), false, h);
  assert.equal(isMapInFront("bot", "#/data"), false);
});

test("mouse: the top edge opens it; leaving closes it after a moment; coming back in time keeps it", () => {
  assert.equal(run([[0, mouse(200)]]).open, false);
  const open = run([[0, mouse(2)]]);
  assert.deepEqual(open, { open: true, closeAt: null });
  assert.equal(run([[10, mouse(56 + BANNER_KEEP_PX)]], open).closeAt, null, "a hand that strays a little keeps it");
  const leaving = run([[10, mouse(300)]], open);
  assert.equal(leaving.closeAt, 10 + BANNER_LINGER_MS);
  assert.equal(run([[100, mouse(400)]], leaving).closeAt, 10 + BANNER_LINGER_MS, "moving on does not put it off");
  assert.equal(run([[100, mouse(30, true)]], leaving).closeAt, null);
  assert.equal(run([[9 + BANNER_LINGER_MS, tick()]], leaving).open, true);
  assert.equal(run([[10 + BANNER_LINGER_MS, tick()]], leaving).open, false);
  assert.equal(run([[9999, tick(true)]], leaving).open, true, "an open menu or the keyboard's focus holds it");
});

test("touch and keyboard: the button toggles it, focus opens it, a press outside or Escape closes it", () => {
  const open = run([[0, { kind: "toggle" }]]);
  assert.deepEqual(open, { open: true, closeAt: null });
  assert.equal(run([[60_000, tick()]], open).open, true, "a finger's banner stays until it is put away");
  for (const e of [{ kind: "toggle" }, { kind: "press-outside" }, { kind: "escape" }] as BannerEvent[]) assert.equal(run([[1, e]], open).open, false, e.kind);
  assert.equal(run([[0, { kind: "focus-in" }]]).open, true);
});

test("arriving at the map shows it once, then it goes by itself", () => {
  const s = run([[0, { kind: "intro" }]]);
  assert.equal(run([[BANNER_INTRO_MS - 1, tick()]], s).open, true);
  assert.equal(run([[BANNER_INTRO_MS, tick()]], s).open, false);
});

test("a bar that slides under a resting mouse opens no menu and does not stay for it", () => {
  assert.equal(isRealMove({ movementX: 0, movementY: 0 }), false);
  assert.equal(isRealMove({ movementX: 0, movementY: -1 }), true);
  const css = fs.readFileSync(new URL("../mapClear.css", import.meta.url), "utf8");
  assert.ok(css.includes(`body[${BANNER_STILL_ATTR}] .desktop-nav { pointer-events: none; }`));
});
