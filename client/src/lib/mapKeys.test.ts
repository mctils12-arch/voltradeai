// Run: npx tsx --test client/src/lib/mapKeys.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { heldKeyId, isTypingTarget, mapTakesKey, zoomKeySign } from "./mapKeys.ts";
import { RIG_TAP_ZOOM_LEVELS, stepRig, zoomGoalStep, type Rig } from "./cameraRig.ts";

const read = (rel: string) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");

test("the browser's own shortcuts are not the map's", () => {
  for (const mod of ["ctrlKey", "metaKey", "altKey"] as const) {
    for (const key of ["f", "r", "=", "-", "ArrowLeft"]) assert.equal(mapTakesKey({ key, [mod]: true }, "#/data"), false, `${mod} ${key}`);
  }
  for (const key of ["f", "r", "=", "-", "ArrowLeft"]) assert.equal(mapTakesKey({ key }, "#/data"), true, key);
});

test("typing is not the map's, an open list box included", () => {
  for (const tagName of ["INPUT", "TEXTAREA", "SELECT", "select"]) {
    assert.equal(isTypingTarget({ tagName }), true, tagName);
    assert.equal(mapTakesKey({ key: "r", target: { tagName } }, "#/data"), false, tagName);
  }
  assert.equal(isTypingTarget({ tagName: "DIV", isContentEditable: true }), true);
  for (const t of [{ tagName: "BUTTON" }, { tagName: "BODY" }, null, undefined, {}]) assert.equal(isTypingTarget(t), false);
});

test("a data page over the map keeps the arrow keys for scrolling", () => {
  assert.equal(mapTakesKey({ key: "ArrowDown" }, "#/data/filings"), false);
  for (const hash of ["", "#/data", "#/data/"]) assert.equal(mapTakesKey({ key: "ArrowDown" }, hash), true, hash);
});

test("Shift let go first: the key that comes up is the key that went down", () => {
  const down = heldKeyId({ key: "+", code: "Equal" }), up = heldKeyId({ key: "=", code: "Equal" });
  assert.equal(down, up);
  assert.equal(heldKeyId({ key: "_", code: "Minus" }), heldKeyId({ key: "-", code: "Minus" }));
  assert.equal(heldKeyId({ key: "Q" }), "q", "a keyboard that gives no code");
  assert.deepEqual(["=", "+", "-", "_", "q"].map(zoomKeySign), [1, 1, -1, -1, 0]);
});

test("a quick tap on + or - moves at least half a level, and gets there smoothly", () => {
  for (const sign of [1, -1]) {
    const at = { bearing: 0, pitch: 0, zoom: 8, lng: 0, lat: 0 };
    const rig: Rig = { cur: { ...at }, goal: { ...at } };
    rig.goal.zoom = zoomGoalStep(rig.cur.zoom, rig.goal.zoom, sign * RIG_TAP_ZOOM_LEVELS, 0, 22);
    let biggest = 0;
    for (let i = 0; i < 200; i++) { const was = rig.cur.zoom; stepRig(rig, 1 / 60); biggest = Math.max(biggest, Math.abs(rig.cur.zoom - was)); }
    assert.ok(Math.abs(rig.cur.zoom - 8) >= 0.5, `${rig.cur.zoom}`);
    assert.ok(biggest < 0.1, "no jump in any frame");
  }
});

test("wiring: the cluster asks this file, holds keys by place, and its buttons take the keyboard", () => {
  const nav = read("../components/MapNavCluster.tsx"), page = read("../pages/datamap.tsx");
  assert.match(nav, /if \(\(suspendedRef\.current && !craft\(\)\) \|\| !mapTakesKey\(e, window\.location\.hash\)\)/, "in space the same keys, once its camera is there");
  assert.match(nav, /keysRef\.current\.set\(heldKeyId\(e\), k\)/);
  assert.match(nav, /keysRef\.current\.delete\(heldKeyId\(e\)\)/);
  assert.match(nav, /window\.addEventListener\("blur", stopAllAndKeys\)/);
  assert.match(nav, /if \(document\.hidden\) stopAllAndKeys\(\)/);
  assert.match(nav, /\.\.\.pressProps\(/, "Enter and Space work the hold buttons");
  assert.match(page, /if \(\(!zin && !zout\) \|\| !mapTakesKey\(e, window\.location\.hash\)\) return;/, "the way into space too");
});
