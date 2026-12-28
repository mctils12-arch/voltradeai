// Run: npx tsx --test client/src/lib/panelFrames.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { PANEL_DOCK_INSET, PANEL_DOCK_SNAP, PANEL_MIN_H, PANEL_MIN_W, clampSize, dockFor, edgeAt, mergePrefs, parseLayout, resizeRect } from "./panelLayout.ts";
import { LAYERS_MAX_W, LAYERS_MIN_W, PANEL_FRAMES, clampLayersW } from "./panelFrames.ts";

const R = (left: number, top: number, width: number, height: number) => ({ left, top, width, height });

test("dockFor: let go near an edge it pins to it, in a corner to both, elsewhere to none", () => {
  assert.equal(dockFor(R(200, 200, 300, 300), 1440, 900), null);
  assert.deepEqual(dockFor(R(PANEL_DOCK_SNAP, 200, 300, 300), 1440, 900), { x: "left" });
  assert.deepEqual(dockFor(R(1440 - 300 - 5, 200, 300, 300), 1440, 900), { x: "right" });
  assert.deepEqual(dockFor(R(2, 598, 300, 300), 1440, 900), { x: "left", y: "bottom" });
  assert.deepEqual(dockFor(R(4, 200, 1430, 300), 1440, 900), { x: "left" }, "as wide as the map: the nearer side");
});

test("edgeAt: edges, corners with a longer reach, and only the edges allowed", () => {
  const b = R(100, 100, 300, 200);
  assert.equal(edgeAt(250, 200, b, 6), "");
  assert.equal(edgeAt(102, 200, b, 6), "w");
  assert.equal(edgeAt(398, 200, b, 6), "e");
  assert.equal(edgeAt(250, 102, b, 6), "n");
  assert.equal(edgeAt(398, 290, b, 6), "se");
  assert.equal(edgeAt(110, 102, b, 6), "nw");
  assert.equal(edgeAt(398, 200, b, 6, "w"), "", "the layers sheet has one edge");
});

test("resizeRect: the far edge stays, the map's edge and the least size stop it, content caps the height", () => {
  const r = R(100, 100, 300, 200);
  assert.deepEqual(resizeRect(r, "e", 50, 0, 1000, 800), R(100, 100, 350, 200));
  assert.deepEqual(resizeRect(r, "w", -50, 0, 1000, 800), R(50, 100, 350, 200));
  assert.deepEqual(resizeRect(r, "w", -500, 0, 1000, 800), R(0, 100, 400, 200), "never off the page");
  assert.deepEqual(resizeRect(r, "w", 500, 0, 1000, 800), R(400 - PANEL_MIN_W, 100, PANEL_MIN_W, 200));
  assert.deepEqual(resizeRect(r, "s", 0, 5000, 1000, 800, 260), R(100, 100, 300, 260));
  assert.deepEqual(resizeRect(r, "n", 0, 500, 1000, 800), R(100, 300 - PANEL_MIN_H, 300, PANEL_MIN_H));
  assert.deepEqual(resizeRect(r, "se", 20, 30, 1000, 800), R(100, 100, 320, 230));
});

test("clampSize: a size saved on a big screen fits a small one", () => {
  assert.deepEqual(clampSize({ w: 900, h: 900 }, 800, 600), { w: 800 - 2 * PANEL_DOCK_INSET, h: 600 - 2 * PANEL_DOCK_INSET });
  assert.deepEqual(clampSize({ w: 10 }, 800, 600), { w: PANEL_MIN_W });
  assert.deepEqual(clampSize({ w: 500 }, 200, 600), { w: 200 - 2 * PANEL_DOCK_INSET });
});

test("the saved record: dock and size survive a round trip, bad ones are dropped, older records still read", () => {
  const l = mergePrefs({}, "site-card", { pos: { left: 1, top: 2 }, dock: { x: "right" }, size: { w: 400 } });
  assert.deepEqual(parseLayout(JSON.stringify(l)), l);
  assert.deepEqual(parseLayout('{"a":{"dock":{"x":"middle"},"size":{"w":-5,"h":"tall"},"min":true}}'), { a: { min: true } });
  assert.deepEqual(mergePrefs(l, "site-card", { pos: undefined, dock: undefined, size: undefined }), mergePrefs({}, "site-card", {}));
});

test("the layers sheet's width leaves half the map", () => {
  assert.equal(clampLayersW(100, 1440), LAYERS_MIN_W);
  assert.equal(clampLayersW(900, 1440), LAYERS_MAX_W);
  assert.equal(clampLayersW(500, 800), 400);
});

test("every box the user opens has a frame, and what stands beside the layers sheet follows its width", () => {
  assert.deepEqual(PANEL_FRAMES.map((f) => f.id), ["space-card", "site-card", "legend-float", "time-machine", "analyst", "layers-panel"]);
  const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");
  for (const [sel, off] of [[".vt-nav-cluster", 28], [".vt-flight-profile", 188]] as const) {
    assert.ok(css.includes(`.vt-map-page[data-vt-panel-open="true"] ${sel} { right: calc(var(--vt-layers-w, 320px) + ${off}px); }`), sel);
  }
});

test("a scroll bar on a box's edge gives way to the hand (Windows: a press on a bar sends no pointermove)", () => {
  const css = readFileSync(new URL("../mapClear.css", import.meta.url), "utf8");
  const src = readFileSync(new URL("./panelFrames.ts", import.meta.url), "utf8");
  assert.match(css, /\[data-vt-held\] \* \{ pointer-events: none; \}/);
  assert.match(css, /\[data-vt-held="bar"\] \{ overflow: hidden !important; scrollbar-gutter: stable; \}/);
  assert.match(src, /window\.addEventListener\("pointerdown", onPress, cap\)/, "the edge is looked up before the arbiter gives a shortened box its height back");
});

test("in the space view the browser leaves every touch to the page", () => {
  const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");
  assert.match(css, /\.vt-space-active, \.vt-space-active \* \{ touch-action: none !important; \}/);
});
