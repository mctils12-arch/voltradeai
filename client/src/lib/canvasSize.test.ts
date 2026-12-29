import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { installCanvasSize } from "./canvasSize.ts";

/** an element whose clientWidth and clientHeight cost a layout */
class Canvas {
  style = { width: "", height: "" }; layouts = 0;
  get clientWidth() { this.layouts++; return 301; }
  get clientHeight() { this.layouts++; return 201; }
}
const mapOf = (c: Canvas) => ({ getCanvas: () => c });

test("the canvas answers with the size MapLibre wrote, without a layout, and follows a resize", () => {
  const c = new Canvas();
  Object.assign(c.style, { width: "1538px", height: "743px" });
  const undo = installCanvasSize(mapOf(c));
  assert.deepEqual([c.clientWidth, c.clientHeight], [1538, 743]);
  Object.assign(c.style, { width: "412px", height: "915px" });
  assert.deepEqual([c.clientWidth, c.clientHeight], [412, 915]);
  assert.equal(c.layouts, 0);
  undo();
  assert.deepEqual([c.clientWidth, c.layouts], [301, 1], "undone: the browser's own answer");
});

test("anything but a plain pixel size is the browser's to answer", () => {
  const c = new Canvas();
  installCanvasSize(mapOf(c));
  for (const odd of ["", "100%", "0px", "12.5px", "calc(100% - 3px)"]) {
    c.style.width = odd;
    assert.equal(c.clientWidth, 301, odd);
  }
});

test("a map without a canvas, and a second install, change nothing", () => {
  installCanvasSize(null)(); installCanvasSize({})();
  const c = new Canvas(); c.style.width = "10px";
  installCanvasSize(mapOf(c));
  installCanvasSize(mapOf(c))();
  assert.equal(c.clientWidth, 10, "the second install's undo leaves the first in place");
});

test("MapLibre writes the size as whole pixels on the canvas itself (what this stands on)", () => {
  const src = readFileSync(join(dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json")), "src/ui/map.ts"), "utf8");
  assert.match(src, /this\._canvas\.style\.width = `\$\{width\}px`;\s*this\._canvas\.style\.height = `\$\{height\}px`;/);
  assert.match(src, /width = this\._container\.clientWidth \|\| 400;/);
});
