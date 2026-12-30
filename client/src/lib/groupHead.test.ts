import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { returnToHead } from "./groupHead";

const read = (p: string) => readFileSync(new URL(p, import.meta.url), "utf8");
const css = read("../phoneLayout.css"), page = read("../pages/datamap.tsx");

test("a group closed from its heading far down the list comes back into view, and one still in view does not move", () => {
  let moved = 0;
  const at = (top: number) => ({ getBoundingClientRect: () => ({ top }), scrollIntoView: () => { moved++; } });
  assert.equal(returnToHead(at(-2400), at(48)), true);
  assert.equal(moved, 1);
  assert.equal(returnToHead(at(300), at(48)), false);
  assert.equal(returnToHead(at(48), at(48)), false);
  assert.equal(returnToHead(at(-2400), null), false);
  assert.equal(moved, 1);
});

test("only closing a group brings it back, and it is measured after the rows are gone", () => {
  assert.match(page, /flushSync\(\(\) => setGroupCollapsed\([^\n]*\n\s*if \(!isCollapsed && group\) returnToHead\(group, group\.closest\("\.vt-layer-panel"\)\);/);
});

test("on a phone the heading of the group you are in stays on top, solid, and nothing scrolls past the end of the list", () => {
  const head = css.match(/\.vt-layer-panel \.vt-layer-group-head \{ position: sticky; top: 0; z-index: (\d); background: var\(--bg-secondary\);/);
  const find = css.match(/\.vt-layer-panel \.vt-layer-find \{ position: sticky; top: 6px; z-index: (\d); background: var\(--bg-secondary\);/);
  assert.ok(head && find);
  assert.ok(Number(find[1]) > Number(head[1]), "the search box is over the headings");
  assert.match(css, /\.vt-layer-panel \{ padding-top: 0; background: var\(--bg-secondary\); backdrop-filter: none; overscroll-behavior: contain;/);
});

test("a row brought into view stands under what stays on top, not behind it", () => {
  const upright = css.slice(css.lastIndexOf("@media (max-width: 639px) {"));
  const top = Number(upright.match(/\.vt-layer-group-head \{ top: (\d+)px; \}/)?.[1]);
  const pad = Number(upright.match(/\.vt-layer-panel \{ scroll-padding-top: (\d+)px; \}/)?.[1]);
  assert.ok(top >= 6 + 44, "the heading clears the search box");
  assert.ok(pad >= top + 44, "and a row clears the heading");
});

test("a layer's name keeps its 44 px inside its own row, which paints nothing outside itself", () => {
  const name = Number(css.match(/\.vt-layer-panel \.vt-layer-namebtn \{ min-height: 44px; padding-block: ([\d.]+)px;/)?.[1]);
  const row = Number(css.match(/\.vt-layer-panel \.vt-layer-row \{ padding-block: ([\d.]+)px/)?.[1]);
  assert.ok(row >= name);
});

test("the panel's buttons are never pushed off its edge: the title and its load note give way first", () => {
  const all = read("../index.css");
  assert.match(all, /\.vt-layer-panel-head \{\s*display: flex; flex-wrap: wrap;/);
  assert.match(all, /\.vt-layer-panel-head > span:first-child \{ display: inline-flex; flex-wrap: wrap; flex: 1 1 0; min-width: 7em;/);
  assert.match(all, /\.vt-layer-panel-head > span:last-child \{ flex: none;/);
  // title (7 em of 11.5 px), three 44 px buttons with their gaps, the head's own padding and the sheet's border
  const need = 7 * 11.5 + 3 * 44 + 2 * 2 + 24 + 1;
  for (const w of [360, 384, 412]) assert.ok(need <= Math.min(320, w - 68), `${w}: ${need} px`);
  assert.match(css, /\.vt-layer-panel-head \.vt-icon-btn \{ width: 44px; height: 44px; min-width: 44px; \}/);
});

test("the airline names in the phone's legend wrap, whole; none is reached by sliding sideways", () => {
  const all = read("../index.css");
  const rule = all.match(/\.vt-legend-float \.vt-legend-airlines \{([^}]*)\}/)?.[1] ?? "";
  assert.doesNotMatch(rule, /nowrap|overflow-x/);
  assert.match(all, /\.vt-satfinder-groups \{ display: flex; flex-wrap: wrap;/);
  assert.match(all, /\.vt-legend-float \.vt-satfinder-chip \{[^}]*flex: none; max-width: 100%; white-space: nowrap; \}/);
});
