// Standing UI Law (no popup covers another element), 2026-12-05: with the
// Time Machine open, the floating Legend covered the panel at 768 and 1440 px
// and at 768 px the nav cluster's cards did too. The visual harness's
// timescrub battery measures the rectangles at 768/1440; this file pins the
// rules that keep them apart, so a CSS edit that drops one fails fast.
// Run: npx tsx --test client/src/pages/datamap.timescrubOverlap.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const css = readFileSync(join(here, "..", "index.css"), "utf8");
const page = readFileSync(join(here, "datamap.tsx"), "utf8");
const ws = (s: string) => s.replace(/\s+/g, " ");
const flat = ws(css);

test("the map page says when the Time Machine is open", () => {
  assert.match(page, /data-vt-timescrub-open=\{timescrubOpen \? "true" : "false"\}/);
});

test("the Legend steps to the right of the open panel, unless the user has put it somewhere", () => {
  assert.ok(flat.includes(
    '@media (min-width: 640px) { .vt-map-page[data-vt-timescrub-open="true"] .vt-legend-float:not([style*="left"]) { left: 376px !important; top: auto !important; right: auto !important; bottom: 64px !important; }'));
  // 2026-12-27 (owner: boxes "can be resized and pin to the edges"): the grip stays, a placed Legend keeps its
  // place, and the arbiter keeps it off the panel (lib/panelArbiter.ts)
  assert.doesNotMatch(flat, /timescrub-open="true"\] \.vt-legend-float-bar/);
});

test("where the shifted Legend would meet the nav cluster, it docks above the panel and stays reachable", () => {
  // never display:none — the Legend's own toggle must stay on screen (lead review 2026-12-05)
  assert.ok(!/data-vt-timescrub-open="true"[^{]*\.vt-legend-float \{ display: none/.test(flat), "the Legend is hidden instead of docked");
  const dock = '.vt-legend-float:not([style*="left"]) { left: 64px !important; top: 12px !important; bottom: auto !important; max-height: 138px; }';
  assert.ok(flat.includes('@media (min-width: 640px) and (max-width: 819px) { .vt-map-page[data-vt-timescrub-open="true"] ' + dock));
  assert.ok(flat.includes('@media (min-width: 640px) and (max-width: 1151px) { .vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"] ' + dock));
  // under the HISTORICAL badge (top-centre at 12 px) it docks lower
  const under = ':has(.vt-time-axis-badge) .vt-legend-float:not([style*="left"]) { top: 56px !important; max-height: 94px; }';
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"]' + under));
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"]' + under));
  // 12 + 138 = 150 and 56 + 94 = 150: both end 12 px above the panel's top (162 px)
  assert.match(css, /\.vt-timescrub-panel \{[^}]*top: 162px;/);
  assert.match(css, /\.vt-time-axis-badge \{[^}]*top: 12px;/);
});

test("where the nav cluster would reach the panel, it collapses to the north-lock button", () => {
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"] .vt-nav-fab { display: flex; }'));
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"] .vt-nav-cluster { display: none; }'));
});

test("the geometry the breakpoints were derived from is still the geometry", () => {
  // legend: 376 + 272 = 648; panel: left 64, at most 300 wide; cluster 144 wide, right 16 / 348
  assert.match(css, /\.vt-legend-float \{[^}]*width: 272px/);
  assert.match(css, /\.vt-timescrub-panel \{[^}]*left: 64px; top: 162px;[^}]*width: min\(300px, calc\(100vw - 452px\)\)/);
  assert.match(css, /\.vt-nav-cluster \{[^}]*right: 16px;[^}]*width: 144px/);
  assert.match(css, /\.vt-map-page\[data-vt-panel-open="true"\] \.vt-nav-cluster \{ right: calc\(var\(--vt-layers-w, 320px\) \+ 28px\); \}/); // 348 at the sheet's own width
});

test("the panel's rows keep their height (it scrolls), and it ends above the status bar", () => {
  assert.ok(flat.includes(".vt-timescrub-panel > * { flex-shrink: 0; }"), "rows can squash and overflow into each other again");
  assert.ok(flat.includes("@media (min-width: 640px) { .vt-timescrub-panel { max-height: calc(100% - 214px); } }"));
  // the status bar it must clear: bottom 12 px, mono 10.5 px with 4 px padding
  assert.match(css, /\.vt-map-statusbar \{[^}]*left: 12px; bottom: 12px;/);
  // 162 (panel top) + 214 = 376: leaves 52 px under the panel for the 12 + ~27 px bar and a gap
  assert.match(css, /\.vt-timescrub-panel \{[^}]*top: 162px;/);
});

test("phone: the sheet sits above the status bar; the Legend pill and north-lock button leave the sheet", () => {
  assert.ok(flat.includes("@media (max-width: 639px) { .vt-timescrub-panel { bottom: 46px; }"));
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"] .vt-legend-float { left: 64px; top: 12px; bottom: auto; }'));
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"] .vt-nav-fab { top: 68px; bottom: auto; }'));
  // 2026-12-17: was "{ top: 56px; }". A phone's HISTORICAL badge is 44 px tall now (12-56 px, the search field's
  // box; it was about 37 px and lay over the layers button), so the pill docks 12 px under it, at 68 px, in the row
  // of the two round buttons, and its open body is 12 px shorter to end where it did (24 px above the sheet).
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"]:has(.vt-time-axis-badge) .vt-legend-float { top: 68px; }'));
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"]:has(.vt-time-axis-badge) .vt-legend-float:has(.vt-legend-body) { max-height: calc(42% - 138px); }'));
  assert.equal(138 - 68, 126 - 56, "the open Legend still ends where it ended under the shorter badge");
});
