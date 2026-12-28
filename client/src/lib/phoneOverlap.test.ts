// ON A PHONE NO MAP CONTROL COVERS ANOTHER (2026-12-17). Owner's standing rule: "Cards are compact and expandable,
// stay draggable, never cover other UI and never go off-screen."; the PREMIUM EXPERIENCE STANDARD (CLAUDE.md):
// "mobile-flawless at 390px, always".
// Four states were measured covered at 390x844 and 412x915 on main (the visual harness's `phoneoverlap` battery
// opens each and measures every control's box): the Time Machine (the HISTORICAL badge over the layers button), the
// analyst (the north-lock button and the Legend pill on the sheet), the layers sheet (the north-lock button on a
// row's on/off switch) and the year bar (under the Legend pill and the north-lock button). The harness measures the
// boxes; these are the SOURCE RATCHETS for the rules that keep them apart, so a CSS edit that drops one fails fast.
// Run: npx tsx --test client/src/lib/phoneOverlap.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (rel: string) => fs.readFileSync(path.join(here, rel), "utf8");
const cssRaw = read("../index.css");
const css = cssRaw.replace(/\/\*[\s\S]*?\*\//g, "");
const flat = css.replace(/\s+/g, " ");
const page = read("../pages/datamap.tsx");
const cluster = read("../components/MapNavCluster.tsx");
const harness = read("../../../scripts/visual_check.mjs");

/** the block this change added at the end of index.css, comments stripped */
const MARK = "ON A PHONE NO MAP CONTROL COVERS ANOTHER (2026-12-17";
const blockRaw = cssRaw.slice(cssRaw.indexOf(MARK));
const block = blockRaw.slice(blockRaw.indexOf("*/") + 2).replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ").trim();
/** class, attribute and pseudo-class parts of a selector: enough to rank two of these rules */
const weight = (sel: string) => (sel.match(/\.[a-zA-Z][\w-]*|\[[^\]]+\]/g) || []).length;
const TM = '.vt-map-page[data-vt-timescrub-open="true"]';
const AN = '.vt-map-page[data-vt-analyst-open="true"]';
const SHEET = '.vt-map-page[data-vt-panel-open="true"]:not([data-vt-search-open="true"])';
const BADGE = `${TM} .vt-time-axis-badge:not(.vt-sim-clock-chip)`;

test("RATCHET: every rule of the block is a phone rule (nothing in it applies at 640 px or wider)", () => {
  assert.ok(cssRaw.includes(MARK), "the block is at the end of index.css");
  assert.ok(block.startsWith("@media (max-width: 639px) {") && block.endsWith("} }"), "one media query wraps the whole block");
  assert.equal((block.match(/@media/g) || []).length, 1, "no second media query, and so no rule outside the first");
  // the phone layout it leans on: below 640 the cluster is its two round buttons and the panels are bottom sheets
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-nav-fab \{ display: flex; \}\s*\.vt-nav-cluster \{ display: none; \}\s*\}/);
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-analyst-panel \{\s*left: 8px; right: 8px; top: auto; bottom: 10px; width: auto;\s*max-height: min\(72%, 480px\);/);
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-timescrub-panel \{\s*left: 8px; right: 8px; top: auto; bottom: 10px; width: auto;/);
  // tokens only: the block adds no colour of its own
  assert.doesNotMatch(block, /#[0-9a-fA-F]{3,8}\b|rgba?\(/);
});

test("RATCHET 1, the Time Machine: the HISTORICAL badge takes the search field's box, clear of the layers button", () => {
  // the box: 12 px in, 44 px tall, ending 68 px short of the right edge (the layers button is 12 + 44 from it: 12 px clear)
  assert.ok(block.includes(`${BADGE} { left: 12px; right: 68px; transform: none; max-width: none; height: 44px; padding: 0 0 0 8px; gap: 6px; font-size: 11px; line-height: 1.25; }`));
  assert.match(css, /\.vt-map-fab \{\s*margin: 12px 12px 0 0;\s*width: 44px; height: 44px;/);
  assert.equal(68 - (12 + 44), 12);
  // it is the search field's own box, which the field has left while the Time Machine is open below 1280 px
  assert.match(css, /\.vt-map-search \{\s*position: absolute; top: 12px; left: 12px; z-index: 13;/);
  assert.match(css, /@media \(max-width: 767px\) \{\s*\.vt-map-search \{ width: calc\(100% - 80px\); \}/);
  assert.equal(12 + 80, 12 + 12 + 68, "the field's right edge and the badge's are the same line");
  assert.match(css, /@media \(max-width: 1279px\) \{\s*\.vt-map-page\[data-vt-timescrub-open="true"\] \.vt-map-search \{ display: none; \}\s*\}/);
  assert.match(css, /\.vt-time-axis-badge \{\s*position: absolute; top: 12px;/, "the badge's top edge is the base rule's 12 px");
  // "Back to live" is the bar's right end: as tall as the bar (the 1 px borders taken back), at least 44 px wide
  assert.ok(block.includes(`${BADGE} .vt-time-axis-badge-live { align-self: stretch; min-width: 44px; margin: -1px -1px -1px 0; padding: 0 10px; border-radius: 0 7px 7px 0; font-size: 11px; }`));
  assert.match(css, /\.vt-time-axis-badge \{[^}]*border: 1px solid/);
  assert.match(css, /\*, \*::before, \*::after \{ box-sizing: border-box;/, "44 px is the bar's outer height");
  // the text wraps instead of being cut, and the instant goes to the second line whole
  assert.ok(block.includes(`${BADGE} > span { flex: 1 1 auto; min-width: 0; max-width: none; white-space: normal; }`));
  assert.ok(block.includes(`${BADGE} .vt-time-axis-at { display: inline-block; overflow: visible; max-width: none; }`));
  assert.match(page, /<span>HISTORICAL — <span className="vt-time-axis-at">\{formatAxisInstant\(historicalAtMs\)\}<\/span><\/span>/);
  // two lines of 11 px at 1.25 fit the bar's 42 px inside; three (a 320 px phone) still do
  assert.ok(3 * 11 * 1.25 <= 44 - 2);
  // only the HISTORICAL badge, only while the Time Machine is open: the simulation-clock chip keeps its own shape
  for (const sel of block.match(/[^{}]*\.vt-time-axis-badge[^{}]*(?=\{)/g) || []) {
    assert.ok(sel.includes(TM) && sel.includes(":not(.vt-sim-clock-chip)"), sel.trim());
  }
  // …and stands under the row of round buttons (68 + 44 + 8) when both are up
  assert.ok(block.includes(`${TM} .vt-sim-clock-chip-stacked { top: 120px; }`));
  // the Legend pill docks 12 px under the taller badge, in the row of the two round buttons
  assert.ok(flat.includes(`${TM}:has(.vt-time-axis-badge) .vt-legend-float { top: 68px; }`));
  assert.ok(flat.includes(`${TM} .vt-nav-fab { top: 68px; bottom: auto; }`));
  assert.ok(flat.includes(`${TM} .vt-nav-viewfab { top: 68px; right: auto; bottom: auto; left: 12px; }`));
  assert.equal(68 - (12 + 44), 12);
});

test("RATCHET 2, the analyst: the Legend pill and the north-lock button leave the sheet and stay in reach", () => {
  // docked at the top between the two button columns, as for the Time Machine; never put away
  assert.ok(block.includes(`${AN} .vt-legend-float { left: 64px; top: 12px; bottom: auto; }`));
  assert.ok(!/data-vt-analyst-open="true"[^{]*(?:\.vt-legend-float|\.vt-nav-fab|\[data-vt-nav-fab\])[^{]*\{[^}]*display: none/.test(flat), "the analyst hides the Legend or the north-lock button");
  // the open Legend ends above the sheet: the sheet is at most min(72%, 480px) tall from 10 px up; 12 (top) + 10 + 24 = 46
  assert.ok(block.includes(`${AN} .vt-legend-float:has(.vt-legend-body) { max-height: calc(100% - min(72%, 480px) - 46px); }`));
  assert.equal(12 + 10 + 24, 46);
  // the north-lock button goes under the layers button; the 2D / 3D switch has the top-left corner
  assert.ok(block.includes(`${AN} [data-vt-nav-fab] { top: 68px; bottom: auto; }`));
  assert.ok(flat.includes(`${AN} .vt-nav-viewfab { top: 12px; right: auto; bottom: auto; left: 12px; }`));
  // the search field is away for the analyst below 1280 px, so the pill's dock (64 px in) is free
  assert.match(css, /\.vt-map-page\[data-vt-analyst-open="true"\] \.vt-map-search \{ display: none; \}/);
  // these two rules come after the selection bar's (which lifts both by their bottom edge), so the dock wins a tie:
  // a pill with both a top and a bottom would stretch between them
  const bar = flat.indexOf(".vt-map-page:has(.vt-card-bar) .vt-legend-float { bottom: 132px; }");
  assert.ok(bar > 0 && flat.indexOf(`${AN} .vt-legend-float { left: 64px; top: 12px; bottom: auto; }`) > bar);
});

test("RATCHET 3, the layers sheet: the north-lock button takes the strip of map beside the sheet, under the switch", () => {
  const rule = `${SHEET} [data-vt-nav-fab] { top: 120px; right: auto; bottom: auto; left: 12px; }`;
  assert.ok(block.includes(rule));
  // right under the 2D / 3D switch, which is at 12,68 in the same state: 68 + 44 + 8
  assert.ok(flat.includes(`${SHEET} .vt-nav-viewfab { top: 68px; right: auto; bottom: auto; left: 12px; }`));
  assert.equal(68 + 44 + 8, 120);
  // the selector is the north-lock button's own mark: the switch (a .vt-nav-fab too) is not moved by it
  assert.equal((cluster.match(/data-vt-nav-fab/g) || []).length, 2, "the north-lock button and its space form (FLY HOME), nothing else");
  const sw = cluster.slice(cluster.indexOf("const viewSwitchBtn ="), cluster.indexOf("if (minChipActive) {"));
  assert.ok(sw.length > 100 && !sw.includes("data-vt-nav-fab"), "the 2D / 3D switch carries the north-lock button's mark");
  // it outranks the Time Machine's and the analyst's rules for the same button (either sheet open beside the layers sheet)
  assert.ok(weight(`${SHEET} [data-vt-nav-fab]`) > weight(`${TM} .vt-nav-fab`));
  assert.ok(weight(`${SHEET} [data-vt-nav-fab]`) > weight(`${AN} [data-vt-nav-fab]`));
  assert.ok(weight(`${SHEET} [data-vt-nav-fab]`) > weight(".vt-map-page:has(.vt-card-bar) .vt-nav-fab"));
  // the strip is there at every phone width: the sheet is 320 px and gives up what a narrower phone lacks (12 + 44 + 12)
  assert.ok(block.includes(".vt-layer-panel { width: min(320px, calc(100vw - 68px)); }"));
  assert.equal(12 + 44 + 12, 68);
  for (const w of [320, 360, 375, 390, 412, 639]) assert.ok(w - Math.min(320, w - 68) >= 68, `${w} px: the strip is ${w - Math.min(320, w - 68)} px`);
  assert.equal(Math.min(320, 390 - 68), 320, "at 390 and wider the sheet is as wide as it was");
  // in space the same button is the FLY HOME pill, too wide for the strip: a round button, its two words on two lines
  assert.ok(block.includes(`${SHEET} .vt-nav-flyhome { width: 44px; padding: 0; border-radius: 50%; white-space: normal; text-align: center; line-height: 1.15; letter-spacing: 0.5px; }`));
  assert.match(cluster, /<button className="vt-nav-fab vt-nav-flyhome" data-vt-nav-fab/);
  // the room at the foot of the sheet is still there: with the search's own sheet open the pair rests on it
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-layer-panel \{ padding-bottom: 152px; scroll-padding-bottom: 152px; \}\s*\}/);
  assert.ok(SHEET.includes(':not([data-vt-search-open="true"])'));
});

test("RATCHET 4, the year bar: right above the status line, the Legend pill above it, the round buttons where they were", () => {
  // was `@media (max-width: 480px) { .vt-nuke-timebar { bottom: 74px; } }`: 74 px up, under the pill and the north-lock button
  assert.ok(flat.includes("@media (max-width: 639px) { .vt-nuke-timebar { bottom: 44px; } .vt-map-page:has(.vt-nuke-timebar) .vt-legend-float { bottom: 96px; } }"));
  assert.doesNotMatch(css, /\.vt-nuke-timebar \{ bottom: 74px; \}/);
  // above the status line: bottom 12 px, about 26 px tall on a phone (9.5 px mono, 3 px padding, 1 px borders)
  assert.match(css, /\.vt-map-statusbar \{\s*position: absolute; left: 12px; bottom: 12px;/);
  assert.match(css, /@media \(max-width: 480px\) \{\s*\.vt-map-statusbar \{ font-size: 9\.5px; gap: 6px; padding: 3px 8px; \}\s*\}/);
  assert.ok(44 - (12 + 26) >= 6);
  // the bar is 44.4 px tall (measured): it ends at 88.4, under the north-lock button (bottom 96) and the pill (now 96 too)
  assert.match(css, /\.vt-nav-fab \{\s*display: none; position: absolute; right: 12px; bottom: 96px;/);
  assert.ok(96 - (44 + 44.4) >= 7);
  // the switch stands above the north-lock button while the bar is up (its resting spot, bottom 44, is the bar's)
  assert.ok(flat.includes(".vt-map-page:has(.vt-nuke-timebar) .vt-nav-viewfab { bottom: 148px; }"));
  assert.equal(148 - (96 + 44), 8);
  // the pill's lift comes before the Time Machine's and the analyst's docks, so with a sheet open the dock wins
  const lift = flat.indexOf(".vt-map-page:has(.vt-nuke-timebar) .vt-legend-float { bottom: 96px; }");
  assert.ok(lift > 0 && lift < flat.indexOf(`${TM} .vt-legend-float { left: 64px; top: 12px; bottom: auto; }`));
  assert.ok(lift < flat.indexOf(`${AN} .vt-legend-float { left: 64px; top: 12px; bottom: auto; }`));
  // the docked flight profile still lifts the bar over itself (a heavier selector than the phone rule)
  assert.match(css, /\.vt-map-page\.vt-profile-open \.vt-nuke-timebar \{ bottom: 252px; \}/);
});

test("RATCHET: the harness battery that measures all four states is wired, at both phone sizes, with bounded waits", () => {
  const start = harness.indexOf('if (!only || only === "data" || only === "phoneoverlap") {');
  assert.ok(start > 0, "`--page phoneoverlap` runs the battery alone, and `--page data` runs it too");
  const body = harness.slice(start, harness.indexOf('label: "phone-overlap"', start));
  assert.match(body, /for \(const vp of \[\{ w: 390, h: 844 \}, \{ w: 412, h: 915, s24: true \}, \.\.\.poExtra\]\)/);
  for (const id of ["time-machine", "analyst", "layers-sheet", "year-bar"]) assert.ok(body.includes(`{ id: "${id}",`), `state ${id}`);
  assert.match(body, /for \(const f of phoneOverlapFailures\(read, st\.need\)\) fail\(f\);/);
  assert.match(body, /"Back to live" is \$\{live\.w\}x\$\{live\.h\} px \(a 44 px touch target is the floor\)/);
  assert.match(body, /the replayed date and time must be readable whole/);
  // every press and every wait in the battery names its own timeout (a missing control costs seconds, never 30 s)
  for (const call of body.match(/\.(?:tap|click|waitForSelector|waitFor)\([^;]*;/g) || []) assert.match(call, /timeout: \d{4}/, call.slice(0, 90));
  assert.ok((body.match(/\.(?:tap|click|waitForSelector|waitFor)\(/g) || []).length >= 8);
  // the fixed list of controls, by name
  const list = harness.slice(harness.indexOf("const PO_CONTROLS = ["), harness.indexOf("const PO_SURFACES = ["));
  for (const name of ["the layers button", "the north-lock button", "the 2D / 3D switch", "the search field", "the Legend pill",
    "the HISTORICAL badge", 'the badge\\\'s "Back to live"', "the Time Machine's close button", "the analyst's close button", "the analyst's input",
    "the analyst's send button", "the layers sheet's header button", "a layers sheet row's switch", "the year bar's play button", "the year bar's handle"]) {
    assert.ok(list.includes(`name: "${name}"`) || list.includes(`name: '${name}'`), `PO_CONTROLS lists ${name}`);
  }
  for (const s of ["the Time Machine sheet", "the analyst sheet", "the layers sheet", "the year bar"]) {
    assert.ok(harness.includes(`{ name: "${s}", sel: `), `PO_SURFACES lists ${s}`);
  }
  // the rule itself: inside the page, on top at its centre, meeting no other control, lying on no sheet
  const rule = harness.slice(harness.indexOf("function phoneOverlapFailures(s, need) {"), harness.indexOf("// ── THE WAY INTO THE MAP SETTINGS"));
  for (const words of ["leaves the map page", "is on top at its centre", "cover each other", "lies on", "is not on screen"]) assert.ok(rule.includes(words), words);
  // no pair is excused. One was until 2026-12-27, the search field lying on the layers sheet: it now steps aside
  // while the sheet is open (owner: "blocks that pop up dont block things")
  assert.match(harness, /const PO_DESIGNED = new Set\(\[\]\);/);
  const clear = read("../mapClear.css");
  assert.match(clear, /\.vt-map-page\[data-vt-panel-open="true"\]:not\(\[data-vt-search-open="true"\]\) \.vt-map-search \{ display: none; \}/);
});
