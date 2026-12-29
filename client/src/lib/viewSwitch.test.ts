// The 2D / 3D view switch (lib/viewSwitch.ts): what it says in each state, and the SOURCE RATCHETS that keep it
// where the owner put it (2026-12-16: "Navigation cluster, bottom right: the existing pan/tilt/zoom/compass
// controls, unchanged in behavior, plus the 2D/3D switch folded into it"; the left rail is gone and "the screen at
// rest has four things only").
// Run: npx tsx --test client/src/lib/viewSwitch.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { VIEW_SWITCH_OPTIONS, VIEW_SWITCH_SPACE_TITLE, VIEW_SWITCH_UNAVAILABLE_TITLE, viewSwitchView, type GlobeSupport } from "./viewSwitch.ts";
import { CHROME_FADE_SELECTOR } from "./chromeAutoHide.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (rel: string) => fs.readFileSync(path.join(here, rel), "utf8");

// ── the rule ────────────────────────────────────────────────────────────────
test("globe drawn: 3D is lit, pressed, and a press goes to the flat map", () => {
  for (const support of ["ok", "unknown"] as GlobeSupport[]) {
    assert.deepEqual(viewSwitchView({ globeOn: true, support }), {
      view: "3D", pressed: true, disabled: false,
      ariaLabel: "Switch to flat map projection", title: "Switch to flat map",
    }, support);
  }
});

test("flat map drawn: 2D is lit, not pressed, and a press goes to the globe", () => {
  for (const support of ["ok", "unknown"] as GlobeSupport[]) {
    assert.deepEqual(viewSwitchView({ globeOn: false, support }), {
      view: "2D", pressed: false, disabled: false,
      ariaLabel: "Switch to 3D globe projection", title: "Switch to 3D globe",
    }, support);
  }
});

test("no globe on this device: disabled, 2D lit whatever the saved preference, and the title says why", () => {
  for (const globeOn of [true, false]) {
    const v = viewSwitchView({ globeOn, support: "unavailable" });
    assert.equal(v.disabled, true);
    assert.equal(v.view, "2D", "the map is drawn flat, so 2D is the lit one");
    assert.equal(v.pressed, false);
    assert.equal(v.title, VIEW_SWITCH_UNAVAILABLE_TITLE);
    assert.equal(v.ariaLabel, "Switch to 3D globe projection");
  }
  // the wording the rail button carried, kept to the letter
  assert.equal(VIEW_SWITCH_UNAVAILABLE_TITLE,
    "3D globe unavailable on this device (the map runtime lacks globe projection support) — flat map shown");
});

test("out in space the Earth is drawn as a globe: 3D is lit whatever is saved, and the switch rests with the reason", () => {
  for (const globeOn of [true, false]) {
    const v = viewSwitchView({ globeOn, support: "ok", inSpace: true });
    assert.deepEqual([v.view, v.pressed, v.disabled, v.title], ["3D", true, true, VIEW_SWITCH_SPACE_TITLE]);
    assert.match(v.title, /Fly home/);
  }
  assert.match(cluster, /\{ \.\.\.viewSwitchState, inSpace: !!suspended \}/);
  // and the way home draws the saved view again: a globe stayed on the map with 2D lit
  assert.match(page, /globeSupport !== "ok" \|\| spaceActive\) return;/);
  assert.match(page, /\}, \[globeOn, mapReady, globeSupport, enabled\.terrain, spaceActive\]\);/);
});

test("both views are written on the control, 2D first, and exactly one is lit", () => {
  assert.deepEqual([...VIEW_SWITCH_OPTIONS], ["2D", "3D"]);
  for (const globeOn of [true, false]) for (const support of ["ok", "unknown", "unavailable"] as GlobeSupport[]) {
    const v = viewSwitchView({ globeOn, support });
    assert.equal(VIEW_SWITCH_OPTIONS.filter((o) => o === v.view).length, 1);
    assert.equal(v.pressed, v.view === "3D", "pressed and the lit label never disagree");
  }
});

// ── source ratchets ─────────────────────────────────────────────────────────
const page = read("../pages/datamap.tsx");
const cluster = read("../components/MapNavCluster.tsx");
const cssRaw = read("../index.css");
const css = cssRaw.replace(/\/\*[\s\S]*?\*\//g, "");
const block = (sel: string) => {
  const m = new RegExp(`(?:^|\\})\\s*${sel.replace(/[.[\]()"=:>~+*-]/g, "\\$&")}\\s*\\{([^}]*)\\}`).exec(css);
  assert.ok(m, `${sel} { … } is in index.css`);
  return m[1];
};

test("RATCHET: no rail button of any kind returns to the map page", () => {
  assert.ok(!page.includes("data-vt-rail-btn"), "datamap.tsx carries a data-vt-rail-btn element or selector (the left rail is gone)");
  assert.ok(!cluster.includes("data-vt-rail-btn"), "the nav cluster carries a rail marker");
  for (const dead of ["vt-map-globe-btn", "vt-map-rail", "GlobeIcon"]) {
    assert.ok(!page.includes(dead), `datamap.tsx still carries ${dead}`);
  }
  // no rule, and no consumer, is left for a rail button anywhere in the client's own code
  assert.doesNotMatch(css, /data-vt-rail-btn|\.vt-map-globe-btn|\.vt-map-rail/);
  for (const rel of ["./chromeAutoHide.ts", "./chromeAutoHideDom.ts", "../components/MapSettings.tsx",
    "../components/RegionPicker.tsx", "../components/CameraViewer.tsx", "../components/MapSearch.tsx"]) {
    assert.ok(!/\[data-vt-rail-btn|data-vt-rail-btn=/.test(read(rel)), `${rel} still selects a rail button`);
  }
});

test("RATCHET: the switch is the navigation cluster's, in every form the cluster takes, and the page only hands it the state", () => {
  // the page: one mount of the cluster, given the projection state and the toggle; no switch markup of its own
  assert.equal((page.match(/<MapNavCluster\b/g) || []).length, 1);
  assert.match(page, /<MapNavCluster\s[^>]*?viewSwitch=\{\{ globeOn, support: globeSupport, onToggle: toggleGlobe \}\}/);
  assert.match(page, /const toggleGlobe = useCallback\(\(\) => setGlobeOn\(\(v\) => !v\), \[\]\);/);
  assert.ok(!page.includes("data-vt-globe"), "datamap.tsx draws a projection switch of its own");
  // the cluster: one renderer, the rule's wording and state, both views written on it
  assert.match(cluster, /const vs = viewSwitch \? viewSwitchView\(viewSwitch\) : null;/);
  assert.match(cluster, /const viewSwitchBtn = \(form: "cluster" \| "chip" \| "fab"\) => vs && \(/, "nothing is drawn, and no slot is kept, without the prop");
  const btn = cluster.slice(cluster.indexOf("const viewSwitchBtn ="), cluster.indexOf("if (minChipActive) {"));
  assert.match(btn, /data-vt-globe=\{form\}/);
  assert.match(btn, /aria-label=\{vs\.ariaLabel\} aria-pressed=\{vs\.pressed\} disabled=\{vs\.disabled\} title=\{vs\.title\}/);
  assert.match(btn, /onClick=\{viewSwitch!\.onToggle\}/);
  assert.match(btn, /VIEW_SWITCH_OPTIONS\.map\(\(v\) => \(\s*<span key=\{v\} className="vt-nav-view-opt" data-on=\{v === vs\.view \? "" : undefined\}/);
  // it reuses the cluster's own button classes: the pill is RESET VIEW's family, the round one is the north-lock button's
  assert.match(btn, /form === "fab" \? "vt-nav-fab vt-nav-viewfab"/);
  assert.match(btn, /`vt-nav-btn vt-nav-view\$\{form === "cluster" \? " vt-nav-wide vt-nav-card" : " vt-nav-view-chip"\}`/);
  // every form of the cluster draws it: full (round + pill), minimized (round + chip); in space the round one is the way home
  assert.equal((cluster.match(/viewSwitchBtn\("fab"\)\}/g) || []).length, 2, "the round form beside the north-lock button, in both variants");
  assert.equal((cluster.match(/\{viewSwitchBtn\("cluster"\)\}/g) || []).length, 1, "the pill: one cluster, the same on the Earth and in space");
  assert.equal((cluster.match(/\{viewSwitchBtn\("chip"\)\}/g) || []).length, 1, "the minimized chip");
  // in the cluster it stands directly above RESET VIEW / FLY HOME
  assert.match(cluster, /\{viewSwitchBtn\("cluster"\)\}\s*<button className="vt-nav-btn vt-nav-wide vt-nav-card" data-vt-nav-reset/);
  assert.match(cluster, /\{suspended \? "FLY HOME" : "RESET VIEW"\}/);
});

test("RATCHET: the round form is a 44 px north-lock-family button under that button, and follows it wherever it goes", () => {
  const fab = block(".vt-nav-fab");
  assert.match(fab, /display: none; position: absolute; right: 12px; bottom: 96px; z-index: 12;\s*width: 44px; height: 44px; border-radius: 50%/);
  // 8 px under the north-lock button, in its column: 96 - 44 - 8
  assert.match(block(".vt-nav-fab.vt-nav-viewfab"), /bottom: 44px;/);
  // so both sit inside the room the layers sheet keeps clear at its bottom (96 + 44 + 12)
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-layer-panel \{ padding-bottom: 152px; scroll-padding-bottom: 152px; \}\s*\}/);
  // it lifts with the north-lock button over the selection bar (both by 76 px)
  const flat = css.replace(/\s+/g, " ");
  assert.ok(flat.includes('.vt-map-page:has(.vt-card-bar) .vt-nav-fab { bottom: 172px; } .vt-map-page:has(.vt-card-bar) .vt-nav-viewfab { bottom: 120px; }'));
  assert.equal(172 - 96, 120 - 44);
  // no rule shows, hides, sizes or re-stacks the round switch on its own: it rides .vt-nav-fab's
  const own = [...css.matchAll(/\.vt-nav-viewfab\s*\{([^}]*)\}/g)].map((m) => m[1]);
  assert.equal(own.length, 6, "its own rules: the resting spot, the lift over the selection bar, and the four places it steps to");
  for (const body of own) assert.doesNotMatch(body, /(?:^|;)\s*(?:display|width|height|z-index)\s*:/, body);
  // …and where something else stands in its resting spot, it steps elsewhere (it covers nothing): a phone's analyst
  // sheet -> the top-left corner the search field left; a phone's Time Machine sheet -> the top-left column under the
  // HISTORICAL badge's row; the year bar on a phone -> above the north-lock button
  // (lead's review, same day) and a phone's layers sheet -> the same top-left column, under the search field: under
  // the north-lock button it stood on the sheet's on/off switches. Not while the search's own sheet is open.
  assert.ok(flat.includes('@media (max-width: 639px) { .vt-map-page[data-vt-panel-open="true"]:not([data-vt-search-open="true"]) .vt-nav-viewfab { top: 68px; right: auto; bottom: auto; left: 12px; } .vt-map-page[data-vt-analyst-open="true"] .vt-nav-viewfab { top: 12px; right: auto; bottom: auto; left: 12px; } .vt-map-page[data-vt-timescrub-open="true"] .vt-nav-viewfab { top: 68px; right: auto; bottom: auto; left: 12px; } .vt-map-page:has(.vt-nuke-timebar) .vt-nav-viewfab { bottom: 148px; } }'));
  // the search field is away in both of those states at a phone's width, so the column is free
  assert.match(css, /\.vt-map-page\[data-vt-analyst-open="true"\] \.vt-map-search \{ display: none; \}/);
  assert.match(css, /@media \(max-width: 1279px\) \{\s*\.vt-map-page\[data-vt-timescrub-open="true"\] \.vt-map-search \{ display: none; \}\s*\}/);
  // …and the north-lock button is opposite it under the layers button while the Time Machine is open
  assert.ok(flat.includes('.vt-map-page[data-vt-timescrub-open="true"] .vt-nav-fab { top: 68px; bottom: auto; } }'));
  // the layers sheet keeps room for the pair in EVERY case where the pair is shown beside an open sheet
  for (const rule of [
    '@media (min-width: 640px) and (max-width: 1279px) { .vt-map-page[data-vt-analyst-open="true"] .vt-layer-panel { padding-bottom: 152px; scroll-padding-bottom: 152px; } }',
    '@media (min-width: 640px) and (max-width: 867px) { .vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"] .vt-layer-panel { padding-bottom: 152px; scroll-padding-bottom: 152px; } }',
    '@media (min-width: 640px) and (max-width: 1279px) { .vt-map-page[data-vt-search-open="true"][data-vt-panel-open="true"] .vt-layer-panel { padding-bottom: 152px; scroll-padding-bottom: 152px; } }',
  ]) assert.ok(flat.includes(rule), rule);
  // …the same three cases in which the cluster folds to its buttons above 639 px
  for (const fold of [
    '@media (max-width: 1279px) { .vt-map-page[data-vt-analyst-open="true"] .vt-nav-fab { display: flex; }',
    '@media (min-width: 640px) and (max-width: 867px) { .vt-map-page[data-vt-timescrub-open="true"][data-vt-panel-open="true"] .vt-nav-fab { display: flex; }',
    '@media (max-width: 1279px) { .vt-map-page[data-vt-search-open="true"] .vt-nav-fab { display: flex; }',
  ]) assert.ok(flat.includes(fold), fold);
  assert.equal((css.match(/\.vt-nav-fab \{ display: flex; \}/g) || []).length, 4, "the phone rule and those three: a fifth place the pair is shown needs its own room in the sheet");
  // touch: the pill is a 44 px target too (the cluster's own coarse-pointer rule; the pill is a .vt-nav-btn)
  assert.match(css, /@media \(pointer: coarse\) \{\s*\.vt-nav-btn \{ width: 44px; height: 44px; \}/);
  // tokens only: no colour literal in the switch's own rules
  const mine = [...css.matchAll(/([^{}]*\.vt-nav-view[^{}]*)\{([^}]*)\}/g)];
  assert.ok(mine.length >= 8, `the switch's rules (${mine.length} found)`);
  for (const [, sel, body] of mine) assert.doesNotMatch(body, /#[0-9a-fA-F]{3,8}\b|rgba?\(/, `${sel.trim()} uses a colour literal`);
  assert.match(block(".vt-nav-view-opt[data-on]"), /color: var\(--flight-ink\); background: var\(--flight-accent-soft\); border-color: var\(--flight-accent\);/);
});

test("RATCHET: the pill costs the cluster no control at short heights (compact sooner, then tight)", () => {
  // Measured in the built page (desktop nav; the cluster's box is the viewport's height less 88 px), with a mouse and
  // on a touch screen: the cluster with the pill is 567.4 / 615.4 px in full, 486.6 / 534.6 px compact, 432.6 / 480.6 px
  // tight; before the pill it was 519.4 / 561.4 px in full and 442.6 / 484.6 px compact, with compact from 640 px down.
  const flat = css.replace(/\s+/g, " ");
  assert.ok(flat.includes("@media (max-height: 655px), (pointer: coarse) and (max-height: 703px) { .vt-nav-cluster { gap: 6px; } .vt-nav-cluster .vt-nav-lbl { display: none; } .vt-nav-compass { width: 72px; height: 72px; } }"));
  assert.ok(flat.includes("@media (max-height: 574px), (pointer: coarse) and (max-height: 622px) { .vt-nav-cluster { gap: 4px; } .vt-nav-compass { width: 52px; height: 52px; } .vt-nav-btncol { gap: 4px; padding: 4px; } .vt-nav-dpad { gap: 2px; padding: 4px; } }"));
  const box = (vh: number) => vh - 88;
  const now = (vh: number, coarse: boolean) => (vh <= (coarse ? 622 : 574) ? (coarse ? 480.6 : 432.6) : vh <= (coarse ? 703 : 655) ? (coarse ? 534.6 : 486.6) : coarse ? 615.4 : 567.4);
  const was = (vh: number, coarse: boolean) => (vh <= 640 ? (coarse ? 484.6 : 442.6) : coarse ? 561.4 : 519.4);
  for (const coarse of [false, true]) for (let vh = 400; vh <= 1200; vh++) {
    const cutNow = Math.max(0, now(vh, coarse) - box(vh)), cutWas = Math.max(0, was(vh, coarse) - box(vh));
    assert.ok(cutNow <= cutWas, `${coarse ? "touch" : "mouse"} at ${vh} px: cut by ${cutNow.toFixed(1)} px, was ${cutWas.toFixed(1)}`);
  }
  // the tight variant changes spacing and the dial only: no rule in it touches a button's size
  const tight = /@media \(max-height: 574px\), \(pointer: coarse\) and \(max-height: 622px\) \{([\s\S]*?)\n\}/.exec(css);
  assert.ok(tight);
  assert.doesNotMatch(tight[1], /\.vt-nav-btn\b|\.vt-nav-wide|\.vt-nav-view/);
});

test("RATCHET: the switch does not fade with the chrome (the owner keeps the nav cluster at rest); the Legend and the status line do", () => {
  assert.equal(CHROME_FADE_SELECTOR, ".vt-legend-float, .vt-map-statusbar");
  assert.doesNotMatch(CHROME_FADE_SELECTOR, /rail|globe|vt-nav|data-vt-nav|vt-map-fab|vt-map-search/);
  // no fade rule of any spelling reaches the cluster, the north-lock button or the switch
  assert.doesNotMatch(css, /\[data-vt-chrome="hidden"\][^{]*(?:vt-nav-|data-vt-nav|data-vt-globe)/);
});

test("RATCHET: the search field has the top-left corner the rail left, and ends short of the layers button", () => {
  const search = block(".vt-map-search");
  assert.match(search, /position: absolute; top: 12px; left: 12px; z-index: 13;/, "12 px in, the inset the rail used; it was 68 px beside the rail");
  // 12 + (100% - 80) = 68 px short of the right edge: 12 px clear of the layers button (12 + 44 from the edge)
  assert.match(search, /width: min\(360px, calc\(100% - 80px\)\);/);
  assert.match(css, /@media \(max-width: 767px\) \{\s*\.vt-map-search \{ width: calc\(100% - 80px\); \}\s*\.vt-map-search-sheet \{ position: absolute; left: 0; width: calc\(100vw - 80px\);/);
  // phone, layers sheet open: the field still ends 152 px short of the edge (12 + 100% - 164), clear of the header's three buttons
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-map-page\[data-vt-panel-open="true"\]:not\(\[data-vt-search-open="true"\]\) \.vt-map-search \{ width: min\(360px, calc\(100% - 164px\)\); \}\s*\}/);
  assert.equal(68 + (390 - 220), 12 + (390 - 164), "the same right edge as before the field moved (at 390: 238 px)");
  // nothing else is left at the rail's old spot: no other rule pins top 12 / left 12 at the page's corner
  assert.doesNotMatch(css, /\{[^}]*position: absolute; top: 12px; left: 12px;[^}]*width: 44px; height: 44px;/);
});
