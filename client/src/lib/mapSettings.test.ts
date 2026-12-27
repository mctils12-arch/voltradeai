// Map settings popover: where it goes and when it opens and closes (lib/mapSettings.ts), and the source ratchets
// that keep the settings where the owner put them (2026-12-16: "Style presets, fullscreen, units, exaggeration:
// one settings popover behind a gear in the layers sheet").
// Run: npx tsx --test client/src/lib/mapSettings.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SETTINGS_GAP, SETTINGS_MARGIN, placeSettingsPopover, settingsStep, type Box } from "./mapSettings.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (rel: string) => fs.readFileSync(path.join(here, rel), "utf8");
const bottom = (b: Box) => b.top + b.height;
const right = (b: Box) => b.left + b.width;
const overlaps = (a: Box, b: Box) => a.left < right(b) && right(a) > b.left && a.top < bottom(b) && bottom(a) > b.top;

// ── placement ───────────────────────────────────────────────────────────────
// container = the layers column (320 px wide when the sheet is open)
const SIZE = { width: 304, height: 420 };
const DESKTOP = { width: 320, height: 844 };
const gearDesktop: Box = { left: 244, top: 12, width: 32, height: 32 };

test("desktop: opens below the gear, a gap under it, inside the sheet, at its own height", () => {
  const p = placeSettingsPopover({ anchor: gearDesktop, container: DESKTOP, size: SIZE });
  assert.equal(p.side, "below");
  assert.equal(p.top, bottom(gearDesktop) + SETTINGS_GAP);
  assert.equal(p.left, SETTINGS_MARGIN, "304 px in a 320 px column: pulled back to the margin");
  assert.equal(p.maxWidth, 320 - 2 * SETTINGS_MARGIN);
  assert.equal(p.scroll, false);
  assert.ok(p.maxHeight >= SIZE.height);
  const box: Box = { left: p.left, top: p.top, width: SIZE.width, height: SIZE.height };
  assert.ok(!overlaps(box, gearDesktop), "never over the gear");
  assert.ok(right(box) <= DESKTOP.width - SETTINGS_MARGIN && bottom(box) <= DESKTOP.height - SETTINGS_MARGIN);
});

test("its right edge follows the gear's when there is room, and it never leaves the container", () => {
  const wide = { width: 900, height: 700 };
  const gear: Box = { left: 500, top: 10, width: 32, height: 32 };
  const p = placeSettingsPopover({ anchor: gear, container: wide, size: SIZE });
  assert.equal(p.left + SIZE.width, right(gear), "right edges together");
  const nearLeft = placeSettingsPopover({ anchor: { left: 20, top: 10, width: 32, height: 32 }, container: wide, size: SIZE });
  assert.equal(nearLeft.left, SETTINGS_MARGIN, "a gear near the left edge: the popover is pulled back inside");
  const narrow = placeSettingsPopover({ anchor: { left: 200, top: 10, width: 44, height: 44 }, container: { width: 260, height: 700 }, size: SIZE });
  assert.equal(narrow.maxWidth, 260 - 2 * SETTINGS_MARGIN, "a column narrower than the popover caps its width");
  assert.equal(narrow.left, SETTINGS_MARGIN);
});

test("phone: it stops short of the search field over the sheet's header and of the north-lock button below", () => {
  // 390x844 phone: the page is 724 px tall; the column starts at x=70
  const phone = { width: 320, height: 724 };
  const gear: Box = { left: 220, top: 14, width: 44, height: 44 };
  const search: Box = { left: -2, top: 12, width: 170, height: 44 };      // over the header row, left of the buttons
  const navFab: Box = { left: 264, top: 584, width: 44, height: 44 };     // drawn above the sheet near its bottom
  const tall = { width: 304, height: 640 };
  const p = placeSettingsPopover({ anchor: gear, container: phone, size: tall, keepClear: [search, navFab] });
  assert.equal(p.side, "below");
  assert.equal(p.top, Math.max(bottom(gear), bottom(search)) + SETTINGS_GAP);
  assert.equal(p.maxHeight, navFab.top - SETTINGS_GAP - p.top, "it ends a gap above the north-lock button");
  assert.equal(p.scroll, true, "taller than the room: it scrolls inside");
  const box: Box = { left: p.left, top: p.top, width: 304, height: p.maxHeight };
  for (const k of [search, navFab, gear]) assert.ok(!overlaps(box, k), "covers none of them");
  // a control in other columns is not in its way
  const elsewhere: Box = { left: 400, top: 300, width: 44, height: 44 };
  const q = placeSettingsPopover({ anchor: gear, container: phone, size: tall, keepClear: [elsewhere] });
  assert.equal(q.maxHeight, phone.height - SETTINGS_MARGIN - q.top);
  // a box with no size (display: none) is ignored
  const r = placeSettingsPopover({ anchor: gear, container: phone, size: tall, keepClear: [{ left: 0, top: 300, width: 0, height: 0 }] });
  assert.equal(r.maxHeight, q.maxHeight);
});

test("the gear scrolled out of the sheet's view: the popover stays on the page, under the search field, with room", () => {
  const phone = { width: 320, height: 724 };
  const gone: Box = { left: 220, top: -300, width: 44, height: 44 };
  const search: Box = { left: -2, top: 12, width: 170, height: 44 };
  const p = placeSettingsPopover({ anchor: gone, container: phone, size: SIZE, keepClear: [search] });
  assert.equal(p.side, "below");
  assert.equal(p.top, bottom(search) + SETTINGS_GAP, "the first free span that holds it starts under the search field");
  assert.ok(p.maxHeight >= SIZE.height && !p.scroll);
  assert.ok(p.top + SIZE.height <= phone.height - SETTINGS_MARGIN);
  const noSearch = placeSettingsPopover({ anchor: gone, container: phone, size: SIZE });
  assert.equal(noSearch.top, SETTINGS_MARGIN);
  assert.equal(noSearch.side, "below");
});

test("no span holds it whole: it takes the roomiest one and scrolls inside, never a sliver between two controls", () => {
  const phone = { width: 320, height: 724 };
  const gear: Box = { left: 220, top: 14, width: 44, height: 44 };
  const a: Box = { left: 100, top: 100, width: 60, height: 40 };   // 36 px under the gear's row
  const b: Box = { left: 100, top: 500, width: 60, height: 40 };
  const p = placeSettingsPopover({ anchor: gear, container: phone, size: { width: 304, height: 500 }, keepClear: [a, b] });
  assert.equal(p.side, "below");
  assert.equal(p.top, bottom(a) + SETTINGS_GAP, "between the two controls: the roomiest span");
  assert.equal(p.maxHeight, b.top - SETTINGS_GAP - p.top);
  assert.equal(p.scroll, true);
});

test("it opens above the gear only when it cannot fit below and there is more room above; never over the gear", () => {
  const c = { width: 320, height: 700 };
  const low: Box = { left: 244, top: 600, width: 32, height: 32 };
  const p = placeSettingsPopover({ anchor: low, container: c, size: SIZE });
  assert.equal(p.side, "above");
  assert.equal(p.top + SIZE.height, low.top - SETTINGS_GAP);
  assert.ok(p.top >= SETTINGS_MARGIN);
  // taller than the room above: capped, scrolls, still ends a gap above the gear
  const huge = placeSettingsPopover({ anchor: low, container: c, size: { width: 304, height: 900 } });
  assert.equal(huge.side, "above");
  assert.equal(huge.scroll, true);
  assert.equal(huge.top, SETTINGS_MARGIN);
  assert.equal(huge.top + huge.maxHeight, low.top - SETTINGS_GAP);
  // fits below: stays below even with more room above
  const mid: Box = { left: 244, top: 400, width: 32, height: 32 };
  const small = placeSettingsPopover({ anchor: mid, container: c, size: { width: 304, height: 200 } });
  assert.equal(small.side, "below");
});

// ── open / close ────────────────────────────────────────────────────────────
test("the gear opens it with focus going in, and closes it with focus back on the gear", () => {
  assert.deepEqual(settingsStep(false, { kind: "gear" }), { open: true, focus: "popover", consumed: true });
  assert.deepEqual(settingsStep(true, { kind: "gear" }), { open: false, focus: "gear", consumed: true });
});

test("Escape closes it, returns focus to the gear, and goes no further; with it closed Escape is not its business", () => {
  assert.deepEqual(settingsStep(true, { kind: "escape" }), { open: false, focus: "gear", consumed: true });
  assert.deepEqual(settingsStep(false, { kind: "escape" }), { open: false, focus: null, consumed: false });
});

test("a press outside closes it and the press still reaches its target; a press inside, or on the gear, does not", () => {
  assert.deepEqual(settingsStep(true, { kind: "press", inPopover: false, onGear: false }), { open: false, focus: "gear-if-lost", consumed: false });
  assert.deepEqual(settingsStep(true, { kind: "press", inPopover: true, onGear: false }), { open: true, focus: null, consumed: false });
  assert.deepEqual(settingsStep(true, { kind: "press", inPopover: false, onGear: true }), { open: true, focus: null, consumed: false }, "the gear's own click toggles it");
  assert.deepEqual(settingsStep(false, { kind: "press", inPopover: false, onGear: false }), { open: false, focus: null, consumed: false });
});

test("it closes with the layers sheet", () => {
  assert.deepEqual(settingsStep(true, { kind: "sheet-closed" }), { open: false, focus: null, consumed: false });
});

// ── source ratchets ─────────────────────────────────────────────────────────
const page = read("../pages/datamap.tsx");
const shell = read("../components/MapSettings.tsx");
const css = read("../index.css").replace(/\/\*[\s\S]*?\*\//g, "");
const slice = (from: string, to: string) => {
  const a = page.indexOf(from);
  assert.ok(a >= 0, `"${from}" is in datamap.tsx`);
  const b = page.indexOf(to, a + from.length);
  assert.ok(b > a, `"${to}" follows it`);
  return page.slice(a, b);
};
const rows = slice("const renderMapSettings = () => {", "const renderOnNow = () => {");
const panelTop = slice('<div className="vt-layer-panel om-sb" role="region" aria-label="Map layers">', "{PANEL_GROUPS.flatMap((g) => {");

test("RATCHET: the fullscreen and style buttons do not return to the rail", () => {
  // 2026-12-16, later the same day: the rail itself is gone. Was: exactly one rail button, the 2D/3D switch. Now
  // the stronger pair: no rail button of any kind, and the 2D/3D switch is the navigation cluster's
  // (lib/viewSwitch.test.ts pins every form it takes there).
  assert.equal((page.match(/data-vt-rail-btn/g) || []).length, 0, "no rail button of any kind");
  assert.match(page, /<MapNavCluster\s[^>]*?viewSwitch=\{\{ globeOn, support: globeSupport, onToggle: toggleGlobe \}\}/, "…the 2D/3D switch is in the navigation cluster");
  assert.match(read("../components/MapNavCluster.tsx"), /<button type="button" data-vt-globe=\{form\}/);
  assert.doesNotMatch(page, /data-vt-rail-btn="(?:fullscreen|style)"/);
  for (const dead of ["vt-map-fs-btn", "vt-preset-switch", "vt-preset-chip", "vt-preset-pop", "RailMenu", "presetOpen", "vt-rail-menu"]) {
    assert.ok(!page.includes(dead), `datamap.tsx still carries ${dead}`);
  }
  // exactly one fullscreen control in the page, and it is a row of the popover
  assert.equal((page.match(/data-vt-fullscreen/g) || []).length, 1);
  assert.ok(rows.includes("data-vt-fullscreen"), "the fullscreen toggle is in Map settings");
  // …and no orphaned rules, files or selectors for what left
  assert.doesNotMatch(css, /\.vt-map-fs-btn|\.vt-preset-switch|\.vt-preset-chip|\.vt-preset-pop|\.vt-rail-menu|\.vt-rail-flyout/);
  for (const gone of ["../components/RailMenu.tsx", "./railFlyout.ts"]) {
    assert.ok(!fs.existsSync(path.join(here, gone)), `${gone} has no caller left and is deleted`);
  }
  // no hole where the fullscreen button was. Was: the globe button took the top slot (top 12, left 12). The globe
  // button's rule left with the rail, so the slot's holder is asserted instead: the search field, at the same inset.
  assert.doesNotMatch(css, /\.vt-map-globe-btn/, "the rail button's rule is gone with the button");
  const search = /(?:^|\})\s*\.vt-map-search\s*\{([^}]*)\}/.exec(css);
  assert.ok(search);
  assert.match(search[1], /top:\s*12px;\s*left:\s*12px/);
});

test("RATCHET: no settings row returns to the top of the layers panel; the gear is in its head", () => {
  assert.doesNotMatch(panelTop, /vt-units-toggle|time-display-toggle|vt-credits-link|data-vt-terrain-exag|vt-preset-pill-on|setUnits\(|setTimeMode\(/);
  assert.match(panelTop, /<MapSettingsButton open=\{settingsOpen\} onOpenChange=\{setSettingsOpen\} btnRef=\{settingsBtnRef\} \/>/);
  // the gear sits in the head's button group, between "about data labels" and close
  const head = panelTop.slice(panelTop.indexOf('<div className="vt-layer-panel-head">'), panelTop.indexOf("{showRawInfo && ("));
  const order = ['aria-label="About data labels"', "<MapSettingsButton", 'aria-label="Collapse layers panel"'].map((x) => head.indexOf(x));
  assert.ok(order.every((x) => x > 0) && order[0] < order[1] && order[1] < order[2], "info, gear, close");
  // the exaggeration slider left the Terrain layer's row too: one slider in the page, in the popover
  assert.equal((page.match(/data-vt-terrain-exag/g) || []).length, 1);
  assert.ok(rows.includes("data-vt-terrain-exag"));
});

test("RATCHET: the popover holds the six entries, in the owner's order, each the control that stood elsewhere", () => {
  const order = ['data-vt-setting="units"', 'data-vt-setting="time"', 'data-vt-setting="style"', 'data-vt-setting="exaggeration"',
    'data-vt-setting="fullscreen"', 'data-vt-setting="credits"'].map((x) => rows.indexOf(x));
  assert.ok(order.every((x) => x > 0), "all six rows");
  assert.deepEqual([...order].sort((a, b) => a - b), order, "units, time, map style, terrain exaggeration, fullscreen, credits");
  for (const label of ["Units", "Time", "Map style", "Terrain exaggeration", "Fullscreen"]) {
    assert.ok(rows.includes(`<span className="vt-map-settings-label"${label === "Terrain exaggeration" ? ' id="vt-map-settings-exag-label"' : ""}>${label}</span>`), `a plain label: ${label}`);
  }
  // units: lib/units, both systems
  assert.match(rows, /\[\["imperial", "mi · °F"\], \["metric", "km · °C"\]\] as const/);
  assert.match(rows, /onClick=\{\(\) => setUnits\(id\)\}/);
  // time: lib/timeDisplay, the three modes, the hook the flight ETA wiring test looks for
  assert.match(rows, /data-testid="time-display-toggle"/);
  assert.match(rows, /\(\["local", "zulu", "dest"\] as const\)/);
  assert.match(rows, /onClick=\{\(\) => setTimeMode\(id\)\}/);
  // map style: the four base styles and the five chart views the rail's menu offered
  for (const id of ["natural", "daily", "night", "minimal", "satellite", "sectional", "tac", "ifrlow", "ifrhigh"]) assert.ok(rows.includes(`["${id}", "`), `style option ${id}`);
  assert.match(rows, /onClick=\{\(\) => setMapPreset\(id\)\}/);
  assert.match(rows, /onClick=\{\(\) => dispatchAero\(\{ type: "setView", view: id \}\)\}/);
  // terrain exaggeration: the same slider and handler; disabled with the reason while 3D terrain is off, never hidden
  assert.match(rows, /type="range" min=\{TERRAIN_EXAG_MIN\} max=\{maxExag\} step=\{0\.1\}\s+value=\{terrainExag\}\s+disabled=\{!terrainOn\}/);
  assert.match(rows, /const v = Math\.min\(maxExag, Number\(e\.target\.value\)\);\s+setTerrainExag\(v\);/);
  assert.match(rows, /map\.setTerrain\(\{ source: \(t as any\)\.source, exaggeration: vv \} as any\)/);
  assert.match(rows, /\{!terrainOn && \(\s*<span className="vt-map-settings-note" role="note" id="vt-map-settings-exag-off" data-vt-exag-off>/);
  // fullscreen: the same state
  assert.match(rows, /aria-pressed=\{fullscreen\}\s+onClick=\{\(\) => setFullscreen\(\(v\) => !v\)\}/);
  // credits: the same link, in a new tab
  assert.match(rows, /<a className="vt-credits-link" href=\{CREDITS_PATH\} target="_blank" rel="noopener"\s+title="[^"]+">Credits<\/a>/);
});

test("RATCHET: the gear is a real button with a name and a popup state; the popover is a named dialog beside the sheet", () => {
  assert.match(shell, /aria-label="Map settings" title="Map settings"/);
  assert.match(shell, /aria-haspopup="dialog" aria-expanded=\{open\} aria-controls=\{open \? MAP_SETTINGS_POP_ID : undefined\}/);
  assert.match(shell, /role="dialog" aria-label="Map settings"/);
  // positioned from layout and a ResizeObserver, never from a map event (Law I)
  assert.doesNotMatch(shell, /\.on\(\s*["'](?:move|moveend|zoom|zoomend|rotate|pitch|idle|render)["']/);
  assert.match(shell, /new ResizeObserver\(place\)/);
  // a sibling of the sheet inside the layers column, mounted only while both are open
  const col = slice('<div className="vt-map-controls">', '<div className="vt-layer-panel om-sb"');
  assert.match(col, /\{panelOpen && settingsOpen && \(\s*<MapSettingsPopover onOpenChange=\{setSettingsOpen\} btnRef=\{settingsBtnRef\}>\s*\{renderMapSettings\(\)\}/);
  assert.match(page, /useEffect\(\(\) => \{ if \(!panelOpen\) setSettingsOpen\(false\); \}, \[panelOpen\]\);/, "it closes with the sheet");
});

test("RATCHET: below 768 px every control in the popover is a 44 px target, and the phone search field clears the sheet's header buttons", () => {
  const phone = /@media \(max-width: 767px\) \{\s*\.vt-map-settings-pop \.vt-preset-pill \{ min-height: 44px; min-width: 44px; \}\s*\.vt-map-settings-pop \.vt-credits-link \{ min-height: 44px; min-width: 44px; justify-content: center; \}\s*\.vt-map-settings-pop \.vt-field-slider input\[type="range"\] \{ min-height: 44px; \}\s*\}/;
  assert.match(css, phone);
  // the field starts at 12 px since the rail left (it was 68 px, and 100% - 220px): its right edge is where it was,
  // 152 px short of the page's (12 + 100% - 164 = 68 + 100% - 220), so the header's three buttons stay uncovered
  assert.match(css, /@media \(max-width: 639px\) \{\s*\.vt-map-page\[data-vt-panel-open="true"\]:not\(\[data-vt-search-open="true"\]\) \.vt-map-search \{ width: min\(360px, calc\(100% - 164px\)\); \}\s*\}/);
  assert.match(css, /(?:^|\})\s*\.vt-map-search \{\s*position: absolute; top: 12px; left: 12px;/);
  assert.equal(12 - 164, 68 - 220);
});

test("the chosen pill keeps its dark words under the pointer: a phone button stays in :hover after a tap", () => {
  assert.match(css, /\.vt-preset-pill:not\(\.vt-preset-pill-on\):hover \{ color: var\(--accent-bright\); \}/);
  assert.doesNotMatch(css, /\.vt-preset-pill:hover/, "it would outrank .vt-preset-pill-on: light blue words on blue");
});
