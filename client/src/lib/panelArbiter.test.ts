import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { boxesIntersect, boxInside, floatOrder, placeClear, shrinkToClear, FOLD_PX, PANEL_GAP, SHRINK_MIN_PX, DATA_PANELS } from "./panelArbiter.ts";
import { isPanelDragging, panelDragProps } from "./panelLayout.ts";

const B = (left: number, top: number, width: number, height: number) => ({ left, top, width, height });
// the map page at 1440 x 900 under the 56 px top bar
const PAGE = B(0, 56, 1440, 844);

test("boxesIntersect / boxInside: touching edges do not overlap; the gap counts", () => {
  assert.equal(boxesIntersect(B(0, 0, 10, 10), B(10, 0, 10, 10)), false);
  assert.equal(boxesIntersect(B(0, 0, 10, 10), B(9, 0, 10, 10)), true);
  assert.equal(boxesIntersect(B(0, 0, 10, 10), B(12, 0, 10, 10), 4), true);
  assert.equal(boxInside(B(0, 56, 10, 10), PAGE), true);
  assert.equal(boxInside(B(1435, 60, 10, 10), PAGE), false);
});

test("placeClear: the measured 1440 case — the open Legend over the open card goes to the nearest clear spot", () => {
  // harness on main: legend 18..290 x 422..836, card 68..420 x 68..833, altitude profile 0..1440 x 703..900
  const card = B(68, 68, 352, 765 - 130 - 8); // the card after it ends above the profile
  const profile = B(0, 703, 1440, 197);
  const legend = B(18, 422, 272, 414);
  const spot = placeClear(legend, [profile, card], PAGE)!;
  assert.ok(spot, "a spot exists");
  const at = { ...legend, left: spot.left, top: spot.top };
  assert.ok(![profile, card].some((o) => boxesIntersect(at, o)), JSON.stringify(spot));
  assert.ok(boxInside(at, PAGE));
  // nearest: right of the card, just above the profile
  assert.equal(spot.left, 68 + 352 + PANEL_GAP);
  assert.equal(spot.top, 703 - 414 - PANEL_GAP);
});

test("placeClear: where it is when nothing is in the way; null when there is no room", () => {
  const legend = B(500, 300, 272, 200);
  assert.deepEqual(placeClear(legend, [B(0, 56, 300, 300)], PAGE), { left: 500, top: 300 });
  // a phone with the sheet over all of it
  const phone = B(0, 56, 390, 788);
  assert.equal(placeClear(B(64, 60, 92, 46), [B(0, 56, 390, 788)], phone), null);
  // bigger than the page
  assert.equal(placeClear(B(0, 0, 2000, 10), [], PAGE), null);
});

test("placeClear: an off-page panel comes back inside", () => {
  const spot = placeClear(B(1300, 800, 272, 200), [], PAGE)!;
  assert.deepEqual(spot, { left: 1440 - 272, top: 900 - 200 });
});

test("shrinkToClear: a panel ends above what is below it; never under the minimum; not for an overlap above", () => {
  const profile = B(0, 703, 1440, 197);
  // the card 68..833 over the profile: it keeps its top and ends 8 px above it
  assert.equal(shrinkToClear(B(68, 68, 352, 765), [profile], PAGE), 703 - PANEL_GAP - 68);
  // the Time Machine 218..848 over the profile
  assert.equal(shrinkToClear(B(64, 218, 300, 630), [profile], PAGE), 703 - PANEL_GAP - 218);
  // too little room left: null
  assert.equal(shrinkToClear(B(64, 600, 300, 250), [profile], PAGE), null);
  // the obstacle is at its top (shrinking cannot help)
  assert.equal(shrinkToClear(B(64, 218, 300, 630), [B(0, 200, 400, 60)], PAGE), null);
  // only the page's bottom
  assert.equal(shrinkToClear(B(64, 218, 300, 800), [], PAGE), 900 - 218);
  assert.ok(SHRINK_MIN_PX >= 120);
});

test("the ranking on a phone: the profile dock and the open card first; buttons under a sheet step aside; the Legend, then a passing notice, last", () => {
  // 2026-12-27: panels that are boxes on a wide screen and sheets on a phone have an entry for each (`only`)
  const phone = DATA_PANELS.filter((p) => p.only !== "wide");
  const sel = phone.map((p) => p.selector);
  // 2026-12-17 (dc-1): the open card is two entries now. A phone's full-screen page (.vt-card-full) is a sheet
  // that is never touched; every other open card is the one that gets shorter. Was one entry,
  // ".vt-site-card:not(.vt-site-card-min)", which also cut the full page short above the dock lying under it.
  assert.deepEqual(sel, ['.vt-map-page[data-vt-search-open="true"] .vt-map-search', "[data-vt-flight-profile]",
    ".vt-fleet-panel", // 2026-12-29: the fleet's list is a sheet too, and its button steps aside with the others
    ".vt-site-card.vt-card-full:not(.vt-site-card-min)", ".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)", ".vt-map-fab", ".vt-fleet-fab", "[data-vt-nav-fab]", ".vt-nav-viewfab",
    '.vt-map-page:not([data-vt-search-open="true"]) .vt-map-search', ".vt-card-bar",
    // 2026-12-28: what stands top middle, the year bar, the chart card and the Google 3D button are known to it too
    '[data-vt-past-flight="map"]', ".vt-time-axis-badge", ".vt-time-axis-badge ~ .vt-sim-clock-chip", ".vt-nuke-timebar",
    ".vt-map-statusbar", ".vt-layer-panel", "[data-vt-analyst-panel]",
    "[data-vt-timescrub-panel]", "[data-vt-aero-card]", ".vt-site-card-min:not(.vt-card-bar)", ".vt-sat-tools", "[data-vt-nav]", "[data-vt-legend-float]", ".vt-g3d-open", ".vt-device-notice"]);
  const at = (q: string) => phone.find((p) => p.selector === q)!;
  assert.equal(at(".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)").move, undefined, "a phone's sheet is never moved");
  assert.equal(at(".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)").shrink, true, "it gets shorter and scrolls inside");
  const page = at(".vt-site-card.vt-card-full:not(.vt-site-card-min)");
  assert.deepEqual([page.shrink, page.move, page.hide], [undefined, undefined, undefined], "a phone's full-screen page is never shortened, moved or hidden");
  assert.equal(at(".vt-site-card-min:not(.vt-card-bar)").move, true, "its folded pill is");
  assert.equal(at(".vt-card-bar").move, undefined, "a phone's selection bar keeps the bottom edge");
  assert.equal(at("[data-vt-legend-float]").hide, true);
  // the scale / zoom line stood under the timeline and was hidden while a flight was open: it moves aside now
  assert.deepEqual([at(".vt-map-statusbar").move, at(".vt-map-statusbar").fit, at(".vt-map-statusbar").hide], [true, true, true]);
  assert.equal(at("[data-vt-nav]").phone, undefined, "the map controls are not moved on phones");
});

test("the ranking where cards are boxes: what is fixed stands, a pinned card makes way for it, and the user's boxes never disappear", () => {
  const wide = DATA_PANELS.filter((p) => p.only !== "phone");
  const rank = (q: string) => wide.findIndex((p) => p.selector === q);
  const CARD = ".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)";
  for (const q of ["[data-vt-flight-profile]", ".vt-layer-panel", ".vt-map-fab", '.vt-map-page:not([data-vt-search-open="true"]) .vt-map-search', ".vt-time-axis-badge"]) {
    assert.ok(rank(q) >= 0 && rank(q) < rank(CARD), `${q} outranks the card`);
  }
  for (const q of [CARD, "[data-vt-analyst-panel]", "[data-vt-timescrub-panel]"]) {
    const p = wide[rank(q)];
    assert.equal(p.float && p.move && p.shrink && !p.hide, true, `${q} moves, shortens and folds; it is never hidden for lack of room`);
    assert.ok(p.narrowTo! >= 220);
  }
  assert.ok(FOLD_PX >= 44, "a folded box's bar can be pressed with a finger");
});

test("top middle and bottom middle: what met there is ranked, so one makes way for the other", () => {
  const wide = DATA_PANELS.filter((p) => p.only !== "phone");
  const rank = (q: string) => { const i = wide.findIndex((p) => p.selector === q); assert.ok(i >= 0, q); return i; };
  const under = (low: string, high: string) => { assert.ok(rank(high) < rank(low), `${low} makes way for ${high}`); assert.equal(wide[rank(low)].move, true, low); };
  const CHART = "[data-vt-aero-card]", SIM = ".vt-time-axis-badge ~ .vt-sim-clock-chip";
  for (const top of ['[data-vt-past-flight="map"]', ".vt-time-axis-badge", SIM, '.vt-map-page:not([data-vt-search-open="true"]) .vt-map-search', ".vt-layer-panel"]) under(CHART, top);
  under(SIM, ".vt-time-axis-badge");
  under(".vt-sat-tools", ".vt-nuke-timebar");
  under(".vt-map-statusbar", ".vt-nuke-timebar");
  for (const dock of ["[data-vt-flight-profile]", ".vt-nuke-timebar", ".vt-sat-tools"]) under(".vt-g3d-open", dock);
  // the search field ends at 372 px, the 380 px chart card is centred: at 1147 px and less it stands under the field
  assert.ok(1148 / 2 - 190 >= 372 + 8);
  const css = readFileSync(new URL("../mapTidy.css", import.meta.url), "utf8");
  assert.match(css, /@media \(max-width: 1147px\) \{\s*\.vt-aero-card, \.vt-aero-card-below-axis \{ top: 66px; \}/);
  assert.match(css, /\.vt-map-page:has\(\.vt-nuke-timebar\) \.vt-sat-tools \{ bottom: 72px; \}/);
});

test("floatOrder: a raised box takes the room first; everything else keeps its rank", () => {
  const ps = [{ float: false }, { float: true }, {}, { float: true }, { float: true }];
  assert.deepEqual(floatOrder(ps, () => 0), [0, 1, 2, 3, 4]);
  assert.deepEqual(floatOrder(ps, (i) => (i === 4 ? 2 : i === 3 ? 1 : 0)), [0, 4, 2, 3, 1]);
});

test("shrinkToClear: room can be kept free under a box for the bar of one that has none", () => {
  const dock = B(0, 700, 1440, 200);
  assert.equal(shrinkToClear(B(68, 100, 300, 650), [dock], PAGE, PANEL_GAP, SHRINK_MIN_PX + 48), 700 - PANEL_GAP - 100);
  assert.equal(shrinkToClear(B(68, 500, 300, 400), [dock], PAGE, PANEL_GAP, SHRINK_MIN_PX + 48), null, "less than the least height plus the bar");
});

test("isPanelDragging: true from a grip press until release (the arbiter waits for the hand)", () => {
  const g = globalThis as { window?: unknown };
  const had = "window" in g;
  g.window = { innerWidth: 1440 };
  try {
    const el = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 10, height: 10 }), offsetParent: null, style: {}, setAttribute() {}, removeAttribute() {} } as unknown as HTMLElement;
    const d = panelDragProps("t", () => el, () => false);
    const ev = { clientX: 1, clientY: 1, pointerId: 1, target: null, preventDefault() {} };
    assert.equal(isPanelDragging(), false);
    d.onPointerDown(ev);
    assert.equal(isPanelDragging(), true);
    d.onPointerCancel(ev);
    assert.equal(isPanelDragging(), false);
  } finally {
    if (!had) delete g.window;
  }
});

// dc-1 (2026-12-17): the panel arbiter, merged as v1.0.1752, cut a phone's full-screen card short above the
// altitude/time dock that lies UNDER that page (the detail-card battery: "the card does not fill the map area
// (card b 725, map b 780)"). Two things keep that from returning: the page is its own never-touched entry in the
// ranking (asserted with the ranking above), and the dock is not laid out while the page covers it.
test("a phone's full-screen card is not shortened for the dock beneath it, and the dock is hidden while the page is up", () => {
  const css = readFileSync(new URL("../index.css", import.meta.url), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ");
  assert.ok(css.includes('.vt-map-page:has(.vt-site-card.vt-card-full:not(.vt-site-card-min)) .vt-flight-profile { visibility: hidden; }'));
  // the page really is drawn over the dock: its z-index is the higher one
  const zPage = Number(/\.vt-map-page \.vt-site-card\.vt-card-full \{[^}]*z-index: (\d+);/.exec(css)![1]);
  const zDock = Number(/\.vt-flight-profile \{[^}]*z-index: (\d+);/.exec(css)![1]);
  assert.ok(zPage > zDock, `page ${zPage} over dock ${zDock}`);
  // the arbiter does not see a hidden panel (so nothing is cut for it)
  const src = readFileSync(new URL("./panelArbiter.ts", import.meta.url), "utf8");
  assert.match(src, /if \(cs\.display === "none" \|\| cs\.visibility === "hidden"\) return null;/);
});
