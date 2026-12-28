// detailCard.test.ts — the one detail card's contract (owner 2026-12-15, by
// voice on his Galaxy S24: "one full card with all the information that you
// just scroll up and down, instead of the dropdowns", "have a show-the-map
// button", "when you click X I can't see where the airplane is", "a section of
// tracked logs, with a way to expand and scroll through all of them").
//
// Three layers: the pure helpers in lib/detailCard.ts; the stylesheet contract
// in index.css (read as source, like cardLayout.test.ts); and the page's own
// source (pages/datamap.tsx) for the parts that are wiring — which control
// clears the selection, and that every layer kind opens this one card. The
// rendered behaviour (sizes, overlaps, scroll, bar, far pan) is measured by
// the visual harness battery `--page detailcard`.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  CARD_FULL_QUERY, MIN_HIT_PX, TRIPS_PREVIEW,
  bodyShown, flightsOf, visibleTrips, fmtTripDuration, tripRoute, showAllLabel, isCardFull,
} from "./detailCard";

const css = readFileSync(new URL("../index.css", import.meta.url), "utf-8").replace(/\/\*[\s\S]*?\*\//g, "");
const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
const planned = readFileSync(new URL("../components/PlannedRoute.tsx", import.meta.url), "utf-8");

/** the declarations of the LAST rule whose selector is exactly `sel` (inside any @media) */
function block(sel: string): string {
  const i = css.lastIndexOf(sel + " {");
  assert.ok(i >= 0, `no rule for ${sel}`);
  const open = css.indexOf("{", i), close = css.indexOf("}", open);
  return css.slice(open + 1, close);
}
const has = (sel: string, re: RegExp) => assert.match(block(sel), re, `${sel} should match ${re}`);

// ── helpers ──────────────────────────────────────────────────────────────

test("the card's phone breakpoint is the card's own (< 768 px) and the hit floor is 44 px", () => {
  assert.equal(CARD_FULL_QUERY, "(max-width: 767px)");
  assert.equal(MIN_HIT_PX, 44);
  assert.equal(isCardFull(), false, "no window (server render / node): the side card");
});

test("a phone shows the body always; a wider screen follows its DETAILS expander", () => {
  assert.equal(bodyShown(true, false), true);
  assert.equal(bodyShown(true, true), true);
  assert.equal(bodyShown(false, false), false);
  assert.equal(bodyShown(false, true), true);
});

const trip = (start: number, extra: Record<string, unknown> = {}) => ({ start_t: start, duration_s: 3600, ...extra });

test("the flight log lists flights only, newest first", () => {
  const out = flightsOf([trip(100), trip(300), trip(200, { is_flight: false }), trip(250)]);
  assert.deepEqual(out.map((t) => t.start_t), [300, 250, 100]);
});

test("the newest TRIPS_PREVIEW rows show until Show all, then every flight", () => {
  const fl = Array.from({ length: 9 }, (_, i) => i);
  assert.equal(TRIPS_PREVIEW, 5);
  assert.deepEqual(visibleTrips(fl, false), [0, 1, 2, 3, 4]);
  assert.equal(visibleTrips(fl, true).length, 9);
  assert.equal(showAllLabel(9, false), "Show all 9 flights");
  assert.equal(showAllLabel(9, true), "Show fewer");
  assert.equal(showAllLabel(5, false), null, "nothing more to show: no control");
  assert.equal(showAllLabel(0, false), null);
});

test("a row says how long and from where to where — or nothing invented", () => {
  assert.equal(fmtTripDuration(5400), "1h30");
  assert.equal(fmtTripDuration(42 * 60), "42m");
  assert.equal(fmtTripDuration(-5), "0m");
  assert.equal(tripRoute({ start_t: 0, duration_s: 1, from_airport: { id: "KPHX" }, to_airport: { id: "KLAS" }, verified: true }), "KPHX → KLAS ✓");
  assert.equal(tripRoute({ start_t: 0, duration_s: 1, from_airport: { id: "KPHX" }, to_airport: { id: "KLAS" } }), "KPHX → KLAS");
  assert.equal(tripRoute({ start_t: 0, duration_s: 1, from_airport: { id: "KPHX" }, to_airport: null }), null);
});

// ── stylesheet: the phone page ───────────────────────────────────────────

const FULL = ".vt-map-page .vt-site-card.vt-card-full";
// THREE ZONES (owner brief "The aircraft card: Watch vs Follow", 2026-12-16: "Fixed header (identity + Watch +
// Follow), one scroll region for details ... No nested scroll areas"): the card's one scroller is the region
// under its header (.vt-card-scroll), on a phone and on the side card alike. The card box itself clips and never
// scrolls, and the header is fixed by being outside the region. lib/planeCardActions.test.ts pins the row.
const SCROLL = ".vt-card-scroll";

test("phone: the card fills the map area and its scroll region scrolls by itself, never chaining to the map", () => {
  const b = block(FULL);
  for (const side of ["left", "right", "top", "bottom"]) assert.match(b, new RegExp(`(^|[;\\s])${side}:\\s*0`), `${side}: 0`);
  assert.match(b, /max-height:\s*none/);
  assert.match(b, /(^|[;\s])overflow:\s*hidden/, "the page box clips; the region inside it scrolls");
  assert.match(b, /touch-action:\s*pan-y/);
  assert.match(b, /background:\s*#0b1322/, "opaque: no map text showing through the page");
  const r = block(SCROLL);
  assert.match(r, /overflow-y:\s*auto/);
  assert.match(r, /overscroll-behavior:\s*contain/);
  const fr = block(`${FULL} ${SCROLL}`);
  assert.match(fr, /overscroll-behavior:\s*contain/);
  assert.match(fr, /touch-action:\s*pan-y/);
});

test("phone: one scroll — nothing inside the card scrolls on its own, rows keep their height", () => {
  has(`${FULL} ${SCROLL} > *`, /flex-shrink:\s*0/);
  const i = css.lastIndexOf(`${FULL} .vt-card-detbody,`);
  assert.ok(i > 0);
  const rule = css.slice(i, css.indexOf("}", i));
  assert.match(rule, /\.vt-trips-list/);
  assert.match(rule, /max-height:\s*none/);
  assert.match(rule, /overflow:\s*visible/);
});

test("phone: the header is fixed above the scroll region (name, Show on map, close always in reach)", () => {
  // fixed by structure: the header is the card's own child, before the region and outside it, and keeps its height
  const cardAt = page.indexOf('className={`vt-site-card${cardFull ? " vt-card-full"');
  const head = page.indexOf('<div className="vt-site-card-head"', cardAt);
  const region = page.indexOf('<div className="vt-card-scroll om-sb" data-vt-card-scroll>', cardAt);
  assert.ok(cardAt > 0 && head > cardAt && region > head, "header first, then the scroll region");
  assert.ok(page.indexOf('data-vt-show-on-map aria-label="Show on map"', cardAt) < region, "Show on map is in the header, not in the region");
  assert.ok(page.indexOf('aria-label="Close details"', cardAt) < region, "close is in the header");
  assert.match(css, /\n\.vt-site-card-head \{[^}]*flex:\s*0 0 auto/, "the header keeps its height");
  assert.doesNotMatch(block(`${FULL} .vt-site-card-head`), /position:\s*sticky/, "nothing to stick to: the card box does not scroll");
  has(".vt-card-showmap", /min-height:\s*44px/);
});

test("phone: every control in the card is at least 44 px, icon buttons 44 × 44", () => {
  has(`${FULL} :is(button, a[href], [role="button"], select, input)`, /min-height:\s*44px/);
  const ib = block(`${FULL} .vt-icon-btn`);
  assert.match(ib, /width:\s*44px/);
  assert.match(ib, /height:\s*44px/);
  has(`${FULL} .vt-trip-row`, /min-height:\s*48px/);
  has(`${FULL} .vt-trip-more`, /min-height:\s*48px/);
  has(`${FULL} .vt-route-opt`, /min-height:\s*52px/);
});

test("phone: no label in the card under DESIGN.md's 11 px floor", () => {
  const i = css.indexOf(FULL + " {");
  const phoneBlock = css.slice(i);
  for (const m of phoneBlock.matchAll(/\.vt-card-full[^{]*\{([^}]*)\}/g)) {
    const f = /font-size:\s*([\d.]+)px/.exec(m[1]);
    if (f) assert.ok(Number(f[1]) >= 11, `a full-card rule sets ${f[1]}px: ${m[0].slice(0, 120)}`);
  }
});

test("phone: the selection bar sits along the bottom and the map's bottom chrome steps up for it", () => {
  const b = block(".vt-map-page .vt-site-card.vt-site-card-min.vt-card-bar");
  assert.match(b, /top:\s*auto/);
  assert.match(b, /bottom:\s*8px/);
  assert.match(b, /left:\s*8px/);
  assert.match(b, /right:\s*8px/);
  for (const sel of [".vt-flight-profile", ".vt-legend-float", ".vt-nav-fab", ".vt-map-statusbar"]) {
    assert.ok(css.includes(`.vt-map-page:has(.vt-card-bar) ${sel} {`), `${sel} must step up while the bar is there`);
  }
  has(".vt-card-bar .vt-icon-btn", /width:\s*48px/);
});

test("the folded card is a row (its old column rule stacked the pill's buttons)", () => {
  has(".vt-site-card.vt-site-card-min", /flex-direction:\s*row/);
});

// ── stylesheet: the side card ────────────────────────────────────────────

const SIDE = ".vt-map-page .vt-site-card:not(.vt-site-card-min):not(.vt-space-card)";

test("side card: one scroller inside the rounded box, a fixed header, below the map search", () => {
  const b = block(SIDE);
  assert.match(b, /(^|[;\s])overflow:\s*hidden/, "nothing paints outside the rounded card, and the box itself does not scroll");
  const r = block(SCROLL);
  assert.match(r, /overflow-x:\s*hidden/, "nothing paints outside the region sideways");
  assert.match(r, /overflow-y:\s*auto/);
  assert.match(r, /overscroll-behavior:\s*contain/);
  assert.match(r, /flex:\s*1 1 auto/, "the region takes the height the card has left");
  assert.match(r, /min-height:\s*0/);
  has(`${SIDE} ${SCROLL} > *`, /flex-shrink:\s*0/);
  // the header is the card's own child above the region (the phone test above pins the markup), no longer sticky
  assert.doesNotMatch(block(`${SIDE} > .vt-site-card-head`), /position:\s*sticky/);
  has(".vt-map-page .vt-site-card:not(.vt-space-card)", /top:\s*64px/);
});

// ── the route control: two halves that cannot overlap ────────────────────

test("route toggles are equal grid halves with a gap, the provenance on its own line", () => {
  const seg = block(".vt-route-seg");
  assert.match(seg, /display:\s*grid/);
  assert.match(seg, /grid-auto-columns:\s*minmax\(0,\s*1fr\)/);
  assert.match(seg, /gap:\s*8px/);
  has(".vt-route-row", /flex-direction:\s*column/);
  assert.match(planned, /className="vt-route-seg"[\s\S]*data-vt-plan-toggle[\s\S]*data-vt-flown-toggle[\s\S]*<\/div>\s*\{lines\.length > 0 && \(\s*<div data-vt-plan-provenance/,
    "both toggles inside the segment, the provenance after it");
});

// ── the page's wiring ────────────────────────────────────────────────────

/** the JSX of the button carrying `marker` */
function buttonWith(marker: string): string {
  const i = page.indexOf(marker);
  assert.ok(i > 0, `no ${marker} in datamap.tsx`);
  const start = page.lastIndexOf("<button", i);
  return page.slice(start, page.indexOf("</button>", i));
}

test("✕ on the card closes the CARD, never the selection", () => {
  const x = buttonWith('aria-label="Close details" title="Close the card');
  assert.match(x, /setDetailMin\(true\)/);
  assert.doesNotMatch(x, /setDetail\(null\)|clearTrail\(\)|stopSatFocus/);
});

test("only Clear selection (or Escape) ends the selection", () => {
  const c = buttonWith('aria-label="Clear selection"');
  assert.match(c, /setDetail\(null\)/);
  assert.match(c, /clearTrail\(\)/);
  assert.match(c, /stopSatFocusRef\.current\?\.\(\)/);
});

test("Show on map folds the card to the selection bar", () => {
  const s = buttonWith('data-vt-show-on-map aria-label="Show on map"');
  assert.match(s, /setDetailMin\(true\)/);
  assert.doesNotMatch(s, /setDetail\(null\)/);
});

test("a tap on empty map folds the card instead of dropping the selection", () => {
  const i = page.indexOf("TAP-AWAY DISMISS (2026-07-18 directive §1): a map click");
  const body = page.slice(i, page.indexOf("map.on(\"click\", onClick)", i));
  assert.match(body, /setDetailMin\(true\)/);
  assert.doesNotMatch(body, /setDetail\(null\)/);
});

test("a click on empty ground with a plane selected folds its card too (the plane click-off handler)", () => {
  const i = page.indexOf("CLICK-OFF DESELECT");
  assert.ok(i > 0);
  const body = page.slice(i, page.indexOf('map.on("click", onClickOff)', i));
  assert.match(body, /setDetailMin\(true\)/);
  const tail = body.slice(body.indexOf("__vtFeatClaim) { clearTrail(); return; }"));
  assert.doesNotMatch(tail.slice(tail.indexOf("return; }") + 9), /setDetail\(null\)|clearTrail\(\)/, "empty ground never drops the plane");
});

test("the DETAILS expander exists only on the side card; the phone page always renders its body", () => {
  assert.match(page, /\{!cardFull && \(\s*<button className="vt-card-details-toggle"/);
  assert.match(page, /\{bodyShown\(cardFull, detailsOpen\) && \(\s*<div className="vt-card-detbody/);
  // owner 2026-12-27 ("when you click on an object it sends you to it"): the card opens over the lower part of
  // the map so the object stays in view, and its handle opens the page (lib/cardSheet.ts). The page itself, as of
  // 2026-12-15, still has none: "Show on map" is the way back.
  assert.match(page, /\{cardFull && !cardPage && \(\s*<button className="vt-card-handle"/, "only the part-height card has a handle");
  assert.equal(page.match(/className="vt-card-handle"/g)!.length, 1);
});

// EVERY LAYER USES THE ONE CARD. The inventory (owner: "inventory them all first"): every kind a /data
// feature opens. Each goes through setDetail into the single card element below; there is no second card
// component and no MapLibre popup on the map page. (The Space View body and landing-site cards are the
// separate space frame, listed in the PR as the follow-up.)
const INVENTORY = [
  "site", "aircraft", "vessel", "powerplant", "substation", "transmission", "train", "fire", "gauge", "alert", "stormreport", "hurricane",
  "airportwx", "tidegauge", "criticalmineral", "refinery",
  "satellite", "coverage", "quake", "volcano", "buoy", "place", "superfund", "nuketest", "waterviolator", "pfas",
  "radiation", "nukeaccident", "nukefacility", "port", "celestial", "military_installation", "methaneplume",
  "camdplant", "faaairport", "flightrestriction", "borderwait", "coalminefeature", "coalterminal", "ironoremine",
  "ironsteelplant", "chemicalplant", "lngshipyard", "steelrawmaterials", "spaceweather", "nrcreactor",
  "cancercounty", "meteor", "cable", "platform", "datacenter", "pipeline", "windturbine", "dam", "commtower", "platereader", "boundary", "timezone", "line", "oceansensor", "gnsscloud", "classairspace", "airmonitor", "snowstation",
  "space_junk", "infraevent", "salinity",
];

test("every inventoried layer kind opens the one shared card", () => {
  const m = /interface Detail \{\s*kind:\s*([^;]+);/.exec(page);
  assert.ok(m, "the Detail kind union");
  const kinds = [...m![1].matchAll(/"([a-z_]+)"/g)].map((x) => x[1]);
  assert.deepEqual([...kinds].sort(), [...INVENTORY].sort(), "a new layer kind must be added to the inventory (and so to the PR's list)");
  const roots = page.match(/className=\{`vt-site-card\$\{cardFull \? " vt-card-full"/g) || [];
  assert.equal(roots.length, 1, "one full card element renders every kind");
  assert.doesNotMatch(page, /new maplibregl\.Popup|new Popup\(/, "no cramped map popups — features open the card");
});

// ── the card's sub-lists and the space cards (no dropdowns on a phone; finger-sized) ──

const planChanges = readFileSync(new URL("../components/PlanChanges.tsx", import.meta.url), "utf-8");
const airportTraffic = readFileSync(new URL("../components/AirportTraffic.tsx", import.meta.url), "utf-8");

for (const [name, src] of [["Plan changes", planChanges], ["Traffic", airportTraffic]] as const) {
  test(`${name}: open on the phone's full card, growing with the page (no expander, no inner scroll)`, () => {
    assert.match(src, /const full = useCardFull\(\);/);
    assert.match(src, /const open = openState \|\| /);
    assert.match(src, /\{full \? \(\s*<div\s+className="vt-flight-follow on" role="heading"/, "on a phone the toggle is a heading, not a dead button");
    assert.match(src, /maxHeight: full \? undefined : 148, overflowY: full \? "visible" : "auto"/);
    assert.match(src, /fontSize: full \? 12 : 10\.5/);
  });
}

test("space cards on a phone: finger-sized controls, no drag-only chrome, readable type", () => {
  const i = css.indexOf(".vt-map-page .vt-site-card.vt-space-card .vt-icon-btn {");
  assert.ok(i > 0);
  assert.match(css.slice(i, css.indexOf("}", i)), /width:\s*44px;\s*height:\s*44px/);
  assert.match(css, /\.vt-site-card\.vt-space-card a\[href\] \{[^}]*min-height:\s*44px/);
  assert.match(css, /\.vt-site-card\.vt-space-card \.vt-lock-btn,[^{]*\{\s*display:\s*none/);
});
