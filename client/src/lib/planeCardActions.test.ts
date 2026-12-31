// The plane card's action row (lib/planeCardActions.ts): what Watch and Follow say in each state, how much room
// the side card has above the docked altitude/time panel, and the SOURCE RATCHETS that keep the row where the
// owner put it ("The aircraft card: Watch vs Follow", 2026-12-16: "They are independent toggles with clear on/off
// states, side by side in one fixed action row at the top of the card that never scrolls away"; "Fixed header
// (identity + Watch + Follow), one scroll region for details ... No nested scroll areas").
// The rendered behaviour (both controls on one row, on top, outside the scroll region, 44 px on a phone, the card
// clear of the panel, for a simulated 35 minutes) is measured by the visual harness battery `--page longwatch`.
// Run: npx tsx --test client/src/lib/planeCardActions.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  CARD_MIN_ROOM_PX, CARD_PANEL_GAP_PX, FOLLOW_LABEL, WATCH_LABEL,
  panelBesideCard, cardRoomAbove, followToggle, planeActionRow, watchToggle,
} from "./planeCardActions.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (rel: string) => fs.readFileSync(path.join(here, rel), "utf8");

const HEX = "a685d1";

// ── the rule: Watch ─────────────────────────────────────────────────────────
test("Watch off: an outline that says Watch; a press saves the plane", () => {
  const w = watchToggle({ hex: HEX, watched: false });
  assert.deepEqual({ enabled: w.enabled, pressed: w.pressed, lit: w.lit, label: w.label }, { enabled: true, pressed: false, lit: false, label: "Watch" });
  assert.match(w.title, /watch list/);
});

test("Watch on: filled, says Watching, and its title says a press removes it", () => {
  const w = watchToggle({ hex: HEX, watched: true });
  assert.deepEqual({ enabled: w.enabled, pressed: w.pressed, lit: w.lit, label: w.label }, { enabled: true, pressed: true, lit: true, label: "Watching" });
  assert.match(w.title, /remove/);
});

test("Watch without a 24-bit ICAO address: disabled, never lit, and the title says why", () => {
  // the watch list keys on the address (lib/air/watchlist.ts normalizeHex): without one a press would do nothing
  for (const hex of ["", "~2b91c4", "abc", "zzzzzz"]) {
    const w = watchToggle({ hex, watched: false });
    assert.equal(w.enabled, false, hex);
    assert.equal(w.pressed, false);
    assert.equal(w.lit, false);
    assert.equal(w.label, WATCH_LABEL.noAddress);
    assert.match(w.title, /no 24-bit ICAO address/);
  }
});

// ── the rule: Follow ────────────────────────────────────────────────────────
test("Follow with a track: off is an outline that says Follow, on is filled and says Following", () => {
  const off = followToggle({ hasTrack: true, following: false });
  assert.deepEqual({ enabled: off.enabled, pressed: off.pressed, lit: off.lit, label: off.label }, { enabled: true, pressed: false, lit: false, label: "Follow" });
  const on = followToggle({ hasTrack: true, following: true });
  assert.deepEqual({ enabled: on.enabled, pressed: on.pressed, lit: on.lit, label: on.label }, { enabled: true, pressed: true, lit: true, label: "Following" });
  assert.match(on.title, /release/);
});

test("Follow without a track: shown disabled with the reason, never hidden, never drawn lit", () => {
  const none = followToggle({ hasTrack: false, following: false });
  assert.equal(none.enabled, false);
  assert.equal(none.lit, false);
  assert.equal(none.pressed, false);
  assert.equal(none.label, FOLLOW_LABEL.noTrack);
  assert.match(none.title, /two or more positions/);
  assert.match(none.title, /nothing to follow/);
  // a pick arms Follow as its fly-in lands, which can be before the track is read: the state is real, the camera
  // is not following yet, so the toggle is pressed but not lit and says it is waiting
  const armed = followToggle({ hasTrack: false, following: true });
  assert.equal(armed.enabled, false);
  assert.equal(armed.pressed, true, "aria-pressed stays the toggle's real state");
  assert.equal(armed.lit, false, "not drawn as following while the camera has nothing to follow");
  assert.equal(armed.label, FOLLOW_LABEL.waiting);
  assert.match(armed.title, /waiting for this aircraft's track/);
});

test("on and off never read the same: a person can tell them apart without a hint", () => {
  assert.notEqual(WATCH_LABEL.on, WATCH_LABEL.off);
  assert.notEqual(FOLLOW_LABEL.on, FOLLOW_LABEL.off);
  const labels = [...Object.values(WATCH_LABEL), ...Object.values(FOLLOW_LABEL)];
  assert.equal(new Set(labels).size, labels.length, "every state of either toggle has its own words");
  for (const following of [true, false]) for (const hasTrack of [true, false]) {
    const f = followToggle({ hasTrack, following });
    assert.equal(f.lit, f.enabled && f.pressed, "filled means on AND in effect");
    assert.ok(f.title.length > 10);
  }
});

// ── the rule: independence ──────────────────────────────────────────────────
test("toggling Watch never changes what Follow shows, and the reverse", () => {
  for (const hasTrack of [true, false]) for (const following of [true, false]) {
    const a = planeActionRow({ hex: HEX, watched: false, hasTrack, following });
    const b = planeActionRow({ hex: HEX, watched: true, hasTrack, following });
    assert.deepEqual(a.follow, b.follow, `Follow is the same watched or not (track ${hasTrack}, following ${following})`);
    assert.notDeepEqual(a.watch, b.watch);
  }
  for (const hex of [HEX, ""]) for (const watched of [true, false]) {
    const seen = new Set<string>();
    for (const hasTrack of [true, false]) for (const following of [true, false]) {
      seen.add(JSON.stringify(planeActionRow({ hex, watched, hasTrack, following }).watch));
    }
    assert.equal(seen.size, 1, `Watch is the same whatever Follow is (hex "${hex}", watched ${watched})`);
  }
});

// ── the rule: room above the docked panel ───────────────────────────────────
test("the card in its own spot ends 12 px above the panel", () => {
  // 1440 x 900: the map page is 844 tall, the open panel 197, the card's top 64
  const r = cardRoomAbove({ cardTop: 64, panelTop: 647 });
  assert.equal(CARD_PANEL_GAP_PX, 12);
  assert.deepEqual(r, { maxHeight: 571, top: null });
  // the panel folded to its strip (51 px): the card gets the room back
  assert.deepEqual(cardRoomAbove({ cardTop: 64, panelTop: 793 }), { maxHeight: 717, top: null });
});

test("a scaled card is measured as drawn: its max-height shrinks by the scale", () => {
  const r = cardRoomAbove({ cardTop: 64, panelTop: 647, scale: 1.2 });
  assert.equal(r.maxHeight, Math.floor(571 / 1.2));
  assert.equal(r.top, null);
  // a bad scale is read as none
  for (const scale of [0, -1, NaN, Infinity]) assert.equal(cardRoomAbove({ cardTop: 64, panelTop: 647, scale }).maxHeight, 571);
});

test("a card dragged too low is lifted so its header and action row stay above the panel", () => {
  assert.equal(CARD_MIN_ROOM_PX, 200);
  const r = cardRoomAbove({ cardTop: 600, panelTop: 647 });
  assert.deepEqual(r, { maxHeight: 200, top: 435 });
  // one that already has the room is left where the user put it
  assert.equal(cardRoomAbove({ cardTop: 300, panelTop: 647 }).top, null);
  // a page too short for the floor: the card goes to the top and takes what is there, never a negative height
  assert.deepEqual(cardRoomAbove({ cardTop: 64, panelTop: 150 }), { maxHeight: 138, top: 0 });
  assert.deepEqual(cardRoomAbove({ cardTop: 0, panelTop: 5 }), { maxHeight: 0, top: null });
});

test("PROPERTY: wherever the card is and whatever its size, its drawn bottom never passes the panel's top less the gap, and it is never moved down", () => {
  for (const panelTop of [150, 300, 647, 793, 1200]) for (const cardTop of [0, 64, 200, 430, 600, 900]) for (const scale of [0.7, 1, 1.3, 1.6]) {
    const r = cardRoomAbove({ cardTop, panelTop, scale });
    const top = r.top ?? cardTop;
    assert.ok(top <= cardTop, "never moved down");
    assert.ok(top >= 0, "never off the top of the page");
    assert.ok(r.maxHeight >= 0);
    assert.ok(top + r.maxHeight * scale <= Math.max(top, panelTop - CARD_PANEL_GAP_PX) + 1e-6,
      `card ${cardTop}, panel ${panelTop}, scale ${scale}: bottom ${top + r.maxHeight * scale}`);
  }
});

// ── source ratchets ─────────────────────────────────────────────────────────
const page = read("../pages/datamap.tsx");
const cssRaw = read("../index.css");
const css = cssRaw.replace(/\/\*[\s\S]*?\*\//g, "");
/** the declarations of the rule whose WHOLE selector is `sel` (the last one, if it is written more than once) */
const block = (sel: string) => {
  const re = new RegExp(`(?:^|[{}])\\s*${sel.replace(/[.[\]()"=:>~+*-]/g, "\\$&")}\\s*\\{([^}]*)\\}`, "g");
  const all = [...css.matchAll(re)];
  assert.ok(all.length > 0, `${sel} { … } is in index.css`);
  return all[all.length - 1][1];
};
/** the open card's JSX: from its root element to the end of the page component */
const cardStart = page.indexOf('className={`vt-site-card${cardFull ? " vt-card-full"');
const card = page.slice(cardStart);
/** the JSX of the button carrying `marker`, opening tag to closing tag */
const buttonWith = (marker: string) => {
  const i = card.indexOf(marker);
  assert.ok(i > 0, `${marker} is on the card`);
  return card.slice(card.lastIndexOf("<button", i), card.indexOf("</button>", i));
};

test("RATCHET: the action row sits directly under the header and before the scroll region, on aircraft cards only", () => {
  assert.ok(cardStart > 0);
  const head = card.indexOf('<div className="vt-site-card-head"');
  const row = card.indexOf('<div className="vt-card-actionrow"');
  const scroll = card.indexOf('<div className="vt-card-scroll om-sb" data-vt-card-scroll>');
  const stats = card.indexOf('<div className="vt-card-stats">');
  assert.ok(head > 0 && row > head && scroll > row && stats > scroll, "header, action row, scroll region, then the card's content");
  // nothing but the row's own comment and its aircraft-only guard between the header's end and the row
  const between = card.slice(head, row);
  assert.match(between, /\{detail\.kind === "aircraft" && \(\(\) => \{[\s\S]*$/);
  assert.deepEqual((between.match(/<div className="vt-card-[a-z-]+/g) || []).filter((d) => !/vt-card-head-actions$/.test(d)), [], "no other card row above the action row");
  assert.match(card.slice(row, scroll), /role="group" aria-label="Watch, follow and inspect" data-vt-card-actionrow/);
});

test("RATCHET: Watch, Follow and Inspect are the row's buttons, in that order, and none is anywhere in the scroll region", () => {
  const row = card.slice(card.indexOf('<div className="vt-card-actionrow"'), card.indexOf('<div className="vt-card-scroll om-sb" data-vt-card-scroll>'));
  assert.equal((row.match(/<button/g) || []).length, 3, "three controls in the row");
  assert.ok(row.indexOf("data-vt-plane-watch") > 0 && row.indexOf("data-vt-flight-follow") > row.indexOf("data-vt-plane-watch") && row.indexOf("data-vt-plane-inspect") > row.indexOf("data-vt-flight-follow"));
  // Inspect sat under the flight log and slid off the card as the log loaded (live, 2026-12-28)
  assert.match(card, /\{\(detail\.kind === "aircraft" \? \[\] : detail\.actions \?\? \[\]\)\.map\(/, "a plane's Inspect is in the row, not repeated below");
  assert.equal((page.match(/data-vt-plane-watch/g) || []).length, 1, "one Watch control on the page's card");
  assert.equal((page.match(/data-vt-flight-follow/g) || []).length, 1, "one Follow control");
  const scrolled = card.slice(card.indexOf("data-vt-card-scroll"));
  assert.doesNotMatch(scrolled, /data-vt-plane-watch|data-vt-flight-follow|watchPlane\(|unwatchPlane\(|setFlightFollow\(/, "nothing in the scroll region watches or follows");
});

test("RATCHET: each is a real toggle (aria-pressed, a lit class, a disabled form with its reason) drawn from the rule", () => {
  assert.match(card, /const row = planeActionRow\(\{ hex, watched, hasTrack: !!flightProfile, following: flightFollow \}\);/);
  const w = buttonWith("data-vt-plane-watch");
  assert.match(w, /className=\{`vt-card-toggle\$\{row\.watch\.lit \? " on" : ""\}`\}/);
  assert.match(w, /aria-pressed=\{row\.watch\.pressed\}/);
  assert.match(w, /disabled=\{!row\.watch\.enabled\}/);
  assert.match(w, /title=\{row\.watch\.title\}/);
  assert.match(w, /<span data-wide=\{WATCH_LABEL\.on\}>\{row\.watch\.label\}<\/span>/);
  const f = buttonWith("data-vt-flight-follow");
  assert.match(f, /className=\{`vt-card-toggle\$\{row\.follow\.lit \? " on" : ""\}`\}/);
  assert.match(f, /aria-pressed=\{flightFollow\}/);
  assert.match(f, /disabled=\{!row\.follow\.enabled\}/);
  assert.match(f, /title=\{row\.follow\.title\}/);
  assert.match(f, /<span data-wide=\{FOLLOW_LABEL\.on\}>\{row\.follow\.label\}<\/span>/);
});

test("RATCHET: Watch's press only touches the watch list; Follow's press only touches the camera", () => {
  const w = buttonWith("data-vt-plane-watch");
  assert.match(w, /if \(watched\) unwatchPlane\(hex\);\s*else watchPlane\(\{ hex, callsign: /);
  assert.doesNotMatch(w, /flightFollow|setFlightFollow|stopSatFocus|setDetail/);
  const f = buttonWith("data-vt-flight-follow");
  assert.match(f, /const v = !flightFollowRef\.current;\s*flightFollowRef\.current = v;\s*setFlightFollow\(v\);/);
  assert.match(f, /if \(v\) \{ try \{ stopSatFocusRef\.current\?\.\(\); \} catch \{\} \}/);
  assert.doesNotMatch(f, /watchPlane|unwatchPlane|getWatchlist|setDetail/);
});

test("RATCHET: Replay this flight heads the flight-log block, inside the scroll region, with its disabled-with-reason form", () => {
  const scroll = card.indexOf("data-vt-card-scroll");
  const trips = card.indexOf('data-testid="plane-watch-trips"');
  const replay = card.indexOf("data-vt-replay-flight");
  const loading = card.indexOf('data-testid="trips-loading"');
  const log = card.indexOf("data-vt-flight-log");
  assert.ok(scroll > 0 && trips > scroll && replay > trips && loading > replay && log > loading, "scroll region > flight block > Replay > the block's notes and log");
  const r = buttonWith("data-vt-replay-flight");
  assert.match(r, /disabled=\{!ask\.ok\}/);
  assert.match(r, /\{ask\.ok \? "▶ Replay this flight" : ask\.reason\}/);
  assert.match(r, /const res = openReplay\(ask\.ask\);/);
});

test("RATCHET: one scroll region. The card box clips and never scrolls; the region does, contained", () => {
  assert.equal((page.match(/data-vt-card-scroll/g) || []).length, 1, "one scroll region element");
  const sc = block(".vt-card-scroll");
  assert.match(sc, /flex:\s*1 1 auto/);
  assert.match(sc, /min-height:\s*0/);
  assert.match(sc, /overflow-y:\s*auto/);
  assert.match(sc, /overflow-x:\s*hidden/);
  assert.match(sc, /overscroll-behavior:\s*contain/);
  for (const sel of [".vt-map-page .vt-site-card.vt-card-full", ".vt-map-page .vt-site-card:not(.vt-site-card-min):not(.vt-space-card)"]) {
    const b = block(sel);
    assert.match(b, /(^|[;\s])overflow:\s*hidden/, `${sel} clips`);
    assert.doesNotMatch(b, /overflow-y:\s*(auto|scroll)/, `${sel} is not a second scroller`);
  }
  // the header is fixed by being outside the region, not sticky inside a scroller
  assert.doesNotMatch(css, /\.vt-site-card-head[^{]*\{[^}]*position:\s*sticky/);
  assert.match(block(".vt-site-card-head"), /flex:\s*0 0 auto/);
});

test("RATCHET: the row shares its width by what each button says, and keeps its height; toggles are 44 px on a phone and on touch", () => {
  const row = block(".vt-card-actionrow");
  assert.match(row, /flex:\s*0 0 auto/, "the row is never squeezed by the scroll region");
  assert.match(row, /display:\s*flex/);
  assert.match(css, /\.vt-card-actionrow > \.vt-card-toggle \{[^}]*flex:\s*1 1 auto/);
  assert.match(css, /\.vt-card-toggle \{[^}]*min-height:\s*36px/);
  assert.match(css, /@media \(max-width: 767px\), \(pointer: coarse\) \{\s*\.vt-card-toggle \{[^}]*min-height:\s*44px/);
  // on is filled with the accent token, off is an outline, disabled is dashed and dimmed
  assert.match(block(".vt-card-toggle.on"), /background:\s*var\(--accent\)/);
  assert.match(css, /\.vt-card-toggle \{[^}]*background:\s*transparent/);
  assert.match(block(".vt-card-toggle:disabled"), /border-style:\s*dashed/);
  // tokens only: no colour literal in the new rules
  const mine = cssRaw.slice(cssRaw.indexOf("/* THE CARD'S ONE SCROLL REGION"), cssRaw.indexOf("/* EDGE ARROW to an off-screen selection"));
  assert.doesNotMatch(mine, /#[0-9a-fA-F]{3,8}\b/, "no hex colour in the action-row rules");
});

test("a timeline standing beside the card leaves it the page's height (the owner's 529 px window: 50 px of readings before)", () => {
  assert.equal(panelBesideCard(68, 352, 428), true);
  assert.equal(panelBesideCard(68, 352, 0), false, "the full-width dock is under it");
  assert.equal(panelBesideCard(68, 352 * 1.3, 428), false, "a card scaled up past it is not clear");
  const under = cardRoomAbove({ cardTop: 64, panelTop: 276 }).maxHeight, beside = cardRoomAbove({ cardTop: 64, panelTop: 473 }).maxHeight;
  assert.deepEqual([under, beside], [200, 397]);
});

test("RATCHET: the side card ends above the altitude/time panel, from a ResizeObserver, never a map event (Law I)", () => {
  const a = page.indexOf("// THE SIDE CARD ENDS ABOVE THE ALTITUDE/TIME PANEL");
  const z = page.indexOf("}, [profileShown, tripReplay, detailMin, cardFull, cardScale, detail?.title, detail?.kind]);", a);
  assert.ok(a > 0 && z > a, "the fitting effect is in datamap.tsx");
  const fx = page.slice(a, z);
  assert.match(fx, /const profileShown = detail\?\.kind === "aircraft" && !!flightProfile && !spaceActive && \(!detailMin \|\| profileKept\);/); // 2026-12-29: away with a shrunk card, unless it is in use
  assert.match(fx, /cardRoomAbove\(\{ cardTop: card\.offsetTop, panelTop: panel\.offsetTop, scale: cardScale \}\)/);
  assert.match(fx, /card\.style\.setProperty\("--vt-card-room", `\$\{room\.maxHeight\}px`\)/);
  assert.match(fx, /const ro = new ResizeObserver\(fit\);\s*ro\.observe\(panel\);\s*ro\.observe\(page\);/);
  assert.match(fx, /ro\.disconnect\(\);/);
  assert.match(fx, /card\.style\.removeProperty\("--vt-card-room"\)/);
  assert.doesNotMatch(fx.replace(/\/\/[^\n]*/g, ""), /\.on\(|\.once\(|moveend|zoomend|addEventListener/, "no map-event or window-event handler computes it");
  // after a drag or a double-click reset the card is fitted again
  assert.match(page, /onMoved: \(\) => cardFitRef\.current\?\.\(\)/);
  assert.match(page, /onDoubleClick\(e: \{ target: EventTarget \| null \}\) \{ d\.onDoubleClick\(e\); cardFitRef\.current\?\.\(\); \}/);
  // the stylesheet takes the room only while the panel is open, at the side-card widths, under its own caps
  const i = css.indexOf(".vt-map-page.vt-profile-open .vt-site-card:not(.vt-card-closed):not(.vt-site-card-min):not(.vt-space-card) {");
  assert.ok(i > 0);
  assert.match(css.slice(i, css.indexOf("}", i)), /max-height:\s*min\(85vh, var\(--vt-card-room, 85vh\)\)/);
  const j = css.indexOf(".vt-map-page.vt-profile-open .vt-site-card.vt-card-closed:not(.vt-site-card-min):not(.vt-space-card) {");
  assert.ok(j > 0);
  assert.match(css.slice(j, css.indexOf("}", j)), /max-height:\s*min\(60vh, var\(--vt-card-room, 60vh\)\)/);
  const media = css.lastIndexOf("@media (min-width: 768px)", i);
  assert.ok(media > 0 && !css.slice(media, i).includes("@media (max-width"), "inside the side card's min-width: 768px block");
});
