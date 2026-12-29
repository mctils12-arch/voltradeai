// The search sheet's standing entries (2026-12-16): the analyst and the Time
// Machine left the map's rail and are opened from the sheet.
//   - the pure rules (when "Ask the analyst" shows; "Replay this view" always
//     opens the panel; where focus parks when a panel closes);
//   - the SOURCE RATCHETS: the two rail buttons do not come back, the two
//     entries stay in the sheet's resting state, and the analyst pane stays a
//     lazy chunk the search does not import.
// Run: npx tsx --test client/src/lib/search/searchEntries.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isAnalystQuery, openViewReplay } from "./searchEntries.js";
import { SEARCH_PARK_SELECTOR, SIDE_PANEL_SELECTOR, attachFocusPark, focusIsLost, parkFocusOnSearch } from "./searchFocusPark.js";
import { VIEW_REPLAY_SPAN_SEC, isReplayViewQuery } from "./searchReplay.js";
import { normalizeReplayRequest, type OpenReplayRequest, type OpenReplayResult } from "../replay/openReplay.js";

const read = (rel: string) => readFileSync(new URL(rel, import.meta.url), "utf-8");
const NOW = 1_797_000_000;

test("Ask the analyst: shown with nothing typed, for 'ask' as a word, and for 4+ letters of 'analyst'", () => {
  for (const t of ["", "   ", "ask", "Ask", " ask ", "ask the analyst", "ASK about ports", "anal", "analy", "analyst", "Analyst", "analyst chat", "analysts"]) {
    assert.equal(isAnalystQuery(t), true, JSON.stringify(t));
  }
  // real searches it must stay out of: ANA is All Nippon's code; ASKY and Alaska are airlines; "as" is two letters
  for (const t of ["a", "as", "an", "ana", "ANA", "asky", "aska", "alaska", "task", "mask", "AAL", "N123AA", "analog", "anatolia", "replay", "time machine"]) {
    assert.equal(isAnalystQuery(t), false, JSON.stringify(t));
  }
});

test("the sheet's resting state offers BOTH entries: an empty field needs no typed word for either", () => {
  for (const t of ["", " ", "\t"]) {
    assert.equal(isReplayViewQuery(t), true, "Replay this view at rest");
    assert.equal(isAnalystQuery(t), true, "Ask the analyst at rest");
  }
});

test("Replay this view: asks for the last 6 hours with no box, and the real check takes that ask", () => {
  const asks: OpenReplayRequest[] = [];
  let plain = 0;
  const out = openViewReplay(NOW + 0.7, {
    openReplay: (ask) => { asks.push(ask); return normalizeReplayRequest(ask, NOW); },
    openPlain: () => { plain++; },
  });
  assert.deepEqual(out, { opened: "replay" });
  assert.equal(plain, 0, "a taken range never also opens the panel plain");
  assert.equal(asks.length, 1);
  // no box: a box only makes the panel frame the camera, and this entry must leave the camera where it is
  assert.deepEqual(asks[0], { kind: "world", from: NOW - VIEW_REPLAY_SPAN_SEC, to: NOW });
  assert.equal("bbox" in asks[0], false, "the view replay never carries a box");
  // and the panel's answer to it frames nothing
  const taken = normalizeReplayRequest(asks[0], NOW);
  assert.ok(taken.ok && taken.replay.bbox === null, "the Time Machine is given no box to frame");
});

test("Replay this view: a refused range still opens the Time Machine, plain", () => {
  let plain = 0;
  const refuse = (): OpenReplayResult => ({ ok: false, error: "to is in the future" });
  const out = openViewReplay(NOW, { openReplay: refuse, openPlain: () => { plain++; } });
  assert.deepEqual(out, { opened: "plain", refused: "to is in the future" });
  assert.equal(plain, 1, "the person is never left with no way in");
  // the real check refusing (the page's clock far behind the ask's): same outcome
  let plain2 = 0;
  const out2 = openViewReplay(NOW, { openReplay: (ask) => normalizeReplayRequest(ask, NOW - 3600), openPlain: () => { plain2++; } });
  assert.equal(out2.opened, "plain");
  assert.equal(plain2, 1);
});

test("focus parks on the search field's frame only when the close took it away", () => {
  assert.equal(focusIsLost(null), true);
  assert.equal(focusIsLost({ tagName: "BODY" }), true);
  assert.equal(focusIsLost({ tagName: "body" }), true);
  assert.equal(focusIsLost({ tagName: "HTML" }), true);
  assert.equal(focusIsLost({ tagName: "BUTTON" }), false);
  assert.equal(focusIsLost({ tagName: "INPUT" }), false);

  const mk = (active: { tagName?: string } | null, frame: "shown" | "hidden" | "absent") => {
    const calls: Array<{ sel: string; opts: unknown }> = [];
    const doc = {
      activeElement: active,
      querySelector: (sel: string) => frame === "absent" ? null : {
        focus: (opts?: { preventScroll?: boolean }) => { calls.push({ sel, opts }); },
        getClientRects: () => ({ length: frame === "shown" ? 1 : 0 }),
      },
    };
    return { doc, calls };
  };
  const gone = { inPanel: true, el: { isConnected: false } };
  // focus was on the panel's X (now removed) and fell to <body>: parked
  const lost = mk({ tagName: "BODY" }, "shown");
  assert.equal(parkFocusOnSearch(lost.doc, gone), true);
  assert.deepEqual(lost.calls, [{ sel: SEARCH_PARK_SELECTOR, opts: { preventScroll: true } }]);
  // Escape with nothing focused: nothing was taken, nothing is moved. That includes the element that opened the
  // panel (the sheet's entry: it left the document when the sheet closed, but it was never inside the panel)
  for (const last of [null, { inPanel: true, el: { isConnected: true } }, { inPanel: false, el: { isConnected: false } }, { inPanel: false, el: { isConnected: true } }]) {
    const idle = mk({ tagName: "BODY" }, "shown");
    assert.equal(parkFocusOnSearch(idle.doc, last), false, JSON.stringify(last));
    assert.equal(idle.calls.length, 0);
  }
  // the person pressed another control: focus is theirs
  const elsewhere = mk({ tagName: "BUTTON" }, "shown");
  assert.equal(parkFocusOnSearch(elsewhere.doc, gone), false);
  assert.equal(elsewhere.calls.length, 0);
  // no search on screen (the space view, or it is stepped aside): nothing to park on
  assert.equal(parkFocusOnSearch(mk(null, "hidden").doc, gone), false);
  assert.equal(parkFocusOnSearch(mk(null, "absent").doc, gone), false);
});

test("the focus park remembers what last took focus, and gives nothing back twice", () => {
  const listeners: Array<(e: { target: unknown }) => void> = [];
  const calls: string[] = [];
  const doc = {
    activeElement: { tagName: "BUTTON" } as { tagName?: string } | null,
    querySelector: (sel: string) => ({ focus: () => { calls.push(sel); }, getClientRects: () => ({ length: 1 }) }),
    addEventListener: (_t: "focusin", l: (e: { target: unknown }) => void) => { listeners.push(l); },
    removeEventListener: (_t: "focusin", l: (e: { target: unknown }) => void) => { const i = listeners.indexOf(l); if (i >= 0) listeners.splice(i, 1); },
  };
  const park = attachFocusPark(doc);
  assert.equal(listeners.length, 1);
  // the sheet's entry opens the panel and leaves the document with the sheet: it was never in the panel
  const seen: string[] = [];
  const entry = { isConnected: true, closest: (sel: string) => { seen.push(sel); return null; } };
  listeners[0]({ target: entry });
  entry.isConnected = false;
  doc.activeElement = { tagName: "BODY" };
  assert.equal(park.panelClosed(), false, "a panel closed by Escape with nothing focused moves nothing");
  assert.deepEqual(seen, [SIDE_PANEL_SELECTOR]);
  assert.equal(calls.length, 0);
  // focus goes into the panel (its close button), the panel closes, the button leaves the document
  const closeBtn = { isConnected: true, closest: (_sel: string) => ({}) };
  listeners[0]({ target: closeBtn });
  closeBtn.isConnected = false;
  doc.activeElement = { tagName: "BODY" };
  assert.equal(park.panelClosed(), true);
  assert.deepEqual(calls, [SEARCH_PARK_SELECTOR]);
  // (the fake frame takes no real focus, so focus is still lost) a second close has nothing to give back
  assert.equal(park.panelClosed(), false);
  assert.equal(calls.length, 1);
  // a panel closed with Escape while focus sat on a control outside it: untouched
  const outside = { isConnected: true, closest: (_sel: string) => null };
  listeners[0]({ target: outside });
  doc.activeElement = { tagName: "BUTTON" };
  assert.equal(park.panelClosed(), false);
  assert.equal(calls.length, 1);
  park.detach();
  assert.equal(listeners.length, 0);
});

// ── source ratchets ─────────────────────────────────────────────────────────
const page = read("../../pages/datamap.tsx");
const sheet = read("../../components/MapSearch.tsx");
const css = read("../../index.css").replace(/\/\*[\s\S]*?\*\//g, "");

test("RATCHET: the analyst and Time Machine rail buttons do not come back", () => {
  assert.doesNotMatch(page, /data-vt-rail-btn="analyst"/, "the analyst leaves the main view (owner's layout; removed 2026-12-16)");
  assert.doesNotMatch(page, /data-vt-rail-btn="timescrub"/, "the Time Machine's standing button leaves the main view (owner's layout; removed 2026-12-16)");
  for (const dead of ["vt-map-analyst-btn", "vt-map-timescrub-btn", "data-vt-analyst ", "data-vt-timescrub "]) {
    assert.ok(!page.includes(dead), `datamap.tsx still carries ${dead.trim()}`);
  }
  assert.doesNotMatch(page, /Open analyst|Open time machine/, "a standing open button's label");
  // …and no orphaned rules for them
  assert.doesNotMatch(css, /\.vt-map-analyst-btn|\.vt-map-timescrub-btn/);
  // the rail is gone (2026-12-16, the third change of the day). Was: the globe button alone on it, 44 px, in the
  // top slot (and before that fullscreen, globe and the style menu at 12 / 62 / 112). The fullscreen and style
  // buttons left for the Map settings popover (lib/mapSettings.test.ts pins where they went); the globe/flat
  // switch is the navigation cluster's 2D / 3D switch (lib/viewSwitch.test.ts pins every form of it). The
  // stronger pair for "one rail button, 44 px, no hole above it": no rail button of any kind, the switch is in the
  // cluster and still a 44 px button where a finger presses it, and the search field holds the corner (top 12).
  assert.equal((page.match(/data-vt-rail-btn/g) || []).length, 0, "no rail button of any kind");
  assert.match(page, /<MapNavCluster\s[^>]*?viewSwitch=\{\{ globeOn, support: globeSupport, onToggle: toggleGlobe \}\}/, "the globe/flat switch is the cluster's");
  assert.doesNotMatch(page, /data-vt-rail-btn="(?:fullscreen|style)"/);
  assert.doesNotMatch(page, /RailMenu/, "no rail menu is mounted (the component is gone with its last caller)");
  assert.doesNotMatch(css, /\.vt-map-globe-btn/, "the rail button's rule is gone with the button");
  const corner = /(?:^|\})\s*\.vt-map-search\s*\{([^}]*)\}/.exec(css);
  assert.ok(corner, ".vt-map-search block");
  assert.match(corner[1], /top:\s*12px;\s*left:\s*12px/, "the search field sits in the corner the rail left: no hole beside it");
  const fab = /(?:^|\})\s*\.vt-nav-fab\s*\{([^}]*)\}/.exec(css);
  assert.ok(fab, ".vt-nav-fab block (the switch's round form is one)");
  assert.match(fab[1], /width:\s*44px;\s*height:\s*44px/, "a 44px button");
  assert.match(read("../../components/MapNavCluster.tsx"), /form === "fab" \? "vt-nav-fab vt-nav-viewfab"/);
  // …and no orphaned rules for the two that left, or for the rail menu
  assert.doesNotMatch(css, /\.vt-map-fs-btn|\.vt-preset-switch|\.vt-preset-chip|\.vt-preset-pop|\.vt-rail-menu|\.vt-rail-flyout/);
});

test("RATCHET: both panels are still mounted from their state, as lazy chunks, and still close", () => {
  assert.match(page, /const AnalystPane = lazy\(\(\) => import\("@\/components\/AnalystPane"\)\)/);
  assert.match(page, /const TimeScrubber = lazy\(\(\) => import\("@\/components\/TimeScrubber"\)\)/);
  assert.match(page, /\{analystOpen && \(\s*<Suspense/);
  assert.match(page, /\{timescrubOpen && \(\s*<Suspense/);
  assert.match(page, /<AnalystPane onClose=\{\(\) => setAnalystOpen\(false\)\}/);
  assert.match(page, /<TimeScrubber map=\{mapRef\.current\} onClose=\{\(\) => setTimescrubOpen\(false\)\}/);
  // every other way into the Time Machine is untouched: a replay asked for anywhere opens the panel
  assert.match(page, /useEffect\(\(\) => subscribeOpenReplay\(\(\) => setTimescrubOpen\(true\)\), \[\]\)/);
  // Escape still closes both, one press each (lib/escOrder.ts)
  assert.match(page, /case "analyst": setAnalystOpen\(false\); return; \/\/ DESIGN\.md: Escape closes panels\/popovers\s+case "timeMachine": setTimescrubOpen\(false\); return;/);
  // the search never imports the pane: closed = zero analyst code loaded
  assert.doesNotMatch(sheet, /AnalystPane|TimeScrubber/);
});

test("RATCHET: the sheet's resting state carries both entries, wired to the page", () => {
  assert.match(sheet, /const showViewReplay = isReplayViewQuery\(text\);/);
  assert.match(sheet, /const showAnalyst = isAnalystQuery\(text\);/);
  assert.match(sheet, /\{showViewReplay && \(\s*<button type="button" className="vt-satfinder-chip vt-map-search-replay" data-testid="map-search-replay-view"/);
  assert.match(sheet, /\{showAnalyst && \(\s*<button type="button" className="vt-satfinder-chip vt-map-search-replay" data-testid="map-search-ask-analyst"/,
    "the analyst entry is in the Replay entry's own chip family");
  assert.match(sheet, />\s*Ask the analyst\s*</);
  // the entry opens the panel whatever openReplay answers, and the sheet closes
  assert.match(sheet, /openViewReplay\(Date\.now\(\) \/ 1000, \{ openReplay, openPlain: pRef\.current\.onOpenTimeMachine \}\);\s*setNote\(null\);\s*close\(\);/);
  assert.match(sheet, /const doAnalyst = \(\) => \{\s*setNote\(null\);\s*close\(\);\s*pRef\.current\.onOpenAnalyst\(\);\s*\};/);
  assert.doesNotMatch(sheet, /Replay: the Time Machine refused/, "a refused view replay no longer ends in a note with no panel");
  assert.match(page, /onOpenTimeMachine=\{openTimeMachineCb\} onOpenAnalyst=\{openAnalystCb\}/);
  assert.match(page, /const openAnalystCb = useCallback\(\(\) => setAnalystOpen\(true\), \[\]\);/);
  assert.match(page, /const openTimeMachineCb = useCallback\(\(\) => setTimescrubOpen\(true\), \[\]\);/);
  // a closing panel parks lost focus on the field's frame, which the sheet marks
  assert.match(sheet, /className="vt-map-search-field" tabIndex=\{-1\} data-vt-map-search-park/);
  assert.match(page, /if \(sidePanelsOpen < sidePanelsWereOpenRef\.current\) focusParkRef\.current\?\.panelClosed\(\);/);
  assert.match(page, /const park = attachFocusPark\(document\);/);
  assert.equal(SEARCH_PARK_SELECTOR, "[data-vt-map-search-park]");
});
