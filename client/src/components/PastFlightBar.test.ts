// The way back from a past flight. Run: npx tsx --test client/src/components/PastFlightBar.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import PastFlightBar, { pastFlightName, pastFlightWhen } from "./PastFlightBar.tsx";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
const START = Date.UTC(2026, 11, 22, 19, 30) / 1000;

test("the line carries that flight's own number and time, not the plane's number now", () => {
  assert.equal(pastFlightWhen(START, "en-US", "America/New_York"), "Dec 22, 2:30 PM");
  assert.equal(pastFlightName({ callsigns: ["AAL3196 ", "AAL3196"] }, "N131NN"), "AAL3196");
  assert.equal(pastFlightName({ callsigns: [] }, "N131NN"), "N131NN");
  assert.equal(pastFlightName(undefined, null), "number not recorded");
  for (const where of ["map", "card"] as const) {
    const html = renderToStaticMarkup(createElement(PastFlightBar, { where, name: "AAL3196", startSec: START, onBack: () => {} }));
    assert.match(html, /<b>Past flight<\/b> · AAL3196<\/span> <span class="vt-past-flight-when">Dec 2/);
    assert.match(html, /data-vt-back-to-live="true"[^>]*>Back to live<\/button>/);
    // one of the two is announced, not both
    assert.equal(/role="status"/.test(html), where === "map");
  }
  assert.doesNotMatch(page, /<PastFlightBar[^>]*detail\.title/);
});

const body = (from: string, to: string) => {
  const a = page.indexOf(from), b = page.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `found: ${from}`);
  return page.slice(a, b);
};

test("one press puts back the track, the clock, the readouts and the view, in that order", () => {
  const f = body("backToLiveRef.current = () => {", "return true;");
  const at = [
    "setTripReplay(null)", "activeTrailRangeRef.current = null",
    "flightClockRef.current = { t: 0, live: true, playing: false }",
    "paintFollowedTrail()", "updateFlightMarker()", 'showTrail("aircraft", id)', "resumeFollow(",
  ].map((s) => { const i = f.indexOf(s); assert.ok(i >= 0, s); return i; });
  assert.deepEqual([...at].sort((x, y) => x - y), at);
  // the live track kept from before is drawn first: a read that fails must not leave the past one on the map
  assert.ok(f.indexOf("liveTrackRef.current") < f.indexOf("paintFollowedTrail()"));
});

test("a read that was on its way when the flight was picked, or left, does not draw over the map", () => {
  const f = body("const showTrail = async", "catch { return { note: \"trail unavailable\" }; }");
  const guard = f.indexOf("if (activeTrailRangeRef.current !== want) return");
  assert.ok(guard > f.indexOf("await r.json()"));
  assert.ok(guard < f.indexOf("archivedTrackRef.current = { kind, id, raw }"));
});

test("Escape, the same row again, the time bar, the map and the card all take the one way back", () => {
  const esc = body("// Escape closes card / tooltip", "endSelection();\n");
  assert.match(esc, /if \(backToLiveRef\.current\(\)\) return;\s*$/); // the past flight first; the card's one close only after
  assert.match(body("const endSelection = ", "/** Paint/refresh"), /setDetail\(null\);[\s\S]*clearTrail\(\);/);
  const row = body("data-vt-trip-row", "vt-trip-when");
  assert.match(row, /if \(on\) \{ if \(backToLiveRef\.current\(\)/);
  assert.match(page, /onBackToLive=\{tripReplay != null \? \(\) => \{ backToLiveRef\.current\(\); \} : undefined\}/);
  assert.equal((page.match(/<PastFlightBar where="(map|card)"/g) || []).length, 2);
  // the time bar starts afresh with each flight and on the way back: a paused head never carries over
  assert.match(page, /key=\{tripReplay \?\? "live"\}/);
});

test("a past flight has the map to itself, and everything live comes back after", () => {
  const open = body("const openPastFlight = ", "backToLiveRef.current = () => {");
  const first = open.slice(0, open.indexOf("const mine = "));
  // at once, before any read: the live planes, the live plane's trail, tag, readouts and note are gone
  for (const s of ["showLivePlanes(false)", "layer?.setTrack(null); layer?.setTail(null); layer?.setMarker(null)", "hideFlightTag()", "syncPlaneNote(null)", "resetFlightReadouts("]) assert.ok(first.includes(s), s);
  // paused at its own start, never at the place in time of the flight before it
  assert.match(first, /flightClockRef\.current = \{ t: row\.start_t, live: false, playing: false \}/);
  // the view is kept once: a second past flight does not overwrite the live view to go back to
  assert.match(first, /if \(!viewBeforeRef\.current\) \{/);
  // the gate-to-gate record first, our own archive when a day is not in it
  assert.ok(open.indexOf("/api/data/aircraft/past-track?") < open.indexOf("/api/data/track/aircraft/"));
  const end = open.slice(open.indexOf("return () => {"));
  for (const s of ["endPastSky()", "showLivePlanes(true)", "setPast(null)"]) assert.ok(end.includes(s), s);
  // nothing live is drawn, refreshed or clickable meanwhile
  for (const re of [/if \(!fid \|\| activeTrailRangeRef\.current\) return;/, /if \(activeTrailRangeRef\.current\) showLivePlanes\(false\)/, /if \(activeTrailRangeRef\.current\) return; \/\/ a past flight does not change/,
    /map\.getZoom\(\) < AIR_3D_MIN_ZOOM \|\| activeTrailRangeRef\.current\) return \[\]/, /const onAir3dClick = \(e: any\) => \{\s*if \(activeTrailRangeRef\.current\) return;/]) assert.match(page, re);
  // what is true now is not on a past flight's card
  for (const row of ["plannedRoute.row", "planChanges.row", "flightProcedures.row", "runwayStatus.row", "runwayStatus.atcRow"]) assert.ok(page.includes(`detail.kind === "aircraft" && tripReplay == null && ${row}`), row);
});

test("a plane that isn't flying: the line says so and the button gives back the map", () => {
  const html = renderToStaticMarkup(createElement(PastFlightBar, { where: "map", name: "AAL3196", startSec: START, flying: false, onBack: () => {} }));
  assert.match(html, /Not flying now/);
  assert.match(html, />Back to the map<\/button>/);
  assert.match(page, /backLabel=\{pastFlying \? undefined : "BACK TO THE MAP"\}/, "the time bar's button says the same");
  // the arrow at the map's edge names the past flight too, not the plane's number now
  assert.match(page, /const name = plainTitle\(cardTitleRef\.current\)/);
  // and it is reached from both watched lists
  assert.equal((page.match(/data-vt-watched-flights/g) || []).length, 2);
});

test("the card says what the record holds: length, holes, the planes around it, whose record it is", () => {
  const sky = { status: "shown" as const, shown: 250, seen: 2067, reason: null, credit: null };
  const card = (p: object) => renderToStaticMarkup(createElement(PastFlightBar, { where: "card", name: "AAL3196", startSec: START, onBack: () => {}, ...p }));
  const html = card({ about: "MIA to LGA · 2 h 26 min", note: "The first minutes are missing.", sky, credit: { text: "Recorded positions: adsb.lol contributors", url: "https://adsb.lol" } });
  for (const s of ["MIA to LGA · 2 h 26 min", "The first minutes are missing.", "250 of the 2,067 planes recorded around it", "adsb.lol contributors"]) assert.ok(html.includes(s), s);
  assert.match(card({ sky: { ...sky, status: "none", shown: 0, seen: 0 } }), /aren&#x27;t recorded for this day/);
  assert.match(card({ state: "failed", sky }), /could not be read just now/);
  assert.doesNotMatch(card({ state: "failed", sky }), /recorded around it/);
});
