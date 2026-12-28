// The way back from a past flight. Run: npx tsx --test client/src/components/PastFlightBar.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import PastFlightBar, { flightName, pastFlightWhen } from "./PastFlightBar.tsx";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
const START = Date.UTC(2026, 11, 22, 19, 30) / 1000;

test("the line names the flight and its own time", () => {
  assert.equal(pastFlightWhen(START, "en-US", "America/New_York"), "Dec 22, 2:30 PM");
  assert.equal(flightName("✈ AAL2674"), "AAL2674");
  const map = renderToStaticMarkup(createElement(PastFlightBar, { where: "map", name: "✈ AAL2674", startSec: START, onBack: () => {} }));
  assert.match(map, /<b>Past flight<\/b> · AAL2674 · /);
  assert.match(map, />Back to live<\/button>/);
  assert.match(map, /role="status"/);
  // on the card the header above it already names the plane, and one of the two is announced, not both
  const card = renderToStaticMarkup(createElement(PastFlightBar, { where: "card", name: "✈ AAL2674", startSec: START, onBack: () => {} }));
  assert.doesNotMatch(card, /AAL2674|role=/);
  assert.match(card, /data-vt-back-to-live/);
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
    "paintFollowedTrail()", "updateFlightMarker()", 'showTrail("aircraft", id)', "resumeFollow()",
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
  const esc = body("// Escape closes card / tooltip", "clearTrail();");
  assert.ok(esc.indexOf("if (backToLiveRef.current()) return;") < esc.indexOf("setDetail(null)"));
  const row = body("data-vt-trip-row", "vt-trip-when");
  assert.match(row, /if \(on\) \{ if \(backToLiveRef\.current\(\)/);
  assert.match(page, /onBackToLive=\{tripReplay != null \? \(\) => \{ backToLiveRef\.current\(\); \} : undefined\}/);
  assert.equal((page.match(/<PastFlightBar where="(map|card)"/g) || []).length, 2);
  // the time bar starts afresh with each flight and on the way back: a paused head never carries over
  assert.match(page, /key=\{tripReplay \?\? "live"\}/);
});
