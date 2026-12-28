// Live-points tick helpers — PERF session #2. Pins the three waste-source
// guards: vector-build gating, count quantization, redundant-refetch skip.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  VEC_MIN_ZOOM,
  VEC_BUILD_ZOOM,
  shouldBuildVectors,
  quantizeLiveCount,
  fetchFootprint,
  needsRefetch,
  isNewQuestion,
  metersPerPixel,
  liveWriteHoldMs,
  shouldWriteLivePoints,
  heldWriteIsDue,
  LIVE_WRITE_MAX_LAG_PX,
  LIVE_WRITE_MAX_HOLD_MS,
  AIR_MAX_GROUND_SPEED_MPS,
  type LiveWriteMark,
} from "./livePoints.js";

test("shouldBuildVectors: skips below the build zoom, builds just before layer visibility", () => {
  assert.equal(VEC_BUILD_ZOOM, VEC_MIN_ZOOM - 0.5, "build margin sits under the layer minzoom");
  assert.equal(shouldBuildVectors(3.6), false, "default continent zoom: vectors are pure waste");
  assert.equal(shouldBuildVectors(VEC_BUILD_ZOOM), true);
  assert.equal(shouldBuildVectors(10), true);
  assert.equal(shouldBuildVectors(Number.NaN), false, "broken zoom fails CLOSED here — skipping a hidden layer loses nothing");
});

test("quantizeLiveCount: exact for small counts, nearest-25 above 500, display-only semantics", () => {
  assert.equal(quantizeLiveCount(0), 0);
  assert.equal(quantizeLiveCount(499), 499, "small counts stay exact — they are information");
  assert.equal(quantizeLiveCount(3_493), 3_500);
  assert.equal(quantizeLiveCount(3_487), 3_475);
  assert.equal(quantizeLiveCount(3_500), 3_500);
  // the point of the quantization: consecutive jiggling ticks map to the
  // same value so React's no-op status bail engages
  assert.equal(quantizeLiveCount(3_493), quantizeLiveCount(3_502));
  assert.equal(quantizeLiveCount(-5), 0, "negative/NaN guard");
});

test("needsRefetch: jitter pans inside coverage skip; real moves and zoom-band changes refetch", () => {
  // ~continent view: halfSpan larger than the 250nm serve ceiling → the
  // effective served radius is the ceiling (250nm ≈ 4.17°); 20% ≈ 0.83°
  const prev = fetchFootprint(40, -100, 3.6, 55, 25, -70, -130);
  assert.equal(needsRefetch(null, prev), true, "first fetch always runs");
  const jitter = fetchFootprint(40.2, -100.3, 3.6, 55, 25, -70, -130);
  assert.equal(needsRefetch(prev, jitter), false, "sub-degree jitter re-downloads nothing");
  const realMove = fetchFootprint(43, -110, 3.6, 58, 28, -80, -140);
  assert.equal(needsRefetch(prev, realMove), true, "leaving coverage refetches");
  const zoomed = fetchFootprint(40, -100, 4.2, 50, 30, -80, -120);
  assert.equal(needsRefetch(prev, zoomed), true, "zoom-band change refetches (density/radius changes)");

  // city view: halfSpan below the 50nm floor → floor radius (≈0.83°); 20% ≈ 0.17°
  const city = fetchFootprint(34, -118, 10, 34.2, 33.8, -117.7, -118.3);
  const cityJitter = fetchFootprint(34.05, -118.05, 10, 34.25, 33.85, -117.75, -118.35);
  assert.equal(needsRefetch(city, cityJitter), false, "city-scale jitter inside the 50nm floor skips");
  const cityMove = fetchFootprint(34.5, -118, 10, 34.7, 34.3, -117.7, -118.3);
  assert.equal(needsRefetch(city, cityMove), true, "half-degree move at city scale leaves the floor radius");
});

// ── (d) screen-space write cadence (2026-12-09) ─────────────────────────────

test("metersPerPixel: MapLibre's 512 px world, shrinking with zoom and latitude", () => {
  assert.ok(Math.abs(metersPerPixel(0, 0) - 78271.517) < 0.01);
  assert.ok(Math.abs(metersPerPixel(4, 0) - 78271.517 / 16) < 0.01);
  assert.ok(Math.abs(metersPerPixel(4, 60) - 78271.517 / 32) < 0.01);
  assert.equal(metersPerPixel(3, -40), metersPerPixel(3, 40));
  assert.ok(metersPerPixel(3, 89.9) > 0, "never zero at the pole (latitude capped at 85)");
});

test("liveWriteHoldMs: the time the fastest aircraft needs to cross the pixel limit, capped at a minute", () => {
  // z3.6 at 38 N: 78271.517 * cos(38 deg) / 2^3.6 = 5,086.6 m per px; 2 px / 350 m/s = 29.07 s
  const hold = liveWriteHoldMs(3.6, 38, AIR_MAX_GROUND_SPEED_MPS);
  assert.ok(Math.abs(hold - 29_066) < 30, String(hold));
  assert.equal(LIVE_WRITE_MAX_LAG_PX, 2);
  // by z6 the hold (5.5 s) is shorter than any poll: every poll is written
  assert.ok(liveWriteHoldMs(6, 38, AIR_MAX_GROUND_SPEED_MPS) < 8_000);
  // a world view would hold for minutes: capped
  assert.equal(liveWriteHoldMs(1, 0, AIR_MAX_GROUND_SPEED_MPS), LIVE_WRITE_MAX_HOLD_MS);
  // no stated speed, or a bad zoom: no holding at all
  assert.equal(liveWriteHoldMs(3, 38, undefined), 0);
  assert.equal(liveWriteHoldMs(3, 38, 0), 0);
  assert.equal(liveWriteHoldMs(NaN, 38, 350), 0);
});

test("shouldWriteLivePoints: drawn positions never stand longer than the hold, at every poll", () => {
  const POLL = 8_000;
  const hold = liveWriteHoldMs(3.6, 38, AIR_MAX_GROUND_SPEED_MPS); // ~29 s
  const m = (at: number, over: Partial<LiveWriteMark> = {}): LiveWriteMark => ({ at, view: "v1", count: 10_000, state: "ok", ...over });
  assert.equal(shouldWriteLivePoints(null, m(0), hold, POLL), true, "nothing drawn yet");
  // a run of polls 8 s apart: written at 0, held at 8 and 16, written at 24 (waiting to 32 would pass 29 s)
  let drawn = m(0);
  const written: number[] = [0];
  let worst = 0;
  for (let t = POLL; t <= 240_000; t += POLL) {
    if (shouldWriteLivePoints(drawn, m(t), hold, POLL)) { drawn = m(t); written.push(t); }
    worst = Math.max(worst, t - drawn.at);
  }
  assert.deepEqual(written.slice(0, 4), [0, 24_000, 48_000, 72_000]);
  assert.ok(worst <= hold, `drawn positions stood ${worst} ms against a ${Math.round(hold)} ms hold`);
  assert.equal(written.length, 11, "one write in three, against 31 polls");
  // control: where the hold is shorter than the poll, every poll is written
  const tight = liveWriteHoldMs(7, 38, AIR_MAX_GROUND_SPEED_MPS);
  for (let t = POLL; t <= 80_000; t += POLL) assert.equal(shouldWriteLivePoints(m(t - POLL), m(t), tight, POLL), true);
  // and with no hold at all (a layer that states no speed) the rule is never in the way
  assert.equal(shouldWriteLivePoints(m(0), m(1), 0, POLL), true);
});

test("shouldWriteLivePoints: a new view, a change of feed state or a jump in the count is drawn at once", () => {
  const hold = 30_000, POLL = 8_000;
  const base: LiveWriteMark = { at: 0, view: "v1", count: 10_000, state: "ok|false|false" };
  const next = (over: Partial<LiveWriteMark>): LiveWriteMark => ({ ...base, at: 8_000, ...over });
  assert.equal(shouldWriteLivePoints(base, next({}), hold, POLL), false, "control: same view, same state, a normal count");
  assert.equal(shouldWriteLivePoints(base, next({ view: "v2" }), hold, POLL), true);
  assert.equal(shouldWriteLivePoints(base, next({ state: "ok|true|false" }), hold, POLL), true);
  assert.equal(shouldWriteLivePoints(base, next({ count: 10_400 }), hold, POLL), false, "ordinary churn (4%) waits");
  assert.equal(shouldWriteLivePoints(base, next({ count: 9_400 }), hold, POLL), true, "6% fewer: a provider dropped out");
  assert.equal(shouldWriteLivePoints({ ...base, count: 0 }, next({ count: 1 }), hold, POLL), true);
});

test("heldWriteIsDue: zooming in on held positions writes the newest payload at the settle", () => {
  const drawn: LiveWriteMark = { at: 0, view: "v1", count: 10_000, state: "ok" };
  const wide = liveWriteHoldMs(3.6, 38, AIR_MAX_GROUND_SPEED_MPS);
  const close = liveWriteHoldMs(6.5, 38, AIR_MAX_GROUND_SPEED_MPS);
  assert.equal(heldWriteIsDue(drawn, true, wide, 16_000), false, "still inside the wide view's hold");
  assert.equal(heldWriteIsDue(drawn, true, close, 16_000), true, "the closer view shows the motion");
  assert.equal(heldWriteIsDue(drawn, false, close, 16_000), false, "nothing newer is held");
  assert.equal(heldWriteIsDue(null, true, close, 16_000), false);
});

test("wiring: the live-points poll loop asks the rule before each write, and the aircraft layer states its speed", () => {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const page = fs.readFileSync(path.join(here, "..", "pages", "datamap.tsx"), "utf8");
  const loop = page.slice(page.indexOf("const wireLivePoints = useCallback("), page.indexOf("// ── live aircraft (RAW; WebGL symbols"));
  assert.ok(loop.length > 5000, "the poll loop was found");
  // the poll's write goes through the rule, with the time to the NEXT poll
  assert.match(loop, /if \(shouldWriteLivePoints\(drawnMark, mark, writeHoldMs\(\), normalMs\(\)\)\) \{\s*src\.setData\(fc\);/);
  // a held poll keeps its payload and is counted, never dropped
  assert.match(loop, /heldNewer = true; heldMark = mark;\s*bumpPerf\(SOURCE_WRITE_METRIC\.held\)/);
  assert.ok(loop.indexOf("lastPayload = dd;") < loop.indexOf("shouldWriteLivePoints(drawnMark"), "the newest payload is kept before the decision");
  // the camera settling on a closer view writes the held payload: from the settle debounce (a timer, not a
  // map event), and not when a new ask is about to go out (its answer is drawn at once), so never twice
  const settle = loop.slice(loop.indexOf("const writeHeldAtSettle = () => {"), loop.indexOf("const onMove = () => {"));
  assert.match(settle, /const held = !!heldMark && heldWriteIsDue\(drawnMark, heldNewer, writeHoldMs\(\), Date\.now\(\)\);/);
  // ... and it brings back the rows the glide left out when it wrote a closer view
  assert.match(settle, /if \(!lastPayload \|\| !\(held \|\| glideTrimmed\)\) return;/);
  assert.match(loop, /opts\.toFeatures\(gliddedPayload\) \}\);\s*glideTrimmed = true;/);
  assert.match(settle, /if \(needsRefetch\(lastFetch, fetchFootprint\(/);
  assert.match(settle, /hsrc\.setData\(\{ type: "FeatureCollection" as const, features: opts\.toFeatures\(lastPayload\) \}\);\s*glideTrimmed = false;\s*if \(heldMark\) \{ drawnMark = heldMark; heldNewer = false; heldMark = null; \}/);
  assert.match(loop, /moveDebounce = window\.setTimeout\(\(\) => \{\s*try \{ writeHeldAtSettle\(\); \} catch \(e\) \{ console\.warn\(/);
  // the hold comes from the camera and the layer's stated speed; a layer that states none is never held
  assert.match(loop, /liveWriteHoldMs\(map\.getZoom\(\), map\.getCenter\(\)\.lat, opts\.maxSpeedMps\)/);
  assert.match(page, /maxSpeedMps: AIR_MAX_GROUND_SPEED_MPS,/);
  const vessels = page.slice(page.indexOf('id: "vessels"', page.indexOf("// ── live aircraft (RAW; WebGL symbols")));
  assert.ok(!/maxSpeedMps/.test(vessels.slice(0, 3000)), "vessels state no speed: every changed poll is written");
});

// [REPAIR] 2026-12-16 (hd-4): during a feed outage a camera that kept moving (the follow camera riding a selected
// plane; bisected to v1.0.1712, which changed when follow lets go) asked on every settle, because "new view" was judged against the last GOOD
// answer only, which cannot move while the feed is down. Harness, 10 simulated minutes of 502: 15 to 26 asks,
// one every ~8 s after the first move, where the back-off allows about 10.
test("isNewQuestion: a view the feed has just failed to answer is not a new question; a really new view still is", () => {
  const good = fetchFootprint(40, -100, 8, 41, 39, -98.5, -101.5);
  const sameAsGood = fetchFootprint(40.02, -100.03, 8, 41.02, 39.02, -98.53, -101.53);
  const away = fetchFootprint(43, -94, 8, 44, 42, -92.5, -95.5);
  const awayJitter = fetchFootprint(43.03, -94.04, 8, 44.03, 42.03, -92.54, -95.54);
  const elsewhere = fetchFootprint(47, -88, 8, 48, 46, -86.5, -89.5);
  // nothing failed: exactly needsRefetch against the last good answer
  assert.equal(isNewQuestion(good, null, sameAsGood), false, "inside the last good answer's coverage");
  assert.equal(isNewQuestion(good, null, away), true, "a new view is a new question");
  assert.equal(isNewQuestion(null, null, good), true, "the first view is always a question");
  // the ask for `away` failed: settling there again (or a little beside it) asks nothing
  assert.equal(isNewQuestion(good, away, away), false, "the same view again is the same question");
  assert.equal(isNewQuestion(good, away, awayJitter), false, "a follow camera drifting inside the failed ask's reach asks nothing");
  // a view neither covers is still a new question, even in the outage
  assert.equal(isNewQuestion(good, away, elsewhere), true);
  // a zoom-band change is a different question (density and radius change), as for needsRefetch
  assert.equal(isNewQuestion(good, away, { ...away, zoom: away.zoom + 1 }), true);
  // going back under the last good answer never asks
  assert.equal(isNewQuestion(good, away, sameAsGood), false);
  // with no good answer at all (the feed was down from the first load), the failed ask still holds its own view
  assert.equal(isNewQuestion(null, away, awayJitter), false);
  assert.equal(isNewQuestion(null, away, elsewhere), true);
});

test("RATCHET: the live poll's settle reload asks only for a new question, and a failed ask is remembered until the feed answers", () => {
  const here2 = path.dirname(fileURLToPath(import.meta.url));
  const src = fs.readFileSync(path.join(here2, "..", "pages", "datamap.tsx"), "utf8");
  // the camera-settle reload is the one caller of cycle(false)
  const call = src.indexOf("void cycle(false);");
  assert.ok(call > 0 && src.indexOf("void cycle(false);", call + 1) === -1, "exactly one settle reload");
  const body = src.slice(call - 1200, call + "void cycle(false);".length);
  assert.match(body, /if \(!isNewQuestion\(lastFetch, lastFailedAsk, next\)\) return;\s*\} catch \{\}\s*void cycle\(false\);/,
    "the settle reload goes through isNewQuestion (not needsRefetch against the last good answer alone)");
  assert.doesNotMatch(body, /if \(!needsRefetch\(lastFetch, next\)\) return;/);
  // the failed ask's view is recorded in load()'s catch and cleared when the feed answers
  assert.match(src, /failedWithRows = null;\s*lastFailedAsk = asked;\s*return \{ kind: "failed"/);
  assert.match(src, /if \(stop\) return SKIPPED;\s*lastFailedAsk = null; \/\/ the feed answered/);
});

