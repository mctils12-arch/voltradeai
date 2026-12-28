// SELECTED-PLANE CARD pins (2026-12-08, owner: "it seemed to display an older
// version of the card when first clicked on"). The page held the PREVIOUS
// plane's recorded track until the new plane's own track read landed, and the
// card readouts, the live tail and the follow camera read it without asking
// whose it was. These pins fail on the pre-repair code: the pure helpers decide
// whose track may be read, and the source pins prove every reader asks.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ownTrack, isPlaneSwitch, resetFlightReadouts } from './selectedTrack.js';

const A = { id: 'a1b2c3', samples: [{ altM: 9_000, vsFpm: -1_800 }] }; // the plane clicked FIRST
const B_HEX = 'a8f0d1';                                                 // the plane clicked next (N685GD-like)

test('the previous plane\'s track is never the new plane\'s', () => {
  assert.equal(ownTrack(A, B_HEX), null);
  assert.equal(ownTrack(A, 'a1b2c3'), A);
});

test('hex case and whitespace do not split one plane in two', () => {
  assert.equal(ownTrack({ id: 'A1B2C3' }, ' a1b2c3 ')?.id, 'A1B2C3');
});

test('no selection, no track, or a track without an id is never a match', () => {
  assert.equal(ownTrack(A, null), null);
  assert.equal(ownTrack(A, ''), null);
  assert.equal(ownTrack(null, 'a1b2c3'), null);
  assert.equal(ownTrack({ id: '' }, 'a1b2c3'), null);
});

test('a click on a different plane is a switch; a re-click on the open plane is not', () => {
  assert.equal(isPlaneSwitch({ kind: 'aircraft', trailId: 'a1b2c3' }, B_HEX), true);
  assert.equal(isPlaneSwitch({ kind: 'aircraft', trailId: 'A1B2C3' }, 'a1b2c3'), false);
  assert.equal(isPlaneSwitch(null, B_HEX), false);                       // nothing open: nothing to drop
  assert.equal(isPlaneSwitch({ kind: 'vessels', trailId: '123' }, B_HEX), false);
  assert.equal(isPlaneSwitch({ kind: 'aircraft', trailId: 'a1b2c3' }, ''), false);
});

// ── source pins: every reader of the held track asks whose it is ──────────
const SRC = readFileSync(new URL('../../pages/datamap.tsx', import.meta.url), 'utf8');

function body(startMarker: string, len = 1_200): string {
  const i = SRC.indexOf(startMarker);
  assert.ok(i >= 0, `marker not found: ${startMarker}`);
  return SRC.slice(i, i + len);
}

test('the live tail reads only the selected plane\'s track', () => {
  const b = body('const updateFlightTail = (frameNowMs?: number) => {');
  assert.match(b, /const st = ownTrack\(trackSamplesRef\.current, airCrumbsRef\.current\.id\)/);
});

test('the card readouts read only the card\'s own plane\'s track', () => {
  const b = body('const updateFlightMarker = () => {');
  assert.match(b, /const st = ownTrack\(trackSamplesRef\.current, det\?\.trailId\)/);
  assert.doesNotMatch(b.slice(0, b.indexOf('ownTrack(')), /const st = trackSamplesRef\.current/);
});

test('the follow camera never targets the previous plane\'s track', () => {
  const b = body('planeTargetRef.current = () => {');
  assert.match(b, /ownTrack\(trackSamplesRef\.current, detailRef\.current\?\.trailId\)/);
  // the rig rides it while Follow is on or a clicked plane is centered (2026-12-27), and only then
  assert.match(SRC, /followTarget=\{\(\) => \(flightFollowRef\.current \|\| centredRef\.current\?\.plane \? planeTargetRef\.current\(\) : null\)\}/);
});

test('a click on another plane drops the previous plane\'s track before the new card paints', () => {
  const b = body('const onAircraftClickProps = async (', 6_000);
  const clear = b.indexOf('if (isPlaneSwitch(detailRef.current, p?.icao24)) clearTrail();');
  const paint = b.indexOf('setDetail({');
  assert.ok(clear > 0, 'the click must drop a different plane\'s track');
  assert.ok(paint > 0, 'the new card is set in the same handler');
  assert.ok(clear < paint, 'and before the new card is set');
});

test('the 2x2 readout cells are reset in place per plane, never remounted', () => {
  // a React key on the grid left the old grid in the page (innerHTML replaced
  // React's text child, so its unmount could not remove it): three grids stacked
  assert.doesNotMatch(SRC, /className="vt-flight-grid"[^>]*\bkey=/);
  const i = SRC.indexOf('airCrumbsRef.current = { id: detailTrailId, crumbs: [] };');
  assert.ok(i > 0);
  assert.match(SRC.slice(i, i + 600), /resetFlightReadouts\(flightGridRef\.current\);/);
});

test('resetFlightReadouts writes a dash and its cache into every cell', () => {
  const cells = [{ innerHTML: '36,000 <small>ft</small>', __vtHtml: '36,000 <small>ft</small>' }, { innerHTML: '-1,800 <small>fpm</small>' }];
  const grid = { querySelectorAll: (sel: string) => { assert.equal(sel, '[data-flight-stat]'); return cells; } };
  assert.equal(resetFlightReadouts(grid), 2);
  for (const c of cells) { assert.equal(c.innerHTML, '\u2014'); assert.equal(c.__vtHtml, '\u2014'); }
  assert.equal(resetFlightReadouts(null), 0);
});
