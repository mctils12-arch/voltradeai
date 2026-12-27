import { test } from 'node:test';
import assert from 'node:assert/strict';
import { filedIdentFor, nextSignalState, RESUME_GRACE_MS, SIGNAL_BACK_WITHIN_SEC, SIGNAL_LOST_AFTER_SEC, type SignalState } from './signalGap.js';
import { createPlaneMotion, stepPlaneMotion } from './planeMotion.js';

test('a short gap is never a loss: the plane is still being flown on for the whole of it', () => {
  // 240 m/s due north, last heard at t=0, a frame every 100 ms
  const m = createPlaneMotion({ lon: -80, lat: 35, altM: 11000, headingDeg: 0, speedMs: 240, onGround: false }, 0, 0);
  let state: SignalState = 'live', lastLat = 35, lostAt: number | null = null;
  for (let t = 100; t <= 180_000; t += 100) {
    const o = stepPlaneMotion(m, t);
    state = nextSignalState(state, t / 1000);
    if (state === 'live') {
      assert.ok(o.phase !== 'held', `still moving at ${t} ms`);
      assert.ok(t === 120_000 || o.lat > lastLat, `advances at ${t} ms`);
    } else lostAt ??= t;
    lastLat = o.lat;
  }
  assert.equal(lostAt, 120_100, 'lost the moment the reckoning runs out, not before');
});

test('back at once on a fresh fix; a nearly spent one does not flip the card back and forth', () => {
  assert.equal(nextSignalState('lost', 2), 'live');
  assert.equal(nextSignalState('lost', SIGNAL_BACK_WITHIN_SEC), 'live');
  assert.equal(nextSignalState('lost', 110), 'lost');
  assert.equal(nextSignalState('live', 110), 'live');
  assert.ok(SIGNAL_LOST_AFTER_SEC - SIGNAL_BACK_WITHIN_SEC >= 60, 'live for at least a minute once back');
});

test('patchy coverage: fixes 40 s apart never leave live', () => {
  let s: SignalState = 'live';
  for (let t = 0; t < 1200; t++) { s = nextSignalState(s, t % 40); assert.equal(s, 'live'); }
});

test('a returning tab is not a lost signal until the lookups had time to answer', () => {
  assert.equal(nextSignalState('live', 1800, 0), 'live');
  assert.equal(nextSignalState('live', 1800, RESUME_GRACE_MS), 'lost');
  assert.equal(nextSignalState('lost', 1800, 0), 'lost', 'and it never makes a dark plane live');
});

test('a card opened from a feed row 7 minutes old: live until its own lookup answers, and no flash of the plan', () => {
  let s: SignalState = 'live';
  for (let ms = 0; ms < 3000; ms += 500) { s = nextSignalState(s, 420 + ms / 1000, ms); assert.equal(s, 'live'); }
  assert.equal(nextSignalState(s, 4, 3000), 'live');
  assert.equal(nextSignalState(s, 440, 20_000), 'lost', 'nobody answered: lost after all');
});

test('no fix held: the card stays what it was opened as', () => {
  assert.equal(nextSignalState('lost', null), 'lost');
  assert.equal(nextSignalState('live', null), 'live');
  assert.equal(nextSignalState('live', NaN), 'live');
});

test('whose plan: the searched tail, else the callsign of a plane last seen in the air', () => {
  const o = { state: 'lost' as const, openedFor: null, callsign: ' DAL1 ', onGround: false };
  assert.equal(filedIdentFor(o), 'DAL1');
  assert.equal(filedIdentFor({ ...o, onGround: true }), null, 'quiet on the ground: parked, not flying a plan');
  assert.equal(filedIdentFor({ ...o, onGround: true, openedFor: 'N1' }), 'N1', 'a search always asks');
  assert.equal(filedIdentFor({ ...o, callsign: null }), null);
  assert.equal(filedIdentFor({ ...o, state: 'live', openedFor: 'N1' }), null);
});
