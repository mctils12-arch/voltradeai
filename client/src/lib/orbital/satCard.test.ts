// The satellite card's words (lib/orbital/satCard.ts). Run: npx tsx --test client/src/lib/orbital/satCard.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { satCardFace, type SatCardNow } from './satCard.js';
import type { GpRecord, SatcatRecord } from './tle.js';
import { setUnits } from '../units.js';
import { setTimeMode } from '../timeDisplay.js';

const NOW = Date.parse('2026-12-28T12:00:00Z');
const ISS = {
  noradId: 25544, name: 'ISS (ZARYA)', epoch: '2026-12-28T06:00:00.000000', meanMotion: 15.49, ecc: 0.0003, inclination: 51.64,
  raan: 120.5, argp: 80.1, meanAnomaly: 10.2, bstar: 0.0001,
} as unknown as GpRecord;
const SC = { noradId: 25544, name: 'ISS (ZARYA)', intlDes: '1998-067A', owner: 'ISS', launchDate: '1998-11-20', objectType: 'PAYLOAD', opStatus: '+', rcsMeters2: 399, rcsSize: 'LARGE' } as unknown as SatcatRecord;
const now = (o: Partial<SatCardNow> = {}): SatCardNow => ({ altKm: 420, orbitClass: 'LEO', nowMs: NOW, followed: true, sc: SC, catalog: 'ready', ...o });
const val = (list: { label: string; value: string }[], label: string) => list.find((r) => r.label === label)?.value;

test('height and speed are those of the moment asked, in the reader\'s units', () => {
  try {
    setUnits('metric');
    const a = satCardFace(ISS, now()), b = satCardFace(ISS, now({ altKm: 431 }));
    assert.equal(val(a.stats, 'Alt km'), '420');
    assert.equal(val(b.stats, 'Alt km'), '431');
    assert.notEqual(val(a.stats, 'Spd km/h'), undefined);
    assert.ok(Number(val(b.stats, 'Spd km/h')!.replace(/,/g, '')) < Number(val(a.stats, 'Spd km/h')!.replace(/,/g, '')), 'higher is slower');
    setUnits('imperial');
    assert.equal(val(satCardFace(ISS, now()).stats, 'Alt mi'), '261');
  } finally { setUnits('imperial'); }
});

test('plain words outside, orbit figures under Technical', () => {
  const f = satCardFace(ISS, now());
  assert.equal(val(f.facts, 'Owner'), 'International Space Station partners', 'no catalogue code');
  assert.equal(val(f.stats, 'Orbit time, min'), '93.0');
  assert.match(f.subtitle, /^Low orbit · International Space Station partners$/);
  const plain = JSON.stringify([f.title, f.subtitle, f.stats, f.facts, f.body]);
  assert.doesNotMatch(plain, /RAAN|B\*|TLE|SGP4|vis-viva|SATCAT country|\(✕\)|Per min/);
  for (const l of ['Orbit data age', 'Crosses the equator at (RAAN)', 'Air drag term (B*)']) assert.ok(val(f.technical, l), l);
  assert.equal(val(f.technical, 'Orbit data age'), '6 h');
});

test('the time its orbit was measured follows the Local / Zulu setting', () => {
  try {
    setTimeMode('zulu');
    assert.equal(val(satCardFace(ISS, now()).technical, 'Orbit measured'), '2026-12-28 06:00Z');
    setTimeMode('local');
    assert.doesNotMatch(val(satCardFace(ISS, now()).technical, 'Orbit measured')!, /\dZ$/);
  } finally { setTimeMode('local'); }
});

test('type, owner and launch fill in when their list lands; the card never asks to be reopened', () => {
  const before = satCardFace(ISS, now({ sc: null, catalog: 'loading' })), after = satCardFace(ISS, now());
  assert.match(before.body, /still downloading; they appear here by themselves/);
  assert.equal(val(before.facts, 'Owner'), undefined);
  assert.equal(val(after.facts, 'Launch date'), '1998-11-20');
  assert.doesNotMatch(before.body + after.body, /reopen/i);
});

test('what ends the orbit line is said as it is: clearing the selection, not the card\'s ✕', () => {
  assert.match(satCardFace(ISS, now()).body, /stays until you clear the selection/);
});

test('no position: a dash, and nothing claims to be followed', () => {
  const f = satCardFace(ISS, now({ altKm: null, orbitClass: null, followed: false }));
  assert.equal(val(f.stats, 'Alt'), '—');
  assert.equal(val(f.stats, 'Spd'), '—');
  assert.match(f.body, /No position right now/);
  assert.doesNotMatch(f.body, /camera stays/);
});
