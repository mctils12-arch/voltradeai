import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  JUNK_NAME_QUERIES, breakupStory, centreOn, colorByKind, countKinds, fetchJunk, glidePositions, junkCard, junkKind, junkShapes,
  junkStatusNote, junkUrl, mergeJunk, parseJunkCsv, sameLaunchCount, type JunkRecord,
} from './spaceJunk.js';
import { packPositions } from './satWorker.js';
import { SAT_STRIDE } from './satBuffer.js';
import { setUnits } from '../units.js';

// Real rows, CelesTrak gp.php?NAME=DEB and ?NAME=R/B, read 2026-12-27.
const HEAD = 'OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT';
const DEB = [HEAD,
  'FENGYUN 1C DEB,1999-025X,2026-12-26T12:35:24.202752,12.97065799,.05649916,99.1991,3.7551,46.8632,100.2220,0,U,29733,999,94029,.54447299E-3,.296E-5,0',
  'CZ-4B DEB,1999-025D,2026-12-27T14:58:06.296736,14.19068265,.00137481,98.6598,40.9348,346.2105,13.8694,0,U,25733,999,42745,.1028883E-3,.172E-5,0',
  'COSMOS 1408 DEB,1982-092RU,2026-12-27T12:24:41.780736,15.49156537,.00128214,82.5611,28.1018,269.6741,90.3040,0,U,50032,999,28477,.42436433E-4,.2359E-4,0',
  'USA 40 R/B DEB,1989-061N,2026-12-27T00:00:52.983936,12.07781161,.14909042,56.9498,205.3798,274.4271,68.8362,0,U,23159,999,28220,.20784016E-2,.9231E-4,0',
  'ORIZURU (DEBUT),1990-013B,2026-12-27T12:40:51.681216,12.84048114,.05389747,99.0657,253.8148,50.9994,313.7845,0,U,20479,999,72838,.15054688E-3,.38E-6,0',
].join('\r\n');
const RB = [HEAD,
  'VANGUARD R/B,1959-001B,2026-12-27T10:35:09.992832,11.48800831,.1643715,32.8966,263.9971,48.9252,324.2138,0,U,12,999,55355,.35933882E-3,.599E-5,0',
  'USA 40 R/B DEB,1989-061N,2026-12-27T00:00:52.983936,12.07781161,.14909042,56.9498,205.3798,274.4271,68.8362,0,U,23159,999,28220,.20784016E-2,.9231E-4,0',
  'MAQSAT 3 & ARIANE 5 R/B,1998-059A,2026-12-26T17:44:41.296704,2.24576460,.70238058,6.6289,188.9099,283.1138,12.5369,0,U,25503,999,23129,.23898504E-2,-.51E-6,0',
  'CZ-4B R/B,1999-025C,2026-12-27T08:32:47.426208,14.18308846,.00364043,98.6251,38.0911,221.2905,149.2123,0,U,25732,999,42965,.23762873E-4,.6E-7,0',
  'SL-12 R/B(AUX MOTOR),1970-103B,2026-12-27T13:45:57.990240,9.06818908,.18025485,51.5813,228.4832,79.3224,311.4179,0,U,4789,999,85723,-.84442984E-3,-.58E-6,0',
].join('\r\n');

const NOW = Date.parse('2026-12-27T20:00:00Z');
const answer = (body: string, status = 200) => ({ ok: status === 200, status, text: async () => body });
const all = () => mergeJunk([parseJunkCsv(DEB), parseJunkCsv(RB)]);
const named = (n: string): JunkRecord => {
  const r = all().find((x) => x.name === n);
  assert.ok(r, n);
  return r;
};

test('the type comes from the catalogue name: DEB before R/B, a payload on its stage is not junk', () => {
  assert.equal(junkKind('FENGYUN 1C DEB'), 'debris');
  assert.equal(junkKind('SL-8 R/B'), 'stage');
  assert.equal(junkKind('DELTA 2 R/B(1)'), 'stage');
  assert.equal(junkKind('USA 40 R/B DEB'), 'debris');
  assert.equal(junkKind('ECHO 1 DEB [METAL OBJ]'), 'debris');
  assert.equal(junkKind('MAQSAT 3 & ARIANE 5 R/B'), null);
  assert.equal(junkKind('ORIZURU (DEBUT)'), null, 'DEB inside another word is a satellite');
  assert.equal(junkKind('STARLINK-1007'), null);
  assert.equal(junkKind(null), null);
});

test('both searches join into one row per piece, with its designator', () => {
  const recs = all();
  assert.equal(new Set(recs.map((r) => r.noradId)).size, recs.length);
  assert.equal(recs.filter((r) => r.name === 'USA 40 R/B DEB').length, 1, 'the fragment both searches return is kept once');
  assert.deepEqual(countKinds(recs), { debris: 4, stage: 3 });
  assert.match(named('FENGYUN 1C DEB').intlDes!, /^1999-025/);
  const old = { ...recs[0], epoch: '2020-01-01T00:00:00' };
  assert.equal(mergeJunk([[recs[0]], [old]])[0].epoch, recs[0].epoch, 'the newest orbit wins');
});

test('the read asks once per search and never passes half a list off as the whole', async () => {
  const asked: string[] = [];
  const recs = await fetchJunk(async (u) => { asked.push(u); return answer(u.includes('DEB') ? DEB : RB); });
  assert.equal(recs.length, 7);
  assert.deepEqual(asked, JUNK_NAME_QUERIES.map(junkUrl));
  assert.equal(asked[1], 'https://celestrak.org/NORAD/elements/gp.php?NAME=R%2FB&FORMAT=csv');

  let n = 0;
  await assert.rejects(fetchJunk(async () => { n++; return answer('blocked', 403); }), /HTTP 403/);
  assert.equal(n, 1, 'CelesTrak asks to stop at the first refusal');
  await assert.rejects(fetchJunk(async (u) => answer(u.includes('DEB') ? DEB : 'No GP data found')), /no orbits for R\/B/);
});

test('every sample row gets a real position, coloured and shaped by kind', () => {
  const recs = all();
  const pack = packPositions(recs, NOW);
  assert.equal(pack.shown, recs.length);
  const buf = colorByKind(pack.buffer, recs);
  const shapes = junkShapes(recs);
  recs.forEach((r, i) => {
    assert.equal(buf[i * SAT_STRIDE + 3], r.kind === 'debris' ? 0 : 1);
    assert.equal(shapes[i], r.kind === 'debris' ? 3 : 2);
  });
});

test('a piece with no position stays undrawn after colouring', () => {
  const recs = all().slice(0, 2).map((r, i) => (i ? r : { ...r, meanMotion: null }));
  const buf = colorByKind(packPositions(recs, NOW).buffer, recs);
  assert.equal(buf[3], -1);
  assert.ok(buf[SAT_STRIDE + 3] >= 0);
});

test('a tap is matched with where a piece is drawn now, not where the last pass put it', () => {
  const recs = all();
  const pass = packPositions(recs, NOW).buffer;
  const drawn = glidePositions(pass, 2);
  const truth = packPositions(recs, NOW + 2000).buffer;
  recs.forEach((r, i) => {
    const b = i * SAT_STRIDE;
    const metres = (p: Float32Array) => Math.hypot(p[b] - truth[b], p[b + 1] - truth[b + 1]) * 40_075_000;
    assert.ok(metres(drawn) < 200, `${r.name}: ${metres(drawn)} m off`);
    assert.ok(metres(drawn) < metres(pass) / 10, r.name!);
  });
  assert.deepEqual(glidePositions(pass, 0), pass);
  const edge = new Float32Array([0.9999, 0.5, 1, 0, 0.0002, 0, 0]);
  assert.ok(glidePositions(edge, 1)[0] < 0.001, 'crossing the date line comes back in on the other side');
});

test('the card: what it is, the break-up it came from, and what is not known', () => {
  setUnits('metric');
  const recs = all();
  const r = named('FENGYUN 1C DEB');
  const card = junkCard(r, sameLaunchCount(r, recs), { altKm: 850, nowMs: NOW }, null, 'loading');
  assert.equal(card.subtitle, 'Debris · launched 1999');
  assert.match(card.body, /anti-satellite missile test in January 2007/);
  assert.match(card.body, new RegExp(`${sameLaunchCount(r, recs)} tracked pieces`));
  assert.match(card.body, /real shape of this piece is not published/);
  assert.match(card.body, /are loading/);
  assert.equal(card.stats[0].value, '850');
  assert.ok(!card.facts.some((f) => f.label === 'Radar size'), 'nothing is filled in before it is known');

  const sc = { rcsMeters2: 0.0212, launchDate: '1999-05-10', owner: 'PRC' } as never;
  const full = junkCard(r, sameLaunchCount(r, recs), { altKm: null, nowMs: NOW }, sc, 'ready');
  assert.deepEqual(full.facts.find((f) => f.label === 'Radar size')?.value, '0.021 m²');
  assert.equal(full.facts.find((f) => f.label === 'Owner')?.value, 'China');
  assert.match(full.body, /No position right now/);
  assert.equal(full.stats[0].value, '—');
});

test('an open card is written again with the height of the moment, in the units and words the satellites use', () => {
  const r = named('FENGYUN 1C DEB');
  const at = (altKm: number) => junkCard(r, 1, { altKm, nowMs: NOW }, null, 'ready');
  try {
    setUnits('metric');
    assert.equal(at(850).stats[0].value, '850');
    assert.equal(at(861).stats[0].value, '861');
    assert.notEqual(at(850).stats[1].value, at(1600).stats[1].value, 'and its speed with it');
    setUnits('imperial');
    assert.equal(at(850).stats[0].label, 'Alt mi');
  } finally { setUnits('imperial'); }
  assert.equal(at(850).stats[3].label, 'Orbit time, min');
  const hook = readFileSync(new URL('../../hooks/useSpaceJunk.ts', import.meta.url), 'utf-8');
  assert.match(hook, /openCard\(\{ \.\.\.face\(\), refresh: face, where \}\)/);
});

test('a break-up story needs the launch and the name', () => {
  assert.equal(breakupStory({ name: 'CZ-4B DEB', intlDes: '1999-025D' }), null, 'the rocket that carried Fengyun-1C has its own history');
  assert.equal(breakupStory({ name: 'FENGYUN 1C DEB', intlDes: null }), null);
  assert.match(breakupStory({ name: 'CZ-6A DEB', intlDes: '2024-140AB' })!, /August 2024/);
  assert.match(breakupStory({ name: 'CZ-6A DEB', intlDes: '2022-151AB' })!, /November 2022/);
});

test('the row says how many, how old, and when the list is a saved one', () => {
  const recs = all();
  assert.equal(junkStatusNote(recs, 7, 3 * 3_600_000, false), '4 debris, 3 dead rocket stages · orbits read 3 h ago');
  assert.match(junkStatusNote(recs, 6, 60_000, true), /1 not drawn .* under an hour ago \(CelesTrak is not answering/);
});

test("a tapped piece is centred only where that puts it mid-screen", () => {
  const leo = { latDeg: 10, lonDeg: -60, altKm: 800 };
  assert.deepEqual(centreOn(leo, 12_000, 0), [-60, 10]);
  assert.equal(centreOn({ ...leo, altKm: 35_786 }, 12_000, 0), null, "above the camera");
  assert.equal(centreOn(leo, 900, 0), null, "about level with the camera");
  assert.equal(centreOn(leo, 12_000, 55), null, "tilted view");
  assert.equal(centreOn(null, 12_000, 0), null, "no position");
});
