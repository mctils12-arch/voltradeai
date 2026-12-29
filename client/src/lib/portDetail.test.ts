// Hermetic tests for the port-dwell click card formatter (user report: port
// markers had no popup at all, so clicks fell through to the Starlink
// coverage fallback). Run: npx tsx --test client/src/lib/portDetail.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatPortDetail } from './portDetail.ts';

const FULL = {
  name: 'Port of Los Angeles',
  in_port_now: 12,
  visits_completed: 87,
  unique_vessels: 61,
  dwell_median_h: 5.9,
  dwell_p90_h: 21.4,
  dwell_max_h: 96.2,
  anomaly_count: 2,
  anomaly_examples: JSON.stringify([
    { mmsi: '367001234', name: 'EVER GIVEN JR', dwell_h: 41.0, median_h: 5.9 },
    { mmsi: '367005678', dwell_h: 22.3, median_h: 5.9 },
    { mmsi: '367009999', dwell_h: 19.9, median_h: 5.9 },
  ]),
  window_hours: 168,
  caveat: 'RAW statistics from our own terrestrial-AIS archive.',
};

test('formatPortDetail: full stats — title, window, dwell spread, capped anomalies, verbatim caveat', () => {
  const card = formatPortDetail(FULL);
  assert.equal(card.title, 'Port of Los Angeles');
  assert.equal(card.subtitle, '12 ships in port now · past 7 days');
  assert.match(card.body, /Finished visits: 87 \(61 different ships\)/);
  assert.match(card.body, /usually 5\.9 h · 9 in 10 leave within 21\.4 h · longest 96\.2 h/);
  assert.match(card.body, /2 ships stayed at least 3 times as long as usual here/);
  assert.match(card.body, /EVER GIVEN JR: 41 h, usually 5\.9 h/);
  assert.match(card.body, /MMSI 367005678/);           // example without a name falls back to MMSI
  assert.ok(!card.body.includes('367009999'), 'anomaly examples cap at 2');
  assert.doesNotMatch(card.body.replace(FULL.caveat, ''), /p90|anomaly|median|dwell/i, 'no statistics words on the card');
  assert.ok(card.body.includes(FULL.caveat), 'server caveat passes through verbatim');
});

test('formatPortDetail: thin history — no median yet, no anomalies, safe defaults', () => {
  const card = formatPortDetail({ name: 'Port of Oakland', in_port_now: 0, visits_completed: 3 });
  assert.equal(card.subtitle, '0 ships in port now');
  assert.match(card.body, /not enough finished visits yet to say/);
  assert.match(card.body, /No unusually long stays/);
});

test('formatPortDetail: malformed anomaly JSON and missing name never throw', () => {
  const card = formatPortDetail({ anomaly_count: 1, anomaly_examples: '{oops' });
  assert.equal(card.title, 'Port');
  assert.match(card.body, /1 ship stayed at least 3 times/); // count still shown, examples silently dropped
});
