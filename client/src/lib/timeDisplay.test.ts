// The site-wide time-display setting (Map Master Prompt Part 16, 2026-12-15).
// Run: npx tsx --test client/src/lib/timeDisplay.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  TIME_PREF_KEY, fmtClock, fmtClockDay, fmtAge, fmtDateTime, fmtEta, fmtRelative, fmtSpan, fmtUtcStamp, fmtZuluClock, getTimeMode, readTimePref,
  setTimeMode, subscribeTimeMode, timeModeLabel, zoneAt,
} from './timeDisplay.ts';

const at = (iso: string) => Date.parse(iso);

test('Local is the default and names the zone the instant falls in, across DST', () => {
  assert.equal(readTimePref(), 'local');
  // New York: EST in winter, EDT in summer — decided by the instant, not by today
  assert.equal(fmtClock(at('2026-12-15T21:40:00Z'), { mode: 'local', localZone: 'America/New_York' }), '4:40 PM EST');
  assert.equal(fmtClock(at('2026-07-15T20:40:00Z'), { mode: 'local', localZone: 'America/New_York' }), '4:40 PM EDT');
  // the hour on each side of the 2026-03-08 spring-forward (07:00Z)
  assert.equal(fmtClock(at('2026-03-08T06:59:00Z'), { mode: 'local', localZone: 'America/New_York' }), '1:59 AM EST');
  assert.equal(fmtClock(at('2026-03-08T07:00:00Z'), { mode: 'local', localZone: 'America/New_York' }), '3:00 AM EDT');
  // and the 2026-11-01 fall-back (06:00Z): 1:xx happens twice, once per abbreviation
  assert.equal(fmtClock(at('2026-11-01T05:30:00Z'), { mode: 'local', localZone: 'America/New_York' }), '1:30 AM EDT');
  assert.equal(fmtClock(at('2026-11-01T06:30:00Z'), { mode: 'local', localZone: 'America/New_York' }), '1:30 AM EST');
  // southern hemisphere: Sydney is on daylight time in December
  assert.match(fmtClock(at('2026-12-15T21:40:00Z'), { mode: 'local', localZone: 'Australia/Sydney' }), /^8:40 AM (AEDT|GMT\+11)$/);
  // a zone with no DST and a half-hour offset
  assert.match(fmtClock(at('2026-12-15T21:40:00Z'), { mode: 'local', localZone: 'Asia/Kolkata' }), /^3:10 AM (IST|GMT\+5:30)$/);
});

test('Zulu is the same instant in UTC, with seconds on request', () => {
  assert.equal(fmtClock(at('2026-12-15T16:40:05Z'), { mode: 'zulu' }), '16:40Z');
  assert.equal(fmtClock(at('2026-12-15T16:40:05Z'), { mode: 'zulu', seconds: true }), '16:40:05Z');
  assert.equal(fmtZuluClock(at('2026-12-15T04:05:00Z')), '04:05Z');
});

test('Destination local uses the airport zone, and falls back to Local without one', () => {
  const lhr = zoneAt(51.47, -0.4543); // London Heathrow
  assert.equal(lhr, 'Europe/London');
  assert.equal(zoneAt(40.6413, -73.7781), 'America/New_York'); // JFK
  assert.equal(fmtClock(at('2026-12-15T21:40:00Z'), { mode: 'dest', destZone: lhr, localZone: 'America/New_York' }), '9:40 PM GMT at destination');
  assert.equal(fmtClock(at('2026-07-15T21:40:00Z'), { mode: 'dest', destZone: lhr, localZone: 'America/New_York' }), '10:40 PM GMT+1 at destination');
  assert.equal(fmtClock(at('2026-12-15T21:40:00Z'), { mode: 'dest', destZone: null, localZone: 'America/New_York' }), '4:40 PM EST');
  assert.equal(zoneAt(Number.NaN, 0), null);
});

test('a date is added only when the time is on another day in the displayed zone', () => {
  const now = at('2026-12-15T21:40:00Z'); // 4:40 PM in New York, 21:40Z
  const late = at('2026-12-16T03:00:00Z'); // 10 PM the same evening in New York, but tomorrow in UTC
  assert.equal(fmtClockDay(late, now, { mode: 'local', localZone: 'America/New_York' }), '10:00 PM EST');
  assert.equal(fmtClockDay(late, now, { mode: 'zulu' }), 'Dec 16 03:00Z');
});

test('ETA text: clock + time remaining', () => {
  const now = at('2026-12-15T21:02:00Z');
  assert.equal(fmtEta(now + 38 * 60_000, now, { mode: 'local', localZone: 'America/New_York' }), 'ETA 4:40 PM EST, in 38 min');
  assert.equal(fmtEta(now + 125 * 60_000, now, { mode: 'zulu' }), 'ETA 23:07Z, in 2 h 5 min');
  assert.equal(fmtSpan(20_000), 'now');
  assert.equal(fmtRelative(now - 25 * 60_000, now), '25 min ago');
});

test('the setting persists, notifies, and labels itself with the device zone', () => {
  const store = new Map<string, string>();
  (globalThis as { localStorage?: unknown }).localStorage = {
    getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v); },
  };
  let calls = 0;
  const off = subscribeTimeMode(() => { calls++; });
  setTimeMode('zulu');
  assert.equal(getTimeMode(), 'zulu');
  assert.equal(store.get(TIME_PREF_KEY), 'zulu');
  assert.equal(readTimePref(), 'zulu');
  setTimeMode('zulu'); // unchanged: no notification
  assert.equal(calls, 1);
  off();
  setTimeMode('local');
  assert.equal(calls, 1);
  assert.equal(timeModeLabel('local', at('2026-12-15T21:40:00Z'), 'America/Chicago'), 'Local (CST)');
  assert.equal(timeModeLabel('zulu', 0), 'Zulu');
  delete (globalThis as { localStorage?: unknown }).localStorage;
});

test('fmtDateTime: the date is the calendar day in the displayed zone; fmtUtcStamp stays fixed UTC', () => {
  // 03:10Z on Dec 16 is still Dec 15 in New York
  assert.equal(fmtDateTime(at('2026-12-16T03:10:00Z'), { mode: 'local', localZone: 'America/New_York' }), '2026-12-15 10:10 PM EST');
  assert.equal(fmtDateTime(at('2026-12-16T03:10:00Z'), { mode: 'zulu' }), '2026-12-16 03:10Z');
  // destination: Tokyo is already on Dec 16 at noon UTC Dec 15 + 9 h
  assert.equal(fmtDateTime(at('2026-12-15T16:00:00Z'), { mode: 'dest', destZone: 'Asia/Tokyo' }), '2026-12-16 1:00 AM GMT+9 at destination');
  assert.equal(fmtDateTime(NaN), '—');
  assert.equal(fmtUtcStamp(at('2026-12-06T20:12:43Z')), '2026-12-06 20:12 UTC');
  assert.equal(fmtUtcStamp(NaN), '—');
});

test('fmtAge: seconds under 90 s, then whole minutes', () => {
  assert.equal(fmtAge(-5_000), '0 s');
  assert.equal(fmtAge(45_000), '45 s');
  assert.equal(fmtAge(89_000), '89 s');
  assert.equal(fmtAge(90_000), '2 min');
  assert.equal(fmtAge(25 * 60_000), '25 min');
});
