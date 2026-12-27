// Aircraft ETA to destination (Map Master Prompt Part 16, 2026-12-15).
// Run: npx tsx --test client/src/lib/air/flightEta.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ETA_SMOOTH_TAU_MS, ETA_SNAP_MS, EtaSmoother, etaProvenance, flightEta, haversineKm, remainingRouteKm } from './flightEta.ts';

const here = dirname(fileURLToPath(import.meta.url));
const NOW = Date.parse('2026-12-15T21:00:00Z');
const JFK = { icao: 'KJFK', iata: 'JFK', name: 'JFK', lat: 40.6413, lon: -73.7781, elevM: 4 };
const ORD = { lat: 41.9742, lon: -87.9073 };
const pt = (lat: number, lon: number) => ({ lat, lon, altM: null, altEstimated: false, name: null });

test('remaining route distance: from the nearest point on the route, then along the rest of it', () => {
  const route = [ORD, { lat: 41.4, lon: -81.85 }, JFK]; // Chicago → Cleveland → New York
  const total = haversineKm(ORD.lat, ORD.lon, 41.4, -81.85) + haversineKm(41.4, -81.85, JFK.lat, JFK.lon);
  assert.ok(Math.abs(remainingRouteKm(route, ORD.lat, ORD.lon)! - total) < 0.5, 'at the start: the whole route');
  assert.ok(Math.abs(remainingRouteKm(route, 41.4, -81.85)! - haversineKm(41.4, -81.85, JFK.lat, JFK.lon)) < 0.5, 'at the middle fix');
  assert.ok(remainingRouteKm(route, JFK.lat, JFK.lon)! < 0.5, 'arrived');
  // 10 km off the route abeam the middle fix: the offset is added, nothing is skipped
  const off = remainingRouteKm(route, 41.4 + 10 / 111.2, -81.85)!;
  assert.ok(off > haversineKm(41.4, -81.85, JFK.lat, JFK.lon) + 5);
  assert.equal(remainingRouteKm([], 0, 0), null);
});

test('ETA = remaining distance at the current ground speed; filed vs predicted is carried', () => {
  const plan = { source: 'FILED_FAA' as const, destination: JFK, points: [pt(ORD.lat, ORD.lon), pt(JFK.lat, JFK.lon)] };
  const km = haversineKm(ORD.lat, ORD.lon, JFK.lat, JFK.lon);
  const e = flightEta(plan, { lat: ORD.lat, lon: ORD.lon, gsKt: 450, onGround: false }, NOW)!;
  const expectMs = NOW + (km / (450 * 1.852)) * 3_600_000;
  assert.ok(Math.abs(e.etaMs - expectMs) < 1000);
  assert.equal(e.filed, true);
  assert.equal(e.destCode, 'JFK');
  assert.equal(etaProvenance(e), 'to JFK (filed)');
  const pred = flightEta({ ...plan, source: 'ROUTE_DB_PREDICTED' }, { lat: ORD.lat, lon: ORD.lon, gsKt: 450 }, NOW)!;
  assert.equal(pred.filed, false);
  assert.equal(etaProvenance(pred), 'to JFK — predicted destination, estimate');
});

test('no ETA on the ground, at taxi speed, without speed, destination or plan', () => {
  const plan = { source: 'FILED_FAA' as const, destination: JFK, points: [pt(ORD.lat, ORD.lon), pt(JFK.lat, JFK.lon)] };
  assert.equal(flightEta(plan, { lat: ORD.lat, lon: ORD.lon, gsKt: 450, onGround: true }, NOW), null);
  assert.equal(flightEta(plan, { lat: ORD.lat, lon: ORD.lon, gsKt: 20 }, NOW), null);
  assert.equal(flightEta(plan, { lat: ORD.lat, lon: ORD.lon, gsKt: null }, NOW), null);
  assert.equal(flightEta({ ...plan, destination: null }, { lat: ORD.lat, lon: ORD.lon, gsKt: 450 }, NOW), null);
  assert.equal(flightEta({ ...plan, source: 'NONE' }, { lat: ORD.lat, lon: ORD.lon, gsKt: 450 }, NOW), null);
  assert.equal(flightEta(null, { lat: 0, lon: 0, gsKt: 450 }, NOW), null);
});

test('a route that stops short of the destination is completed to it', () => {
  const plan = { source: 'HISTORY_PREDICTED' as const, destination: JFK, points: [pt(ORD.lat, ORD.lon), pt(41.4, -81.85)] };
  const e = flightEta(plan, { lat: ORD.lat, lon: ORD.lon, gsKt: 450 }, NOW)!;
  assert.ok(e.remainingKm > haversineKm(ORD.lat, ORD.lon, 41.4, -81.85) + 500);
});

test('smoothing: speed wobble moves the ETA a little, a real change shows at once, a new plane resets', () => {
  const s = new EtaSmoother();
  assert.equal(s.update('a', NOW + 3_600_000, NOW), NOW + 3_600_000);
  // a raw jump of 2 min one second later moves the shown ETA by ~1/30 of it
  const one = s.update('a', NOW + 3_720_000, NOW + 1000);
  const moved = one - (NOW + 3_600_000);
  assert.ok(moved > 0 && moved < 120_000 * (1 - Math.exp(-1000 / ETA_SMOOTH_TAU_MS)) + 1);
  // a re-plan beyond the snap distance is shown immediately
  assert.equal(s.update('a', NOW + 3_600_000 + ETA_SNAP_MS + 60_000, NOW + 2000), NOW + 3_600_000 + ETA_SNAP_MS + 60_000);
  assert.equal(s.update('b', NOW + 100, NOW + 3000), NOW + 100);
});

test('wiring: the card row and the destination label show the ETA through the time setting', () => {
  const row = readFileSync(join(here, '..', '..', 'components', 'PlannedRoute.tsx'), 'utf8');
  assert.match(row, /flightEta\(plan, pos, now\)/);
  assert.match(row, /fmtEta\(shown, now, \{ destZone \}\)/);
  assert.match(row, /data-testid="plane-eta"/);
  assert.match(row, /handleRef\.current\?\.setEtaText\(/);
  const page = readFileSync(join(here, '..', '..', 'pages', 'datamap.tsx'), 'utf8');
  assert.match(page, /getEtaPos: \(\) => \{/);
  assert.match(page, /data-testid="time-display-toggle"/);
  const find = readFileSync(join(here, 'planeFind.ts'), 'utf8');
  assert.doesNotMatch(find, /toISOString\(\)\.slice\(11/, 'no Zulu-only filed times left in the plane finder');
});
