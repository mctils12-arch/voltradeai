// "Take me there" on an airline (2026-12-10): the clustering rule picks
// where MOST of the matched planes are, not a box around every outlier.
import { test } from "node:test";
import assert from "node:assert/strict";
import { clusterFleet, clusterZoom, greatCircleKm, sphericalCenter, type FleetPoint } from "./fleetClusters.js";
import { buildFleetNav, clusterLabel, fleetNote, fleetStepWords, flyTargetOf, isUsersPick, nextFleetStep, type FleetGroupAnswer } from "./fleetGroupNav.js";

/** deterministic pseudo-random (LCG) */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}
function blob(n: number, lat: number, lon: number, spread: number, seed: number): FleetPoint[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => ({ lat: lat + (r() * 2 - 1) * spread, lon: lon + (r() * 2 - 1) * spread * 1.6 }));
}

// a fleet split across two continents + an Atlantic stream + outliers
const US = blob(60, 38.5, -95, 7, 1);
const EU = blob(30, 50, 8, 4, 2);
const NAT = Array.from({ length: 8 }, (_, i) => ({ lat: 51 + (i % 3), lon: -57 + i * 6 }));
const ASIA = [{ lat: 35.55, lon: 139.78 }, { lat: 35.7, lon: 139.6 }];
const PACIFIC = [{ lat: 21, lon: -158 }];
const FLEET = [...US, ...EU, ...NAT, ...ASIA, ...PACIFIC];

test("two continents + outliers: the densest cluster is the US, then Europe; the ocean stream does not merge them", () => {
  const cs = clusterFleet(FLEET);
  assert.equal(cs.reduce((s, c) => s + c.count, 0), FLEET.length, "every plane is in exactly one cluster");
  assert.ok(cs[0].count >= 55, `first cluster holds most of the US group (${cs[0].count})`);
  assert.ok(greatCircleKm(cs[0].center.lat, cs[0].center.lon, 38.5, -95) < 600, JSON.stringify(cs[0].center));
  assert.ok(cs[1].count >= 28 && cs[1].count < 45, `second is Europe (${cs[1].count})`);
  assert.ok(greatCircleKm(cs[1].center.lat, cs[1].center.lon, 50, 8) < 600, JSON.stringify(cs[1].center));
  // Japan's two planes are their own cluster, never pulled into a continent
  assert.ok(cs.some((c) => c.count === 2 && greatCircleKm(c.center.lat, c.center.lon, 35.6, 139.7) < 100));
  // the densest cluster's view is the US, not a box from Hawaii to Tokyo
  assert.ok(cs[0].radiusKm < 1500, `radius ${cs[0].radiusKm}`);
  assert.ok(cs.length >= 4);
});

test("the antimeridian: a group straddling 180° is ONE cluster centred on it", () => {
  const pts = [...blob(10, 52, 179, 1, 3), ...blob(10, 52, -179, 1, 4)].map((p) => ({ lat: p.lat, lon: ((p.lon + 540) % 360) - 180 }));
  const cs = clusterFleet(pts);
  assert.equal(cs[0].count, 20);
  assert.ok(Math.abs(Math.abs(cs[0].center.lon) - 180) < 2, JSON.stringify(cs[0].center));
  assert.ok(cs[0].radiusKm < 400);
});

test("the poles: planes around the North Pole on every longitude are ONE cluster near 90°N", () => {
  const pts = Array.from({ length: 12 }, (_, i) => ({ lat: 87.5 + (i % 3) * 0.5, lon: -180 + i * 30 }));
  const cs = clusterFleet(pts);
  assert.equal(cs.length, 1);
  assert.ok(cs[0].center.lat > 85, JSON.stringify(cs[0].center));
  assert.equal(sphericalCenter([{ lat: -89, lon: 0 }, { lat: -89, lon: 180 }]).lat < -88, true);
});

test("ranking is stable: ties go west to east; empty input is no cluster", () => {
  assert.deepEqual(clusterFleet([]), []);
  const cs = clusterFleet([{ lat: 10, lon: 100 }, { lat: 10, lon: -100 }]);
  assert.deepEqual(cs.map((c) => Math.round(c.center.lon)), [-100, 100]);
  assert.deepEqual(clusterFleet([{ lat: NaN, lon: 0 }]), []);
});

test("zoom fits the cluster on a phone and on a desktop", () => {
  const c = { radiusKm: 1200, center: { lat: 39, lon: -95 } };
  const phone = clusterZoom(c, 390), desk = clusterZoom(c, 900);
  assert.ok(phone >= 1.5 && phone < desk && desk <= 9, `${phone} ${desk}`);
  assert.ok(clusterZoom({ radiusKm: 10, center: { lat: 0, lon: 0 } }, 900) <= 9);
});

const answer = (over: Partial<FleetGroupAnswer> = {}): FleetGroupAnswer => ({
  at: 0, prefix: "AAL",
  snapshot: { rows: 11842, last_ingest_at: "2026-12-10T22:00:00Z", age_s: 12, state: "live", note: null },
  matched: FLEET.length + 3, left_out_stale: 3, max_position_age_s: 120, matched_fresh: FLEET.length,
  returned: FLEET.length, cap: 1500, sampled: false, sources: { adsblol: FLEET.length }, fields: ["lon", "lat", "callsign", "age_s"],
  rows: FLEET.map((p, i) => [p.lon, p.lat, `AAL${i}`, 5]),
  ...over,
});

test("the control's words: '2 of 5 · 14 planes', the honest note, and the empty answer", () => {
  const nav = buildFleetNav(answer());
  assert.match(clusterLabel(nav, 0), /^1 of \d+ · \d+ planes$/);
  assert.match(clusterLabel(nav, 1), new RegExp(`^2 of ${nav.clusters.length} · ${nav.clusters[1].count} planes$`));
  assert.match(fleetNote(nav), /^101 AAL\* callsigns the server can see now \(worldwide snapshot 12 s old, 11,842 planes held\) — not the whole fleet; 3 left out: position over 2 min old$/);
  const t = flyTargetOf(nav, 0, 390);
  assert.ok(t && greatCircleKm(t.lat, t.lon, 38.5, -95) < 600);
  assert.equal(flyTargetOf(nav, 99, 390), null);

  const none = buildFleetNav(answer({ rows: [], matched: 0, matched_fresh: 0, returned: 0, left_out_stale: 0 }));
  assert.equal(none.clusters.length, 0);
  assert.equal(fleetNote(none), "No AAL* callsigns with a current position in the worldwide snapshot 12 s old, 11,842 planes held.");
  const empty = buildFleetNav(answer({ rows: [], matched: 0, matched_fresh: 0, returned: 0, snapshot: { rows: 0, last_ingest_at: null, age_s: null, state: "empty", note: "The server holds no worldwide aircraft snapshot right now. Nothing was fetched for this request." } }));
  assert.match(fleetNote(empty), /^The server holds no worldwide aircraft snapshot/);
});

test("the camera moves on the user's pick only: a control that mounts on an airline already picked waits for a tap", () => {
  // the Legend reopened (or the aircraft layer toggled back on) with American still picked
  assert.equal(isUsersPick("AAL", "AAL", false), false, "mounting is not a pick");
  // no airline at mount, then the user picks one
  assert.equal(isUsersPick(null, "AAL", true), true);
  // mounted on American, the user switches to Delta, then back to American
  assert.equal(isUsersPick("AAL", "DAL", true), true);
  assert.equal(isUsersPick("AAL", "AAL", true), true, "picked again after a change is a pick");
  // nothing picked never flies
  assert.equal(isUsersPick("AAL", null, true), false);
  assert.equal(isUsersPick(null, null, false), false);

  // the waiting control: the first tap goes to the cluster it shows, not past it
  const waiting = { index: 0, flown: false };
  assert.equal(fleetStepWords(waiting, 5), "Take me there ›");
  assert.equal(fleetStepWords(waiting, 1), "Take me there ›", "one cluster still needs a way to go there");
  assert.deepEqual(nextFleetStep(waiting, 5), { index: 0, flown: true });
  // after that it steps and wraps
  assert.equal(fleetStepWords({ index: 0, flown: true }, 5), "Next cluster ›");
  assert.deepEqual(nextFleetStep({ index: 0, flown: true }, 5), { index: 1, flown: true });
  assert.deepEqual(nextFleetStep({ index: 4, flown: true }, 5), { index: 0, flown: true });
  // one cluster, already there: nothing left for the button to do
  assert.equal(fleetStepWords({ index: 0, flown: true }, 1), null);
  // no match: no button, no step
  assert.equal(fleetStepWords(waiting, 0), null);
  assert.deepEqual(nextFleetStep(waiting, 0), waiting);
});
