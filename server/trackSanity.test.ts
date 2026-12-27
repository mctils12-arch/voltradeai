// shared/trackSanity.ts — the vessel track sanity filter (2026-12-16, owner
// report "SHIP TRACKS ZIGZAG"). Lives under server/ because CI runs
// server/*.test.ts and client/**/*.test.ts, not shared/.
//
// The fixtures in server/__fixtures__/vessel_zigzag/ are REAL tracks captured
// from production GET /api/data/track/vessels/:mmsi on 2026-12-16, unmodified.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import {
  sanitizeTrack, vesselSpeedCapKn, trackSanityNote, haversineKm,
  UNKNOWN_CAP_KN, TIME_SLACK_SEC, GRACE_KM, type TrackFix,
} from "../shared/trackSanity";

interface Fixture { mmsi: string; name: string; shiptype: number | null; points: TrackFix[] }
const load = (m: string): Fixture =>
  JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "__fixtures__", "vessel_zigzag", `${m}.json`), "utf8"));

/** fastest implied speed (kn) between consecutive fixes, raw dt (no slack) */
function maxKn(pts: TrackFix[], slack = 0): number {
  let mx = 0;
  for (let k = 1; k < pts.length; k++) {
    const km = haversineKm(pts[k - 1].la, pts[k - 1].lo, pts[k].la, pts[k].lo);
    if (km <= GRACE_KM) continue;
    const h = (pts[k].t - pts[k - 1].t + slack) / 3600;
    mx = Math.max(mx, km / 1.852 / h);
  }
  return mx;
}

test("fixture 210017000 (ELBWIND, cargo): the raw track jumps Helsinki <-> Kiel Canal; sanitized it never exceeds the cargo cap", () => {
  const f = load("210017000");
  assert.ok(maxKn(f.points) > 1000, "the captured zigzag: an implied 1,734 kn jump to the Kiel Canal and back");
  const cap = vesselSpeedCapKn(f.shiptype);
  assert.equal(cap, 35);
  const r = sanitizeTrack(f.points, { capKn: cap });
  assert.ok(maxKn(r.points, TIME_SLACK_SEC) <= cap, "every kept step is sailable at the cap");
  assert.ok(!r.points.some((p) => p.lo < 15), "the Kiel Canal fix (9.85E) is not on the Helsinki ship's line");
  assert.equal(r.dropped.jump, 1, "one isolated fix, not a transmitter: dropped and counted");
  assert.equal(r.collision, false);
  assert.equal(r.points.length, f.points.length - 1, "everything else is kept");
  // the newest fix is the ship's current one: the track still ends where the map shows it
  assert.deepEqual(r.points[r.points.length - 1], f.points[f.points.length - 1]);
});

test("fixture 268268603 (cargo): two transmitters on one MMSI are split, flagged, and never joined", () => {
  const f = load("268268603");
  assert.ok(maxKn(f.points) > 400, "the captured zigzag: 405 to 1,221 kn between the Gulf of Finland and inland Russia");
  const r = sanitizeTrack(f.points, { capKn: vesselSpeedCapKn(f.shiptype) });
  assert.equal(r.collision, true);
  assert.equal(r.interleaved, true, "both transmitters were heard during the same hours");
  assert.equal(r.others.length, 1);
  assert.ok(r.others[0].length >= 3);
  assert.ok(r.others[0].every((p) => p.lo > 32 && p.la < 58), "the other transmitter is the inland one (57.67N 32.53E)");
  assert.ok(r.points.every((p) => p.lo < 31), "the main track never visits the inland transmitter");
  assert.ok(maxKn(r.points, TIME_SLACK_SEC) <= r.capKn);
  assert.ok(maxKn(r.others[0], TIME_SLACK_SEC) <= r.capKn, "each transmitter's own segment is sailable");
  assert.deepEqual(r.points[r.points.length - 1], f.points[f.points.length - 1], "main = the transmitter heard most recently");
  // nothing silently lost: kept + other + dropped = input
  const total = r.points.length + r.others.reduce((s, o) => s + o.length, 0) + r.dropped.jump + r.dropped.duplicate + r.dropped.invalid;
  assert.equal(total, f.points.length);
  assert.match(trackSanityNote(r) || "", /Two transmitters report this MMSI/);
});

test("fixture 636092313 (a clean cargo voyage): unchanged, no note", () => {
  const f = load("636092313");
  const r = sanitizeTrack(f.points, { capKn: vesselSpeedCapKn(f.shiptype) });
  assert.deepEqual(r.points, f.points);
  assert.equal(r.others.length, 0);
  assert.deepEqual(r.dropped, { invalid: 0, duplicate: 0, jump: 0 });
  assert.equal(trackSanityNote(r), null);
});

test("a channel zigzag from two transmitters 40 km apart alternating every 10 min is two lines, not one", () => {
  // A sails east along a channel at ~10 kn; B sits at a berth 40 km north; the archive alternates between them
  const pts: TrackFix[] = [];
  for (let k = 0; k < 12; k++) {
    const t = 1_800_000_000 + k * 600;
    pts.push(k % 2 === 0 ? { t, la: 53.90, lo: 9.0 + k * 0.05 } : { t, la: 54.26, lo: 9.3 });
  }
  const r = sanitizeTrack(pts, { capKn: 35 });
  assert.equal(r.collision, true);
  const main = r.points, other = r.others[0];
  assert.ok(main.every((p) => p.la === 54.26) || main.every((p) => p.la === 53.90), "each line holds one transmitter only");
  assert.ok(other.every((p) => p.la !== main[0].la));
  assert.equal(main.length + other.length, 12);
});

test("out-of-order rows are time-sorted; exact duplicates and invalid rows are dropped and counted", () => {
  const pts = [
    { t: 300, la: 60.02, lo: 25.0 },
    { t: 100, la: 60.0, lo: 25.0 },
    { t: 200, la: 60.01, lo: 25.0 },
    { t: 200, la: 60.01, lo: 25.0 }, // same second, same place: one fix recorded twice
    { t: 250, la: Number.NaN, lo: 25.0 },
    { t: 260, la: 95, lo: 25.0 },
  ];
  const r = sanitizeTrack(pts, { capKn: 35 });
  assert.deepEqual(r.points.map((p) => p.t), [100, 200, 300]);
  assert.equal(r.dropped.duplicate, 1);
  assert.equal(r.dropped.invalid, 2);
  assert.equal(r.collision, false);
});

test("an anchored ship's GPS scatter is never cut, even seconds apart", () => {
  const pts: TrackFix[] = [];
  for (let k = 0; k < 20; k++) pts.push({ t: 1000 + k * 5, la: 59.898 + (k % 3) * 0.002, lo: 26.107 + (k % 2) * 0.003 });
  const r = sanitizeTrack(pts, { capKn: 25 });
  assert.equal(r.points.length, 20);
  assert.equal(r.dropped.jump, 0);
});

test("a long coverage gap is not a jump: a ship reappearing 200 km on after 10 h stays one track", () => {
  const pts: TrackFix[] = [
    { t: 0, la: 60.0, lo: 20.0 }, { t: 600, la: 60.0, lo: 20.05 }, { t: 1200, la: 60.0, lo: 20.1 },
    { t: 36_000, la: 60.0, lo: 23.7 }, { t: 36_600, la: 60.0, lo: 23.75 },
  ];
  const r = sanitizeTrack(pts, { capKn: 35 });
  assert.equal(r.points.length, 5);
  assert.equal(r.collision, false);
});

test("vesselSpeedCapKn: AIS ship-type classes (ITU-R M.1371 Table 53) and the unknown fallback", () => {
  assert.equal(vesselSpeedCapKn(70), 35);
  assert.equal(vesselSpeedCapKn(79), 35);
  assert.equal(vesselSpeedCapKn(84), 30);
  assert.equal(vesselSpeedCapKn(60), 60);
  assert.equal(vesselSpeedCapKn(40), 70);
  assert.equal(vesselSpeedCapKn(52), 25);
  assert.equal(vesselSpeedCapKn(37), 70);
  assert.equal(vesselSpeedCapKn(null), UNKNOWN_CAP_KN);
  assert.equal(vesselSpeedCapKn(undefined), UNKNOWN_CAP_KN);
  assert.equal(vesselSpeedCapKn(0), UNKNOWN_CAP_KN);
  assert.equal(vesselSpeedCapKn(99), UNKNOWN_CAP_KN);
  assert.ok(UNKNOWN_CAP_KN < 102.3, "below the AIS SOG field's not-available sentinel");
});

test("empty and one-point tracks pass through", () => {
  assert.deepEqual(sanitizeTrack([], { capKn: 35 }).points, []);
  const one = [{ t: 1, la: 1, lo: 1 }];
  assert.deepEqual(sanitizeTrack(one, { capKn: 35 }).points, one);
});
