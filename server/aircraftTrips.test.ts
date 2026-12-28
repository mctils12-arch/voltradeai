import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { splitTrips, fullTrackAsync, tripsCoverage, classifyTrip, TRIP_GAP_SEC, type ArchivedFix } from "./aircraftTrips";

const fix = (t: number, extra: Partial<ArchivedFix> = {}): ArchivedFix =>
  ({ t, la: 40 + t / 1e6, lo: -95 + t / 1e6, al: 9000, c: "SWA762", ...extra });

// ── splitTrips ──────────────────────────────────────────────────────────────

test("one continuous airborne track is one trip, newest-first ordering fields intact", () => {
  const fixes = [0, 60, 120, 180, 240].map((s) => fix(1000 + s));
  const trips = splitTrips(fixes);
  assert.equal(trips.length, 1);
  assert.equal(trips[0].fixes, 5);
  assert.equal(trips[0].duration_s, 240);
  assert.deepEqual(trips[0].callsigns, ["SWA762"]);
  assert.equal(trips[0].max_alt_m, 9000);
});

test("a gap > 45 min splits into two trips, newest first", () => {
  const a = [0, 60, 120].map((s) => fix(1000 + s));
  const b = [0, 60, 120].map((s) => fix(1000 + 120 + TRIP_GAP_SEC + 60 + s, { c: "SWA100" }));
  const trips = splitTrips([...a, ...b]);
  assert.equal(trips.length, 2);
  assert.ok(trips[0].start_t > trips[1].start_t, "newest trip first");
  assert.deepEqual(trips[0].callsigns, ["SWA100"]);
});

test("a >=15min ground dwell inside an airborne track splits; the dwell's last fix leads the next trip in", () => {
  const leg1 = [0, 60, 120].map((s) => fix(1000 + s));
  const dwell = [180, 600, 1080].map((s) => fix(1000 + s, { al: null, g: true }));
  const leg2 = [1140, 1200, 1260].map((s) => fix(1000 + s));
  const trips = splitTrips([...leg1, ...dwell, ...leg2]);
  assert.equal(trips.length, 2);
  const older = trips[1], newer = trips[0];
  assert.equal(older.end_t, 1000 + 1080, "trip 1 ends at the dwell");
  assert.equal(newer.start_t, 1000 + 1080, "dwell's last fix is the takeoff lead-in");
});

test("a parked transponder alone (never airborne) is one ground track, not many trips", () => {
  const parked = [0, 1200, 2400, 3600].map((s) => fix(1000 + s, { al: null, g: true }));
  const trips = splitTrips(parked);
  assert.equal(trips.length, 1);
  assert.equal(trips[0].max_alt_m, null, "no altitude ever seen -> honest null");
});

test("segments below the minimum fix count are dropped as noise", () => {
  const lone = [fix(1000), fix(1000 + TRIP_GAP_SEC + 100)];
  assert.equal(splitTrips(lone).length, 0);
});

test("empty input -> empty output", () => {
  assert.deepEqual(splitTrips([]), []);
});

// ── fullTrackAsync (real files in a temp archive) ───────────────────────────

test("fullTrackAsync reads ALL retained days (not 48h), keeps c/al/g, respects time bounds", async () => {
  const base = mkdtempSync(path.join(tmpdir(), "trips-"));
  const dir = path.join(base, "aircraft");
  mkdirSync(dir, { recursive: true });
  const mk = (day: string, hour: string, rows: object[]) =>
    writeFileSync(path.join(dir, `${day}-${hour}.jsonl`), rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
  const t3d = Math.floor(Date.parse("2026-08-05T10:00:00Z") / 1000);
  const t1d = Math.floor(Date.parse("2026-08-07T10:00:00Z") / 1000);
  mk("2026-08-05", "10", [
    { t: t3d, i: "abe872", c: "SWA762", la: 37.3, lo: -102.7, al: 11000 },
    { t: t3d + 60, i: "ffffff", c: "OTHER1", la: 1, lo: 1, al: 5000 }, // other hex filtered out
  ]);
  mk("2026-08-07", "10", [
    { t: t1d, i: "abe872", c: "SWA100", la: 38.0, lo: -100.0, g: true },
  ]);
  const all = await fullTrackAsync("aircraft", "abe872", base);
  assert.equal(all.length, 2, "3-day-old fix included — recentTrack's 48h cap does not apply");
  assert.equal(all[0].c, "SWA762");
  assert.equal(all[1].g, true);
  assert.equal(all[1].al, null);
  const bounded = await fullTrackAsync("aircraft", "abe872", base, { fromSec: t1d - 3600 });
  assert.equal(bounded.length, 1, "time bound excludes the older day");
  assert.equal(bounded[0].c, "SWA100");
  rmSync(base, { recursive: true, force: true });
});

test("tripsCoverage states the raw-retention bound and the thinning caveat", () => {
  const c = tripsCoverage();
  assert.equal(c.raw_days, 30);
  assert.match(c.note, /retained 30 days/);
  assert.match(c.note, /lower bounds/);
});

test("fullTrackAsync collapses same-second poller+backfill duplicates, keeping the altitude-bearing fix", async () => {
  const base = mkdtempSync(path.join(tmpdir(), "dedupe-"));
  const dir = path.join(base, "aircraft");
  mkdirSync(dir, { recursive: true });
  const t0 = Math.floor(Date.parse("2026-08-08T10:00:00Z") / 1000);
  writeFileSync(path.join(dir, "2026-08-08-10.jsonl"), [
    { t: t0, i: "ab8c8e", la: 41.92, lo: -72.70 },              // poller fix, no altitude
    { t: t0, i: "ab8c8e", la: 41.9221, lo: -72.7071, al: 594 }, // backfill same second, altitude
    { t: t0 + 30, i: "ab8c8e", la: 41.93, lo: -72.69, al: 800 },
  ].map((r) => JSON.stringify(r)).join("\n") + "\n");
  const pts = await fullTrackAsync("aircraft", "ab8c8e", base);
  assert.equal(pts.length, 2, "same-second duplicate collapsed");
  assert.equal(pts[0].al, 594, "the altitude-bearing fix wins");
  rmSync(base, { recursive: true, force: true });
});

test("off_t and on_t leave out the time parked: a landing doesn't share its minute with the next take-off", () => {
  const park = (from: number, to: number) => { const out = []; for (let t = from; t <= to; t += 300) out.push(fix(t, { al: null, g: true })); return out; }, air = (from: number, to: number) => { const out = []; for (let t = from; t <= to; t += 300) out.push(fix(t, { al: t - from < 300 || to - t < 300 ? 900 : 9000 })); return out; };
  const [second, first] = splitTrips([
    ...park(0, 900), ...air(1000, 6700),
    ...park(7000, 14500), fix(14600, { al: 900 }), fix(15000, { al: 5000 }), fix(15200, { al: 6000 }),
  ]);
  assert.deepEqual([first.off_t, first.on_t].map((t) => t - first.start_t), [900, 7000]); assert.equal(second.off_t - first.start_t, 14500);
  assert.equal(first.end_t, second.start_t, "start_t and end_t stay as they were"); assert.equal(second.on_t, second.end_t, "not on the ground yet");
  // no altitude is not the ground
  const quiet = splitTrips([fix(0, { al: 9000 }), fix(60, { al: 9000 }), fix(120, { al: 8000 }), fix(180, { al: null })])[0]; assert.equal(quiet.on_t, quiet.end_t);
});

// ── QC-1 trip quality (human directive 2026-08-11) ──────────────────────────

test("classifyTrip: a real flight — ground, climb, cruise, descend, ground — is complete", () => {
  const s = [
    fix(0, { al: null, g: true }), fix(60, { al: 300 }), fix(120, { al: 5000 }),
    fix(180, { al: 9000 }), fix(240, { al: 2000 }), fix(300, { al: null, g: true }),
  ];
  assert.equal(classifyTrip(s).quality, "complete");
});

test("classifyTrip: taxi-around with ADS-B on is NOT a flight", () => {
  const s = [fix(0, { al: null, g: true }), fix(60, { al: null, g: true }), fix(120, { al: null, g: true })];
  const q = classifyTrip(s);
  assert.equal(q.quality, "taxi_only");
  // low hops under the airborne threshold also stay taxi_only
  const hop = [fix(0, { al: 200 }), fix(60, { al: 350 }), fix(120, { al: 210 })];
  assert.equal(classifyTrip(hop).quality, "taxi_only");
});

test("classifyTrip: first-seen-at-cruise is partial_start (coverage began mid-flight)", () => {
  const s = [fix(0, { al: 10000 }), fix(60, { al: 9000 }), fix(120, { al: 400 }), fix(180, { al: null, g: true })];
  assert.equal(classifyTrip(s).quality, "partial_start");
});

test("classifyTrip: last-seen-at-altitude is signal_lost_airborne — logged, never asserted as a crash", () => {
  const s = [fix(0, { al: null, g: true }), fix(60, { al: 4000 }), fix(120, { al: 11000 })];
  const q = classifyTrip(s);
  assert.equal(q.quality, "signal_lost_airborne");
  assert.match(q.basis, /never asserted/);
});

test("classifyTrip: airborne at both ends is a pass through coverage (partial_both)", () => {
  const s = [fix(0, { al: 11000 }), fix(60, { al: 11500 }), fix(120, { al: 10800 })];
  assert.equal(classifyTrip(s).quality, "partial_both");
});

test("splitTrips carries quality + basis on every trip", () => {
  const fixes = [
    fix(0, { al: null, g: true }), fix(60, { al: 5000 }), fix(120, { al: 9000 }), fix(180, { al: null, g: true }),
  ];
  const trips = splitTrips(fixes);
  assert.equal(trips.length, 1);
  assert.equal(trips[0].quality, "complete");
  assert.ok(trips[0].quality_basis.length > 0);
});

// ── per-hour-file id bloom (2026-10-01) ─────────────────────────────────────
test("fullTrackAsync bloom: second scan skips files lacking the id, results identical", async () => {
  const { _resetBloomCache, bloomCacheSize, bloomAdd, bloomMayHave } = await import("./aircraftTrips");
  _resetBloomCache();
  const base = mkdtempSync(path.join(tmpdir(), "bloom-"));
  const dir = path.join(base, "aircraft");
  mkdirSync(dir, { recursive: true });
  const t0 = Math.floor(Date.parse("2026-08-05T10:00:00Z") / 1000);
  const wr = (h: string, rows: object[]) =>
    writeFileSync(path.join(dir, `2026-08-05-${h}.jsonl`), rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
  wr("10", [{ t: t0, i: "abe872", la: 1, lo: 1, al: 100 }, { t: t0 + 5, i: "111111", la: 2, lo: 2 }]);
  wr("11", [{ t: t0 + 3600, i: "222222", la: 3, lo: 3 }]);
  const a = await fullTrackAsync("aircraft", "abe872", base);
  assert.equal(bloomCacheSize(), 2, "both closed hour files got a filter");
  const b = await fullTrackAsync("aircraft", "abe872", base);
  assert.deepEqual(b, a, "identical result with the filters in play");
  assert.equal((await fullTrackAsync("aircraft", "222222", base)).length, 1, "other id still found via filter");
  assert.equal((await fullTrackAsync("aircraft", "999999", base)).length, 0);
  const bl = new Uint8Array(1 << 15);
  bloomAdd(bl, "abc123");
  assert.ok(bloomMayHave(bl, "abc123"));
  rmSync(base, { recursive: true, force: true });
});

test("fullTrackAsync bloom: a rewritten file is re-read (size/mtime key), never stale-skipped", async () => {
  const { _resetBloomCache } = await import("./aircraftTrips");
  _resetBloomCache();
  const base = mkdtempSync(path.join(tmpdir(), "bloom2-"));
  const dir = path.join(base, "aircraft");
  mkdirSync(dir, { recursive: true });
  const fp = path.join(dir, "2026-08-05-10.jsonl");
  const t0 = Math.floor(Date.parse("2026-08-05T10:00:00Z") / 1000);
  writeFileSync(fp, JSON.stringify({ t: t0, i: "aaaaaa", la: 1, lo: 1 }) + "\n");
  assert.equal((await fullTrackAsync("aircraft", "bbbbbb", base)).length, 0);
  writeFileSync(fp, JSON.stringify({ t: t0, i: "aaaaaa", la: 1, lo: 1 }) + "\n" + JSON.stringify({ t: t0 + 9, i: "bbbbbb", la: 2, lo: 2 }) + "\n");
  assert.equal((await fullTrackAsync("aircraft", "bbbbbb", base)).length, 1);
  rmSync(base, { recursive: true, force: true });
});
