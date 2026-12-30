// A past flight as the map and the card show it. Run: npx tsx --test client/src/lib/air/pastFlight.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { airportCode, flightLength, flightMissing, flightRoute, flightRows, heardAt, ownPastPoints, readPastTrack, standOnGround, trackBounds, tripView } from "./pastFlight.ts";
import { FLIGHT_SPLIT_GAP_SEC } from "./trackModel.ts";

const T = 1_797_961_846; // Dec 22 2026, 12:50 PM in New York
const ap = (id: string) => ({ id, name: id });

test("a row says from where to where in the names people use, and never makes one up", () => {
  assert.equal(airportCode(ap("KMIA")), "MIA");
  assert.equal(airportCode(ap("EGLL")), "EGLL");
  assert.equal(airportCode(ap("US-12876")), null, "a record id is no airport's name");
  assert.equal(airportCode(null), null);
  const r = (from: string | null, to: string | null, callsigns = ["AAL3196"]) => flightRoute({ from: from ? ap(from) : null, to: to ? ap(to) : null, callsigns });
  assert.equal(r("KMIA", "KLGA"), "MIA to LGA");
  assert.equal(r("KMIA", null), "From MIA");
  assert.equal(r(null, "KLGA"), "To LGA");
  assert.equal(r(null, null), "AAL3196");
  assert.equal(r(null, null, []), "Airports not recorded");
  assert.equal(flightMissing({ startMissing: true, endMissing: false }), "Start not recorded");
  assert.equal(flightMissing({ startMissing: true, endMissing: true }), "Start and end not recorded");
  assert.equal(flightMissing({ startMissing: false, endMissing: false }), null);
  assert.deepEqual([flightLength(8760), flightLength(7200), flightLength(2520), flightLength(-5)], ["2 h 26 min", "2 h", "42 min", "0 min"]);
});

const own = (start_t: number, min: number, extra: object = {}) => ({ start_t, end_t: start_t + min * 60, duration_s: min * 60, ...extra });
const rec = (takeoff_t: number, min: number, extra: object = {}) => ({
  from_t: takeoff_t - 900, to_t: takeoff_t + min * 60 + 300, takeoff_t, landing_t: takeoff_t + min * 60, callsign: "AAL3196 ",
  from_airport: ap("KMIA"), to_airport: ap("KLGA"), start_seen: true, end_seen: true, ...extra,
});

test("two records, one list: newest first, one row for a flight both hold, the whole one", () => {
  const rows = flightRows([
    own(T + 1200, 60, { quality: "partial_start" }), own(T + 6000, 40), // the same flight in ours: joined late, cut in two
    own(T + 90_000, 80, { callsigns: ["AAL1 ", "AAL1", null], quality: "signal_lost_airborne" }), // a day the other lacks
    own(T + 6000, 120, { quality: "partial_start" }), // joined 46 minutes before the landing, ended long after it
    own(T + 50_000, 10, { is_flight: false }),
  ], { recorded: true, flights: [rec(T, 146), rec(T - 80_000, 100, { from_airport: null, start_seen: false })] });
  assert.deepEqual(rows.map((r) => [r.start_t - T, r.source]), [[90_000, "own"], [0, "recorded"], [-80_000, "recorded"]]);
  assert.equal(flightRoute(rows[1]), "MIA to LGA");
  assert.deepEqual(rows[0].callsigns, ["AAL1"]);
  assert.equal(flightMissing(rows[0]), "End not recorded");
  assert.equal(flightMissing(rows[2]), "Start not recorded");
  assert.equal(flightRows([own(T, 60)], null).length, 1, "without the daily record ours stands alone");
  const seconds = { ...own(T, 1), duration_s: 20, end_t: T + 20 };
  assert.equal(flightRows([{ ...seconds, from_airport: null, to_airport: null }], null).length, 0, "a flight only just picked up is no past flight");
  assert.equal(flightRows([{ ...seconds, from_airport: ap("KCLT"), to_airport: null }], null).length, 1, "a hop with an airport stays");
});

const answer = {
  recorded: true, status: "partial", reason: "A piece is missing.", callsign: "AAL3196 ", ty: "A321",
  flight: { from_t: T - 60, to_t: T + 1000, takeoff_t: T, landing_t: T + 900, from_airport: null, to_airport: null },
  points: [[T - 60, 25.79, -80.29, null], [T, 25.8, -80.28, 100], [T + 60, 25.9, -80.2, 900], [T + 600, 27, -80, 9000], [T + 1000, 27.5, -80, null]] as [number, number, number, number | null][],
  gaps: [T + 600], credit: { text: "Recorded positions: adsb.lol contributors", url: "https://adsb.lol", licence: "ODbL" },
};

test("the recorded track: standing on the ground says so, a hole is two edges with no height, nothing is filled in", () => {
  const p = readPastTrack(answer)!;
  assert.equal(p.callsign, "AAL3196");
  assert.equal(p.note, "A piece is missing.");
  assert.equal(p.takeoffT, T);
  assert.equal(p.points.length, 7);
  assert.deepEqual(p.points.map((q) => !!q.ground), [true, false, false, false, false, false, true]);
  assert.deepEqual(p.points.map((q) => !!q.silent), [false, false, false, true, true, false, false]);
  assert.deepEqual([p.points[3].la, p.points[4].la], [25.9, 27], "the edges sit on the positions heard either side");
  for (const bad of [null, undefined, {}, { ...answer, recorded: false }, { ...answer, status: "none" }, { ...answer, points: [] }, { ...answer, flight: null }]) assert.equal(readPastTrack(bad as typeof answer), null);
});

test("our own archive's long silences are marked the same way", () => {
  const p = (t: number) => ({ t, la: 1, lo: 2, al: 3000 });
  assert.equal(ownPastPoints([p(0), p(300), p(600)]).length, 3);
  assert.deepEqual(ownPastPoints([p(0), p(FLIGHT_SPLIT_GAP_SEC + 1)]).map((q) => !!q.silent), [false, true, true, false]);
});

test("a plane on the ground stands at the ground's height, or its nearest own until the ground is known", () => {
  const { points } = readPastTrack(answer)!;
  const up = standOnGround(points, () => 3);
  assert.deepEqual([up[0].al, up[1].al, up[6].al], [3, 100, 3]);
  const none = standOnGround(points, () => null);
  assert.deepEqual([none[0].al, none[6].al], [100, 9000]);
  const air = points.filter((p) => !p.ground);
  assert.equal(standOnGround(air, () => 3), air);
});

test("in a hole the plane waits where it was last heard, and is never put on a line nobody recorded", () => {
  const { points } = readPastTrack(answer)!;
  assert.equal(heardAt(points, T - 100), null);
  assert.deepEqual(heardAt(points, T - 30), { la: 25.79, lo: -80.29, al: null, ground: true, silent: false });
  assert.deepEqual(heardAt(points, T + 300), { la: 25.9, lo: -80.2, al: 900, ground: false, silent: true });
  assert.deepEqual(heardAt(points, T + 700), { la: 27, lo: -80, al: 9000, ground: false, silent: false });
  assert.equal(heardAt(points, T + 99_999)!.ground, true);
});

test("the whole trip fits the free part of the map, also over the date line and for a hop round the field", () => {
  const b = trackBounds([{ la: 25.8, lo: -80.3 }, { la: 40.8, lo: -73.9 }])!;
  assert.deepEqual(b, [[-80.3, 25.8], [-73.9, 40.8]]);
  const v = tripView(b, { w: 1280, h: 720 }, { left: 0, top: 60, right: 380, bottom: 200 });
  const px = (lat: number) => (0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI)) * 512 * 2 ** v.zoom;
  assert.ok(px(25.8) - px(40.8) <= 460 && px(25.8) - px(40.8) > 300, "tall trip: height decides");
  assert.ok(Math.abs(px(v.center[1]) - (px(25.8) + px(40.8)) / 2) < 0.01, "its middle on screen, not its middle latitude");
  // tilted, on a phone: both ends where they can be seen, by the map's own perspective
  const box = { w: 360, h: 636 }, pad = { left: 0, top: 0, right: 0, bottom: 136 }, clear = { left: 0, top: 130, right: 0, bottom: 84 }, pitch = 30;
  const t = tripView(b, box, pad, { pitch, clear }), S = 512 * 2 ** t.zoom, D = 1.5 * box.h, tilt = (pitch * Math.PI) / 180;
  const my = (lat: number) => (0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI)) * S;
  const at = (lat: number) => { const g = my(lat) - my(t.center[1]); return (box.h - pad.bottom) / 2 + (g * Math.cos(tilt) * D) / (D - g * Math.sin(tilt)); };
  assert.ok(at(40.8) > 130 && at(25.8) < box.h - pad.bottom - 84, `the ends stand at ${at(40.8).toFixed()} and ${at(25.8).toFixed()} of ${box.h}`);
  assert.ok(at(25.8) - at(40.8) > 200, "and fill what is free");
  const d = trackBounds([{ la: 35, lo: 170 }, { la: 40, lo: -170 }])!;
  assert.deepEqual(d, [[170, 35], [190, 40]]);
  assert.equal(Math.abs(tripView(d, { w: 1280, h: 720 }, { left: 0, top: 0, right: 0, bottom: 0 }).center[0]), 180);
  assert.equal(tripView([[1, 1], [1, 1]], { w: 1280, h: 720 }, { left: 0, top: 0, right: 0, bottom: 0 }).zoom, 11);
  assert.equal(trackBounds([]), null);
});
