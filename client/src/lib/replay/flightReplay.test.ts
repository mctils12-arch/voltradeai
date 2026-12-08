import { test } from "node:test";
import assert from "node:assert/strict";
import { flightReplayAsk, fixesBox, summarizeCardTrack, RECEIVE_PAD_SEC, type CardTrackResponse } from "./flightReplay.ts";
import { normalizeReplayRequest } from "./openReplay.ts";

/** the card keeps the summary of its track read; the ask is built from it at the click */
const ask = (hex: string, resp: CardTrackResponse | null | undefined, now: number) => flightReplayAsk(hex, summarizeCardTrack(resp), now);

const NOW = 1_765_000_000;

// the owner's N252QS shape: Port Angeles → Las Vegas, 379 fixes over 2.2 h
const flight = { start_t: NOW - 3 * 3600, end_t: NOW - 3 * 3600 + 7920, fixes: 379, in_progress: false };
const points = [
  { la: 48.12, lo: -123.5 }, { la: 44.0, lo: -120.6 }, { la: 39.9, lo: -117.8 }, { la: 36.08, lo: -115.15 },
];

test("a landed flight: its first fix to its last (+ the receive-stamp pad), framed on its fixes", () => {
  const r = ask("A2F5C1", { flight, points }, NOW);
  assert.ok(r.ok);
  if (!r.ok) return;
  assert.deepEqual(r.ask, {
    kind: "aircraft", id: "a2f5c1", from: flight.start_t, to: flight.end_t + RECEIVE_PAD_SEC,
    bbox: [-123.5, 36.08, -115.15, 48.12],
  });
  assert.equal(r.fixes, 379);
  assert.equal(r.inProgress, false);
  // openReplay takes it as it is: aircraft, the hex, the range, the box
  const n = normalizeReplayRequest(r.ask, NOW);
  assert.ok(n.ok);
  if (n.ok) {
    assert.equal(n.replay.id, "a2f5c1");
    assert.equal(n.replay.fromSec, flight.start_t);
    assert.equal(n.replay.toSec, flight.end_t + RECEIVE_PAD_SEC);
    assert.equal(n.replay.stepSec, 60, "a 2.2 h replay steps by the minute");
  }
});

test("a flight still in the air replays up to now; the pad never runs past now", () => {
  const live = ask("a2f5c1", { flight: { ...flight, end_t: NOW - 20, in_progress: true }, points }, NOW);
  assert.ok(live.ok && live.ask.to === NOW && live.inProgress);
  const justLanded = ask("a2f5c1", { flight: { ...flight, end_t: NOW - 30 }, points }, NOW);
  assert.ok(justLanded.ok && justLanded.ask.to === NOW);
});

test("no flight, or no fixes: a reason, never a request", () => {
  for (const resp of [null, undefined, {}, { flight: null }, { flight: { ...flight, fixes: 0 } }, { flight: { ...flight, end_t: flight.start_t - 5 } }]) {
    const r = ask("a2f5c1", resp, NOW);
    assert.equal(r.ok, false);
    if (!r.ok) assert.equal(r.reason, "No archived flight to replay");
  }
});

test("fixesBox: bad points skipped, a point grows to a box, the antimeridian gives no box", () => {
  assert.equal(fixesBox([]), null);
  assert.equal(fixesBox([{ la: NaN, lo: 3 }, { lo: 4 }]), null);
  const one = fixesBox([{ la: 36.08, lo: -115.15 }])!;
  assert.ok(one[2] - one[0] >= 0.0499 && one[3] - one[1] >= 0.0499);
  assert.ok(one[0] < -115.15 && one[2] > -115.15);
  assert.equal(fixesBox([{ la: 60, lo: 179.5 }, { la: 61, lo: -179.5 }]), null);
  // a box at the pole stays a valid [w,s,e,n]
  const pole = fixesBox([{ la: 90, lo: 0 }])!;
  assert.ok(pole[3] <= 90 && pole[1] < pole[3]);
  // without a box the ask still opens (the focus flies to the plane)
  const r = ask("a2f5c1", { flight, points: [{ la: 60, lo: 179.5 }, { la: 61, lo: -179.5 }] }, NOW);
  assert.ok(r.ok && r.ask.bbox === undefined);
});
