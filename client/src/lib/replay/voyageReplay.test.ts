// "Replay this voyage" (2026-12-10): the ship card's own track read -> one openReplay request.
// Run: npx tsx --test client/src/lib/replay/voyageReplay.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  summarizeCardVoyage, voyageReplayAsk, voyageReplayTitle, NO_VOYAGE_REASON, VOYAGE_END_PAD_SEC, VOYAGE_GAP_SEC, VOYAGE_LIVE_SEC,
} from "./voyageReplay.ts";
import { normalizeReplayRequest } from "./openReplay.ts";

const NOW = 1_765_000_000;
const MMSI = "366999001";
type P = { t: number; la: number; lo: number };
/** n fixes every `every` s ending at `end`, heading north-east from (la, lo) */
function leg(end: number, n: number, every: number, la = 29.3, lo = -94.8): P[] {
  return Array.from({ length: n }, (_, k) => ({ t: end - (n - 1 - k) * every, la: la + k * 0.01, lo: lo + k * 0.015 }));
}
const ask = (pts: Array<Partial<P>> | null | undefined, now = NOW, mmsi = MMSI) =>
  voyageReplayAsk(mmsi, summarizeCardVoyage(pts == null ? (pts as null) : { points: pts }), now);

test("span: the continuous stretch ending at the newest fix; a hole over 6 h ends it, a shorter one does not", () => {
  // an older leg, a 7 h hole, then today's leg with a 2 h coverage dropout inside it
  const older = leg(NOW - 30 * 3600, 20, 600, 25, -90);
  const a = leg(NOW - 6 * 3600, 30, 600);
  const b = leg(NOW - 600, 25, 600, 29.7, -94.2); // 2 h + after a's last fix: a dropout, same voyage
  assert.ok(a[0].t - older[older.length - 1].t > VOYAGE_GAP_SEC);
  assert.ok(b[0].t - a[a.length - 1].t < VOYAGE_GAP_SEC && b[0].t - a[a.length - 1].t > 3600);
  const s = summarizeCardVoyage({ points: [...b, ...older, ...a] }); // unsorted, as a merge could be
  assert.deepEqual(s.voyage, { start_t: a[0].t, end_t: b[b.length - 1].t, fixes: 55, fromReadStart: false });
  // the box is the voyage's, not the older leg's
  assert.ok(s.bbox && s.bbox[1] >= 29.29 && s.bbox[0] >= -94.81, JSON.stringify(s.bbox));
  // exactly 6 h apart is still the same voyage (at most VOYAGE_GAP_SEC)
  const edge = summarizeCardVoyage({ points: [{ t: NOW - VOYAGE_GAP_SEC - 600, la: 1, lo: 1 }, { t: NOW - 600, la: 1.1, lo: 1.1 }] });
  assert.equal(edge.voyage!.fixes, 2);
});

test("a ship still reporting replays up to now; a stopped report ends just after its last fix", () => {
  const live = ask(leg(NOW - 120, 40, 600));
  assert.ok(live.ok);
  if (live.ok) {
    assert.equal(live.ask.to, NOW);
    assert.equal(live.underway, true);
    assert.equal(live.fixes, 40);
    assert.equal(live.ask.from, NOW - 120 - 39 * 600);
    assert.equal(live.ask.kind, "vessels");
    assert.equal(live.ask.id, MMSI);
    assert.equal(live.fromReadStart, true, "the whole read is one voyage: it may have begun before the read");
  }
  const end = NOW - VOYAGE_LIVE_SEC - 3600;
  const quiet = ask(leg(end, 12, 600));
  assert.ok(quiet.ok);
  if (quiet.ok) {
    assert.equal(quiet.ask.to, end + VOYAGE_END_PAD_SEC, "the pad keeps the last fix inside the range");
    assert.equal(quiet.underway, false);
  }
  // the pad never runs past now
  const justQuiet = ask(leg(NOW - VOYAGE_LIVE_SEC - 10, 5, 600));
  assert.ok(justQuiet.ok && justQuiet.ask.to <= NOW);
});

test("pad and box: the ask goes through openReplay unchanged (vessels, the MMSI, the range, the box)", () => {
  const pts = leg(NOW - 2 * 3600, 37, 600);
  const r = ask(pts);
  assert.ok(r.ok);
  if (!r.ok) return;
  const [w, s, e, n0] = r.ask.bbox!;
  assert.ok(Math.abs(w - -94.8) < 1e-9 && Math.abs(s - 29.3) < 1e-9, "west/south: the first fix");
  assert.ok(Math.abs(e - -94.26) < 1e-9 && Math.abs(n0 - 29.66) < 1e-9, "east/north: the newest fix");
  const n = normalizeReplayRequest(r.ask, NOW);
  assert.ok(n.ok);
  if (n.ok) {
    assert.equal(n.replay.kind, "vessels");
    assert.equal(n.replay.id, MMSI);
    assert.equal(n.replay.fromSec, pts[0].t);
    assert.equal(n.replay.toSec, pts[36].t + VOYAGE_END_PAD_SEC);
    assert.equal(n.replay.stepSec, 300, "6 h of fixes plus the pad is past the 1-minute step's 6 h: 5-minute steps");
    assert.deepEqual(n.replay.bbox, r.ask.bbox);
  }
  // one fix (a ship that reported once): a small box around it, still a replay
  const one = ask([{ t: NOW - 300, la: 29.7, lo: -94.9 }]);
  assert.ok(one.ok && one.ask.bbox && one.ask.bbox[2] - one.ask.bbox[0] >= 0.0499);
  assert.ok(one.ok && one.ask.to === NOW && one.ask.from === NOW - 300);
});

test("antimeridian: a voyage across 180 degrees gets no box (the focus still flies to the ship)", () => {
  const pts = [{ t: NOW - 7200, la: 52.1, lo: 179.6 }, { t: NOW - 6600, la: 52.2, lo: 179.9 }, { t: NOW - 6000, la: 52.3, lo: -179.8 }];
  const r = ask(pts);
  assert.ok(r.ok);
  if (r.ok) assert.equal(r.ask.bbox, undefined);
  assert.ok(normalizeReplayRequest(r.ok ? r.ask : null, NOW).ok);
});

test("no voyage: a reason, never a request", () => {
  for (const pts of [null, undefined, [], [{ t: NaN, la: 1, lo: 1 }], [{ t: NOW, la: 95, lo: 1 }], [{ la: 1, lo: 1 }]]) {
    const r = ask(pts as Array<Partial<P>> | null);
    assert.equal(r.ok, false, JSON.stringify(pts));
    if (!r.ok) assert.equal(r.reason, NO_VOYAGE_REASON);
  }
  // a malformed MMSI never makes a request openReplay would refuse
  const bad = ask(leg(NOW - 60, 5, 600), NOW, "12345");
  assert.equal(bad.ok, false);
  // a fix in the future of the clock (clock skew): from >= to -> a reason
  const fut = ask([{ t: NOW + 600, la: 1, lo: 1 }]);
  assert.equal(fut.ok, false);
});

test("the tooltip says what is replayed, in plain words", () => {
  const r = ask(leg(NOW - 120, 40, 600));
  assert.ok(r.ok);
  if (r.ok) assert.equal(voyageReplayTitle(r), "Open the Time Machine on this voyage: 40 archived positions over 6.5 h, still reporting (the card's read starts here; the voyage may have begun earlier)");
  const q = ask(leg(NOW - 5 * 3600, 3, 600));
  assert.ok(q.ok);
  if (q.ok) assert.equal(voyageReplayTitle(q), "Open the Time Machine on this voyage: 3 archived positions over 21 min (the card's read starts here; the voyage may have begun earlier)");
});
