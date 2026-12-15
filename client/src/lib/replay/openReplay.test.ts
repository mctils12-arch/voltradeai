import { test } from "node:test";
import assert from "node:assert/strict";
import {
  normalizeReplayRequest, openReplay, subscribeOpenReplay, takePendingReplay, hookOpenReplayEvent, replayLine, stepForSpan, focusTrackLine,
  _resetOpenReplay, OPEN_REPLAY_EVENT, type PendingReplay,
} from "./openReplay.ts";

const NOW = 1_796_400_000;
const H = 3600;

test("normalize: kinds, ids, the 30-day span and retention, the future, bbox", () => {
  const ok = normalizeReplayRequest({ kind: "aircraft", id: "A1B2C3", from: NOW - 2 * H, to: NOW - H, bbox: [-75, 40, -73, 41] }, NOW);
  assert.ok(ok.ok);
  if (ok.ok) assert.deepEqual({ ...ok.replay, seq: 0 }, { kind: "aircraft", id: "a1b2c3", fromSec: NOW - 2 * H, toSec: NOW - H, bbox: [-75, 40, -73, 41], stepSec: 60, seq: 0 });
  const bad: Array<[unknown, RegExp]> = [
    [null, /object/],
    [{ kind: "trains", from: NOW - H, to: NOW }, /kind/],
    [{ kind: "aircraft", from: "x", to: NOW }, /unix seconds/],
    [{ kind: "aircraft", from: NOW - H, to: NOW + 3600 }, /future/],
    [{ kind: "aircraft", from: NOW, to: NOW - H }, /before/],
    [{ kind: "world", from: NOW - 31 * 86400, to: NOW }, /30 days/],
    [{ kind: "aircraft", id: "zz", from: NOW - H, to: NOW }, /icao24/],
    [{ kind: "vessels", id: "12345", from: NOW - H, to: NOW }, /MMSI/],
    [{ kind: "world", id: "a1b2c3", from: NOW - H, to: NOW }, /needs kind/],
    [{ kind: "aircraft", from: NOW - H, to: NOW, bbox: [10, 0, 5, 1] }, /bbox/],
  ];
  for (const [req, why] of bad) {
    const r = normalizeReplayRequest(req, NOW);
    assert.equal(r.ok, false, JSON.stringify(req));
    if (!r.ok) assert.match(r.error, why);
  }
  const late = normalizeReplayRequest({ kind: "vessels", id: "211234560", from: NOW - H, to: NOW + 30 }, NOW);
  assert.ok(late.ok && late.replay.toSec === NOW, "a few seconds ahead is clamped to now");
  assert.deepEqual([stepForSpan(H), stepForSpan(12 * H), stepForSpan(3 * 86400), stepForSpan(20 * 86400)], [60, 300, 900, 3600]);
});

test("handoff: a request made before the panel loads waits once; an open panel gets later ones; refusals change nothing", () => {
  _resetOpenReplay();
  const seen: PendingReplay[] = [];
  const offPage = subscribeOpenReplay((r) => seen.push(r)); // the page: opens the panel, never takes
  const r1 = openReplay({ kind: "aircraft", id: "abc123", from: NOW - 3 * H, to: NOW - H }, { nowSec: NOW });
  assert.ok(r1.ok);
  assert.equal(seen.length, 1);
  const taken = takePendingReplay(); // the panel mounts
  assert.equal(taken?.id, "abc123");
  assert.equal(takePendingReplay(), null, "applied exactly once");
  let applied: PendingReplay | null = null;
  const offPanel = subscribeOpenReplay(() => { applied = takePendingReplay(); });
  const r2 = openReplay({ kind: "aircraft", id: "abc123", from: NOW - 3 * H, to: NOW - H }, { nowSec: NOW });
  assert.ok(r2.ok && r1.ok && r2.replay.seq > r1.replay.seq, "the same range asked again is a new request");
  assert.equal((applied as PendingReplay | null)?.seq, r2.ok ? r2.replay.seq : -1);
  assert.equal(openReplay({ kind: "aircraft", from: NOW, to: NOW - H }, { nowSec: NOW }).ok, false);
  assert.equal(seen.length, 2, "a refused request notifies no one");
  offPage(); offPanel();
  openReplay({ kind: "world", from: NOW - H, to: NOW }, { nowSec: NOW });
  assert.equal(seen.length, 2, "unsubscribed");
  _resetOpenReplay();
});

test("the window event is the same request; the panel's line says what is replayed", () => {
  _resetOpenReplay();
  const handlers: Array<(e: Event) => void> = [];
  const target = { addEventListener: (t: string, l: (e: Event) => void) => { if (t === OPEN_REPLAY_EVENT) handlers.push(l); } };
  hookOpenReplayEvent(target);
  const real = Math.floor(Date.now() / 1000);
  for (const h of handlers) h({ detail: { kind: "vessels", id: "211234560", from: real - 2 * H, to: real - H } } as unknown as Event);
  assert.equal(handlers.length, 1, "hooked once (no window in node, so the test target is the first)");
  const p = takePendingReplay();
  assert.equal(p?.id, "211234560");
  assert.match(replayLine(p!), /^Replaying vessel 211234560, \d{4}-\d\d-\d\d \d\d:\d\d to \d{4}-\d\d-\d\d \d\d:\d\d UTC$/);
  assert.equal(replayLine({ kind: "aircraft", id: "abc123", fromSec: NOW - H, toSec: NOW, bbox: null, stepSec: 60, seq: 1 }),
    "Replaying aircraft ABC123, 2026-12-04 15:00 to 2026-12-04 16:00 UTC");
  assert.match(replayLine({ kind: "world", id: null, fromSec: NOW - H, toSec: NOW, bbox: null, stepSec: 60, seq: 1 }), /^Replaying planes and ships/);
  _resetOpenReplay();
});

test("focusTrackLine: the plane's words unchanged; the ship's say voyage, gaps and the read's limit", () => {
  assert.equal(focusTrackLine("aircraft", { focusFullRes: "ok", focusTrackFixes: 379 }), " · whole flight shown: 379 archived positions, other aircraft dimmed");
  assert.equal(focusTrackLine("aircraft", { focusFullRes: "loading" }), " · loading the whole flight from our archive…");
  assert.equal(focusTrackLine("aircraft", { focusFullRes: "failed", focusTrackFixes: 0 }), " · no archived positions for this plane in the range");
  assert.equal(focusTrackLine("aircraft", { focusFullRes: "failed", focusTrackFixes: null }), " · the whole flight could not be read — showing what the view's read holds");
  assert.equal(focusTrackLine("vessels", { focusFullRes: "ok", focusTrackFixes: 60 }), " · whole voyage shown: 60 archived positions, gaps where our archive has none, other ships dimmed");
  assert.equal(focusTrackLine("vessels", { focusFullRes: "ok", focusTrackFixes: 2000, focusTrackCapped: true }), " · voyage shown: the newest 2000 archived positions (the read's limit), gaps where our archive has none, other ships dimmed");
  assert.equal(focusTrackLine("vessels", { focusFullRes: "loading" }), " · loading the whole voyage from our archive…");
  assert.equal(focusTrackLine("vessels", { focusFullRes: "failed", focusTrackFixes: 0 }), " · no archived positions for this ship in the range");
  assert.equal(focusTrackLine("vessels", { focusFullRes: null }), "");
});
