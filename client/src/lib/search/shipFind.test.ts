// The map search's ship kind and its Replay entry (2026-12-11).
import { test } from "node:test";
import assert from "node:assert/strict";
import { fetchShipFind, shipHits, shipIcon, shipNote, shipQueryOf, shipSubtitle, type ShipFindAnswer } from "./shipFind.js";
import { askSearchReplay, replayAskFromTrack, replayTargetOf, replayTrackUrl, type ReplayTarget } from "./searchReplay.js";

const ANSWER: ShipFindAnswer = {
  at: 0, query: "OHIO", enabled: true,
  snapshot: { held: 2379, fresh: 2210, newest_at: null, age_s: 4, window_s: 1200 },
  matched: 3, left_out_older_than_window: 1, returned: 2, cap: 50, recent_s: 300,
  rows: [["366999002", "OHIO RIVER", -94.8, 29.6, 80, 360], ["538001234", "STENA OHIO", 4.1, 51.9, 70, 10]],
};

test("when a ship request is sent: 5-9 digits, or 4-40 characters with a letter; never 1-3 letters", () => {
  assert.equal(shipQueryOf("366999001"), "366999001");
  assert.equal(shipQueryOf("36699"), "36699");
  assert.equal(shipQueryOf("3669"), null);
  assert.equal(shipQueryOf("1234567890"), null);
  assert.equal(shipQueryOf("ohio"), "OHIO");
  assert.equal(shipQueryOf("  maersk   ohio "), "MAERSK OHIO");
  for (const t of ["", "a", "aa", "AAL", "JFK", "<b>", "A".repeat(41)]) assert.equal(shipQueryOf(t), null, t);
});

test("hits: an old position is kept and says how old; the class and icon come from the registry's own decode", () => {
  const h = shipHits(ANSWER);
  assert.equal(h.length, 2);
  assert.equal(h[0].old, true);
  assert.equal(shipSubtitle(h[0]), "MMSI 366999002 · tanker · position 6 min old");
  assert.equal(shipSubtitle(h[1]), "MMSI 538001234 · cargo · live");
  assert.equal(shipIcon(h[0]), "vt-tanker");
  assert.equal(shipIcon({ shiptype: null }), "vt-boat");
  assert.equal(shipNote(ANSWER), "from 2,210 ships with a position in the last 20 min (AIS, terrestrial receivers: not every ship); 1 more with an older position not shown");
  assert.deepEqual(shipHits({ ...ANSWER, enabled: false, reason: "the vessel feed is not configured" }), []);
  assert.equal(shipNote({ ...ANSWER, enabled: false, reason: "the vessel feed is not configured" }), "Ships are not searchable: the vessel feed is not configured.");
});

test("the request is abortable and never throws", async () => {
  const calls: string[] = [];
  const ok = (async (u: string) => { calls.push(u); return { ok: true, json: async () => ANSWER }; }) as unknown as typeof fetch;
  assert.equal((await fetchShipFind("OHIO", { fetchImpl: ok }))?.returned, 2);
  assert.equal(calls[0], "/api/data/vessels/find?q=OHIO");
  const abort = (async () => { throw Object.assign(new Error("x"), { name: "AbortError" }); }) as unknown as typeof fetch;
  assert.equal(await fetchShipFind("OHIO", { fetchImpl: abort }), null);
});

const NOW = 1_790_000_000;
const PLANE: ReplayTarget = { kind: "plane", hex: "A1B2C3", label: "AAL123" };
const SHIP: ReplayTarget = { kind: "ship", mmsi: "366999002", label: "OHIO RIVER" };

test("Replay: exactly one plane in view or one ship gets the entry; anything else gets none", () => {
  const plane = { kind: "plane", scope: "in view", replay: PLANE };
  const ship = { kind: "ship", replay: SHIP };
  assert.deepEqual(replayTargetOf([plane]), PLANE);
  assert.deepEqual(replayTargetOf([ship, { kind: "airport" }]), SHIP);
  assert.equal(replayTargetOf([plane, ship]), null);
  assert.equal(replayTargetOf([plane, { ...plane }]), null);
  assert.equal(replayTargetOf([{ kind: "plane", scope: "anywhere", replay: null }]), null);
  assert.equal(replayTargetOf([]), null);
});

test("Replay uses the card's own track read and the cards' own decision", async () => {
  assert.equal(replayTrackUrl(PLANE), "/api/data/track/aircraft/a1b2c3");
  assert.equal(replayTrackUrl(SHIP), "/api/data/track/vessels/366999002");
  // a plane with an archived flight: the same ask as flightReplayAsk
  const fl = replayAskFromTrack(PLANE, { flight: { start_t: NOW - 3600, end_t: NOW - 60, fixes: 120, in_progress: true }, points: [{ la: 39, lo: -95 }, { la: 40, lo: -94 }] }, NOW);
  assert.ok(fl.ok);
  assert.deepEqual(fl.ok && { kind: fl.ask.kind, id: fl.ask.id, from: fl.ask.from, to: fl.ask.to }, { kind: "aircraft", id: "a1b2c3", from: NOW - 3600, to: NOW });
  // nothing archived: the card's own reason
  assert.deepEqual(replayAskFromTrack(PLANE, { flight: null, points: [] }, NOW), { ok: false, reason: "No archived flight to replay" });
  const pts = Array.from({ length: 10 }, (_, i) => ({ t: NOW - 3000 + i * 300, la: 29.6, lo: -94.8 + i * 0.01 }));
  const v = replayAskFromTrack(SHIP, { points: pts }, NOW);
  assert.ok(v.ok && v.ask.kind === "vessels" && v.ask.id === "366999002");
  assert.deepEqual(replayAskFromTrack(SHIP, { points: [] }, NOW), { ok: false, reason: "No archived voyage to replay" });
  // one read, on the press
  const calls: string[] = [];
  const f = (async (u: string) => { calls.push(u); return { ok: true, json: async () => ({ points: pts }) }; }) as unknown as typeof fetch;
  const r = await askSearchReplay(SHIP, { fetchImpl: f, nowSec: NOW });
  assert.ok(r.ok);
  assert.deepEqual(calls, ["/api/data/track/vessels/366999002"]);
  const down = (async () => { throw new Error("boom"); }) as unknown as typeof fetch;
  assert.deepEqual(await askSearchReplay(PLANE, { fetchImpl: down, nowSec: NOW }), { ok: false, reason: "The archive could not be read just now" });
});

test("Replay this view: shown for nothing typed and for 'replay' / 'time machine'; the last 6 h, with no box (the camera stays put)", async () => {
  const { isReplayViewQuery, viewReplayAsk, VIEW_REPLAY_SPAN_SEC } = await import("./searchReplay.js");
  const { openReplay } = await import("../replay/openReplay.js");
  for (const t of ["", "  ", "rep", "Replay", "replay the gulf", "time", "Time Machine"]) assert.equal(isReplayViewQuery(t), true, t);
  for (const t of ["re", "ti", "AAL", "N123AA", "repair", "timer"]) assert.equal(isReplayViewQuery(t), false, t);
  assert.equal(VIEW_REPLAY_SPAN_SEC, 21600);
  // 2026-12-16: the ask carried the view's box (rounded) until the entry became the standing way into the Time
  // Machine. A box only makes the panel frame the camera on it, and on a zoomed-out globe that swung the camera
  // 40 degrees; the rule is now stricter: the view replay NEVER carries a box, whatever the view.
  const a = viewReplayAsk(NOW);
  assert.deepEqual(a, { kind: "world", from: NOW - 21600, to: NOW });
  assert.equal(a.bbox, undefined);
  assert.equal(viewReplayAsk(NOW + 0.9).to, NOW, "whole seconds");
  // the Time Machine takes it, at its finest step
  const r = openReplay(a, { nowSec: NOW });
  assert.ok(r.ok && r.replay.stepSec === 60 && r.replay.toSec - r.replay.fromSec === 21600);
});
