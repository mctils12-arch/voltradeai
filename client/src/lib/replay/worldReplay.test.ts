import { test } from "node:test";
import assert from "node:assert/strict";
import {
  WORLD_CHOICE, replayKindsFor, replayLayerId, worldCountsText,
  manifestBbox, replayManifestUrl, asReplayManifest, coverageSegments, coverageLine, coverageRowLabel, saneUnits,
  type ReplayManifestLayer,
} from "./worldReplay.ts";

const H = 3600;
function layer(over: Partial<ReplayManifestLayer> = {}): ReplayManifestLayer {
  return {
    layer: "aircraft", label: "Aircraft", grain: "hour", coverage: "known", status: "partial",
    holds: { from: 0, to: 10 * H },
    units: { past: 10, held: 7, local: 5, r2: 2, missing: 3, expired: 0, future: 0 },
    gaps: [{ from: 2 * H, to: 5 * H, reason: "missing" }], gaps_total: 1, ...over,
  };
}

test("manifest bbox: map bounds wrap into -180..180, wider-than-world is the world, antimeridian kept", () => {
  assert.deepEqual(manifestBbox(-10, 40, 10, 50), [-10, 40, 10, 50]);
  assert.deepEqual(manifestBbox(-400, -95, 300, 95), [-180, -90, 180, 90]);
  assert.deepEqual(manifestBbox(170, 0, 190, 10), [170, 0, -170, 10]);
  assert.deepEqual(manifestBbox(-200, 0, -100, 10), [160, 0, -100, 10]);
  assert.deepEqual(manifestBbox(100, 0, 180, 10), [100, 0, 180, 10], "a view ending on the seam is not a zero-width box");
});

test("manifest URL carries every param the server requires", () => {
  const u = replayManifestUrl(["aircraft", "vessels"], 1000.7, 4600, [-10, 40, 10.123456, 50], 5.678, 300);
  assert.equal(u, "/api/data/replay/window?layers=aircraft,vessels&from=1000&to=4600&bbox=-10,40,10.1235,50&zoom=5.68&step=300");
});

test("only a real manifest is accepted (the harness answers unknown routes with {})", () => {
  assert.equal(asReplayManifest({}), null);
  assert.equal(asReplayManifest(null), null);
  assert.equal(asReplayManifest({ window: { from: 5, to: 5 }, layers: [] }), null);
  assert.ok(asReplayManifest({ window: { from: 0, to: 5 }, layers: [], generated_at: "x" }));
});

test("coverage strip: held stretches around the gaps, as percent of the window", () => {
  const s = coverageSegments(layer(), 0, 10 * H);
  assert.deepEqual(s.map((x) => [x.state, Math.round(x.left), Math.round(x.width)]), [["held", 0, 20], ["missing", 20, 30], ["held", 50, 50]]);
});

test("coverage strip: nothing held draws only the gap; unknown coverage draws nothing", () => {
  const none = layer({ status: "none", holds: null, gaps: [{ from: 0, to: 10 * H, reason: "missing" }] });
  assert.deepEqual(coverageSegments(none, 0, 10 * H).map((x) => x.state), ["missing"]);
  assert.deepEqual(coverageSegments(layer({ coverage: "unknown", status: "unknown" }), 0, 10 * H), []);
  assert.deepEqual(coverageSegments(layer(), 10, 10), [], "an empty window draws nothing");
});

test("coverage strip: a cut gap list never paints the unlisted tail as recorded", () => {
  const cut = layer({ gaps_total: 3, gaps: [{ from: 2 * H, to: 3 * H, reason: "expired" }] });
  const s = coverageSegments(cut, 0, 10 * H);
  assert.equal(s[s.length - 1].to, 3 * H, "drawing stops at the last listed gap");
  assert.ok(!s.some((x) => x.state === "held" && x.to > 3 * H));
});

test("coverage line: plain words for no data, partial, unknown; nothing for a full window", () => {
  const ships = layer({ layer: "vessels", label: "Ships", status: "none", holds: null,
    units: { past: 24, held: 0, local: 0, r2: 0, missing: 24, expired: 0, future: 0 } });
  assert.equal(coverageLine(ships), "Ships: no recorded data in this window. An empty sea in this replay is missing data, not an empty sea.");
  assert.equal(coverageLine(layer({ status: "full" })), null);
  assert.equal(coverageLine(layer({ units: { past: 10, held: 7, local: 5, r2: 2, missing: 1, expired: 2, future: 0 } })),
    "Planes: 7 of 10 hours recorded, 2 hours past the replay retention; the gaps are marked on the bar.");
  assert.match(coverageLine(layer({ coverage: "unknown", status: "unknown" }))!, /unknown/);
  assert.equal(coverageRowLabel(layer({ layer: "trains", label: "Trains" })), "Trains");
});

test("coverage: the GPS integrity row is short-labeled and says no cells is no data", () => {
  const g = layer({ layer: "gnss", label: "GPS integrity", status: "none", holds: null,
    units: { past: 4, held: 0, local: 0, r2: 0, missing: 4, expired: 0, future: 0 } });
  assert.equal(coverageRowLabel(g), "GPS");
  assert.equal(coverageLine(g), "GPS: no recorded data in this window. No cells in this replay means no data, not clean GPS.");
});

test("coverage: the flight restriction row is short-labeled and says no record is not open airspace", () => {
  const t = layer({ layer: "tfr", label: "Flight restrictions", grain: "day", status: "none", holds: null,
    units: { past: 3, held: 0, local: 0, r2: 0, missing: 3, expired: 0, future: 0 } });
  assert.equal(coverageRowLabel(t), "TFRs");
  assert.equal(coverageLine(t), "TFRs: no recorded data in this window. No restrictions drawn here means no record, not open airspace.");
});

test("coverage: the grid demand row is short-labeled and says no reading is not a quiet grid", () => {
  const g = layer({ layer: "grid", label: "Grid demand", grain: "day", status: "none", holds: null,
    units: { past: 2, held: 0, local: 0, r2: 0, missing: 2, expired: 0, future: 0 } });
  assert.equal(coverageRowLabel(g), "Grid");
  assert.equal(coverageLine(g), "Grid: no recorded data in this window. No grid reading here means no record, not a quiet grid.");
});

test("coverage: the strait crossings row is short-labeled and says no counts is not a closed strait", () => {
  const c = layer({ layer: "chokepoints", label: "Strait crossings", grain: "day", status: "none", holds: null,
    units: { past: 2, held: 0, local: 0, r2: 0, missing: 2, expired: 0, future: 0 } });
  assert.equal(coverageRowLabel(c), "Straits");
  assert.equal(coverageLine(c), "Straits: no recorded data in this window. No strait counts here means no record, not a closed strait.");
});

test("world replays planes and ships with aircraft leading the clock", () => {
  assert.deepEqual(replayKindsFor(WORLD_CHOICE), ["aircraft", "vessels"]);
  assert.deepEqual(replayKindsFor("aircraft"), ["aircraft"]);
  assert.deepEqual(replayKindsFor("vessels"), ["vessels"]);
  assert.deepEqual(replayKindsFor("trains"), []);
});

test("each kind gets its own GL layer id; aircraft keeps the harness id", () => {
  assert.equal(replayLayerId("aircraft"), "fleet-replay-3d");
  assert.equal(replayLayerId("vessels"), "fleet-replay-3d-vessels");
  assert.notEqual(replayLayerId("aircraft"), replayLayerId("vessels"));
});

test("counts line names every kind and says when a cap hid some", () => {
  assert.equal(worldCountsText([{ kind: "aircraft", shown: 800, seen: 812 }, { kind: "vessels", shown: 340, seen: 340 }]),
    "800 aircraft (of 812) · 340 vessels");
  assert.equal(worldCountsText([null, { kind: "vessels", shown: 3, seen: 3 }]), "3 vessels");
});

// 2026-12-08 (seen in the harness for a "Replay this flight" range, 02:14 to
// 04:27 UTC): the panel read "Planes: -1 of 2 hours recorded". A count is
// never negative, and a range not on hour boundaries says what it counts.
test("coverage line: a count that does not add up is never printed", () => {
  const bad = layer({ units: { past: 2, held: -1, local: -1, r2: 0, missing: 3, expired: 0, future: 0 } });
  const line = coverageLine(bad)!;
  assert.doesNotMatch(line, /-\d/, line);
  assert.equal(line, "Planes: partly recorded; the gaps are marked on the bar (the archive's hour count for this window does not add up, so it is not shown).");
  for (const u of [
    { past: 2, held: 3, local: 3, r2: 0, missing: 0, expired: 0, future: 0 },
    { past: 2, held: 1.5, local: 1, r2: 0, missing: 0, expired: 0, future: 0 },
    { past: 2, held: 1, local: 1, r2: 0, missing: 1, expired: 3, future: 0 },
  ]) assert.equal(saneUnits(u), null, JSON.stringify(u));
  assert.equal(saneUnits(null), null);
});

test("coverage line: a range off the hour boundaries counts the archive hours it touches", () => {
  const from = Date.UTC(2026, 11, 7, 2, 14) / 1000, to = Date.UTC(2026, 11, 7, 4, 27) / 1000;
  // the server's answer for such a range: the 02, 03 and 04 hour files (foldUnits)
  const l = layer({ units: { past: 3, held: 2, local: 2, r2: 0, missing: 1, expired: 0, future: 0 } });
  assert.equal(coverageLine(l, { from, to }),
    "Planes: 2 of the 3 archive hours this window touches recorded (the first and last only in part); the gaps are marked on the bar.");
  // on the hour boundaries the sentence is the plain count
  assert.equal(coverageLine(l, { from: from - 14 * 60, to: to + 33 * 60 }), "Planes: 2 of 3 hours recorded; the gaps are marked on the bar.");
  // one unit: singular
  assert.equal(coverageLine(layer({ units: { past: 1, held: 0, local: 0, r2: 0, missing: 0, expired: 1, future: 0 } })),
    "Planes: 0 of 1 hour recorded, 1 hour past the replay retention; the gaps are marked on the bar.");
});
