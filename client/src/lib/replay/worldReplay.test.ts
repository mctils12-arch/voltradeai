import { test } from "node:test";
import assert from "node:assert/strict";
import { WORLD_CHOICE, replayKindsFor, replayLayerId, worldCountsText } from "./worldReplay.ts";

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
