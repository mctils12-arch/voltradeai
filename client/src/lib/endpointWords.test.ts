import { test } from "node:test";
import assert from "node:assert/strict";
import { apiMeta } from "../../../server/apiProduct";
import { WORKING_WORDS, comingLine, endpointLine, hasFullNotes, isDescribed } from "./endpointWords";

const meta = apiMeta() as { endpoints: { path: string; desc: string }[]; coming_gated: string[] };

test("every address on the real list has a plain line, with none of the working notes' words", () => {
  assert.ok(meta.endpoints.length > 60);
  for (const e of meta.endpoints) {
    const line = endpointLine(e.path, e.desc);
    assert.ok(isDescribed(e.path), `${e.path} has no line of its own`);
    assert.doesNotMatch(line, WORKING_WORDS, `${e.path}: ${line}`);
    assert.doesNotMatch(line, /[—–]/, e.path);
    assert.ok(line.length <= 260, `${e.path} is ${line.length} long`);
  }
});

test("an address nobody described yet shows the server's first sentence, and no second copy of it", () => {
  assert.equal(endpointLine("/api/v1/data/new", "Tide levels by port. GATE 1 PASSED."), "Tide levels by port.");
  assert.equal(hasFullNotes("/api/v1/data/new", "Tide levels by port. GATE 1 PASSED."), false);
});

test("what is coming is named without the internal reason", () => {
  for (const g of meta.coming_gated) assert.doesNotMatch(comingLine(g), WORKING_WORDS);
  assert.equal(comingLine("tank-fill readings (ladder gate 2 not yet passed)"), "Tank-fill readings. Still being tested.");
});
