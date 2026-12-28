import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { vesselDrawsHeadingLine } from "./vesselLine";

test("a ship with no known speed or course draws no heading line", () => {
  assert.equal(vesselDrawsHeadingLine({ sog: 102.3, cog: 90 }), false, "102.3 is AIS for not available");
  assert.equal(vesselDrawsHeadingLine({ sog: 102.2, cog: 90 }), false, "102.2 is off the scale");
  assert.equal(vesselDrawsHeadingLine({ sog: null, cog: 90 }), false);
  assert.equal(vesselDrawsHeadingLine({ cog: 90 }), false);
  assert.equal(vesselDrawsHeadingLine({ sog: 12, cog: null }), false);
  assert.equal(vesselDrawsHeadingLine({ sog: 12, cog: 360 }), false, "360 is AIS for not available");
});

test("a moving ship still draws its line and a moored one does not", () => {
  assert.equal(vesselDrawsHeadingLine({ sog: 12, cog: 0 }), true);
  assert.equal(vesselDrawsHeadingLine({ sog: 41, cog: 359.9 }), true, "fast ferries are real");
  assert.equal(vesselDrawsHeadingLine({ sog: 0.1, cog: 90 }), false);
});

test("the ships layer uses the rule", () => {
  const map = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(map, /d\.vessels \|\| \[\]\)\s*\.filter\(vesselDrawsHeadingLine\)/);
});
