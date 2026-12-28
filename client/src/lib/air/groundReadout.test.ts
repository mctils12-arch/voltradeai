import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { readout } from "./groundReadout.ts";

test("a plane on the ground stands at the field's height, with no rate of descent", () => {
  assert.deepEqual(readout({ altM: 0, groundM: 228, vsFpm: -3746, onGround: true }), { mslM: 228, aglM: 0, vsFpm: 0, ground: true });
  assert.ok(Number.isNaN(readout({ altM: 0, groundM: null, vsFpm: null, onGround: true }).mslM), "a field height not known yet is no zero");
  assert.equal(readout({ altM: 0, groundM: 228, vsFpm: -200, onGround: false }).ground, true, "the archive's mark for the ground");
});
test("a plane in the air reads as it did", () => {
  assert.deepEqual(readout({ altM: 1500, groundM: 228, vsFpm: -700, onGround: false }), { mslM: 1500, aglM: 1272, vsFpm: -700, ground: false });
  assert.equal(readout({ altM: 1500, groundM: null, vsFpm: null, onGround: false }).aglM, null);
  assert.equal(readout({ altM: NaN, groundM: 10, vsFpm: null, onGround: false }).aglM, null);
});
test("the card and the tag over the plane both use it", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const read = readout\(\{ altM: alt, groundM, vsFpm, onGround: clock\.live && flightOnGroundRef\.current \}\)/);
  assert.match(page, /read\.ground \? "On the ground"/);
});
