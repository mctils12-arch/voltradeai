import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { readout } from "./groundReadout.ts";
import { groundMarks, standOnGround } from "./pastFlight.ts";
import { buildTrackSamples } from "./trackModel.ts";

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
  assert.match(page, /const read = readout\(\{ altM: [^}]+ alt, groundM, vsFpm, onGround: ground \}\)/);
  assert.match(page, /read\.ground \? "On the ground"/);
});

// Charlotte, 748 ft: an approach at 700 fpm, then the feed's ground mark (height 0) on the runway
test("a landing ends at the field's height: no dive to sea level at the end of it", () => {
  const F = 228, fly = Array.from({ length: 12 }, (_, i) => ({ t: 1000 + i * 15, la: 35.1 + i * 0.01, lo: -80.95, al: F + 5 + (11 - i) * 53 }));
  const roll = [1, 2, 3].map((k) => ({ t: 1165 + k * 10, la: 35.21 + k * 0.004, lo: -80.95, al: 0 }));
  const old = buildTrackSamples([...fly, ...roll]).samples, now = buildTrackSamples(standOnGround(groundMarks([...fly, ...roll]), () => F)).samples;
  const worst = (s: typeof old) => Math.min(...s.map((x) => x.vsFpm));
  assert.equal(Math.min(...old.map((x) => x.altM)), 0, "before: down to sea level, 748 ft under the runway");
  assert.ok(worst(now) > -760 && worst(now) < -600, `now: ${worst(now).toFixed()} fpm`);
  assert.equal(now[now.length - 1].altM, F);
  assert.ok(now[now.length - 1].ground && now[now.length - 1].vsFpm === 0 && !now[0].ground);
  assert.ok(Math.min(...now.map((x) => x.altM)) >= F, "never under the runway");
  const plain = [...fly]; assert.equal(groundMarks(plain), plain, "a track in the air is left as it is");
});
