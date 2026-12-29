import test from "node:test";
import assert from "node:assert/strict";
import { CITY_PHOTO_SETS, photoSetFor } from "@shared/cityPhotoSets";
import { SHORE_M, WATER_M, photoCams, photoUniforms, photoVectors } from "./photo.ts";

const set = CITY_PHOTO_SETS.find((s) => s.id === "uptown")!, { cams, not, more } = photoCams(set, 2048);
/** a place in metres from the anchor, height above the sea, in parts of the photo's width and height from the top left */
const at = (i: number, x: number, y: number, z: number) => {
  const c = cams[i], v = photoVectors(c), d = [x - c.x, y - c.y, z - c.z], dot = (a: { x: number; y: number; z: number }) => a.x * d[0] + a.y * d[1] + a.z * d[2];
  const w = dot(v.f), q = dot(v.r) / w, u = dot(v.u) / w, g = 1 + c.k * (q * q + u * u); assert.ok(w > 0);
  return [0.5 + (c.cx + c.f * q * g) / c.width, 0.5 + (c.cy - c.f * u * g) / c.height];
};
const near = (got: number[], want: [number, number]) => assert.ok(Math.hypot(got[0] - want[0], got[1] - want[1]) < 0.01, `${got.map((v) => v.toFixed(3))} is not ${want}`);

test("Uptown Charlotte's photo: the tops of its towers fall where the photo shows them", () => {
  near(at(0, 217, 50, 425.8), [0.8445, 0.1635]); // Truist Center
  near(at(0, -138, -355, 405.5), [0.2, 0.2765]); // One Wells Fargo Center
});

test("a city on high ground: low and near the ground are counted from its own ground, not from the sea", () => {
  assert.ok(more.ground! > 200 && cams[0].z > WATER_M && cams[0].z < more.ground! + WATER_M, "taken from a low place, though 237 m above the sea");
  assert.ok(more.ground! + SHORE_M < 260); assert.equal(photoUniforms().uShare.value.z, 0, "at the sea nothing changes");
  for (const s of CITY_PHOTO_SETS) if (s !== set) assert.equal(photoCams(s, 2048).more.ground, undefined, s.id);
});

test("Duke Energy Plaza is newer than the photo and keeps our own drawing; 550 South Tryon beside it wears the photo", () => {
  const newer = (x: number, y: number) => not.some((q) => Math.hypot(x - q.x, y - q.y) < q.r && q.photos.includes(0));
  for (const [x, y] of [[-338, -446], [-403, -447], [-414, -381], [-458, -405], [-372, -406]]) assert.ok(newer(x, y), `${x}, ${y}`);
  for (const [x, y] of [[-501, -385], [-488, -322], [-442, -340]]) assert.ok(!newer(x, y), `${x}, ${y}`);
  assert.equal(photoSetFor(set.lng, set.lat), set);
});
