import test from "node:test";
import assert from "node:assert/strict";
import { CITY_PHOTO_SETS, photoSetFor } from "@shared/cityPhotoSets";
import { PHOTO_MAX, PLAN_FRAG, SHORE_M, WATER_M, photoCams, photoVectors } from "./photo.ts";

const set = CITY_PHOTO_SETS.find((s) => s.id === "downtown")!, M = 111_319.5 * Math.cos((set.lat * Math.PI) / 180), { cams, not } = photoCams(set, 2048);
/** where a place, metres above the sea, falls in a photo, in parts of its width and height from the top left */
const at = (id: string, lng: number, lat: number, z: number) => {
  const c = cams[set.photos.findIndex((p) => p.id === id)], v = photoVectors(c), d = [(lng - set.lng) * M - c.x, (lat - set.lat) * 111_319.5 - c.y, z - c.z];
  const dot = (a: { x: number; y: number; z: number }) => a.x * d[0] + a.y * d[1] + a.z * d[2], w = dot(v.f), x = dot(v.r) / w, y = dot(v.u) / w, g = 1 + c.k * (x * x + y * y);
  assert.ok(w > 0, `${id} looks that way`);
  return [0.5 + (c.cx + c.f * x * g) / c.width, 0.5 + (c.cy - c.f * y * g) / c.height];
};
const near = (got: number[], want: [number, number]) => assert.ok(Math.hypot(got[0] - want[0], got[1] - want[1]) < 0.012, `${got.map((v) => v.toFixed(3))} is not ${want}`);

test("Lower Manhattan's photos: the tip of One World Trade Center falls where each of the five shows it", () => {
  assert.ok(set.photos.length <= PHOTO_MAX);
  const tip = [-74.013186, 40.713002, 545] as const;
  near(at("dw23", ...tip), [0.322, 0.064]); near(at("ds23", ...tip), [0.3035, 0.074]); near(at("de23", ...tip), [0.6505, 0.118]);
  near(at("dn23", ...tip), [0.856, 0.055]); near(at("dh18", ...tip), [0.274, 0.282]);
});

test("photos taken from the water: what boats, piers and trees hide near the ground is not put on a wall, and a tree at the edge is left out", () => {
  const low = set.photos.filter((p) => p.cam[2] < WATER_M).map((p) => p.id); assert.deepEqual(low, ["dw23", "ds23", "de23", "dn23"]);
  for (const s of CITY_PHOTO_SETS) if (s !== set) for (const p of s.photos) assert.ok(p.cam[2] > WATER_M, `${p.id} was taken from the air: nothing changes for it`);
  assert.ok(SHORE_M > 20 && SHORE_M < 40); assert.match(PLAN_FRAG, /bool low\(int i\) \{ return uCamAt\[i\]\.z < WATER \+ uShare\.z; \}[\s\S]*if \(low\(i\) && p\.z < SHORE \+ uShare\.z\) return 0\.0;/); assert.match(PLAN_FRAG, /c\.x > uMid\[i\]\.w/);
  const crown = Number(/const float CROWN = ([\d.]+);/.exec(PLAN_FRAG)?.[1]); assert.ok(crown >= 30 && crown <= 45, "a crown our model lacks, over the roof in front"); assert.match(PLAN_FRAG, /behind\(i, q - vec3\(0\.0, 0\.0, CROWN\)\)/);
  assert.deepEqual(cams.map((c) => c.right ?? 1), [1, 1, 1, 0.79, 1]);
});

test("towers newer than the photos keep our own drawing; Midtown and Lower Manhattan each get their own photos", () => {
  const newer = (lng: number, lat: number) => not.filter((q) => Math.hypot((lng - set.lng) * M - q.x, (lat - set.lat) * 111_319.5 - q.y) < q.r).flatMap((q) => q.photos).sort();
  assert.deepEqual(newer(-74.01392, 40.70878), [0, 1, 2, 3, 4], "8 Carlisle Street, 2026"); assert.deepEqual(newer(-74.01276, 40.70911), [4], "125 Greenwich Street"); assert.deepEqual(newer(-74.01319, 40.713), [], "One World Trade Center");
  for (const [lng, lat, name] of [[-74.01205, 40.71331, "7 World Trade Center"], [-74.00553, 40.71085, "8 Spruce Street"], [-74.0092, 40.71285, "30 Park Place"]] as const) assert.deepEqual(newer(lng, lat), [0, 1, 2, 3, 4], name);
  assert.equal(not.filter((q) => q.blocks).length, 3, "they stood there already and hide what is behind them");
  const mid = CITY_PHOTO_SETS.find((s) => s.id === "midtown")!; assert.equal(photoSetFor(set.lng, set.lat), set); assert.equal(photoSetFor(mid.lng, mid.lat), mid); assert.equal(photoSetFor(mid.lng, mid.lat, set), mid);
});
