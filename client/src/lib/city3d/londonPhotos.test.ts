import test from "node:test";
import assert from "node:assert/strict";
import { CITY_PHOTO_SETS } from "@shared/cityPhotoSets";
import { PHOTO_MAX, photoCams, photoVectors } from "./photo.ts";

const set = CITY_PHOTO_SETS.find((s) => s.id === "london")!, M = 111_319.5 * Math.cos((set.lat * Math.PI) / 180);
/** where a place, metres above the sea, falls in a photo, in parts of its width and height from the top left */
const at = (id: string, lng: number, lat: number, z: number) => {
  const { cams } = photoCams(set, 2048), c = cams[set.photos.findIndex((p) => p.id === id)], v = photoVectors(c), d = [(lng - set.lng) * M - c.x, (lat - set.lat) * 111_319.5 - c.y, z - c.z];
  const dot = (a: { x: number; y: number; z: number }) => a.x * d[0] + a.y * d[1] + a.z * d[2], w = dot(v.f), x = dot(v.r) / w, y = dot(v.u) / w, g = 1 + c.k * (x * x + y * y);
  assert.ok(w > 0, `${id} looks that way`);
  return [0.5 + (c.cx + c.f * x * g) / c.width, 0.5 + (c.cy - c.f * y * g) / c.height];
};
const near = (got: number[], want: [number, number]) => assert.ok(Math.hypot(got[0] - want[0], got[1] - want[1]) < 0.012, `${got.map((v) => v.toFixed(3))} is not ${want}`);

test("London's photos: the tip of the Gherkin and the Barbican's towers fall where the photos show them", () => {
  assert.ok(set.photos.length <= PHOTO_MAX);
  const gherkin = [-0.08033, 51.51447, 195] as const, cromwell = [-0.09276, 51.52054, 140] as const;
  near(at("lf26", ...gherkin), [0.693, 0.2085]); near(at("lc26", ...gherkin), [0.761, 0.527]); near(at("lt26", ...gherkin), [0.6265, 0.361]); near(at("lg26", ...gherkin), [0.577, 0.3397]);
  near(at("lp26", ...cromwell), [0.523, 0.2018]); near(at("lb26", ...cromwell), [0.664, 0.2567]); near(at("lf26", ...cromwell), [0.0967, 0.1603]);
});

test("London's photos: the Shard's tip in the photo taken over the river, looking south", () => near(at("ls26", -0.0865, 51.5045, 308), [0.5408, 0.0964]));
