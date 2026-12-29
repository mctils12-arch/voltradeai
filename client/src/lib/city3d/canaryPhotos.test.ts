import test from "node:test";
import assert from "node:assert/strict";
import { CITY_PHOTO_SETS, photoSetFor } from "@shared/cityPhotoSets";
import { PHOTO_MAX, photoCams, photoVectors } from "./photo.ts";

const set = CITY_PHOTO_SETS.find((s) => s.id === "canary")!, M = 111_319.5 * Math.cos((set.lat * Math.PI) / 180);
/** where a place, metres above the sea, falls in a photo, in parts of its width and height from the top left */
const at = (id: string, lng: number, lat: number, z: number) => {
  const { cams } = photoCams(set, 2048), c = cams[set.photos.findIndex((p) => p.id === id)], v = photoVectors(c), d = [(lng - set.lng) * M - c.x, (lat - set.lat) * 111_319.5 - c.y, z - c.z];
  const dot = (a: { x: number; y: number; z: number }) => a.x * d[0] + a.y * d[1] + a.z * d[2], w = dot(v.f), x = dot(v.r) / w, y = dot(v.u) / w, g = 1 + c.k * (x * x + y * y);
  assert.ok(w > 0, `${id} looks that way`);
  return [0.5 + (c.cx + c.f * x * g) / c.width, 0.5 + (c.cy - c.f * y * g) / c.height];
};
const near = (got: number[], want: [number, number]) => assert.ok(Math.hypot(got[0] - want[0], got[1] - want[1]) < 0.012, `${got.map((v) => v.toFixed(3))} is not ${want}`);

test("Canary Wharf's photos: the tip of One Canada Square falls where each of the six shows it", () => {
  assert.ok(set.photos.length <= PHOTO_MAX);
  const tip = [-0.019524, 51.504935, 240] as const;
  near(at("wt26", ...tip), [0.3776, 0.3094]); near(at("wd26", ...tip), [0.3288, 0.3374]); near(at("wb26", ...tip), [0.2464, 0.2713]);
  near(at("wc26", ...tip), [0.2363, 0.1928]); near(at("wp26", ...tip), [0.5176, 0.3139]); near(at("ws26", ...tip), [0.3936, 0.213]);
});

test("the photos follow the camera from one part of a city to the next, and do not come and go on the way", () => {
  const [mid, city, wharf] = ["midtown", "london", "canary"].map((id) => CITY_PHOTO_SETS.find((s) => s.id === id)!), way = (t: number) => [city.lng + (wharf.lng - city.lng) * t, city.lat + (wharf.lat - city.lat) * t] as const;
  assert.equal(photoSetFor(mid.lng, mid.lat), mid); assert.equal(photoSetFor(2.35, 48.86), undefined, "Paris has none");
  assert.equal(photoSetFor(...way(0)), city); assert.equal(photoSetFor(...way(1)), wharf);
  assert.equal(photoSetFor(...way(0.52), city), city, "half way: what is on stays"); assert.equal(photoSetFor(...way(0.7), city), wharf); assert.equal(photoSetFor(...way(0.52), wharf), wharf); assert.equal(photoSetFor(...way(0.3), wharf), city);
  let on = city, changes = 0;
  for (let i = 0; i <= 100; i++) { const s = photoSetFor(...way(i / 100), on)!; if (s !== on) changes++; on = s; }
  assert.equal(changes, 1); assert.equal(photoSetFor(-0.2, 51.6, city), undefined, "far from both");
});
