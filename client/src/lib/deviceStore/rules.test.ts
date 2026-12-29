import { test } from "node:test";
import assert from "node:assert/strict";
import { parseRange, storeRule } from "./rules";
import { VERSIONED_FOLDERS } from "../../../../script/fileVersions";

const O = "https://site.example";
const get = (url: string, range: string | null = null, cache = "default", method = "GET") => storeRule({ method, url, range, cache }, O);

test("kept: addresses whose bytes can never change", () => {
  const terrain = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/12/1123/1622.png";
  assert.deepEqual(get(terrain), { key: terrain, range: null, confirm: false, refresh: false });
  assert.ok(get("https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/1.0.0/default/default028mm/3/2/5.jpg"));
  assert.ok(get(`${O}/city3d/9013_12948_b-1fef1c4d37.bin`)?.confirm);
  assert.ok(get(`${O}/tiles-r2/pipelines_20261209t120000z_0a1b2c3d.pmtiles`, "bytes=0-16383"));
  for (const f of VERSIONED_FOLDERS) assert.ok(get(`${O}/${f}/x.json?v=0a1b2c3d`), f);
});

test("a byte range is kept under its own name, and a new version is a new name", () => {
  const a = get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=0-99")!, b = get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=100-199")!;
  assert.equal(a.key, `${O}/tiles/places.pmtiles?v=0a1b2c3d&bytes=0-99`);
  assert.deepEqual(a.range, [0, 99]);
  assert.notEqual(a.key, b.key);
  assert.notEqual(a.key, get(`${O}/tiles/places.pmtiles?v=ffffffff`, "bytes=0-99")!.key);
});

test("the map library's Windows setting (no-store) is still answered from the device; reload is not", () => {
  assert.equal(get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=0-99", "no-store")!.refresh, false);
  assert.equal(get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=0-99", "reload")!.refresh, true);
});

test("never kept: live data, pages, scripts, unversioned files, satellite pictures, other sites", () => {
  for (const u of [
    `${O}/api/data/aircraft`, `${O}/api/auth/me`, `${O}/api/data/x.json?v=0a1b2c3d`, `${O}/`, `${O}/app`, `${O}/index.html?v=0a1b2c3d`,
    `${O}/assets/index-abc.js`, `${O}/tiles/places.pmtiles`, `${O}/tiles-r2/power_us.pmtiles`, `${O}/cables/submarine_cables.json?v=latest`,
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/3/2/1",
    "https://evil.example/tiles/places.pmtiles?v=0a1b2c3d",
    "https://s3.amazonaws.com/another-bucket/1/1/1.png", "http://s3.amazonaws.com/elevation-tiles-prod/terrarium/1/1/1.png", "not a url",
  ]) assert.equal(get(u), null, u);
  assert.equal(get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, null, "default", "POST"), null);
  // a range we could not rebuild exactly
  assert.equal(get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=100-"), null);
  assert.equal(get(`${O}/tiles/places.pmtiles?v=0a1b2c3d`, "bytes=0-1,5-6"), null);
});

test("parseRange", () => {
  assert.deepEqual(parseRange("bytes=5-9"), [5, 9]);
  for (const h of [null, "", "bytes=9-5", "bytes=-5", "items=1-2"]) assert.equal(parseRange(h), null);
});
