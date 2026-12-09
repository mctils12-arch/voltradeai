// /tiles-r2/:name cache headers by name class (2026-12-08). A content-named
// archive cannot change under its name: a year, immutable. A fixed name can be
// re-uploaded: an hour, revalidated with the ETag (If-None-Match forwarded, 304
// passed through). Before this, every name was `immutable` for a day.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  CC_CONTENT_NAMED, CC_FIXED_NAME, isContentNamedArchive, passThroughTileStatus, tileCacheControl, upstreamTileHeaders,
} from "./tileCacheControl";

const here = path.dirname(new URL(import.meta.url).pathname);

test("content-named archives (tileset contract v1 file names) are immutable for a year", () => {
  for (const n of ["wells_20261208t001206z_3f2a9c1b.pmtiles", "power_us_20270101t000000z_00ff00aa.pmtiles", "a_20261208t001206z_3f2a9c1b.pmtiles"]) {
    assert.ok(isContentNamedArchive(n), n);
    assert.equal(tileCacheControl(n), "public, max-age=31536000, immutable");
  }
});

test("fixed names get an hour and no immutable: a re-upload under the same name shows within the hour", () => {
  for (const n of ["power_tx.pmtiles", "places.pmtiles", "power_hifld_sub.pmtiles", "seafloor_gebco_mariana.pmtiles",
    // near misses: upper-case hex, a short hash, no time, a v-prefixed version, the wrong extension
    "wells_20261208T001206Z_3f2a9c1b.pmtiles", "wells_20261208t001206z_3f2a9c1.pmtiles", "wells_20261208_3f2a9c1b.pmtiles",
    "wells_v20261208a.pmtiles", "wells_20261208t001206z_3f2a9c1b.mbtiles"]) {
    assert.ok(!isContentNamedArchive(n), n);
    assert.equal(tileCacheControl(n), "public, max-age=3600");
    assert.ok(!tileCacheControl(n).includes("immutable"));
  }
  assert.notEqual(CC_CONTENT_NAMED, CC_FIXED_NAME);
});

test("the browser's range and ETag check go upstream; 200, 206 and 304 pass through, anything else does not", () => {
  assert.deepEqual(upstreamTileHeaders({ range: "bytes=0-16383", "if-none-match": "\"abc\"" }), { range: "bytes=0-16383", "if-none-match": "\"abc\"" });
  assert.deepEqual(upstreamTileHeaders({}), {});
  for (const s of [200, 206, 304]) assert.ok(passThroughTileStatus(s), String(s));
  for (const s of [301, 403, 404, 416, 500, 502]) assert.ok(!passThroughTileStatus(s), String(s));
});

test("wiring: the /tiles-r2 route sets the header by name class and no longer marks every name immutable", () => {
  // the handler lives in server/tilesR2Proxy.ts since the range cache (2026-12-08); the route registers it
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /const r2TileHandler = tilesR2Handler\(\{ base: R2_TILES_BASE \}\);/);
  const proxy = fs.readFileSync(path.join(here, "tilesR2Proxy.ts"), "utf8");
  const handler = proxy.slice(proxy.indexOf("export function tilesR2Handler("));
  assert.ok(handler.includes('res.setHeader("cache-control", tileCacheControl(name))'));
  assert.ok(!routes.includes("max-age=86400, immutable"));
  assert.ok(handler.includes("upstreamTileHeaders(req.headers)"));
  assert.ok(handler.includes("passThroughTileStatus(up.status)"));
  assert.ok(handler.includes("up.status === 304"), "a 304 ends without a body");
  assert.ok(!handler.includes("max-age=86400, immutable"), "the one-day immutable for every name is gone");
});
