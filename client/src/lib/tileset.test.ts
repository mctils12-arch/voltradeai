// Run: npx tsx --test client/src/lib/tileset.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  parseTilesets, tilesetSource, tilesetFeatureCount, tilesetApproximateCount, tilesetStatusWords, loadTilesets, resetTilesetsForTest,
  TILESETS_REFRESH_MS, type TilesetEntryView,
} from "./tileset.js";

const NOW = Date.parse("2026-12-10T12:00:00Z");
const entry = (over: Partial<TilesetEntryView> = {}, tileset: Record<string, unknown> = {}): TilesetEntryView => ({
  manifest: {
    dataset_id: "wells", version: "20261208T201400Z-87353fb2", built_at: "2026-12-08T20:14:00Z", source_date: "2026-12-01",
    attribution: "US BOEM (public domain)",
    tileset: { file: "wells_20261208t201400z_87353fb2.pmtiles", minzoom: 0, maxzoom: 10, bounds: [-180, -85, 180, 85],
      sublayers: [
        { id: "wells", geometry: "point", feature_count: 55123, by_confidence: { source: 55001, derived: 0, approximate: 122 } },
        { id: "fields", geometry: "polygon", feature_count: 310, by_confidence: { source: 310 } },
      ], ...tileset } as TilesetEntryView["manifest"]["tileset"],
  },
  read_at: NOW - 60_000, held: null, ...over,
});

test("the source is the served version through the same-origin proxy, with the archive's own zooms", () => {
  assert.deepEqual(tilesetSource(entry()), {
    type: "vector", url: "pmtiles:///tiles-r2/wells_20261208t201400z_87353fb2.pmtiles", minzoom: 0, maxzoom: 10, attribution: "US BOEM (public domain)",
  });
  assert.equal(tilesetFeatureCount(entry()), 55433);
  assert.equal(tilesetFeatureCount(entry(), "fields"), 310);
  assert.equal(tilesetFeatureCount(entry(), "none"), 0);
  assert.equal(tilesetApproximateCount(entry()), 122);
});

test("the status line says the data's age, the build's age, what is estimated, and when the version is a held one", () => {
  assert.equal(tilesetStatusWords(entry(), NOW), "source data as of 2026-12-01 (9 days ago) · built 1 day ago · 122 drawn as estimates");
  const noDate = entry();
  noDate.manifest.source_date = null;
  noDate.manifest.tileset.sublayers = [{ id: "wells", geometry: "point", feature_count: 5 }];
  assert.equal(tilesetStatusWords(noDate, NOW), "the sources' dates are not stated · built 1 day ago");
  assert.match(tilesetStatusWords(entry({ held: { since: NOW - 1000, reason: "bucket answered 502" } }), NOW), /the server could not re-read the published version; this is the last one it read$/);
  assert.match(tilesetStatusWords(entry(), Date.parse("2026-12-08T21:00:00Z")), /built today/);
  assert.doesNotMatch(tilesetStatusWords(noDate, NOW), /undefined|NaN|null/);
});

test("parseTilesets: an answer that is not the route's is null; an entry that cannot be drawn from is unavailable, never half-used", () => {
  for (const bad of [null, "<!doctype html>", {}, { tilesets: [] }, { tilesets: "x" }]) assert.equal(parseTilesets(bad), null);
  const v = parseTilesets({
    tilesets: {
      wells: entry(),
      escaped: entry({}, { file: "../x.pmtiles" }),
      empty: entry({}, { sublayers: [] }),
      nozoom: entry({}, { maxzoom: "10" }),
      junk: 7,
    },
    unavailable: { rigs: "no pointer in the bucket (never published)", wells: "ignored: it is served" },
  })!;
  assert.deepEqual(Object.keys(v.tilesets), ["wells"]);
  assert.deepEqual(Object.keys(v.unavailable).sort(), ["empty", "escaped", "junk", "nozoom", "rigs"]);
  assert.equal(v.unavailable.rigs, "no pointer in the bucket (never published)");
  assert.deepEqual(parseTilesets({ tilesets: {} }), { tilesets: {}, unavailable: {} });
});

test("loadTilesets: one read shared by every layer, refreshed after the period, never rejects, a failure is not kept", async () => {
  resetTilesetsForTest();
  let calls = 0;
  const ok = (async (url: string) => { calls++; assert.equal(url, "/api/data/tilesets"); return { ok: true, json: async () => ({ tilesets: { wells: entry() } }) }; }) as unknown as typeof fetch;
  const [a, b] = await Promise.all([loadTilesets(ok, NOW), loadTilesets(ok, NOW + 5)]);
  assert.equal(a, b);
  assert.equal(calls, 1);
  assert.ok(a.tilesets.wells);
  await loadTilesets(ok, NOW + TILESETS_REFRESH_MS - 1);
  assert.equal(calls, 1);
  await loadTilesets(ok, NOW + TILESETS_REFRESH_MS);
  assert.equal(calls, 2);
  // the server answers an error, the page, or nothing at all: an empty view, and the next call tries again
  resetTilesetsForTest();
  const down = (async () => { calls++; throw new Error("offline"); }) as unknown as typeof fetch;
  assert.deepEqual(await loadTilesets(down, NOW), { tilesets: {}, unavailable: {} });
  const before = calls;
  await loadTilesets(ok, NOW + 1000);
  assert.equal(calls, before + 1, "a failed read is not held for the refresh period");
  resetTilesetsForTest();
  const html = (async () => ({ ok: true, json: async () => { throw new SyntaxError("Unexpected token <"); } })) as unknown as typeof fetch;
  assert.deepEqual(await loadTilesets(html, NOW), { tilesets: {}, unavailable: {} });
  const e500 = (async () => { calls++; return { ok: false, json: async () => ({}) }; }) as unknown as typeof fetch;
  resetTilesetsForTest();
  assert.deepEqual(await loadTilesets(e500, NOW), { tilesets: {}, unavailable: {} });
  const n = calls;
  assert.ok((await loadTilesets(ok, NOW + 1000)).tilesets.wells, "an error status is not kept either");
  assert.equal(calls, n + 1);
  resetTilesetsForTest();
});
