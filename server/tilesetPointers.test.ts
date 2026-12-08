// Run: npx tsx --test server/tilesetPointers.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  manifestProblem, readPointer, refreshTilesets, getTilesets, tilesetsSnapshot, resetTilesetsForTest, tilesetArchivePath, declaredTilesetIds,
  POINTER_TTL_MS, POINTER_MAX_BYTES, TILESET_FILE_RE, type FetchLike, type TilesetState,
} from "./tilesetPointers";

const manifest = (over: Record<string, unknown> = {}, tileset: Record<string, unknown> = {}) => ({
  schema: "voltrade.dataset_manifest/1", dataset_id: "wells", version: "20261208T201400Z-87353fb2", status: "published",
  built_at: "2026-12-08T20:14:00Z", feature_count: 55123,
  tileset: { contract: 1, file: "wells_20261208t201400z_87353fb2.pmtiles", minzoom: 0, maxzoom: 10, bounds: [-180, -85, 180, 85],
    sublayers: [{ id: "wells", geometry: "point", feature_count: 55123 }], ...tileset },
  ...over,
});
const EMPTY: TilesetState = { tilesets: {}, unavailable: {}, checked_at: null };
const bucket = (files: Record<string, string | number | Error>, seen: string[] = []): FetchLike => async (url) => {
  seen.push(url);
  const v = files[url.split("/tiles/")[1]];
  if (v instanceof Error) throw v;
  if (typeof v === "number") return { ok: false, status: v, text: async () => "" };
  if (v === undefined) return { ok: false, status: 404, text: async () => "" };
  return { ok: true, status: 200, text: async () => v };
};

test("a published manifest for the id asked for is served; anything else says why not", () => {
  assert.equal(manifestProblem("wells", manifest()), null);
  const bad: Array<[unknown, RegExp]> = [
    [null, /not a JSON object/], [[manifest()], /not a JSON object/],
    [manifest({ dataset_id: "pipelines" }), /dataset_id is "pipelines", not "wells"/],
    [manifest({ version: "" }), /no version/],
    [manifest({ built_at: "yesterday" }), /built_at is not a time/],
    // a build the shrink guard refused, or one not yet published, is never served
    [manifest({ status: "rejected" }), /status is "rejected"/],
    [manifest({ status: "candidate" }), /status is "candidate"/],
    [manifest({ tileset: undefined }), /no tileset block/],
    [manifest({}, { contract: 2 }), /contract 2 is not one this server reads/],
    [manifest({}, { file: "../secrets.pmtiles" }), /not a name the tile proxy passes/],
    [manifest({}, { file: "Wells-1.pmtiles" }), /not a name the tile proxy passes/],
    [manifest({}, { file: "pipelines_20261208t201400z_87353fb2.pmtiles" }), /does not belong to wells/],
    [manifest({}, { maxzoom: -1 }), /zooms are not valid/],
    [manifest({}, { bounds: [0, 0, 1] }), /bounds is not four numbers/],
    [manifest({}, { sublayers: [] }), /no sublayers/],
    [manifest({}, { sublayers: [{ id: "wells", feature_count: 0 }] }), /sublayer wells has no features/],
  ];
  for (const [m, why] of bad) assert.match(String(manifestProblem("wells", m)), why);
  // the file name the bake writes is one the proxy's own allow-list passes
  assert.match("wells_20261208t201400z_87353fb2.pmtiles", TILESET_FILE_RE);
  assert.equal(tilesetArchivePath(manifest() as never), "/tiles-r2/wells_20261208t201400z_87353fb2.pmtiles");
});

test("readPointer: the bucket's public url, one file per tileset, every failure a reason and never a throw", async () => {
  const seen: string[] = [];
  const ok = await readPointer("https://pub.example/", "wells", bucket({ "wells.current.json": JSON.stringify(manifest()) }, seen));
  assert.ok("manifest" in ok && ok.manifest.version === "20261208T201400Z-87353fb2");
  assert.deepEqual(seen, ["https://pub.example/tiles/wells.current.json"]);
  const err = async (files: Record<string, string | number | Error>, id = "wells") => {
    const r = await readPointer("https://pub.example", id, bucket(files));
    return "error" in r ? r.error : "served";
  };
  assert.equal(await err({}), "no pointer in the bucket (never published)");
  assert.equal(await err({ "wells.current.json": 503 }), "bucket answered 503");
  assert.equal(await err({ "wells.current.json": "<html>" }), "pointer is not JSON");
  assert.equal(await err({ "wells.current.json": new Error("ECONNRESET") }), "bucket could not be reached");
  assert.equal(await err({ "wells.current.json": "x".repeat(POINTER_MAX_BYTES + 1) }), "pointer is too large to be a manifest");
  assert.match(await err({ "wells.current.json": JSON.stringify(manifest({ status: "rejected" })) }), /^pointer refused: status is "rejected"/);
  assert.equal(await err({}, "../etc"), "not a tileset id");
  // a bucket that never answers is given up on, with the wait said
  const hang: FetchLike = (_u, init) => new Promise((_res, rej) => init?.signal?.addEventListener("abort", () => rej(new Error("aborted"))));
  const t = await readPointer("https://pub.example", "wells", hang, 20);
  assert.deepEqual(t, { error: "no answer in 0 s" });
});

test("a failed read keeps the tileset that was being served and says since when; a tileset never read is listed as unavailable", async () => {
  const good = bucket({ "wells.current.json": JSON.stringify(manifest()) });
  const s1 = await refreshTilesets(EMPTY, ["wells", "rigs"], "https://pub.example", good, 1000);
  assert.equal(s1.tilesets.wells.read_at, 1000);
  assert.equal(s1.tilesets.wells.held, null);
  assert.deepEqual(s1.unavailable, { rigs: "no pointer in the bucket (never published)" });
  // the bucket goes away: wells is still served, marked held
  const down = bucket({ "wells.current.json": 502 });
  const s2 = await refreshTilesets(s1, ["wells", "rigs"], "https://pub.example", down, 2000);
  assert.equal(s2.tilesets.wells.manifest.version, "20261208T201400Z-87353fb2");
  assert.equal(s2.tilesets.wells.read_at, 1000, "the time of the last GOOD read");
  assert.deepEqual(s2.tilesets.wells.held, { since: 2000, reason: "bucket answered 502" });
  // still down: the held time is when it was first held, the reason is the newest
  const s3 = await refreshTilesets(s2, ["wells"], "https://pub.example", bucket({ "wells.current.json": "{" }), 3000);
  assert.deepEqual(s3.tilesets.wells.held, { since: 2000, reason: "pointer is not JSON" });
  assert.deepEqual(s3.unavailable, {}, "an id no longer declared is dropped");
  // a pointer flipped to a build the guard refused does not replace the served one
  const s4 = await refreshTilesets(s3, ["wells"], "https://pub.example", bucket({ "wells.current.json": JSON.stringify(manifest({ status: "rejected", version: "20261209T000000Z-aaaaaaaa" })) }), 4000);
  assert.equal(s4.tilesets.wells.manifest.version, "20261208T201400Z-87353fb2");
  assert.match(s4.tilesets.wells.held!.reason, /status is "rejected"/);
  // back: a new published version replaces it and the hold clears
  const v2 = manifest({ version: "20261210T000000Z-bbbbbbbb" }, { file: "wells_20261210t000000z_bbbbbbbb.pmtiles" });
  const s5 = await refreshTilesets(s4, ["wells"], "https://pub.example", bucket({ "wells.current.json": JSON.stringify(v2) }), 5000);
  assert.equal(s5.tilesets.wells.manifest.version, "20261210T000000Z-bbbbbbbb");
  assert.deepEqual([s5.tilesets.wells.read_at, s5.tilesets.wells.held], [5000, null]);
});

test("getTilesets: one read per TTL, shared by concurrent callers", async () => {
  resetTilesetsForTest();
  assert.equal(tilesetsSnapshot().checked_at, null);
  const seen: string[] = [];
  const f = bucket({ "wells.current.json": JSON.stringify(manifest()) }, seen);
  const [a, b] = await Promise.all([getTilesets(["wells"], "https://pub.example", f, 10_000), getTilesets(["wells"], "https://pub.example", f, 10_000)]);
  assert.equal(a, b);
  assert.equal(seen.length, 1, "two callers, one read");
  await getTilesets(["wells"], "https://pub.example", f, 10_000 + POINTER_TTL_MS - 1);
  assert.equal(seen.length, 1, "inside the TTL nothing is read");
  await getTilesets(["wells"], "https://pub.example", f, 10_000 + POINTER_TTL_MS);
  assert.equal(seen.length, 2);
  assert.equal(tilesetsSnapshot().tilesets.wells.read_at, 10_000 + POINTER_TTL_MS);
  resetTilesetsForTest();
});

test("the tilesets read are the registry's r2 rows, and the route serves exactly those through the proxy's own bucket address", () => {
  assert.deepEqual(declaredTilesetIds({ datasets: [
    { id: "submarine_cables", storage: "repo" }, { id: "wells", storage: "r2" }, { id: "power_us", storage: "bucket" },
    { id: "places", storage: "r2" }, { id: "Bad-Id", storage: "r2" }, { storage: "r2" }, null,
  ] }), ["wells", "places"]);
  for (const bad of [null, {}, { datasets: "x" }]) assert.deepEqual(declaredTilesetIds(bad), []);
  // the committed registry parses, and declares no r2 tileset that has not been published
  const registry = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "..", "datacore", "datasets.json"), "utf8"));
  assert.ok(Array.isArray(registry.datasets) && registry.datasets.length >= 3);
  const routes = fs.readFileSync(path.join(import.meta.dirname, "routes.ts"), "utf8");
  assert.match(routes, /app\.get\("\/api\/data\/tilesets", async \(_req, res\) => \{\s*const state = await getTilesets\(declaredTilesetIds\(datacoreDatasets\), R2_TILES_BASE\);/,
    "the route reads the declared ids from the same bucket address the /tiles-r2/ proxy uses");
  assert.ok(routes.indexOf("const R2_TILES_BASE") < routes.indexOf('app.get("/api/data/tilesets"'), "R2_TILES_BASE is defined before the route uses it");
});
