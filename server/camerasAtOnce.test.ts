import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { CameraService, keptCameras, CATALOG_WAIT_MS, type CameraAdapter, type IngestedCamera } from "./cameras";
import { keptCatalogs } from "./cameraAdapters";

const cam = (source: string, n = 1): IngestedCamera => ({
  id: `${source}:${n}`, source, source_id: String(n), name: `Camera ${n}`, lat: 35, lon: -80, src_lat: 35, src_lon: -80,
  snapped: false, snap_m: null, snap_ref: null, road: null, still_url: `https://example.org/${n}.jpg`,
} as unknown as IngestedCamera);

function source(id: string, fetchCatalog: () => Promise<IngestedCamera[]>): CameraAdapter & { calls: number } {
  const a = {
    id, label: id, credit: id, commercial_ok: true, terms_url: "https://example.org", calls: 0,
    catalogTtlMs: 60_000, minStillIntervalMs: 60_000, stillRatePerSec: 1, stillBurst: 1,
    fetchCatalog: () => { a.calls++; return fetchCatalog(); },
  };
  return a as unknown as CameraAdapter & { calls: number };
}
const later = <T,>(ms: number, v: T) => new Promise<T>((r) => setTimeout(() => r(v), ms));
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "cams-"));

test("one slow source does not hold back the others, and says that it is still coming", async () => {
  const slow = source("slow", () => later(150, [cam("slow")])), quick = source("quick", async () => [cam("quick")]);
  const svc = new CameraService([slow, quick], { log: () => {}, catalogWaitMs: 20 });
  const first = await svc.catalog();
  assert.deepEqual(first.cameras.map((c) => c.id), ["quick:1"]);
  assert.deepEqual(first.sources.map((s) => [s.id, s.refreshing, s.fetched_at == null]), [["slow", true, true], ["quick", false, false]]);
  await later(170, 0);
  const second = await svc.catalog();
  assert.deepEqual(second.cameras.map((c) => c.id), ["slow:1", "quick:1"]);
  assert.ok(second.sources.every((s) => !s.refreshing));
  assert.equal(slow.calls, 1, "the fetch behind the first answer is the one that is used");
});

test("a lapsed catalog is shown at its own age while the new one is fetched", async () => {
  let t = 1_000, rows = [cam("a")], ms = 0;
  const a = source("a", () => later(ms, rows));
  const svc = new CameraService([a], { now: () => t, log: () => {}, catalogWaitMs: 20 });
  await svc.catalog(undefined, Infinity);
  t += 61_000; ms = 80; rows = [cam("a"), cam("a", 2)];
  const old = await svc.catalog();
  assert.equal(old.cameras.length, 1);
  assert.equal(old.sources[0].fetched_at, new Date(1_000).toISOString(), "never re-stamped");
  assert.equal(old.sources[0].refreshing, true);
  await later(100, 0);
  assert.equal((await svc.catalog()).cameras.length, 2);
});

test("after a restart the last catalog of the data volume answers, with its own date, and is replaced", async () => {
  const dir = tmp(), at = Date.now() - 3_600_000;
  const before = new CameraService([source("a", async () => [cam("a")])], { now: () => at, log: () => {}, kept: keptCatalogs(dir) });
  await before.catalog();
  const a = source("a", () => later(60, [cam("a"), cam("a", 2)]));
  const svc = new CameraService([a], { log: () => {}, kept: keptCatalogs(dir), catalogWaitMs: 15 });
  const first = await svc.catalog();
  assert.deepEqual([first.cameras.length, first.sources[0].fetched_at, first.sources[0].refreshing], [1, new Date(at).toISOString(), true]);
  assert.ok(!("still_url" in first.cameras[0]));
  assert.ok(svc.find("a:1")?.still_url, "its still can be opened at once");
  await later(80, 0);
  const next = await svc.catalog();
  assert.deepEqual([next.cameras.length, next.sources[0].refreshing], [2, false]);
});

test("a failing source keeps showing the kept rows at their age and is not asked on every request", async () => {
  const dir = tmp(); let t = Date.now();
  keptCatalogs(dir).save("a", t - 1000, [cam("a")]);
  const a = source("a", async () => { throw new Error("down"); });
  const svc = new CameraService([a], { now: () => t, log: () => {}, kept: keptCatalogs(dir) });
  for (let i = 0; i < 5; i++) await svc.catalog();
  const out = await svc.catalog();
  assert.deepEqual([a.calls, out.cameras.length, out.sources[0].error, out.sources[0].fetched_at], [1, 1, "down", new Date(t - 1000).toISOString()]);
  t += 61_000; await svc.catalog();
  assert.equal(a.calls, 2);
});

test("kept rows that do not hold together are dropped, and an empty catalog never replaces a kept one", async () => {
  assert.deepEqual(keptCameras("a", [cam("a"), cam("b"), null, { ...cam("a", 2), lat: "35" }, "x"]).map((c) => c.id), ["a:1"]);
  assert.deepEqual(keptCameras("a", { a: 1 }), []);
  const dir = tmp(), kept = keptCatalogs(dir);
  kept.save("a", Date.now(), [cam("a")]);
  await new CameraService([source("a", async () => [])], { log: () => {}, kept }).catalog();
  assert.equal((kept.load("a")!.cams as unknown[]).length, 1);
});

test("the wait is short enough for a phone, and the map asks again for what is still coming", () => {
  assert.ok(CATALOG_WAIT_MS <= 2_000);
  const layer = fs.readFileSync(new URL("../client/src/lib/camerasLayer.ts", import.meta.url), "utf8");
  assert.match(layer, /x\.refreshing\) && asked < CAMERAS_ASK_AGAIN_MAX/);
  assert.match(layer, /clearTimeout\(again\); iv\(\)/);
});
