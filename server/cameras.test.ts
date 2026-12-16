import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { CameraService, TokenBucket, placeCamera, normHeading, type CameraAdapter, type IngestedCamera } from "./cameras";
import { parseCaltransDistrict, caltransAdapter } from "./cameraAdapters/caltrans";
import { CAMERA_ADAPTERS } from "./cameraAdapters";

const fixture = JSON.parse(fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "cameraAdapters", "caltrans.fixture.json"), "utf8"));

function cam(over: Partial<IngestedCamera> = {}): IngestedCamera {
  return {
    id: "t:1", source: "t", source_id: "1", name: "Test cam",
    src_lat: 37, src_lon: -122, lat: 37, lon: -122, snapped: false, snap_m: null, snap_ref: null,
    heading_deg: null, heading_field: null, road: { ref: "I-80", travel_direction: "West", locality: null },
    stream_url: null, in_service: true, still_update_s: 300, sensors: [], record_at: null,
    still_url: "https://example.test/1.jpg", ...over,
  };
}

function fakeAdapter(cams: IngestedCamera[], over: Partial<CameraAdapter> = {}): CameraAdapter & { calls: number } {
  const a = {
    id: "t", label: "Test", credit: "Test DOT", commercial_ok: true, terms_url: "https://example.test/terms",
    catalogTtlMs: 60_000, minStillIntervalMs: 60_000, stillRatePerSec: 1, stillBurst: 2, calls: 0,
    async fetchCatalog() { a.calls++; return cams; },
    ...over,
  };
  return a;
}

function imgFetch(counter: { n: number }, lastModified = "Wed, 16 Dec 2026 07:26:54 GMT"): typeof fetch {
  return (async () => {
    counter.n++;
    return new Response(new Uint8Array([0xff, 0xd8, 0xff, 1, 2, 3]), { status: 200, headers: { "content-type": "image/jpeg", "last-modified": lastModified } });
  }) as unknown as typeof fetch;
}

test("caltrans: real fixture parses with verbatim coordinates, stable ids, and NO heading from the road's travel direction", () => {
  const cams = parseCaltransDistrict(fixture, 4);
  assert.equal(cams.length, 4);
  const c = cams[0];
  assert.equal(c.id, "caltrans:d4-tv102i580westofsr24");
  assert.equal(c.src_lat, 37.82539);
  assert.equal(c.src_lon, -122.27291);
  assert.equal(c.heading_deg, null, "Caltrans 'direction' is the road's travel direction, never a camera heading");
  assert.equal(c.road?.travel_direction, "West");
  assert.equal(c.road?.ref, "I-580");
  assert.equal(c.still_update_s, 300);
  assert.match(c.still_url!, /^https:\/\/cwwp2\.dot\.ca\.gov\//);
  assert.match(c.stream_url!, /\.m3u8$/);
  assert.ok(cams.some((x) => !x.in_service), "out-of-service camera kept and flagged");
  assert.ok(cams.some((x) => x.road?.travel_direction === null), "blank direction = not published");
  for (const x of cams) assert.deepEqual(x.sensors, [], "no sensor guessed by proximity");
});

test("caltrans: a still on a foreign host is refused, junk rows dropped", () => {
  const bad = JSON.parse(JSON.stringify(fixture));
  bad.data[0].cctv.imageData.static.currentImageURL = "https://evil.test/x.jpg";
  bad.data[1].cctv.location.latitude = "Not Reported";
  const cams = parseCaltransDistrict(bad, 4);
  assert.equal(cams.length, 3);
  assert.equal(cams[0].still_url, null);
  assert.deepEqual(parseCaltransDistrict(null, 4), []);
  assert.deepEqual(parseCaltransDistrict({ data: "x" }, 4), []);
});

test("registry: every adapter carries credit, terms and a commercial_ok decision", () => {
  assert.ok(CAMERA_ADAPTERS.includes(caltransAdapter));
  const ids = new Set<string>();
  for (const a of CAMERA_ADAPTERS) {
    assert.ok(!ids.has(a.id)); ids.add(a.id);
    assert.ok(a.credit && a.terms_url.startsWith("https://"));
    assert.equal(typeof a.commercial_ok, "boolean");
    assert.ok(a.stillRatePerSec > 0 && a.stillBurst >= 1 && a.minStillIntervalMs >= 30_000);
  }
});

test("placement: no snapper -> source position, flagged unsnapped", () => {
  const c = placeCamera(cam(), null);
  assert.equal(c.snapped, false);
  assert.equal(c.snap_m, null);
  assert.equal(c.lat, 37);
});

test("placement: snapper within range moves it and records the distance; out of range stays flagged", () => {
  const near = { nearest: () => ({ lat: 37.0001, lon: -122.0001, distance_m: 12.34, ref: "way/1" }) };
  const c = placeCamera(cam(), near);
  assert.equal(c.snapped, true);
  assert.equal(c.snap_m, 12.3);
  assert.equal(c.snap_ref, "way/1");
  assert.equal(c.src_lat, 37, "source position kept");
  const far = { nearest: () => ({ lat: 38, lon: -121, distance_m: 900, ref: "way/2" }) };
  assert.equal(placeCamera(cam(), far).snapped, false);
  let hint: string | null = "unset";
  placeCamera(cam(), { nearest: (_a, _b, h) => { hint = h.ref; return null; } });
  assert.equal(hint, "I-80", "the source's own route ref is passed as the hint");
});

test("normHeading: only finite numbers, wrapped", () => {
  assert.equal(normHeading(370), 10);
  assert.equal(normHeading(-90), 270);
  assert.equal(normHeading("45"), 45);
  assert.equal(normHeading(null), null);
  assert.equal(normHeading(""), null);
  assert.equal(normHeading("North"), null, "a compass word is not silently a number");
});

test("token bucket: burst then rate", () => {
  let t = 0;
  const b = new TokenBucket(1, 2, () => t);
  assert.ok(b.take()); assert.ok(b.take()); assert.ok(!b.take());
  t = 1000; assert.ok(b.take()); assert.ok(!b.take());
});

test("service: ONE upstream catalog call per server across many concurrent requests; TTL refresh", async () => {
  let t = 0;
  const a = fakeAdapter([cam()]);
  const svc = new CameraService([a], { now: () => t, log: () => {} });
  await Promise.all(Array.from({ length: 20 }, () => svc.catalog()));
  assert.equal(a.calls, 1);
  t = 30_000; await svc.catalog(); assert.equal(a.calls, 1);
  t = 61_000; await svc.catalog(); assert.equal(a.calls, 2);
  const out = await svc.catalog();
  assert.equal(out.cameras.length, 1);
  assert.ok(!("still_url" in out.cameras[0]), "upstream still URL never leaves the server");
  assert.equal(out.sources[0].credit, "Test DOT");
});

test("service: a source nobody asked for is never fetched upstream", async () => {
  const a = fakeAdapter([cam()]);
  const b = fakeAdapter([cam({ id: "u:1", source: "u" })], { id: "u" });
  const svc = new CameraService([a, b], { log: () => {} });
  const out = await svc.catalog(["u"]);
  assert.equal(a.calls, 0);
  assert.equal(b.calls, 1);
  assert.deepEqual(out.sources.map((s) => s.id), ["u"]);
});

test("service: upstream failure keeps last-known and logs loudly", async () => {
  let t = 0, fail = false;
  const logs: string[] = [];
  const a = fakeAdapter([cam()], { async fetchCatalog() { if (fail) throw new Error("boom"); return [cam()]; } });
  const svc = new CameraService([a], { now: () => t, log: (m) => logs.push(m) });
  await svc.catalog();
  fail = true; t = 120_000;
  const out = await svc.catalog();
  assert.equal(out.cameras.length, 1);
  assert.equal(out.sources[0].error, "boom");
  assert.ok(logs.some((l) => /PROVIDER FAILURE t/.test(l)));
});

test("service: stills are lazy, cached for the source interval, and carry the upstream age", async () => {
  let t = 1_000_000;
  const n = { n: 0 };
  const svc = new CameraService([fakeAdapter([cam()])], { now: () => t, log: () => {}, fetchImpl: imgFetch(n) });
  await svc.catalog();
  assert.equal(n.n, 0, "no still fetched until one is asked for");
  const a = await svc.still("t:1");
  assert.equal(n.n, 1);
  assert.equal(a!.entry.upstream_at, Date.parse("Wed, 16 Dec 2026 07:26:54 GMT"));
  await Promise.all([svc.still("t:1"), svc.still("t:1")]);
  t += 299_000; await svc.still("t:1");
  assert.equal(n.n, 1, "inside the camera's 5-min update period, served from cache");
  t += 2_000; await svc.still("t:1");
  assert.equal(n.n, 2);
  assert.equal(await svc.still("nope:1"), null);
});

test("service: per-source rate limit serves the cached still marked stale instead of hammering upstream", async () => {
  let t = 0;
  const n = { n: 0 };
  const cams = [1, 2, 3, 4].map((i) => cam({ id: `t:${i}`, source_id: String(i) }));
  const svc = new CameraService([fakeAdapter(cams, { stillRatePerSec: 0.001, stillBurst: 2 })], { now: () => t, log: () => {}, fetchImpl: imgFetch(n) });
  await svc.catalog();
  assert.ok(await svc.still("t:1"));
  assert.ok(await svc.still("t:2"));
  assert.equal(await svc.still("t:3"), null, "over budget and nothing cached -> nothing");
  t = 400_000;
  const r = await svc.still("t:1");
  assert.equal(r!.stale, true, "over budget -> last still with its true age");
  assert.equal(n.n, 2);
});

test("service: still cache is byte-capped (LRU)", async () => {
  const n = { n: 0 };
  const cams = Array.from({ length: 10 }, (_, i) => cam({ id: `t:${i}`, source_id: String(i) }));
  const svc = new CameraService([fakeAdapter(cams, { stillRatePerSec: 100, stillBurst: 100 })], { log: () => {}, fetchImpl: imgFetch(n), stillCacheBytes: 20 });
  await svc.catalog();
  for (let i = 0; i < 10; i++) await svc.still(`t:${i}`);
  assert.ok(svc.stats().still_bytes <= 20);
  assert.ok(svc.stats().stills <= 3);
});

test("service: a non-image response is refused", async () => {
  const f = (async () => new Response("<html>", { status: 200, headers: { "content-type": "text/html" } })) as unknown as typeof fetch;
  const svc = new CameraService([fakeAdapter([cam()])], { log: () => {}, fetchImpl: f });
  await svc.catalog();
  assert.equal(await svc.still("t:1"), null);
});
