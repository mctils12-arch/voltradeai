import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseIbi511, makeIbi511Adapter, ibiTravelDirection, type Ibi511Config } from "./ibi511";
import * as states from "./ibi511States";
import { CAMERA_ADAPTERS } from "./index";

const here = path.dirname(new URL(import.meta.url).pathname);
const load = (f: string) => JSON.parse(fs.readFileSync(path.join(here, f), "utf8")).cameras;

/** [config, documented-sample fixture, first view id, first camera's published lat/lon, expected travel direction] */
const CASES: Array<[Ibi511Config, string, string, number, number, string | null]> = [
  [states.GA511, "ga511.fixture.json", "186", 33.698067, -84.44784, "Westbound"],
  [states.AZ511, "az511.fixture.json", "960", 35.172449, -114.566108, null],
  [states.NV511, "nv511.fixture.json", "2362", 36.26138, -115.14415, null],
  [states.ID511, "id511.fixture.json", "2403", 43.60515, -116.28108, null],
  [states.UDOT511, "udot511.fixture.json", "15160", 37.09616, -113.55726, null],
];

for (const [cfg, file, firstView, lat, lon, dir] of CASES) {
  test(`${cfg.id}: documented sample parses — one camera per view, verbatim coordinates, still on the 511 host`, () => {
    const cams = parseIbi511(load(file), cfg);
    assert.ok(cams.length >= 2);
    const c = cams[0];
    assert.equal(c.id, `${cfg.id}:${firstView}`);
    assert.equal(c.src_lat, lat);
    assert.equal(c.src_lon, lon);
    assert.equal(c.road?.travel_direction, dir);
    for (const x of cams) {
      assert.equal(x.heading_deg, null, "no compass bearing is published");
      assert.ok(cfg.stillHosts.includes(new URL(x.still_url!).hostname));
      assert.deepEqual(x.sensors, []);
    }
  });
}

test("ibi511: direction words — only carriageway words become a travel direction, never a heading", () => {
  assert.equal(ibiTravelDirection("Northbound"), "Northbound");
  assert.equal(ibiTravelDirection("both directions"), "Both directions");
  assert.equal(ibiTravelDirection("North"), null);
  assert.equal(ibiTravelDirection("Unknown"), null);
  assert.equal(ibiTravelDirection(null), null);
});

test("ibi511: foreign still / video hosts refused, disabled views flagged, junk dropped", () => {
  const cfg = states.GA511;
  const rows = [
    { Latitude: 33.7, Longitude: -84.4, Roadway: "I-75", Direction: "Northbound", Location: "I-75 at X", Views: [
      { Id: 1, Url: "https://511ga.org/map/Cctv/1", Status: "Enabled", Description: "", VideoUrl: "https://evil.test/a.m3u8" },
      { Id: 2, Url: "https://evil.test/map/Cctv/2", Status: "Enabled" },
      { Id: 3, Url: "https://511ga.org/map/Cctv/3", Status: "Disabled", Description: "Ramp view", VideoUrl: "https://video.dot.ga.gov/x/playlist.m3u8" },
      { Id: 1, Url: "https://511ga.org/map/Cctv/1", Status: "Enabled" },
    ] },
    { Latitude: 0, Longitude: 0, Views: [{ Id: 9, Url: "https://511ga.org/map/Cctv/9", Status: "Enabled" }] },
  ];
  const cams = parseIbi511(rows, cfg);
  assert.deepEqual(cams.map((c) => c.source_id), ["1", "3"]);
  assert.equal(cams[0].stream_url, null);
  assert.equal(cams[1].in_service, false);
  assert.equal(cams[1].name, "I-75 at X — Ramp view");
  assert.equal(cams[1].stream_url, "https://video.dot.ga.gov/x/playlist.m3u8");
  assert.deepEqual(parseIbi511({ not: "an array" }, cfg), []);
});

test("ibi511: no key -> no upstream call, [] (awaiting key); with a key the key goes only in the query", async () => {
  let calls = 0; let seen = "";
  const f = (async (u: string) => { calls++; seen = u; return new Response(JSON.stringify(load("ga511.fixture.json"))); }) as unknown as typeof fetch;
  const noKey = makeIbi511Adapter(states.GA511, {});
  assert.deepEqual(await noKey.fetchCatalog(f), []);
  assert.equal(calls, 0);
  const keyed = makeIbi511Adapter(states.GA511, { GA511_API_KEY: "k&1" });
  const cams = await keyed.fetchCatalog(f);
  assert.equal(calls, 1);
  assert.equal(seen, "https://511ga.org/api/v2/get/cameras?key=k%261&format=json");
  assert.ok(cams.length >= 2);
  const fail = (async () => new Response("Invalid Key", { status: 400 })) as unknown as typeof fetch;
  await assert.rejects(keyed.fetchCatalog(fail), (e: Error) => /HTTP 400/.test(e.message) && !e.message.includes("k&1"));
});

test("ibi511: every state adapter is registered, key-gated, and commercial_ok false until its agreement is read", () => {
  const all = Object.values(states).filter((v): v is ReturnType<typeof makeIbi511Adapter> => typeof v === "object" && v != null && "fetchCatalog" in v);
  assert.equal(all.length, CASES.length);
  for (const a of all) {
    assert.ok(CAMERA_ADAPTERS.includes(a), `${a.id} registered`);
    assert.equal(a.commercial_ok, false);
    assert.ok(a.envVars.length > 0);
    assert.ok(a.catalogTtlMs >= 60 * 60_000, "10 calls/min throttle: 1 call/h");
  }
  assert.ok(!CAMERA_ADAPTERS.some((a) => /wi|wisconsin/i.test(a.id)), "511WI needs WisDOT's written consent: no adapter");
});
