import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseReadings, parseUsgsRivers, usgsRiversAdapter, USGS_CAMERAS_URL } from "./usgs_rivers";
import { npsYellowstoneAdapter, yellowstoneCameras } from "./nps_yellowstone";
import { CAMERA_ADAPTERS } from "./index";

// real catalog rows read 2026-12-25: three reporting, one hidden by USGS, one silent for weeks
const fixture = JSON.parse(fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "usgs_rivers.fixture.json"), "utf8"));
const NOW = Date.parse("2026-12-25T15:20:00Z");
const row = (site: string, code: string, value: string, unit: string, time = "2026-12-25T15:00:00+00:00") => ({ properties: { monitoring_location_id: `USGS-${site}`, parameter_code: code, value, unit_of_measure: unit, time } });
const LATEST = { features: [row("02146409", "00065", "3.41", "ft"), row("02146409", "00065", "9.99", "ft", "2020-01-01T00:00:00+00:00"), row("02146409", "00060", "12.5", "ft^3/s"), row("05576100", "00065", "-999999", "ft"), row("05576100", "00065", "2", "m"), row("02146409", "00010", "9", "degC")] };

test("usgs rivers: published position, newest photo on USGS's own host, hidden cameras skipped, silent ones off", () => {
  const cams = parseUsgsRivers(fixture, new Map(), NOW);
  assert.equal(cams.length, 4);
  const c = cams[0];
  assert.equal(c.id, "usgs_rivers:NC_Little_Sugar_Creek_at_Medical_Center_Dr_at_Charlotte");
  assert.deepEqual([c.src_lat, c.src_lon, c.heading_deg, c.road, c.stream_url], [35.2036111, -80.8369444, null, null, null]);
  assert.equal(c.still_url, "https://usgs-nims-images.s3.amazonaws.com/720/NC_Little_Sugar_Creek_at_Medical_Center_Dr_at_Charlotte/NC_Little_Sugar_Creek_at_Medical_Center_Dr_at_Charlotte_newest.jpg");
  assert.equal(c.record_at, "2026-12-25T15:15:01.000Z");
  assert.deepEqual(cams.map((x) => x.in_service), [true, true, true, false]);
  assert.equal(cams[3].still_url, null);
});

test("usgs rivers: water level and flow by the camera's own station; the no-data value is never a reading", () => {
  const r = parseReadings(LATEST);
  assert.deepEqual(r.get("02146409")!.map((x) => [x.label, x.value, x.unit, x.observed_at]), [
    ["Water level (gage height)", 3.41, "ft", "2026-12-25T15:00:00.000Z"], ["Flow", 12.5, "ft³/s", "2026-12-25T15:00:00.000Z"]]);
  assert.equal(r.has("05576100"), false);
  const cams = parseUsgsRivers(fixture, r, NOW);
  assert.equal(cams[0].sensors.length, 2);
  assert.deepEqual(cams[1].sensors, []);
  assert.equal(parseReadings(null).size, 0);
});

test("usgs rivers: junk rows and an image folder that is not the camera's own are refused", () => {
  const good = fixture[0];
  const cams = parseUsgsRivers([null, { ...good, camId: "../x" }, { ...good, camId: "no_position", lat: "", lng: "" }, { ...good, smallDir: "https://evil.test/720/x/" }], new Map(), NOW);
  assert.equal(cams.length, 1);
  assert.deepEqual([cams[0].in_service, cams[0].still_url], [false, null]);
  assert.deepEqual(parseUsgsRivers({}, new Map(), NOW), []);
});

test("usgs rivers: cameras still load when the water-level service is down", async () => {
  const fresh = fixture.map((x: { newestImageDT: string }) => ({ ...x, newestImageDT: new Date().toISOString() }));
  const f = (async (u: string) => (String(u) === USGS_CAMERAS_URL ? new Response(JSON.stringify(fresh)) : new Response("", { status: 503 }))) as unknown as typeof fetch;
  const cams = await usgsRiversAdapter.fetchCatalog(f);
  assert.equal(cams.length, 4);
  assert.ok(cams.every((c) => c.sensors.length === 0));
});

test("yellowstone: nine nps.gov stills, each at its own spot on the map", () => {
  const cams = yellowstoneCameras();
  assert.equal(cams.length, 9);
  assert.equal(new Set(cams.map((c) => `${c.lat},${c.lon}`)).size, 9);
  assert.ok(cams.every((c) => /^https:\/\/www\.nps\.gov\/webcams-yell\/[a-z_]+\.jpg$/.test(c.still_url!) && c.lat > 44.4 && c.lat < 45.1 && c.lon < -109.9 && c.lon > -111.2));
});

test("both are registered and never snapped to a road", () => {
  for (const a of [usgsRiversAdapter, npsYellowstoneAdapter]) { assert.ok(CAMERA_ADAPTERS.includes(a)); assert.equal(a.roadSnap, false); }
});
