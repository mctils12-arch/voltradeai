import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseBuoycams, buoycamImageTime, buoySensors, ndbcBuoycamAdapter, makeNdbcBuoycamAdapter } from "./ndbc_buoycam";
import { parseLatestObs } from "../ndbcBuoys";
import { CAMERA_ADAPTERS } from "./index";

const fixture = JSON.parse(fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "ndbc_buoycam.fixture.json"), "utf8"));
// two real latest_obs.txt rows, 2026-12-16 08:10Z (MM = missing)
const OBS = parseLatestObs([
  "#STN       LAT      LON  YYYY MM DD hh mm WDIR WSPD   GST WVHT  DPD APD MWD   PRES  PTDY  ATMP  WTMP  DEWP  VIS   TIDE",
  "41004    32.502  -79.099 2026 12 16 08 10 280  13.0  16.0   MM  MM   MM  MM 1016.4    MM   9.5    MM   4.7   MM     MM",
  "41009    28.508  -80.185 2026 12 16 08 10 310  11.0  14.0   MM  MM   MM  MM 1018.7    MM  15.5    MM  12.0   MM     MM",
].join("\n"), "2026-12-16");

test("buoycam: real fixture, coordinates verbatim, no heading, still on NDBC's own host", () => {
  const cams = parseBuoycams(fixture, OBS);
  assert.equal(cams.length, 4);
  const c = cams[0];
  assert.equal(c.id, "ndbc_buoycam:41004");
  assert.equal(c.src_lat, 32.502);
  assert.equal(c.src_lon, -79.099);
  assert.equal(c.heading_deg, null);
  assert.equal(c.road, null);
  assert.equal(c.still_url, "https://www.ndbc.noaa.gov/images/buoycam/Z20A_2026_12_16_0810.jpg");
  assert.equal(c.record_at, "2026-12-16T08:10:00.000Z");
});

test("buoycam: a buoy NDBC blanks (no report in 16 h) is listed not-in-service with no still", () => {
  const c = parseBuoycams(fixture, OBS).find((x) => x.source_id === "41013")!;
  assert.equal(c.in_service, false);
  assert.equal(c.still_url, null);
});

test("buoycam: sensors attach by NDBC station id only; MM stays absent (never 0)", () => {
  const cams = parseBuoycams(fixture, OBS);
  const s = cams.find((x) => x.source_id === "41004")!.sensors;
  assert.deepEqual(s.map((x) => x.label), ["Air temperature", "Wind speed", "Wind from", "Pressure"]);
  assert.ok(s.every((x) => x.link === "source_station_id" && x.station_id === "41004"));
  assert.equal(s.find((x) => x.label === "Air temperature")!.value, 9.5);
  assert.equal(s[0].observed_at, "2026-12-16T08:10:00.000Z");
  // 41010 has no obs row in OBS -> no sensors, not a neighbour's
  assert.deepEqual(cams.find((x) => x.source_id === "41010")!.sensors, []);
  assert.deepEqual(buoySensors(undefined), []);
});

test("buoycam: file-name time parse, junk rows and foreign file names refused", () => {
  assert.equal(buoycamImageTime("X02A_2026_12_16_0810.jpg"), "2026-12-16T08:10:00.000Z");
  assert.equal(buoycamImageTime("nope.jpg"), null);
  const cams = parseBuoycams([{ id: "../x", lat: 1, lng: 1, img: "a.jpg" }, { id: "12345", lat: 0, lng: 0, img: "a.jpg" }, { id: "22222", lat: 10, lng: 10, img: "https://evil.test/a.jpg" }]);
  assert.equal(cams.length, 1);
  assert.equal(cams[0].still_url, null);
  assert.deepEqual(parseBuoycams(null), []);
});

test("buoycam: registered, never road-snapped, reads the buoys cache without an extra upstream call", async () => {
  assert.ok(CAMERA_ADAPTERS.includes(ndbcBuoycamAdapter));
  assert.equal(ndbcBuoycamAdapter.roadSnap, false);
  const urls: string[] = [];
  const f = (async (u: string) => { urls.push(String(u)); return new Response(JSON.stringify(fixture), { status: 200, headers: { "content-type": "application/json" } }); }) as unknown as typeof fetch;
  const cams = await makeNdbcBuoycamAdapter(() => OBS).fetchCatalog(f);
  assert.deepEqual(urls, ["https://www.ndbc.noaa.gov/buoycams.php"]);
  assert.equal(cams.find((c) => c.source_id === "41009")!.sensors.length, 4);
});
