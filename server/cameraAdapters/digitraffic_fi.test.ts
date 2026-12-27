import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseDtStations, parseDtDetail, parseDtWeather, DtDetailFiller, digitrafficFiAdapter, DT_STATIONS_URL } from "./digitraffic_fi";
import { CAMERA_ADAPTERS } from "./index";

const fx = JSON.parse(fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "digitraffic_fi.fixture.json"), "utf8"));

test("digitraffic: list alone -> one camera per preset, verbatim coordinates, no heading, no sensors (no detail yet)", () => {
  const cams = parseDtStations(fx.list);
  const inkoo = cams.filter((c) => c.source_id.startsWith("C01503"));
  assert.deepEqual(inkoo.map((c) => c.source_id), ["C0150301", "C0150302", "C0150309"]);
  assert.equal(inkoo[0].id, "digitraffic_fi:C0150301");
  assert.equal(inkoo[0].src_lat, 60.05374);
  assert.equal(inkoo[0].src_lon, 23.99616);
  assert.equal(inkoo[0].name, "kt51 Inkoo · view 01");
  assert.equal(inkoo[0].still_url, "https://weathercam.digitraffic.fi/C0150301.jpg");
  for (const c of cams) { assert.equal(c.heading_deg, null); assert.deepEqual(c.sensors, []); }
});

test("digitraffic: with the station detail and weather data -> names, road, and the source-linked weather station's readings", () => {
  const d = parseDtDetail(fx.detail_C01503, 0)!;
  assert.equal(d.nearestWeatherStationId, 1013);
  const weather = parseDtWeather(fx.weather);
  const cams = parseDtStations(fx.list, new Map([[d.id, d]]), weather);
  const c = cams.find((x) => x.source_id === "C0150301")!;
  assert.equal(c.name, "Road 51 Inkoo · Inkooseen");
  assert.deepEqual(c.road, { ref: "Road 51", travel_direction: null, locality: "Inkoo" });
  assert.equal(c.heading_deg, null, "INCREASING_DIRECTION is road-relative, not a compass heading");
  assert.equal(c.still_update_s, 600);
  const labels = c.sensors.map((x) => x.label);
  assert.deepEqual(labels, ["Air temperature", "Road surface temperature", "Wind speed (average)", "Wind from", "Visibility", "Relative humidity", "Road surface"]);
  assert.ok(c.sensors.every((x) => x.station_id === "1013" && x.link === "source_station_id"));
  assert.equal(c.sensors.find((x) => x.label === "Road surface")!.value, "Wet and salty");
  // the other station has no detail -> no sensors, never a neighbour's
  assert.ok(cams.filter((x) => !x.source_id.startsWith("C01503")).every((x) => x.sensors.length === 0));
});

test("digitraffic: a foreign image host in a detail is ignored; junk refused", () => {
  const d = parseDtDetail(fx.detail_C01503, 0)!;
  d.presets[0].imageUrl = "https://evil.test/x.jpg";
  const c = parseDtStations(fx.list, new Map([[d.id, d]])).find((x) => x.source_id === "C0150301")!;
  assert.equal(c.still_url, "https://weathercam.digitraffic.fi/C0150301.jpg");
  assert.deepEqual(parseDtStations(null), []);
  assert.equal(parseDtDetail({}), null);
  assert.equal(parseDtWeather(null).size, 0);
});

test("digitraffic: the detail filler fetches one station per tick and skips fresh ones", async () => {
  const urls: string[] = [];
  const f = (async (u: string) => { urls.push(String(u)); return new Response(JSON.stringify(fx.detail_C01503), { status: 200 }); }) as unknown as typeof fetch;
  const fl = new DtDetailFiller(() => f, 1_000_000, () => 0);
  fl.want(["C01503", "C01698"]);
  assert.equal(fl.pending(), 2);
  await fl.tick();
  assert.deepEqual(urls, [`${DT_STATIONS_URL}/C01503`]);
  assert.ok(fl.details.has("C01503"));
  fl.want(["C01503"]);
  assert.equal(fl.pending(), 1, "fresh detail not re-queued");
  await fl.tick();
  assert.equal(fl.pending(), 0);
});

test("digitraffic: registered, CC BY credit", () => {
  assert.ok(CAMERA_ADAPTERS.includes(digitrafficFiAdapter));
  assert.match(digitrafficFiAdapter.credit, /Fintraffic \/ digitraffic\.fi, CC BY 4\.0/);
  assert.ok(digitrafficFiAdapter.stillRatePerSec <= 1);
});
