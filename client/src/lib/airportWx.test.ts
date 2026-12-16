import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  barbFeathers, barbIconFor, barbIconName, BARB_SPEEDS, BARB_ICON_CALM, BARB_ICON_VRB, BARB_ICON_NOWIND,
  airportWxFeatures, airportWxLayerDef, upsertAirportWxLayer, removeAirportWxLayer, airportWxCard, airportWxStatusNote,
  windWords, visWords, ceilingWords, altimWords, tafLines, trendSeries, trendCats, sparkPath, stationTitle,
  FLIGHT_CAT_COLOR, AIRPORT_WX_LAYER_ID, AIRPORT_WX_SOURCE_ID, AIRPORT_WX_MAX_FEATURES,
  type AirportWxDetail, type MetarObs,
} from "./airportWx.ts";

const here = path.dirname(fileURLToPath(import.meta.url));

test("flight-category colours are the FAA convention", () => {
  assert.equal(FLIGHT_CAT_COLOR.VFR, "#22c55e");  // green
  assert.equal(FLIGHT_CAT_COLOR.MVFR, "#3b82f6"); // blue
  assert.equal(FLIGHT_CAT_COLOR.IFR, "#ef4444");  // red
  assert.equal(FLIGHT_CAT_COLOR.LIFR, "#d946ef"); // magenta
});

test("barb feathers: nearest 5 kt, pennant 50 / barb 10 / half 5", () => {
  assert.deepEqual(barbFeathers(2), { pennants: 0, barbs: 0, halves: 0, bucket: 0 });
  assert.deepEqual(barbFeathers(7), { pennants: 0, barbs: 0, halves: 1, bucket: 5 });
  assert.deepEqual(barbFeathers(13), { pennants: 0, barbs: 1, halves: 1, bucket: 15 });
  assert.deepEqual(barbFeathers(64), { pennants: 1, barbs: 1, halves: 1, bucket: 65 });
  assert.equal(barbFeathers(140).bucket, 95, "capped at the top bucket");
});

test("barb icon: calm / variable / missing are never given a direction icon", () => {
  assert.equal(barbIconFor("calm", 0), BARB_ICON_CALM);
  assert.equal(barbIconFor("vrb", 3), BARB_ICON_VRB);
  assert.equal(barbIconFor("missing", null), BARB_ICON_NOWIND);
  assert.equal(barbIconFor("dir", 22), barbIconName(20));
});

test("every barb icon the layer can ask for is drawn in the shared icon registry (map and legend parity)", () => {
  const src = fs.readFileSync(path.join(here, "mapIcons.ts"), "utf8");
  assert.ok(/for \(let kt = 0; kt <= 95; kt \+= 5\) shapes\[`vt-wxbarb-\$\{kt\}`\]/.test(src), "bucket loop must cover BARB_SPEEDS");
  assert.equal(BARB_SPEEDS[0], 0); assert.equal(BARB_SPEEDS[BARB_SPEEDS.length - 1], 95); assert.equal(BARB_SPEEDS.length, 20);
  for (const n of [BARB_ICON_CALM, BARB_ICON_VRB, BARB_ICON_NOWIND]) assert.ok(src.includes(`shapes["${n}"]`), n);
});

const PAYLOAD = {
  time: Date.parse("2026-12-16T09:00:00Z"), count: 4, counts: { VFR: 1, MVFR: 0, IFR: 1, LIFR: 1, none: 1 },
  fields: ["id", "lat", "lon", "cat", "wdir", "wspd", "wgst", "wind", "t"],
  rows: [
    ["KJFK", 40.6392, -73.7639, "VFR", 60, 7, null, "dir", 1],
    ["CYQZ", 53.027, -122.506, "LIFR", 170, 2, null, "dir", 1],
    ["LWSK", 41.952, 21.627, "IFR", null, 1, null, "vrb", 1],
    ["KJDN", 47.3259, -106.9488, null, 300, 12, 21, "dir", 1],
    ["BAD", 95, 0, "VFR", 0, 0, null, "calm", 1],
  ],
};

test("features: rotation only from a reported direction, worse categories sort first, bad positions dropped", () => {
  const fc = airportWxFeatures(PAYLOAD);
  assert.equal(fc.features.length, 4);
  const by = Object.fromEntries(fc.features.map((f) => [f.properties.id, f.properties]));
  assert.equal(by.KJFK.r, 60); assert.equal(by.KJFK.b, "vt-wxbarb-5"); assert.equal(by.KJFK.c, "VFR");
  assert.equal(by.LWSK.r, 0); assert.equal(by.LWSK.b, BARB_ICON_VRB);
  assert.equal(by.KJDN.c, "none");
  assert.ok((by.CYQZ.k as number) < (by.LWSK.k as number) && (by.LWSK.k as number) < (by.KJFK.k as number));
  const many = { ...PAYLOAD, rows: Array.from({ length: AIRPORT_WX_MAX_FEATURES + 50 }, () => PAYLOAD.rows[0]) };
  assert.equal(airportWxFeatures(many).features.length, AIRPORT_WX_MAX_FEATURES, "Law IV cap");
});

test("layer def: rotates on the map plane, colour by category", () => {
  const def = airportWxLayerDef() as { layout: Record<string, unknown>; paint: Record<string, unknown> };
  assert.equal(def.layout["icon-rotation-alignment"], "map");
  assert.deepEqual(def.layout["icon-rotate"], ["get", "r"]);
  assert.ok(JSON.stringify(def.paint["icon-color"]).includes("#d946ef"));
});

test("upsert swaps data in place; teardown removes layer then source", () => {
  const added: string[] = [], removed: string[] = [];
  let data: unknown = null;
  const srcs = new Map<string, unknown>(), lays = new Set<string>();
  const map = {
    getSource: (id: string) => srcs.get(id), addSource: (id: string, s: unknown) => { srcs.set(id, { setData: (x: unknown) => { data = x; }, s }); added.push(id); },
    removeSource: (id: string) => { srcs.delete(id); removed.push(id); },
    getLayer: (id: string) => (lays.has(id) ? {} : undefined), addLayer: (d: unknown) => { lays.add((d as { id: string }).id); added.push((d as { id: string }).id); },
    removeLayer: (id: string) => { lays.delete(id); removed.push(id); },
  };
  assert.equal(upsertAirportWxLayer(map, PAYLOAD), 4);
  upsertAirportWxLayer(map, PAYLOAD);
  assert.deepEqual(added, [AIRPORT_WX_SOURCE_ID, AIRPORT_WX_LAYER_ID], "second poll re-uses source and layer");
  assert.ok(data, "second poll goes through setData");
  assert.equal(removeAirportWxLayer(map), true);
  assert.deepEqual(removed, [AIRPORT_WX_LAYER_ID, AIRPORT_WX_SOURCE_ID]);
  assert.equal(removeAirportWxLayer(null), false);
});

test("status note states counts and the poll's age; a failed poll is said", () => {
  const n = airportWxStatusNote({ ...PAYLOAD, error: "HTTP 503" }, PAYLOAD.time + 4 * 60_000);
  assert.match(n, /4 reporting stations/); assert.match(n, /1 LIFR/); assert.match(n, /polled 4 min ago/); assert.match(n, /last poll failed/);
});

const OBS: MetarObs = {
  id: "CYQZ", lat: 53.027, lon: -122.506, raw: "SPECI CYQZ 160849Z AUTO 17002KT 3SM BR OVC003 M04/M05 A3003 RMK SLP202",
  t: Date.parse("2026-12-16T08:49:00Z"), type: "SPECI", cat: "LIFR", tempC: -4, dewC: -5, wdir: 170, wspd: 2, wgst: null, wind: "dir",
  visSm: 3, visPlus: false, altimInHg: 30.03, slpHpa: 1020.2, wx: "BR", sky: [{ cover: "OVC", baseFt: 300 }], vertVisFt: null, ceilingFt: 300, elevM: 548,
};

test("decoders: wind words honest for calm/VRB/missing; units through units.ts", () => {
  assert.equal(windWords({ wind: "calm", wdir: null, wspd: 0, wgst: null }), "Calm");
  assert.equal(windWords({ wind: "vrb", wdir: null, wspd: 3, wgst: null }), "Variable at 3 kt");
  assert.equal(windWords({ wind: "dir", wdir: 60, wspd: 7, wgst: 15 }), "From 060° at 7 gusting 15 kt");
  assert.equal(windWords({ wind: "missing", wdir: null, wspd: null, wgst: null }), "not published");
  assert.equal(visWords(10, true, "imperial"), "at least 10 mi");
  assert.equal(visWords(3, false, "metric"), "4.8 km");
  assert.equal(visWords(null, false, "metric"), "not published");
  assert.equal(ceilingWords(300, "imperial"), "300 ft above ground");
  assert.equal(ceilingWords(300, "metric"), "91 m above ground");
  assert.match(ceilingWords(null), /No ceiling/);
  assert.equal(altimWords(29.92), "29.92 inHg (1013 hPa)");
});

test("card: buoy-card structure — title, observation age, chips, raw METAR + TAF, source link", () => {
  const d: AirportWxDetail = {
    id: "CYQZ", name: { site: "Quesnel", state: "BC", country: "CA", faa: null, iata: "YQZ" }, obs: OBS,
    taf: { id: "CYQZ", raw: "TAF CYQZ 160840Z 1609/1621 VRB03KT 1SM BR OVC003", issued: Date.parse("2026-12-16T08:40:00Z"), validFrom: null, validTo: null,
      periods: [{ from: Date.parse("2026-12-16T09:00:00Z"), to: Date.parse("2026-12-16T21:00:00Z"), change: null, prob: null, wdir: null, wvrb: true, wspd: 3, wgst: null, visSm: 1, visPlus: false, wx: "BR", sky: [{ cover: "OVC", baseFt: 300 }], vertVisFt: null }] },
    trend: [], at: 0, fileTime: null, tafAt: null, error: null,
  };
  const c = airportWxCard(d, Date.parse("2026-12-16T09:00:00Z"), "imperial");
  assert.equal(c.title, "Quesnel, BC, CA (CYQZ)");
  assert.match(c.subtitle, /LIFR · observed 11 min ago/);
  assert.deepEqual(c.stats.map((s) => s.label), ["Category", "Wind kt", "Temp", "Ceiling"]);
  assert.equal(c.stats[1].value, "170° 2");
  assert.equal(c.stats[3].value, "300 ft");
  assert.ok(c.body.includes(OBS.raw) && c.body.includes("TAF CYQZ"));
  assert.match(c.body, /Not for flight planning/);
  assert.ok(c.facts.some((f) => f.label === "Altimeter" && f.value === "30.03 inHg (1017 hPa)"));
  assert.ok(c.facts.some((f) => f.label === "Observed" && /special report/.test(f.value)));
  assert.match(c.links[0].href, /aviationweather\.gov\/data\/metar\/\?id=CYQZ/);
  const lines = tafLines(d.taf, Date.parse("2026-12-16T09:00:00Z"), "metric");
  assert.equal(lines.length, 1); assert.match(lines[0], /^Initially .*wind variable 3 kt, visibility 1\.6 km, BR, overcast at 91 m/);
  assert.equal(stationTitle({ id: "XXXX", name: null }), "XXXX");
  const noObs = airportWxCard({ ...d, obs: null }, 0, "imperial");
  assert.match(noObs.facts[0].value, /No current METAR/);
});

test("trend: series in display units, categories per point, sparkline scaled into the box", () => {
  const t0 = Date.parse("2026-12-16T06:00:00Z");
  const tr: Array<[number, number, number | null, number | null, number | null, number | null, number | null, number | null]> = [
    [t0, 0, 0, 10, null, 5, null, 30],
    [t0 + 3600_000, 2, -2, 2, 800, 9, 15, 30],
    [t0 + 7200_000, -1, -4, 1, 300, null, null, 30],
  ];
  const s = trendSeries(tr, "imperial");
  assert.deepEqual(s.map((x) => x.key), ["temp", "vis", "ceil", "wind"]);
  assert.deepEqual(s[0].pts.map((p) => p[1]), [32, 28.4, 24.8]);
  assert.equal(s[2].pts.length, 2, "points without a ceiling are skipped, not drawn as 0");
  assert.deepEqual(trendCats(tr).map((x) => x.cat), ["VFR", "IFR", null]);
  const p = sparkPath([[t0, 1], [t0 + 10, 3]], 100, 20, t0, t0 + 10);
  assert.equal(p, "0.0,19.0 100.0,1.0");
  assert.equal(sparkPath([[t0, 5]], 100, 20, t0, t0), "0.0,10.0");
});
