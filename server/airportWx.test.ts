import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import zlib from "zlib";
import {
  parseMetarCsv, parseTafXml, parseStations, windFromRaw, ceilingOf, splitCsvLine, pushRing, trendPoint,
  refreshAirportWx, airportWxSnapshot, airportWxDetail, airportWxWind, resolveStationId, loadState, parseHistoryJson,
  altimeterRows, cloudBaseRows, backfillRing, _resetAirportWxForTests, METAR_CSV_URL, TAF_XML_URL, STATIONS_JSON_URL, RING_MAX, BACKFILL_PER_MIN,
  type TrendPoint,
} from "./airportWx";
import { metarFetcher } from "./procedures";

// Rows copied from the live metars.cache.csv.gz of 2026-12-16T08:51Z (header verbatim).
const HEADER = "raw_text,station_id,observation_time,latitude,longitude,temp_c,dewpoint_c,wind_dir_degrees,wind_speed_kt,wind_gust_kt,visibility_statute_mi,altim_in_hg,sea_level_pressure_mb,corrected,auto,auto_station,maintenance_indicator_on,no_signal,lightning_sensor_off,freezing_rain_sensor_off,present_weather_sensor_off,wx_string,sky_cover,cloud_base_ft_agl,sky_cover,cloud_base_ft_agl,sky_cover,cloud_base_ft_agl,sky_cover,cloud_base_ft_agl,flight_category,three_hr_pressure_tendency_mb,maxT_c,minT_c,maxT24hr_c,minT24hr_c,precip_in,pcp3hr_in,pcp6hr_in,pcp24hr_in,snow_in,vert_vis_ft,metar_type,elevation_m";
const ROWS = [
  `"METAR LWSK 160850Z VRB01KT CAVOK 00/M03 Q1036 NOSIG",LWSK,2026-12-16T08:50:00.000Z,41.9520,21.6270,0,-3,0,1,,6+,30.59,,,,,,TRUE,,,,,,,,,,,,,VFR,,,,,,,,,,,,METAR,232`,
  `"METAR KQFX 160850Z AUTO 6000 -RA OVC048 07/06 A3019 RMK A02 TSNO",KQFX,2026-12-16T08:50:00.000Z,-99.9900,-99.9900,7,6,,,,3.73,30.19,,,TRUE,TRUE,,,TRUE,,,-RA,OVC,4800,,,,,,,MVFR,,,,,,,,,,,,METAR,9999`,
  `"METAR KSFO 160756Z 00000KT 10SM CLR 10/07 A3013 RMK AO2 SLP204 T01000072 401440089 $",KSFO,2026-12-16T07:56:00.000Z,37.6196,-122.3656,10,7.2,0,0,,10+,30.13,1020.4,,,TRUE,TRUE,,,,,,,,,,,,,,VFR,,,,144,89,,,,,,,METAR,2`,
  `"SPECI CYQZ 160849Z AUTO 17002KT 3SM BR OVC003 M04/M05 A3003 RMK SLP202",CYQZ,2026-12-16T08:49:00.000Z,53.0270,-122.5060,-4,-5,170,2,,3,30.03,1020.2,,TRUE,,,,,,,BR,OVC,300,,,,,,,LIFR,,,,,,,,,,,,SPECI,548`,
  `"METAR KJFK 160751Z 06007KT 10SM FEW037 FEW055 OVC075 12/11 A2950 RMK RAE49 SLP991 P0000 T011701006 $",KJFK,2026-12-16T07:51:00.000Z,40.6392,-73.7639,11.7,10,60,7,,10+,29.50,999.1,,,,TRUE,,,,,,FEW,3700,FEW,5500,OVC,7500,,,VFR,,,,,,0.005,,,,,,METAR,3`,
  `"METAR NCPL 160800Z 11006KT //// ////// 26/22 Q1012",NCPL,2026-12-16T08:00:00.000Z,,,26,22,110,6,,,29.88,,,,,,,,,,,,,,,,,,,null,,,,,,,,,,,,METAR,null`,
  `"METAR KJDN 160848Z AUTO 30012G21KT M01/M03 A2991 RMK AO1 SLP147 60002 T10061028 51041",KJDN,2026-12-16T08:48:00.000Z,47.3259,-106.9488,-0.6,-2.8,300,12,21,,29.91,1014.7,,TRUE,TRUE,,,,,,,,,,,,,,,null,0.41,,,,,,0.02,,,,,METAR,802`,
];
const CSV = [HEADER, ...ROWS].join("\n") + "\n";

const TAF = `<?xml version="1.0" encoding="UTF-8"?><response><data num_results="1"><TAF><raw_text><![CDATA[TAF KORD 160520Z 1606/1712 25004KT P6SM SKC FM161500 21008KT P6SM BKN200 PROB30 1708/1712 1SM -SN BR VV010]]></raw_text><station_id>KORD</station_id><issue_time>2026-12-16T05:20:00.000Z</issue_time><valid_time_from>2026-12-16T06:00:00.000Z</valid_time_from><valid_time_to>2026-12-17T12:00:00.000Z</valid_time_to><forecast><fcst_time_from>2026-12-16T06:00:00.000Z</fcst_time_from><fcst_time_to>2026-12-16T15:00:00.000Z</fcst_time_to><wind_dir_degrees>250</wind_dir_degrees><wind_speed_kt>4</wind_speed_kt><visibility_statute_mi>6+</visibility_statute_mi><sky_condition sky_cover="SKC"/></forecast><forecast><fcst_time_from>2026-12-17T08:00:00.000Z</fcst_time_from><fcst_time_to>2026-12-17T12:00:00.000Z</fcst_time_to><change_indicator>PROB</change_indicator><probability>30</probability><wind_dir_degrees>VRB</wind_dir_degrees><wind_speed_kt>3</wind_speed_kt><visibility_statute_mi>1</visibility_statute_mi><wx_string>-SN BR</wx_string><vert_vis_ft>1000</vert_vis_ft></forecast></TAF></data></response>`;

test("splitCsvLine keeps a quoted raw_text whole", () => {
  assert.deepEqual(splitCsvLine(`"A, ""B""",x,,3`), [`A, "B"`, "x", "", "3"]);
});

test("wind comes from the report: VRB and calm are never given a direction", () => {
  assert.deepEqual(windFromRaw("METAR LWSK 160850Z VRB01KT CAVOK"), { kind: "vrb", dir: null });
  assert.deepEqual(windFromRaw("METAR KSFO 160756Z 00000KT 10SM"), { kind: "calm", dir: null });
  assert.deepEqual(windFromRaw("METAR KJDN 160848Z AUTO 30012G21KT M01/M03"), { kind: "dir", dir: 300 });
  assert.deepEqual(windFromRaw("METAR XXXX 160848Z AUTO M01/M03"), { kind: "missing", dir: null });
});

test("ceiling = lowest BKN/OVC/OVX base, else vertical visibility; FEW/SCT are not a ceiling", () => {
  assert.equal(ceilingOf([{ cover: "FEW", baseFt: 1000 }, { cover: "BKN", baseFt: 4000 }, { cover: "OVC", baseFt: 2500 }], null), 2500);
  assert.equal(ceilingOf([{ cover: "SCT", baseFt: 1000 }], null), null);
  assert.equal(ceilingOf([], 300), 300);
});

test("parseMetarCsv: decodes the live sample, drops hidden and position-less stations", () => {
  const m = parseMetarCsv(CSV);
  const ids = m.map((o) => o.id).sort();
  assert.deepEqual(ids, ["CYQZ", "KJDN", "KJFK", "KSFO", "LWSK"]); // KQFX at -99.99 and NCPL with no position dropped
  const by = Object.fromEntries(m.map((o) => [o.id, o]));
  assert.equal(by.LWSK.wind, "vrb"); assert.equal(by.LWSK.wdir, null); assert.equal(by.LWSK.wspd, 1);
  assert.equal(by.KSFO.wind, "calm"); assert.equal(by.KSFO.wdir, null); assert.equal(by.KSFO.wspd, 0);
  assert.equal(by.KSFO.visSm, 10); assert.equal(by.KSFO.visPlus, true);
  assert.equal(by.CYQZ.cat, "LIFR"); assert.equal(by.CYQZ.ceilingFt, 300); assert.equal(by.CYQZ.type, "SPECI"); assert.equal(by.CYQZ.wx, "BR");
  assert.equal(by.KJFK.ceilingFt, 7500); assert.equal(by.KJFK.sky.length, 3); assert.equal(by.KJFK.altimInHg, 29.5);
  assert.equal(by.KJDN.cat, null, "AWC published no category: not computed by us");
  assert.equal(by.KJDN.wgst, 21); assert.equal(by.KJDN.visSm, null, "missing visibility stays missing, never 0");
  assert.equal(by.CYQZ.lon, -122.506, "western longitudes beyond -99 are kept (regression: an early filter dropped ~1,100 stations)");
});

test("parseTafXml: periods, PROB, VRB, vertical visibility", () => {
  const t = parseTafXml(TAF).get("KORD")!;
  assert.ok(t.raw.startsWith("TAF KORD"));
  assert.equal(t.periods.length, 2);
  assert.equal(t.periods[0].wdir, 250); assert.equal(t.periods[0].visPlus, true); assert.equal(t.periods[0].sky[0].cover, "SKC");
  assert.equal(t.periods[1].change, "PROB"); assert.equal(t.periods[1].prob, 30); assert.equal(t.periods[1].wvrb, true);
  assert.equal(t.periods[1].wdir, null); assert.equal(t.periods[1].vertVisFt, 1000); assert.equal(t.periods[1].wx, "-SN BR");
});

test("parseStations keys by ICAO and keeps the FAA id", () => {
  const n = parseStations([{ id: "KORD", icaoId: "KORD", faaId: "ORD", iataId: "ORD", site: "Chicago/O'Hare Intl", state: "IL", country: "US" }, { id: "41001", icaoId: null, site: "Buoy" }]);
  assert.equal(n.get("KORD")?.faa, "ORD");
  assert.equal(n.get("41001")?.site, "Buoy");
});

test("pushRing: sorted, deduped by time, windowed and capped", () => {
  const now = Date.parse("2026-12-16T12:00:00Z");
  let r: TrendPoint[] = [];
  for (let h = 20; h >= 0; h--) r = pushRing(r, [now - h * 3600_000, 0, h, null, null, null, null, null], now);
  assert.equal(r.length, RING_MAX);
  assert.ok(r.every((p, i) => i === 0 || p[0] > r[i - 1][0]));
  assert.ok(now - r[0][0] <= 12 * 3600_000);
  r = pushRing(r, [now, 1, 99, null, null, null, null, null], now);
  assert.equal(r.filter((p) => p[0] === now).length, 1);
  assert.equal(r[r.length - 1][2], 99);
});

function fakeFetch(bodies: Record<string, Buffer | string | null>, calls: string[] = []) {
  return async (url: string) => {
    calls.push(url);
    const b = bodies[url];
    if (b == null) return { ok: false, status: 503, headers: { get: () => null }, arrayBuffer: async () => new ArrayBuffer(0) };
    const buf = typeof b === "string" ? Buffer.from(b) : b;
    return {
      ok: true, status: 200, headers: { get: (n: string) => (n === "last-modified" ? "Wed, 16 Dec 2026 08:50:10 GMT" : null) },
      arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer,
      json: async () => JSON.parse(buf.toString()),
    };
  };
}

test("refresh: one bulk poll fills snapshot, detail, TAF, names, wind lookup; state survives a restart", async () => {
  _resetAirportWxForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "awx-"));
  const now = Date.parse("2026-12-16T09:00:00Z");
  const calls: string[] = [];
  const f = fakeFetch({
    [METAR_CSV_URL]: zlib.gzipSync(CSV),
    [TAF_XML_URL]: zlib.gzipSync(TAF.replace(/KORD/g, "KJFK")),
    [STATIONS_JSON_URL]: zlib.gzipSync(JSON.stringify([{ id: "KJFK", icaoId: "KJFK", faaId: "JFK", site: "New York/JF Kennedy Intl", state: "NY", country: "US" }])),
  }, calls);
  await refreshAirportWx(f, now, dir);
  assert.deepEqual(calls.sort(), [METAR_CSV_URL, STATIONS_JSON_URL, TAF_XML_URL].sort(), "bulk files only, no per-station call");
  const s = airportWxSnapshot()!;
  assert.equal(s.rows.length, 5);
  assert.equal(s.counts.LIFR, 1); assert.equal(s.counts.none, 1);
  assert.equal(s.fileTime, "Wed, 16 Dec 2026 08:50:10 GMT");
  assert.equal(resolveStationId("JFK"), "KJFK", "a 3-letter FAA code resolves to its ICAO");
  const d = airportWxDetail("KJFK")!;
  assert.equal(d.name?.site, "New York/JF Kennedy Intl");
  assert.equal(d.taf?.periods.length, 2);
  assert.equal(d.trend.length, 1);
  assert.deepEqual(airportWxWind("KJFK", now), { dirDeg: 60, speedKt: 7, gustKt: null, obsTime: "2026-12-16T07:51:00.000Z", raw: d.obs!.raw });
  assert.equal(airportWxWind("KJFK", now + 3 * 3600_000), null, "an old report is not served as current wind");
  // a failed later poll keeps the last-known snapshot (Law V) — and a cold restart reloads it from disk
  await refreshAirportWx(fakeFetch({}), now + 300_000, dir);
  assert.equal(airportWxSnapshot()!.rows.length, 5);
  assert.match(String(airportWxSnapshot()!.error), /HTTP 503/);
  _resetAirportWxForTests();
  assert.equal(loadState(dir), true);
  assert.equal(airportWxSnapshot()!.rows.length, 5);
  assert.equal(airportWxDetail("KJFK")!.trend.length, 1);
});

test("history backfill: only for a cold ring, rate-capped server-wide", async () => {
  _resetAirportWxForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "awx-"));
  const now = Date.parse("2026-12-16T09:00:00Z");
  await refreshAirportWx(fakeFetch({ [METAR_CSV_URL]: zlib.gzipSync(CSV) }), now, dir);
  const hist = JSON.stringify([
    { obsTime: now / 1000 - 3600, temp: 11, visib: "10+", wspd: 6, altim: 999.1, fltCat: "VFR", clouds: [{ cover: "OVC", base: 8000 }] },
    { obsTime: now / 1000 - 7200, temp: 10.5, visib: 5, wspd: 4, altim: 1000, fltCat: "MVFR", clouds: [{ cover: "BKN", base: 2500 }] },
  ]);
  const calls: string[] = [];
  const f = fakeFetch({ "https://aviationweather.gov/api/data/metar?ids=KJFK&format=json&hours=6": hist }, calls);
  await backfillRing("KJFK", f, now);
  const tr = airportWxDetail("KJFK")!.trend;
  assert.equal(tr.length, 3);
  assert.equal(tr[0][4], 2500); assert.equal(tr[0][1], 1, "MVFR code");
  await backfillRing("KJFK", f, now);
  assert.equal(calls.length, 1, "a filled ring never calls again");
  for (let i = 0; i < BACKFILL_PER_MIN + 5; i++) await backfillRing(`ZZ${String(i).padStart(2, "0")}`, f, now);
  assert.ok(calls.length <= BACKFILL_PER_MIN, `per-minute cap held (${calls.length})`);
  assert.equal(parseHistoryJson("nope").length, 0);
});

test("procedures metarFetcher reads the bulk poll first and skips the per-airport call", async () => {
  const calls: string[] = [];
  const fetchImpl = (async (u: string) => { calls.push(u); return { ok: true, json: async () => [{ wspd: 9, wdir: 180, obsTime: 1797411060, rawOb: "X" }] }; }) as unknown as typeof fetch;
  const bulkWind = { dirDeg: 60, speedKt: 7, gustKt: null, obsTime: "t", raw: "r" };
  const viaBulk = metarFetcher(fetchImpl, () => 0, () => bulkWind);
  assert.deepEqual(await viaBulk("KJFK"), bulkWind);
  assert.equal(calls.length, 0);
  const fallback = metarFetcher(fetchImpl, () => 0, () => null);
  assert.equal((await fallback("KJFK"))?.speedKt, 9);
  assert.equal(calls.length, 1, "falls back to the single-station request when the poll has no fresh report");
  assert.equal(trendPoint(parseMetarCsv(CSV)[0])[1], 0);
});

test("altimeterRows: what each airport reports, without old reports, typing errors and stations with no pressure", () => {
  const now = 1_798_489_200_000, o = (lat: number, lon: number, hPa: number | null, ageH = 0.5) => ({ lat, lon, altimInHg: hPa == null ? null : hPa / 33.8639, t: now - ageH * 3600_000 }) as unknown as Parameters<typeof altimeterRows>[0] extends Iterable<infer M> ? M : never;
  const rows = altimeterRows([o(40.64, -73.76, 995.7), o(40.78, -73.87, 996), o(40.69, -74.17, 996.4), o(40.85, -74.06, 996.2), o(41.07, -73.71, 1096 - 61), // the last is 39 hPa off all its neighbors
    o(35.22, -80.95, 1012.3), o(39.85, -104.66, null), o(25.79, -80.32, 1015.7, 5), o(-33.9, 151.2, 820)], now);
  assert.deepEqual(rows, [4064, -7376, 9957, 4078, -7387, 9960, 4069, -7417, 9964, 4085, -7406, 9962, 3522, -8095, 10123]);
});

test("cloudBaseRows: the lowest layer that covers a real part of the sky, never an old report or a station with no place", () => {
  const now = Date.parse("2026-12-16T09:05:00.000Z"), rows = cloudBaseRows(parseMetarCsv(CSV).values(), now), of = (id: string) => rows.find((r) => r[0] === id);
  assert.deepEqual(of("CYQZ"), ["CYQZ", 53.027, -122.506, 300, "OVC", 548, Date.parse("2026-12-16T08:49:00.000Z")]);
  assert.equal(of("KJFK")?.[3], 7500, "a few clouds at 3,700 ft are not the base of the overcast");
  assert.equal(of("KQFX"), undefined, "-99.99 and 9999 m stand for an unknown place");
  assert.equal(of("NCPL"), undefined);
  assert.equal(of("KJDN"), undefined, "said nothing about the sky");
  assert.deepEqual(cloudBaseRows(parseMetarCsv(CSV).values(), now + 3 * 3600_000), []);
});
test("cloudBaseRows: only a few clouds, or a sky hidden by fog, still give a height", () => {
  const now = 1_798_489_200_000, o = (id: string, sky: unknown[], vertVisFt: number | null = null) => ({ id, lat: 40, lon: -75, elevM: 10, t: now - 60_000, sky, vertVisFt }) as unknown as Parameters<typeof cloudBaseRows>[0] extends Iterable<infer M> ? M : never;
  const rows = cloudBaseRows([o("A", [{ cover: "FEW", baseFt: 2500 }, { cover: "FEW", baseFt: 1200 }]), o("B", [], 200), o("C", [{ cover: "BKN", baseFt: 9000 }, { cover: "SCT", baseFt: 3000 }]), o("D", [{ cover: "CLR", baseFt: null }])], now);
  assert.deepEqual(rows.map((r) => [r[0], r[3], r[4]]), [["A", 1200, "FEW"], ["B", 200, "OVX"], ["C", 3000, "SCT"], ["D", null, "CLR"]], "a clear sky is a report with no height");
});
