// nhcStorms — parser on a REAL archived NHC advisory (Hurricane Milton, AL142024
// advisory 18, 1100 AM EDT Wed Oct 09 2024; fixture built by
// scripts/nhc_fixture_build.py from nhc.noaa.gov/gis archives), the empty
// off-season state, and the poll's failure path.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  parseStorm, payloadFromFixture, parseAdvDate, parseDtg, saffirSimpson, glyphOf, decimate,
  indexServiceLayers, fetchStorms, refreshStorms, latestStorms, _setStormsCache, CURRENT_STORMS_URL, NHC_ARCGIS,
} from "./nhcStorms";

type TF = { properties: Record<string, unknown>; geometry: { type: string; coordinates: unknown } };
const feats = (p: { features: { features: unknown[] } }) => p.features.features as TF[];
const FX = JSON.parse(readFileSync(new URL("./__fixtures__/nhc_al142024_adv018.json", import.meta.url), "utf8"));

test("Milton advisory 18: the card numbers are NHC's own", () => {
  const p = payloadFromFixture(FX, "2026-12-16T09:00:00.000Z");
  assert.equal(p.storms.length, 1);
  const s = p.storms[0];
  assert.equal(s.id, "al142024");
  assert.equal(s.name, "Milton");
  assert.equal(s.classification, "MH");
  assert.equal(s.classLabel, "Major hurricane");
  assert.equal(s.glyph, "hurricane");
  assert.equal(s.category, 4);              // SSNUM as published
  assert.equal(s.maxWindKt, 125);
  assert.equal(s.gustKt, 150);
  assert.equal(s.pressureMb, 931);
  assert.equal(s.movementDirDeg, 35);
  assert.equal(s.movementSpeedKt, 15);
  assert.equal(s.advisoryNum, "18");
  assert.equal(s.advisoryText, "1100 AM EDT Wed Oct 09 2024");
  assert.equal(s.advisoryIso, "2024-10-09T15:00:00.000Z");
  assert.deepEqual([s.lon, s.lat], [-84.3, 25.8]);
  assert.equal(s.basin, "AL");
  assert.equal(p.fixture, "al142024_adv018");
});

test("wind field stays BY QUADRANT as published (never one radius)", () => {
  const s = payloadFromFixture(FX, "x").storms[0];
  assert.deepEqual(s.windRadiiNm.map((w) => w.kt), [34, 50, 64]);
  const r34 = s.windRadiiNm[0];
  assert.deepEqual([r34.ne, r34.se, r34.sw, r34.nw], [140, 120, 130, 150]);
  const wind = feats(payloadFromFixture(FX, "x")).filter((f) => f.properties.part === "wind");
  assert.equal(wind.length, 3);
  // the polygon is NHC's own quadrant shape: its NW extent (150 nm) exceeds its SE extent (120 nm)
  const ring34 = (wind.find((f) => f.properties.kt === 34)!.geometry.coordinates as number[][][])[0];
  const [cx, cy] = [-84.3, 25.8];
  const far = (pick: (x: number, y: number) => boolean) =>
    Math.max(...ring34.filter(([x, y]: number[]) => pick(x - cx, y - cy)).map(([x, y]: number[]) => Math.hypot((x - cx) * Math.cos(cy * Math.PI / 180), y - cy)));
  assert.ok(far((dx, dy) => dx < 0 && dy > 0) > far((dx, dy) => dx > 0 && dy < 0), "NW radius > SE radius");
});

test("every part draws: cone, forecast track, past track, current + forecast + past points", () => {
  const f = feats(payloadFromFixture(FX, "x"));
  const by = (part: string) => f.filter((x) => x.properties.part === part);
  assert.equal(by("cone").length, 1);
  assert.equal(by("cone")[0].geometry.type, "Polygon");
  assert.ok((by("cone")[0].geometry.coordinates as number[][][])[0].length <= 361, "cone decimated for display");
  assert.equal(by("track").length, 1);
  assert.equal(by("past").length, 1);
  const pts = by("point");
  assert.equal(pts.filter((x) => x.properties.when === "current").length, 1);
  assert.equal(pts.filter((x) => x.properties.when === "forecast").length, 8);
  assert.equal(pts.filter((x) => x.properties.when === "past").length, 21);
  const t12 = pts.find((x) => x.properties.tau === 12)!;
  assert.equal(t12.properties.mb, null, "9999 (not forecast) is not a pressure");
  assert.equal(t12.properties.kt, 110);
  // forecast decays: tau 120 is a subtropical depression, drawn with the depression glyph
  assert.equal(pts.find((x) => x.properties.tau === 120)!.properties.glyph, "depression");
  for (const x of f) assert.equal(x.properties.storm, "al142024");
});

test("advisory times and codes", () => {
  assert.equal(parseAdvDate("500 PM CDT Mon Aug 26 2024"), "2024-08-26T22:00:00.000Z");
  assert.equal(parseAdvDate("1200 PM HST Tue Jul 01 2025"), "2025-07-01T22:00:00.000Z");
  assert.equal(parseAdvDate("1200 AM EDT Tue Jul 01 2025"), "2025-07-01T04:00:00.000Z");
  assert.equal(parseAdvDate("500 PM XYZ Mon Aug 26 2024"), null);
  assert.equal(parseDtg("2024100912"), "2024-10-09T12:00:00.000Z");
  assert.equal(parseDtg("garbage"), null);
  assert.deepEqual([63, 64, 83, 96, 113, 137].map(saffirSimpson), [0, 1, 2, 3, 4, 5]);
  assert.equal(saffirSimpson(null), null);
  assert.deepEqual(["HU", "MH", "TS", "STS", "TD", "SD", "PTC", "PT", ""].map(glyphOf),
    ["hurricane", "hurricane", "storm", "storm", "depression", "depression", "other", "other", "other"]);
  assert.deepEqual(decimate([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], 2), [[0, 0], [3, 3], [4, 4]]);
});

test("a storm with no GIS parts still yields its CurrentStorms numbers (nothing invented)", () => {
  const meta = { id: "ep092025", binNumber: "EP1", name: "Ivo", classification: "TS", intensity: "45", pressure: "998",
    latitudeNumeric: 17.1, longitudeNumeric: -106.2, publicAdvisory: { advNum: "005", issuance: "2025-08-08T15:00:00.000Z", url: "https://www.nhc.noaa.gov/text/MIATCPEP1.shtml" } };
  const r = parseStorm({}, meta, null)!;
  assert.equal(r.storm.name, "Ivo");
  assert.equal(r.storm.glyph, "storm");
  assert.equal(r.storm.category, 0);
  assert.equal(r.storm.maxWindKt, 45);
  assert.equal(r.storm.pressureMb, 998);
  assert.equal(r.storm.movementSpeedKt, null, "no forecast points → movement not published here, not guessed");
  assert.equal(r.storm.advisoryIso, "2025-08-08T15:00:00.000Z");
  assert.equal(r.storm.basin, "EP");
  assert.deepEqual(r.features, []);
});

function fakeFetch(routes: Record<string, any>, calls: string[] = []) {
  return async (url: string) => {
    calls.push(url);
    const key = Object.keys(routes).find((k) => url.startsWith(k));
    if (!key) return { ok: false, status: 404, json: async () => ({}) };
    const v = routes[key];
    if (v instanceof Error) throw v;
    return { ok: true, status: 200, json: async () => v };
  };
}

test("off-season: an empty activeStorms list makes ZERO GIS calls and says so", async () => {
  const calls: string[] = [];
  const p = await fetchStorms(fakeFetch({ [CURRENT_STORMS_URL]: { activeStorms: [] } }, calls) as any);
  assert.deepEqual(calls, [CURRENT_STORMS_URL]);
  assert.equal(p.storms.length, 0);
  assert.equal(p.ok, true);
  assert.ok(p.checked_at && Date.parse(p.checked_at) > 0);
  assert.equal(p.features.features.length, 0);
});

test("live: an active storm's bin is resolved from the service's own layer list, then each part queried", async () => {
  _setStormsCache(null);
  const calls: string[] = [];
  const svc = { layers: [
    { id: 6, name: "AT1 Forecast Points" }, { id: 7, name: "AT1 Forecast Track" }, { id: 8, name: "AT1 Forecast Cone" },
    { id: 11, name: "AT1 Past Points" }, { id: 12, name: "AT1 Past Track" }, { id: 17, name: "AT1 Advisory Wind Field" },
  ] };
  assert.equal(indexServiceLayers(svc).get("AT1 Forecast Cone"), 8);
  const L = FX.layers;
  const routes: Record<string, any> = {
    [CURRENT_STORMS_URL]: { activeStorms: [{ id: "al142024", binNumber: "AT1", name: "Milton", classification: "HU", intensity: "125", pressure: "931" }] },
    [`${NHC_ARCGIS}?f=json`]: svc,
    [`${NHC_ARCGIS}/6/`]: L.forecastPoints, [`${NHC_ARCGIS}/7/`]: L.forecastTrack, [`${NHC_ARCGIS}/8/`]: L.forecastCone,
    [`${NHC_ARCGIS}/11/`]: L.pastPoints, [`${NHC_ARCGIS}/12/`]: L.pastTrack, [`${NHC_ARCGIS}/17/`]: new Error("boom"),
  };
  const p = await fetchStorms(fakeFetch(routes, calls) as any);
  assert.equal(calls.length, 2 + 6);
  assert.ok(calls.every((u) => !u.includes("/query") || u.includes("f=geojson")));
  assert.equal(p.storms[0].classification, "HU", "CurrentStorms classification wins over the point's");
  assert.equal(p.storms[0].bin, "AT1");
  assert.deepEqual(p.storms[0].windRadiiNm, [], "a failed wind-field query is an absent wind field, not a guessed one");
  assert.ok(feats(p).some((f) => f.properties.part === "cone"));
});

test("a failed poll keeps the last good payload and flags it", async () => {
  _setStormsCache(null);
  await refreshStorms(fakeFetch({ [CURRENT_STORMS_URL]: { activeStorms: [] } }) as any);
  const good = latestStorms()!;
  assert.equal(good.ok, true);
  await refreshStorms(fakeFetch({ [CURRENT_STORMS_URL]: new Error("network down") }) as any);
  const after = latestStorms()!;
  assert.equal(after.ok, false);
  assert.match(after.error || "", /network down/);
  assert.equal(after.checked_at, good.checked_at, "the age shown stays the age of the data we have");
  _setStormsCache(null);
  await refreshStorms(fakeFetch({}) as any);
  assert.equal(latestStorms()!.ok, false);
  assert.equal(latestStorms()!.checked_at, null);
});
