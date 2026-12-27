import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import {
  siteNo, parseLatestContinuous, parseSiteMeta, mergeNational, parseSeries, parseNwpsGauge,
  refreshNational, latestNational, loadNationalSnapshot, siteSeries, siteFlood,
  latestUrl, metaUrl, _resetNationalForTests, STALE_DAYS,
} from "./usgsWaterNational";

// Shapes copied from the live OGC API responses (probed 2026-12-16).
const NOW = Date.parse("2026-12-16T09:00:00Z");
const feat = (id: string, time: string, value: string, lon: number, lat: number, approval = "Provisional") => ({
  type: "Feature",
  properties: { monitoring_location_id: id, parameter_code: "00060", time, value, approval_status: approval },
  geometry: { type: "Point", coordinates: [lon, lat] },
});

const FLOW = { type: "FeatureCollection", features: [
  feat("USGS-07010000", "2026-12-16T08:30:00+00:00", "171000", -90.179784, 38.629),
  // older secondary series for the same site — the newest must win
  feat("USGS-07010000", "2026-12-16T06:00:00+00:00", "1", -90.179784, 38.629),
  // stale (2025) series still listed by latest-continuous
  feat("USGS-02234435", "2025-11-20T15:30:00+00:00", "993", -81.181175, 28.784161),
  feat("USGS-04109000", "2026-12-16T08:30:00+00:00", "-999999", -84.41, 42.28),
  feat("USGS-01646500", "2026-12-16T08:15:00+00:00", "8120", -77.1276, 38.9497, "Approved"),
] };
const STAGE = { type: "FeatureCollection", features: [
  feat("USGS-07010000", "2026-12-16T08:30:00+00:00", "7.17", -90.179784, 38.629),
  feat("USGS-04163400", "2026-12-16T08:45:00+00:00", "2.34", -83.0713, 42.6014),
] };
const META = { type: "FeatureCollection", features: [
  { properties: { monitoring_location_id: "USGS-07010000", monitoring_location_name: "Mississippi River at St. Louis, MO", site_type_code: "ST" } },
  { properties: { monitoring_location_id: "USGS-04163400", monitoring_location_name: "PLUM BROOK AT UTICA, MI", site_type_code: "ST" } },
] };

test("siteNo strips the agency prefix", () => {
  assert.equal(siteNo("USGS-07010000"), "07010000");
  assert.equal(siteNo(""), null);
  assert.equal(siteNo(null), null);
});

test("parseLatestContinuous keeps the newest series per site and skips sentinels", () => {
  const m = parseLatestContinuous(FLOW);
  assert.equal(m.get("07010000")?.v, 171000);
  assert.equal(m.has("04109000"), false);
  assert.equal(m.get("01646500")?.prov, false);
  assert.equal(m.get("07010000")?.prov, true);
});

test("mergeNational drops stale readings, flags the barge corridor, joins names", () => {
  const rows = mergeNational(parseLatestContinuous(FLOW), parseLatestContinuous(STAGE), parseSiteMeta(META), NOW);
  const bySite = Object.fromEntries(rows.map((r) => [r[0], r]));
  assert.equal(bySite["02234435"], undefined, `a reading older than ${STALE_DAYS} d is not live`);
  const stl = bySite["07010000"];
  assert.equal(stl[1], "Mississippi River at St. Louis, MO");
  assert.equal(stl[4], 171000);
  assert.equal(stl[6], 7.17);
  assert.equal(stl[9], 1, "St. Louis is a barge-corridor gauge");
  assert.equal(bySite["04163400"][4], null, "stage-only site has no discharge");
  assert.equal(bySite["04163400"][9], 0);
  assert.equal(bySite["01646500"][1], null, "no metadata = no invented name");
  assert.equal(bySite["01646500"][8], 0, "approved reading");
});

test("refreshNational: two bulk requests + one metadata request, snapshot persisted for cold boot", async () => {
  _resetNationalForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "usgsnat-"));
  const urls: string[] = [];
  const fake = async (url: string) => {
    urls.push(url);
    const body = url.includes("combined-metadata") ? META : url.includes("00060") ? FLOW : STAGE;
    return { ok: true, status: 200, text: async () => JSON.stringify(body) };
  };
  await refreshNational(fake as any, NOW, dir);
  assert.equal(urls.length, 3);
  assert.ok(urls.includes(latestUrl("00060")) && urls.includes(latestUrl("00065")) && urls.includes(metaUrl()));
  assert.equal(latestNational()?.rows.length, 3);
  // a later failing poll keeps the snapshot and does not refetch metadata
  const failing = async (url: string) => { urls.push(url); return { ok: false, status: 503, text: async () => "" }; };
  await refreshNational(failing as any, NOW + 3600_000, dir);
  assert.equal(urls.length, 5);
  assert.equal(latestNational()?.rows.length, 3);
  // cold boot reads the disk snapshot
  const disk = loadNationalSnapshot(dir);
  assert.equal(disk?.source, "disk");
  assert.equal(disk?.rows.length, 3);
  _resetNationalForTests();
});

test("parseSeries thins to one point per hour, oldest first, per parameter", () => {
  const mk = (pc: string, time: string, value: string) => ({ properties: { parameter_code: pc, time, value } });
  const s = parseSeries({ features: [
    mk("00060", "2026-12-16T08:30:00+00:00", "171000"),
    mk("00060", "2026-12-16T08:00:00+00:00", "170000"),
    mk("00060", "2026-12-16T07:45:00+00:00", "169000"),
    mk("00065", "2026-12-16T08:30:00+00:00", "7.17"),
    mk("00010", "2026-12-16T08:30:00+00:00", "4.1"),
  ] });
  assert.deepEqual(s.flow.map((p) => p[1]), [169000, 171000]);
  assert.deepEqual(s.stage.map((p) => p[1]), [7.17]);
});

// NWPS detail shape (EADM7 probed live 2026-12-16; NWS flood stage 30 ft).
const NWPS_EADM7 = {
  lid: "EADM7", usgsId: "07010000", name: "Mississippi River at St. Louis",
  status: { observed: { primary: 7.17, primaryUnit: "ft", floodCategory: "no_flooding", validTime: "2026-12-16T08:30:00Z" } },
  flood: { stageUnits: "ft", categories: { major: { stage: 40 }, moderate: { stage: 35 }, minor: { stage: 30 }, action: { stage: 28 } } },
};

test("parseNwpsGauge matches by usgsId only and drops -9999 sentinels", () => {
  const f = parseNwpsGauge(NWPS_EADM7, "07010000");
  assert.equal(f?.categories.minor, 30);
  assert.equal(f?.observed?.category, "no_flooding");
  assert.equal(parseNwpsGauge(NWPS_EADM7, "07020500"), null, "a nearby NWS point for another site is never borrowed");
  const noStage = parseNwpsGauge({ ...NWPS_EADM7, flood: { categories: { minor: { stage: -9999 } } } }, "07010000");
  assert.equal(noStage?.categories.minor, null);
});

test("siteFlood looks up candidates in a bbox, returns null when none link to the site; results cached", async () => {
  _resetNationalForTests();
  let calls = 0;
  const fake = async (url: string) => {
    calls++;
    const body = url.includes("/gauges?") ? { gauges: [{ lid: "ALNI2" }, { lid: "EADM7" }] }
      : url.endsWith("/EADM7") ? NWPS_EADM7 : { lid: "ALNI2", usgsId: "05587498" };
    return { ok: true, status: 200, text: async () => JSON.stringify(body) };
  };
  const f = await siteFlood("07010000", 38.629, -90.18, fake as any, NOW);
  assert.equal(f?.lid, "EADM7");
  assert.equal(calls, 3);
  await siteFlood("07010000", 38.629, -90.18, fake as any, NOW + 60_000);
  assert.equal(calls, 3, "12 h server cache");
  assert.equal(await siteFlood("09999999", 38.629, -90.18, fake as any, NOW), null);
});

test("siteSeries caches per site and does not cache failures", async () => {
  _resetNationalForTests();
  let calls = 0;
  const bad = async () => { calls++; return { ok: false, status: 429, text: async () => "" }; };
  await assert.rejects(siteSeries("07010000", bad as any, NOW));
  await new Promise((r) => setImmediate(r));
  const good = async (url: string) => {
    calls++;
    assert.match(url, /monitoring_location_id=USGS-07010000/);
    return { ok: true, status: 200, text: async () => JSON.stringify({ features: [] }) };
  };
  await siteSeries("07010000", good as any, NOW);
  await siteSeries("07010000", good as any, NOW + 1000);
  assert.equal(calls, 2);
});
