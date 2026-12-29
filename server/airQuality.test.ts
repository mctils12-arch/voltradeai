// Google Air Quality datacore stream (EDGE-DOCTRINE root). No live network:
// every test drives an injected FetchFn against fixtures mirrored from the
// DOCUMENTED contract (developers.google.com/maps/documentation/air-quality).
// Covers: key gate (awaiting_key = zero calls), awaiting_enable (403
// SERVICE_DISABLED → honest state, no throw), happy-path extract
// (uaqi/usa_epa/pm25/no2), Google's one-hour limit (nothing on disk, gone from
// memory at 60 min), the shared on-demand refresh, the free-tier guard (day
// cap that survives a restart, rotating subset), key-scrub, and the required
// manifest envelope.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  airQualityEnabled, airQualityKey, SITES,
  selectCycleSites, callBudgetState,
  currentConditionsUrl, currentConditionsBody, heatmapTileUrl, isServiceDisabled,
  parseCurrentConditions, scrubKey, AQ_ATTRIBUTION,
  refreshAirQuality, currentAirQuality, latestAirQuality, dropExpired, callsToday,
  resetAirQualityForTests,
  DAILY_CALL_BUDGET, MONTHLY_FREE_TIER, MAX_SITES_PER_REFRESH, HOLD_MS, REFRESH_AFTER_MS, DISABLED_HOLD_MS,
} from "./airQuality";

const KEY = "AIzaSyFAKE_TESTKEY_0123456789abcdef";
const here = path.dirname(fileURLToPath(import.meta.url));

// Fixture mirrored from the documented currentConditions:lookup response.
const CURRENT = (dateTime: string, opts: { uaqi?: number; epa?: number; pm25?: number; no2?: number } = {}) => ({
  dateTime,
  regionCode: "us",
  indexes: [
    { code: "uaqi", displayName: "Universal AQI", aqi: opts.uaqi ?? 72, aqiDisplay: String(opts.uaqi ?? 72),
      color: { red: 100, green: 180, blue: 60 }, category: "Good air quality", dominantPollutant: "pm25" },
    { code: "usa_epa", displayName: "AQI (US)", aqi: opts.epa ?? 54, aqiDisplay: String(opts.epa ?? 54),
      category: "Moderate air quality", dominantPollutant: "pm25" },
  ],
  pollutants: [
    { code: "pm25", displayName: "PM2.5", fullName: "Fine particulate matter (<2.5µm)",
      concentration: { value: opts.pm25 ?? 12.7, units: "MICROGRAMS_PER_CUBIC_METER" } },
    { code: "no2", displayName: "NO2", fullName: "Nitrogen dioxide",
      concentration: { value: opts.no2 ?? 21.4, units: "PARTS_PER_BILLION" } },
    { code: "o3", displayName: "O3", fullName: "Ozone", concentration: { value: 40, units: "PARTS_PER_BILLION" } },
  ],
});

// Documented Google API "service disabled" error envelope (HTTP 403).
const DISABLED_BODY = JSON.stringify({
  error: {
    code: 403,
    message: "Air Quality API has not been used in project 123456 before or it is disabled. Enable it by visiting https://console.developers.google.com/apis/api/airquality.googleapis.com/overview then retry.",
    status: "PERMISSION_DENIED",
    details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "SERVICE_DISABLED",
      domain: "googleapis.com", metadata: { service: "airquality.googleapis.com", consumer: "projects/123456" } }],
  },
});

const okResp = (obj: any) => ({ ok: true, status: 200, text: async () => JSON.stringify(obj) });
const ENV = { GOOGLE_MAPS_API_KEY: KEY } as any;
const MIN = 60_000;
/** a throwaway call ledger, and a clean module, per test */
const freshLedger = () => { resetAirQualityForTests(); return path.join(fs.mkdtempSync(path.join(os.tmpdir(), "aq-")), "calls.json"); };
const twoSites = [{ id: "site_a", lat: 35.9, lon: -96.7 }, { id: "site_b", lat: 33.7, lon: -118.2 }];

test("key gate: GOOGLE_MAPS_API_KEY activates; keyless = awaiting_key, zero network calls", async () => {
  assert.equal(airQualityEnabled({} as any), false);
  assert.equal(airQualityEnabled({ GOOGLE_MAPS_API_KEY: KEY } as any), true);
  assert.equal(airQualityKey({ GOOGLE_MAPS_API_KEY: KEY } as any), KEY);
  let called = 0;
  const spy = async () => { called++; return okResp(CURRENT("2026-07-07T15:00:00Z")); };
  const file = freshLedger();
  await refreshAirQuality(spy as any, {} as any, Date.parse("2026-07-07T15:30:00Z"), twoSites, file);
  assert.equal(await currentAirQuality(spy as any, {} as any, Date.parse("2026-07-07T15:30:00Z"), twoSites, file), null);
  assert.equal(called, 0, "no key ⇒ never calls the network");
});

test("url + body contract: POST currentConditions, key URL-encoded, LOCAL_AQI + POLLUTANT_CONCENTRATION requested", () => {
  const u = currentConditionsUrl("se cret&x");
  assert.ok(u.startsWith("https://airquality.googleapis.com/v1/currentConditions:lookup?key="));
  assert.ok(u.includes("key=se%20cret%26x"), "key URL-encoded");
  const b = currentConditionsBody(35.9487, -96.7587);
  assert.equal(b.universalAqi, true);
  assert.deepEqual(b.location, { latitude: 35.9487, longitude: -96.7587 });
  assert.ok(b.extraComputations.includes("LOCAL_AQI") && b.extraComputations.includes("POLLUTANT_CONCENTRATION"));
  // heatmap template (later client layer)
  assert.equal(heatmapTileUrl("PM25_INDIGO_PERSIAN", 4, 3, 6, "K"),
    "https://airquality.googleapis.com/v1/mapTypes/PM25_INDIGO_PERSIAN/heatmapTiles/4/3/6?key=K");
});

test("parse: extracts universal + US EPA AQI and pm25/no2 concentrations; no dateTime ⇒ null", () => {
  const r = parseCurrentConditions(CURRENT("2026-07-07T15:00:00Z", { uaqi: 80, epa: 61, pm25: 9.3, no2: 15.2 }), "site_a", "2026-07-07")!;
  assert.equal(r.siteId, "site_a");
  assert.equal(r.dateTime, "2026-07-07T15:00:00Z");
  assert.equal(r.uaqi, 80);
  assert.equal(r.uaqi_dominant, "pm25");
  assert.equal(r.epa_aqi, 61);
  assert.equal(r.epa_category, "Moderate air quality");
  assert.equal(r.pm25, 9.3);
  assert.equal(r.pm25_units, "MICROGRAMS_PER_CUBIC_METER");
  assert.equal(r.no2, 15.2);
  assert.equal(r.no2_units, "PARTS_PER_BILLION");
  assert.ok(r.pollutants.length >= 3, "full pollutant list retained");
  assert.equal(parseCurrentConditions({ indexes: [], pollutants: [] }, "x", "y"), null, "no dateTime ⇒ null, never fabricated");
});

test("awaiting_enable: 403 SERVICE_DISABLED ⇒ honest state, no throw, one call, asked again after the hold", async () => {
  const file = freshLedger();
  const t0 = Date.parse("2026-07-07T15:30:00Z");
  let called = 0;
  const fake = async () => { called++; return { ok: false, status: 403, text: async () => DISABLED_BODY }; };
  const hit = (await currentAirQuality(fake as any, ENV, t0, twoSites, file))!;
  assert.ok(hit, "answer set even when disabled");
  assert.equal(hit.awaiting_enable, true, "awaiting_enable surfaced");
  assert.equal(called, 1, "disabled is project-wide — stops after the first call, doesn't burn the budget");
  assert.equal(callsToday(t0, file), 1);
  assert.ok(String(hit.issues.site_a).includes("api_not_enabled"));
  await currentAirQuality(fake as any, ENV, t0 + DISABLED_HOLD_MS - 1, twoSites, file);
  assert.equal(called, 1, "a disabled API is not asked on every page view");
  // switched on in the console: the next look after the hold gets readings
  const on = (await currentAirQuality((async () => okResp(CURRENT("2026-07-07T15:00:00Z"))) as any, ENV, t0 + DISABLED_HOLD_MS, twoSites, file))!;
  assert.equal(on.awaiting_enable, false);
  assert.equal(on.readings.length, 2);
  assert.ok(isServiceDisabled(403, DISABLED_BODY));
  assert.ok(!isServiceDisabled(200, DISABLED_BODY), "only 403 counts");
  assert.ok(!isServiceDisabled(403, "{}"), "a plain 403 without the reason is not treated as disabled");
});

test("one site refused as switched off among answers is that site's issue, not the API being off (2026-12-28)", async () => {
  const file = freshLedger();
  const t0 = Date.parse("2026-12-28T00:13:04Z");
  const fake = async (_u: string, init: { body: string }) =>
    JSON.parse(init.body).location.latitude === twoSites[1].lat
      ? { ok: false, status: 403, text: async () => DISABLED_BODY }
      : okResp(CURRENT("2026-12-28T00:00:00Z"));
  const hit = (await currentAirQuality(fake as unknown as typeof fetch, ENV, t0, twoSites, file))!;
  assert.equal(hit.readings.length, 1);
  assert.equal(hit.awaiting_enable, false);
  assert.match(hit.issues.site_b, /^api_not_enabled/);
});

test("happy path: fixture ⇒ readings with correct extracted fields, and NOTHING on disk but the call count", async () => {
  const file = freshLedger();
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "aq-data-"));
  const prior = process.env.DATA_DIR;
  process.env.DATA_DIR = dataDir;
  try {
    const fake = async (_u: string, init: any) => {
      const isA = JSON.parse(init.body).location.latitude === twoSites[0].lat;
      return okResp(CURRENT("2026-07-07T15:00:00Z", isA ? { pm25: 30.1, no2: 44.0 } : { pm25: 5.0, no2: 8.0 }));
    };
    const hit = (await currentAirQuality(fake as any, ENV, Date.parse("2026-07-07T15:30:00Z"), twoSites, file))!;
    assert.equal(hit.awaiting_enable, false);
    assert.equal(hit.readings.length, 2);
    const a = hit.readings.find((r) => r.siteId === "site_a")!;
    assert.equal(a.pm25, 30.1);
    assert.equal(a.no2, 44.0);
    assert.equal(a.epa_aqi, 54);
    assert.equal(a.rt, "2026-07-07");
    assert.deepEqual(fs.readdirSync(dataDir), [], "no reading reaches the data volume");
    assert.deepEqual(JSON.parse(fs.readFileSync(file, "utf8")), { day: "2026-07-07", calls: 2 }, "the only file is a count");
  } finally {
    if (prior === undefined) delete process.env.DATA_DIR; else process.env.DATA_DIR = prior;
  }
});

test("Google's hour: a reading is refreshed before it lapses and deleted when it does", async () => {
  const file = freshLedger();
  const t0 = Date.parse("2026-05-01T09:10:00Z");
  let calls = 0;
  const good = async () => { calls++; return okResp(CURRENT("2026-05-01T09:00:00Z")); };
  await currentAirQuality(good as any, ENV, t0, twoSites, file);
  await currentAirQuality(good as any, ENV, t0 + REFRESH_AFTER_MS - 1, twoSites, file);
  assert.equal(calls, 2, "inside the window every look shares the held readings");
  await currentAirQuality(good as any, ENV, t0 + REFRESH_AFTER_MS, twoSites, file);
  assert.equal(calls, 4, "asked again before the hour is out");
  const t1 = t0 + REFRESH_AFTER_MS;
  assert.equal(latestAirQuality(t1 + HOLD_MS - 1)!.readings.length, 2);
  dropExpired(t1 + HOLD_MS);
  assert.equal(latestAirQuality(t1)!.readings.length, 0, "deleted at 60 minutes, not merely hidden");
  // a failed refresh never stretches the old readings past their hour
  await currentAirQuality(good as any, ENV, t1 + 2 * HOLD_MS, twoSites, file);
  const down = async () => ({ ok: false, status: 500, text: async () => "" });
  const late = (await currentAirQuality(down as any, ENV, t1 + 3 * HOLD_MS, twoSites, file))!;
  assert.deepEqual(late.readings, []);
  assert.equal(late.issues.site_a, "http 500");
});

test("many people looking at once share one refresh", async () => {
  const file = freshLedger();
  let calls = 0;
  const slow = async () => { calls++; await new Promise((r) => setTimeout(r, 5)); return okResp(CURRENT("2026-05-01T09:00:00Z")); };
  const t = Date.parse("2026-05-01T09:10:00Z");
  const all = await Promise.all(Array.from({ length: 10 }, () => currentAirQuality(slow as any, ENV, t, twoSites, file)));
  assert.equal(calls, 2);
  assert.ok(all.every((h) => h!.readings.length === 2));
});

test("budget guard: the day cap keeps the longest month free, survives a restart, and a large list rotates", async () => {
  assert.ok(DAILY_CALL_BUDGET * 31 < MONTHLY_FREE_TIER, `${DAILY_CALL_BUDGET * 31} < ${MONTHLY_FREE_TIER}`);
  assert.ok(SITES.length <= MAX_SITES_PER_REFRESH, `real site list (${SITES.length}) is read whole every time`);
  assert.equal(callBudgetState(SITES.length, SITES.length, false, 0).exhausted, false);

  const big = Array.from({ length: 40 }, (_, i) => ({ id: `s${i}`, lat: 0, lon: 0 }));
  const c0 = selectCycleSites(big, 0, 18), c1 = selectCycleSites(big, 1, 18), c2 = selectCycleSites(big, 2, 18);
  assert.equal(c0.batch.length, 18);
  assert.equal(c0.limited, true);
  const covered = new Set([...c0.batch, ...c1.batch, ...c2.batch].map((s) => s.id));
  assert.equal(covered.size, 40, "three refreshes visit every site (no starvation)");

  // end-to-end over 40 sites: one refresh asks for the cap, the day stops at the budget
  const file = freshLedger();
  let calls = 0;
  const fake = async () => { calls++; return okResp(CURRENT("2026-07-07T00:00:00Z")); };
  const t = Date.parse("2026-07-07T00:30:00Z");
  await refreshAirQuality(fake as any, ENV, t, big, file);
  assert.equal(calls, 18, "one refresh self-limits to the per-refresh cap");
  assert.equal(latestAirQuality(t)!.budget.rotating_subset, true);
  for (let i = 0; i < 40; i++) {
    resetAirQualityForTests(); // a deploy: only the file remembers what was spent
    await refreshAirQuality(fake as any, ENV, t, big, file);
  }
  assert.ok(calls <= DAILY_CALL_BUDGET, `${calls} <= ${DAILY_CALL_BUDGET}`);
  assert.equal(callsToday(t, file), calls);
  assert.match(latestAirQuality(t)!.issues.budget, /free calls are used/, "said, not silent");
  await refreshAirQuality(fake as any, ENV, t + 24 * 60 * MIN, big, file);
  assert.equal(callsToday(t + 24 * 60 * MIN, file), 18, "a new UTC day starts a new count");
});

test("key scrub: the API key never lands in an answer or an issue string", async () => {
  assert.equal(scrubKey(`GET https://x/?key=${KEY}&a=1`, KEY), "GET https://x/?key=REDACTED&a=1");
  const file = freshLedger();
  const t = Date.parse("2026-07-07T15:30:00Z");
  // a fetch that throws an error echoing the full URL (key in the query)
  const throwing = async (url: string) => { throw new Error(`connect ECONNREFUSED ${url}`); };
  await refreshAirQuality(throwing as any, ENV, t, twoSites, file);
  const issueBlob = JSON.stringify(latestAirQuality(t)!.issues);
  assert.ok(!issueBlob.includes(KEY), "key scrubbed from issue strings");
  assert.ok(issueBlob.includes("REDACTED"), "scrubbed placeholder present");
  await refreshAirQuality((async () => okResp(CURRENT("2026-07-07T15:00:00Z"))) as any, ENV, t, twoSites, file);
  assert.ok(!JSON.stringify(latestAirQuality(t)).includes(KEY), "no answer contains the key");
  assert.ok(!fs.readFileSync(file, "utf8").includes(KEY));
});

test("manifest: airquality.json carries the full universal envelope", () => {
  const doc = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "manifests", "airquality.json"), "utf8"));
  for (const k of ["stream", "storage", "written_by", "source", "license", "attribution",
    "schema_version", "field_map", "confidence_model", "geo_fields", "entity_key", "started", "cadence"]) {
    assert.ok(k in doc, `manifest missing '${k}'`);
  }
  assert.equal(doc.stream, "airquality");
  assert.ok(Object.keys(doc.field_map).length >= 3);
  assert.match(doc.attribution, /Google/);
  assert.equal(doc.attribution, AQ_ATTRIBUTION, "Google's required wording, one source for page and manifest");
});
