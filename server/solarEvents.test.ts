// Rows below are copied from the live answers of 2026-12-27 (trimmed).
import { test } from "node:test";
import assert from "node:assert/strict";
import { parseCmes, parseFlares, parseRegions, createSolarEventsReader, fetchSolarEvents, TTL_MS } from "./solarEvents";

const ANALYSIS = { isMostAccurate: true, time21_5: "2026-12-23T06:30Z", latitude: -15, longitude: 40, halfAngle: 27, speed: 355, enlilList: null as any };
const CME = {
  activityID: "2026-12-22T18:00:00-CME-001", startTime: "2026-12-22T18:00Z", sourceLocation: "S16W37", activeRegionNum: 14589,
  link: "https://ccmc.gsfc.nasa.gov/DONKI/view/CME/50150/-1",
  cmeAnalyses: [ANALYSIS],
};
const RUN = {
  modelCompletionTime: "2026-12-23T03:12Z", estimatedShockArrivalTime: "2026-12-26T00:00Z", isEarthGB: true,
  kp_18: null, kp_90: 3, kp_135: 3, kp_180: 2, impactList: [{ location: "Mars", arrivalTime: "2026-12-28T06:00Z", isGlancingBlow: true }],
};

test("an eruption keeps NASA's direction, width, speed and its model's arrivals", () => {
  const [c] = parseCmes([{ ...CME, cmeAnalyses: [{ ...ANALYSIS, enlilList: [{ ...RUN, modelCompletionTime: "2026-12-23T02:32Z", kp_90: 9 }, RUN] }] }]);
  assert.equal(c.lon, 40);
  assert.equal(c.speedKms, 355);
  assert.equal(c.at21_5, "2026-12-23T06:30:00.000Z");
  assert.deepEqual(c.nasa, { earthAt: "2026-12-26T00:00:00.000Z", glancing: true, kpMax: 3, arrivals: [{ place: "Mars", at: "2026-12-28T06:00:00.000Z" }] }, "the newest run wins");
  assert.equal(parseCmes([CME])[0].nasa, null, "no run is said as null, never as 'misses Earth'");
});

test("two 'most accurate' rows: the faster front leads (the Dec 24, 2026 shock and cloud)", () => {
  const [c] = parseCmes([{ ...CME, cmeAnalyses: [{ ...ANALYSIS, speed: 1305 }, { ...ANALYSIS, speed: 2175, longitude: -160 }, { ...ANALYSIS, speed: 3000, isMostAccurate: false }] }]);
  assert.equal(c.speedKms, 2175);
  assert.equal(c.lon, -160);
});

test("an eruption without a direction, speed or time is left out, not guessed", () => {
  for (const bad of [{ speed: null }, { longitude: null }, { time21_5: null }, { halfAngle: 0 }, { latitude: 120 }]) {
    assert.equal(parseCmes([{ ...CME, cmeAnalyses: [{ ...ANALYSIS, ...bad }] }]).length, 0, JSON.stringify(bad));
  }
  assert.equal(parseCmes([{ ...CME, cmeAnalyses: null }]).length, 0);
  assert.equal(parseCmes("API Error").length, 0);
});

test("only the source's own links are passed on", () => {
  assert.equal(parseCmes([{ ...CME, link: "https://example.com/x" }])[0].link, null);
  assert.ok(parseCmes([CME])[0].link);
});

test("flares: class and place kept, newest first, a row without a class dropped", () => {
  const f = parseFlares([
    { flrID: "a", beginTime: "2026-12-02T14:58Z", peakTime: "2026-12-02T15:08Z", endTime: "2026-12-02T15:12Z", classType: "M1.1", sourceLocation: "S11E87", activeRegionNum: 14588 },
    { flrID: "b", beginTime: "2026-12-12T00:08Z", classType: "C9.7", sourceLocation: "N15W74" },
    { flrID: "c", beginTime: "2026-12-12T00:08Z", classType: "" },
  ]);
  assert.deepEqual(f.map((x) => x.cls), ["C9.7", "M1.1"]);
  assert.equal(f[0].peak, null);
});

test("sunspot regions: the newest day only, and only those that still have spots", () => {
  const r = parseRegions([
    { observed_date: "2026-12-26", region: 4598, latitude: 17, longitude: 17, carrington_longitude: 210, area: 10 },
    { observed_date: "2026-12-27", region: 4598, latitude: 17, longitude: 4, location: "N17E04", carrington_longitude: 210, area: 20, number_spots: 4, m_flare_probability: 1, x_flare_probability: 1 },
    { observed_date: "2026-12-27", region: 4593, latitude: -15, longitude: -105, location: "S15W0*", carrington_longitude: 319, area: null },
  ]);
  assert.equal(r.length, 1);
  assert.equal(r[0].carrLon, 210);
});

const ok = (b: unknown) => ({ ok: true, status: 200, text: async () => (typeof b === "string" ? b : JSON.stringify(b)) });

test("a part that fails keeps its last rows and their age; an empty body is an empty list", async () => {
  const good = await fetchSolarEvents(async (u) => ok(u.includes("/CME?") ? [CME] : u.includes("/FLR?") ? "" : []), 1000, null);
  assert.equal(good.cmes.length, 1);
  assert.deepEqual(good.errors, []);
  const bad = await fetchSolarEvents(async (u) => (u.includes("/CME?") ? { ok: false, status: 503, text: async () => "" } : ok([])), 2000, good);
  assert.equal(bad.cmes.length, 1);
  assert.equal(bad.at.cmes, 1000);
  assert.equal(bad.at.flares, 2000);
  assert.deepEqual(bad.errors, ["eruptions -> 503"]);
});

test("the asked range stays under NASA's 60-day cap and one read serves many viewers", async () => {
  let t = Date.parse("2026-12-27T20:00:00Z");
  const urls: string[] = [];
  const reader = createSolarEventsReader(async (u) => { urls.push(u); return ok([]); }, () => t);
  await Promise.all([reader.read(), reader.read(), reader.read()]);
  assert.equal(urls.length, 3, "three lists, once");
  assert.ok(urls[0].includes("startDate=2026-12-19&endDate=2026-12-27"));
  t += TTL_MS - 1;
  await reader.read();
  assert.equal(urls.length, 3);
  t += 1;
  await reader.read();
  assert.equal(urls.length, 6);
});
