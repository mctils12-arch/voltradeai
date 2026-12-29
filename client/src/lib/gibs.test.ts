import { test } from "node:test";
import assert from "node:assert/strict";
import { gibsTileUrl, gibsDefaultDate, gibsStepDate, gibsIsLatestAvailable, gibsLatestScanTime,
  GIBS_NIGHTLIGHTS, GIBS_VEGETATION, gibsLatestDate, gibsServedDate } from "./gibs";
import fs from "node:fs";
import path from "node:path";

test("gibsTileUrl: builds the verified WMTS REST template with z/y/x tokens intact", () => {
  const url = gibsTileUrl(
    { layer: "VIIRS_SNPP_DayNightBand_At_Sensor_Radiance", tileMatrixSet: "GoogleMapsCompatible_Level8", ext: "png" },
    "2026-07-07",
  );
  assert.equal(
    url,
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_SNPP_DayNightBand_At_Sensor_Radiance/default/2026-07-07/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png",
  );
});

test("gibsDefaultDate: yesterday in UTC, not local time", () => {
  // 2026-07-08T00:30Z -> yesterday is 2026-07-07 regardless of the
  // container's local timezone (charter: default the scrubber to yesterday).
  const nowMs = Date.parse("2026-07-08T00:30:00Z");
  assert.equal(gibsDefaultDate(nowMs), "2026-07-07");
});

test("gibsDefaultDate: month/year boundary", () => {
  assert.equal(gibsDefaultDate(Date.parse("2026-01-01T12:00:00Z")), "2025-12-31");
});

test("gibsStepDate: steps forward and backward across a month boundary", () => {
  assert.equal(gibsStepDate("2026-07-01", -1), "2026-06-30");
  assert.equal(gibsStepDate("2026-06-30", 1), "2026-07-01");
  assert.equal(gibsStepDate("2026-07-15", 3), "2026-07-18");
});

test("gibsIsLatestAvailable: true only once the date reaches the honest 'yesterday' ceiling", () => {
  const nowMs = Date.parse("2026-07-08T15:00:00Z"); // "yesterday" = 2026-07-07
  assert.equal(gibsIsLatestAvailable("2026-07-06", nowMs), false);
  assert.equal(gibsIsLatestAvailable("2026-07-07", nowMs), true);
  // never claims "today" or a future date is behind the ceiling either
  assert.equal(gibsIsLatestAvailable("2026-07-08", nowMs), true);
});

test("gibsDefaultDate: latencyDays steps the default back by a layer's real lag (SMAP ~6d)", () => {
  const nowMs = Date.parse("2026-07-08T15:00:00Z");
  assert.equal(gibsDefaultDate(nowMs), "2026-07-07");        // default = yesterday
  assert.equal(gibsDefaultDate(nowMs, 1), "2026-07-07");     // explicit 1 = same
  assert.equal(gibsDefaultDate(nowMs, 7), "2026-07-01");     // 7-day-lag layer
  // never returns "today" even if given a nonsense sub-1 latency
  assert.equal(gibsDefaultDate(nowMs, 0), "2026-07-07");
});

test("gibsIsLatestAvailable: ceiling honors the same latencyDays as the default", () => {
  const nowMs = Date.parse("2026-07-08T15:00:00Z"); // 7-day ceiling = 2026-07-01
  assert.equal(gibsIsLatestAvailable("2026-06-30", nowMs, 7), false);
  assert.equal(gibsIsLatestAvailable("2026-07-01", nowMs, 7), true);
  assert.equal(gibsIsLatestAvailable("2026-07-05", nowMs, 7), true);
});

test("gibsLatestScanTime: HEADs the z=0/y=0/x=0 tile with 'default' as the time token and reads layer-time-actual", async (t) => {
  let requestedUrl: string | undefined;
  let requestedInit: RequestInit | undefined;
  t.mock.method(globalThis, "fetch", async (url: string, init?: RequestInit) => {
    requestedUrl = url;
    requestedInit = init;
    return {
      ok: true,
      headers: new Map([["layer-time-actual", "2026-07-10T12:20:00Z"]]) as any,
    } as Response;
  });
  const result = await gibsLatestScanTime(
    { layer: "GOES-East_ABI_FireTemp", tileMatrixSet: "GoogleMapsCompatible_Level7", ext: "png" },
  );
  assert.equal(
    requestedUrl,
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/GOES-East_ABI_FireTemp/default/default/GoogleMapsCompatible_Level7/0/0/0.png",
  );
  assert.equal(requestedInit?.method, "HEAD");
  assert.equal(result, "2026-07-10T12:20:00Z");
});

test("gibsLatestScanTime: a non-ok response or thrown fetch returns null, never fabricates a time", async (t) => {
  t.mock.method(globalThis, "fetch", async () => ({ ok: false, headers: new Map() as any } as Response));
  const notOk = await gibsLatestScanTime(
    { layer: "GOES-East_ABI_FireTemp", tileMatrixSet: "GoogleMapsCompatible_Level7", ext: "png" },
  );
  assert.equal(notOk, null);

  t.mock.method(globalThis, "fetch", async () => { throw new Error("network down"); });
  const threw = await gibsLatestScanTime(
    { layer: "GOES-East_ABI_FireTemp", tileMatrixSet: "GoogleMapsCompatible_Level7", ext: "png" },
  );
  assert.equal(threw, null);
});

// ── 2026-12-05: Suomi NPP ended in GIBS on 2026-11-02; both SNPP layers 404'd ──
test("night lights and vegetation ask a live JPSS product with the same tile matrix set, not Suomi NPP", () => {
  assert.equal(GIBS_NIGHTLIGHTS.layer, "VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance");
  assert.equal(GIBS_VEGETATION.layer, "VIIRS_NOAA20_NDVI_8Day");
  for (const s of [GIBS_NIGHTLIGHTS, GIBS_VEGETATION]) {
    assert.ok(!/SNPP/.test(s.layer));
    assert.equal(s.tileMatrixSet, "GoogleMapsCompatible_Level8");
  }
});

test("no map layer asks GIBS for a Suomi NPP product (sweep of datamap.tsx's layer specs)", () => {
  const dm = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "..", "pages", "datamap.tsx"), "utf8");
  const specs = dm.match(/layer: "[A-Za-z0-9_-]+"/g) ?? [];
  assert.ok(specs.length >= 5, "sanity: the sweep finds the GIBS layer specs");
  assert.deepEqual(specs.filter((x) => x.includes("SNPP")), []);
  assert.ok(dm.includes("GIBS_NIGHTLIGHTS,") && dm.includes("GIBS_VEGETATION,"));
});

test("gibsServedDate: a date after the product's newest is held at the newest; unknown newest leaves it", () => {
  assert.deepEqual(gibsServedDate("2026-12-04", "2026-11-02"), { date: "2026-11-02", clamped: true });
  assert.deepEqual(gibsServedDate("2026-11-01", "2026-11-02"), { date: "2026-11-01", clamped: false });
  assert.deepEqual(gibsServedDate("2026-11-02", "2026-11-02"), { date: "2026-11-02", clamped: false });
  assert.deepEqual(gibsServedDate("2026-12-04", null), { date: "2026-12-04", clamped: false });
});

test("gibsLatestDate reads GIBS's own layer-time-actual on the default tile; null when unreadable", async () => {
  const orig = globalThis.fetch;
  const asked: string[] = [];
  try {
    globalThis.fetch = (async (url: string, init?: RequestInit) => {
      asked.push(`${init?.method} ${url}`);
      return new Response(null, { status: 200, headers: { "layer-time-actual": "2026-11-02T00:00:00Z" } });
    }) as typeof fetch;
    assert.equal(await gibsLatestDate(GIBS_VEGETATION), "2026-11-02");
    assert.deepEqual(asked, ["HEAD https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA20_NDVI_8Day/default/default/GoogleMapsCompatible_Level8/0/0/0.png"]);
    globalThis.fetch = (async () => new Response(null, { status: 404 })) as typeof fetch;
    assert.equal(await gibsLatestDate(GIBS_VEGETATION), null);
    globalThis.fetch = (async () => { throw new Error("offline"); }) as typeof fetch;
    assert.equal(await gibsLatestDate(GIBS_NIGHTLIGHTS), null);
  } finally {
    globalThis.fetch = orig;
  }
});

test("every dated GIBS layer is held at the newest date GIBS has for it", () => {
  // 2026-12-27: the flood product had stopped at 12-16; asking for yesterday
  // drew nothing while the legend said the layer was on.
  const dm = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "..", "pages", "datamap.tsx"), "utf8");
  const dated = Array.from(dm.matchAll(/gibsTileUrl\(\s*([^,{]+|\{[^}]*\}),\s*(\w+Date)\b/g), (m) => ({ spec: m[1].trim(), date: m[2] }));
  assert.ok(dated.length >= 5, `found ${dated.length} dated layers`);
  for (const { spec, date } of dated) {
    if (dm.includes(`sstGibsLatestDate(${spec})`) && dm.includes("sstGibsServedDate(d, latest).date")) continue; // sea surface temperature holds its own date
    assert.ok(dm.includes(`useGibsDateClamp(${spec}, `) && new RegExp(`useGibsDateClamp\\(${spec}, [^;]*\\b${date}, `).test(dm), `${spec} drawn at ${date} has no clamp`);
  }
});
