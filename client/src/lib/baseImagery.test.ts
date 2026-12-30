// baseImagery.test.ts — brief A4: what the base imagery is and how old it is.
import test from "node:test";
import assert from "node:assert/strict";
import {
  CAPTURE_SETTLE_MS, CAPTURE_UNKNOWN, captureKey, captureTitle, DAILY_TRUECOLOR, dailyImageryLabel,
  dailyTrueColorTiles, deepestEsriLevel, drawnEsriZoom, ESRI_IMAGERY_TILES, ESRI_MAX_LEVEL, ESRI_MAX_PROBES,
  esriIdentifyUrl, esriTileOf, esriTilemapUrl, esriZoomStop, parseTilemapHas, pickEsriCapture, SettleGate,
} from "./baseImagery";
import { gibsDateForAxis } from "./timeAxis";

// A real Esri World_Imagery identify answer (Cushing OK, captured 2026-12-05;
// first seven results, fields the picker reads). Layer order as served.
const CUSHING = { results: [
  { layerId: 0, layerName: "World Imagery", attributes: { "DATE (YYYYMMDD)": "20220124", MinMapLevel: "12", MaxMapLevel: "19", SOURCE: "Vantor", "RESOLUTION (M)": "0.5", DESCRIPTION: "WV02" } },
  { layerId: 1, layerName: "Low Resolution 15m Imagery", attributes: { MinMapLevel: "0", MaxMapLevel: "11", SOURCE: "Earthstar Geographics", "RESOLUTION (M)": "15", DESCRIPTION: "TerraColor NextGen" } },
  { layerId: 2, layerName: "High Resolution 60cm Imagery", attributes: { "DATE (YYYYMMDD)": "20220124", MinMapLevel: "12", MaxMapLevel: "19", SOURCE: "Vantor", "RESOLUTION (M)": "0.5", DESCRIPTION: "WV02" } },
  { layerId: 3, layerName: "High Resolution 30cm Imagery", attributes: { "DATE (YYYYMMDD)": "20220124", MinMapLevel: "12", MaxMapLevel: "19", SOURCE: "Vantor", "RESOLUTION (M)": "0.5", DESCRIPTION: "WV02" } },
  { layerId: 4, layerName: "Citations", attributes: { "DATE (YYYYMMDD)": "20220124", SOURCE: "Vantor", "RESOLUTION (M)": "0.5", DESCRIPTION: "WV02" } },
  { layerId: 4, layerName: "Citations", attributes: { "DATE (YYYYMMDD)": "Null", SOURCE: "Earthstar Geographics", "RESOLUTION (M)": "15", DESCRIPTION: "TerraColor NextGen" } },
  { layerId: 9, layerName: "30cm Resolution Metadata", attributes: { MinMapLevel: "12", MaxMapLevel: "19" } },
] };

test("at high-res zooms the drawn imagery's date, vendor and resolution are reported", () => {
  for (const z of [12, 14.4, 19]) {
    assert.deepEqual(pickEsriCapture(CUSHING, z), { label: "2022-01-24", known: true, source: "Vantor", resM: 0.5 });
  }
});

test("below the high-res levels no date is claimed: the undated 15 m mosaic is what is drawn", () => {
  // the old picker accepted the level-less Citations row and showed 2022-01-24 here
  const c = pickEsriCapture(CUSHING, 10);
  assert.equal(c.known, false);
  assert.equal(c.label, "photo date unknown");
  assert.equal(c.source, "Earthstar Geographics");
  assert.equal(c.resM, 15);
  assert.match(captureTitle(c), /no capture date published/);
});

test("garbage or empty answers are 'photo date unknown', never a guess", () => {
  for (const body of [null, {}, { results: "x" }, { results: [] }, { results: [{ attributes: { "DATE (YYYYMMDD)": "2022", MinMapLevel: "0", MaxMapLevel: "19" } }] }]) {
    assert.deepEqual(pickEsriCapture(body, 14), CAPTURE_UNKNOWN);
  }
  // a level-less dated row alone is not trusted at any zoom
  assert.deepEqual(pickEsriCapture({ results: [CUSHING.results[4]] }, 15), CAPTURE_UNKNOWN);
});

test("the hover text names the date, vendor and resolution", () => {
  assert.equal(captureTitle(pickEsriCapture(CUSHING, 15)),
    "Esri World Imagery at the view centre: captured 2022-01-24 (Vantor, 0.5 m). Dates vary within a view and by zoom.");
});

test("identify URL is the one the map always sent", () => {
  const u = esriIdentifyUrl({ lng: -96.75, lat: 35.98, zoom: 14, west: -97, south: 35.9, east: -96.5, north: 36.1, widthPx: 800, heightPx: 600 });
  assert.equal(u, "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/identify" +
    "?geometry=-96.75000,35.98000&geometryType=esriGeometryPoint&sr=4326&tolerance=1" +
    "&mapExtent=-97,35.9,-96.5,36.1&imageDisplay=800,600,96&layers=all&returnGeometry=false&f=json");
});

test("daily base: NASA GIBS NOAA-20 true color on the Time Machine's date, never same-day", () => {
  assert.deepEqual(dailyTrueColorTiles("2026-12-04"), [
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/2026-12-04/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg",
  ]);
  assert.equal(DAILY_TRUECOLOR.ext, "jpg");
  assert.equal(dailyImageryLabel("2026-12-04"), "NASA 2026-12-04");
  const now = Date.parse("2026-12-05T18:00:00Z");
  assert.equal(gibsDateForAxis({ mode: "live" }, now).dateISO, "2026-12-04", "live → yesterday");
  assert.equal(gibsDateForAxis({ mode: "historical", atMs: Date.parse("2026-11-20T12:00:00Z") }, now).dateISO, "2026-11-20");
});

test("captureKey changes only when the centre crosses a tile at this zoom, or the zoom level changes", () => {
  assert.equal(captureKey(-96.75, 35.98, 14), captureKey(-96.7501, 35.9801, 14.2));
  assert.notEqual(captureKey(-96.75, 35.98, 14), captureKey(-96.75, 35.98, 15));
  assert.notEqual(captureKey(-96.75, 35.98, 14), captureKey(-96.70, 35.98, 14));
  assert.equal(captureKey(180, 0, 3), captureKey(-180, 0, 3), "antimeridian wraps");
  assert.doesNotThrow(() => captureKey(0, 90, 2));
});

test("SettleGate: a moving camera looks nothing up; a resting one looks up once", () => {
  const g = new SettleGate();
  let t = 0;
  const fires: string[] = [];
  const feed = (k: string, dt: number) => { t += dt; const f = g.sample(k, t); if (f) fires.push(f); };
  // moving through keys every 250 ms: nothing fires
  for (const k of ["a", "b", "c", "d", "e"]) feed(k, 250);
  assert.deepEqual(fires, []);
  // rest on "e"
  for (let i = 0; i < 10; i++) feed("e", 250);
  assert.deepEqual(fires, ["e"], "fires once after the settle time");
  assert.ok(CAPTURE_SETTLE_MS <= 10 * 250);
  // move away and come back to "e" without resting elsewhere: "e" was already answered
  feed("f", 250); feed("e", 250);
  for (let i = 0; i < 10; i++) feed("e", 250);
  assert.deepEqual(fires, ["e"]);
  // rest somewhere new, then return and rest: both fire
  for (let i = 0; i < 10; i++) feed("g", 250);
  for (let i = 0; i < 10; i++) feed("e", 250);
  assert.deepEqual(fires, ["e", "g", "e"]);
  g.reset();
  for (let i = 0; i < 10; i++) feed("e", 250);
  assert.deepEqual(fires, ["e", "g", "e", "e"], "reset forgets what fired");
});

// ── owner report 2026-12-06: never the "Map data not yet available" tile ──

test("Esri tiles ask for a 404 instead of the placeholder", () => {
  // measured live 2026-12-06: without the parameter a missing tile is HTTP 200
  // with a grey placeholder JPEG; with it, 404 (and a real tile is unchanged)
  assert.ok(ESRI_IMAGERY_TILES.endsWith("/tile/{z}/{y}/{x}?blankTile=false"), ESRI_IMAGERY_TILES);
  assert.ok(ESRI_IMAGERY_TILES.startsWith("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/"));
});

test("tile of a point and the tilemap URL (row before column, 1x1 block)", () => {
  // the live probe point: open Pacific, lon -139.5 lat 2.0
  assert.deepEqual(esriTileOf(-139.5, 2.0, 13), { x: 921, y: 4050 });
  assert.deepEqual(esriTileOf(-139.5, 2.0, 14), { x: 1843, y: 8100 });
  assert.equal(esriTilemapUrl(13, 921, 4050),
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tilemap/13/4050/921/1/1");
  // clamps: the poles and the antimeridian stay inside the grid
  assert.deepEqual(esriTileOf(180, 89.9, 2), { x: 0, y: 0 });
  assert.deepEqual(esriTileOf(-180, -89.9, 2), { x: 0, y: 3 });
});

test("tilemap answers parse to true / false / null", () => {
  // answers as served 2026-12-06
  assert.equal(parseTilemapHas({ data: [1], location: { height: 1, left: 921, top: 4050, width: 1 }, valid: true }), true);
  assert.equal(parseTilemapHas({ data: [0], location: { height: 1, left: 1843, top: 8100, width: 1 }, valid: true }), false);
  assert.equal(parseTilemapHas({ data: [1], valid: false }), null);
  assert.equal(parseTilemapHas({ error: { code: 400 } }), null);
  assert.equal(parseTilemapHas(null), null);
  assert.equal(parseTilemapHas({ data: [7], valid: true }), null);
});

test("deepest level: the last level with data, bounded probes", async () => {
  const run = async (deepest: number, hint?: number) => {
    const asked: number[] = [];
    const d = await deepestEsriLevel(async (l) => { asked.push(l); return l <= deepest; }, hint);
    return { d, asked };
  };
  // the hint right: two probes (hint has data, hint + 1 has none)
  let r = await run(13, 13);
  assert.equal(r.d, 13);
  assert.deepEqual(r.asked, [13, 14]);
  // every depth from 1 to the scheme's maximum, from a wrong hint, within the bound
  for (let deepest = 1; deepest <= ESRI_MAX_LEVEL; deepest++) {
    for (const hint of [1, 8, 16, 23]) {
      r = await run(deepest, hint);
      assert.equal(r.d, deepest, `deepest ${deepest} from hint ${hint}`);
      assert.ok(r.asked.length <= ESRI_MAX_PROBES, `${r.asked.length} probes for ${deepest} from ${hint}`);
    }
  }
  // an unreadable answer: no stop at all, never a guessed one
  assert.equal(await deepestEsriLevel(async (l) => (l === 14 ? null : l <= 13), 13), null);
  // a bound hit returns the deepest level KNOWN to have data (never deeper)
  const capped = await deepestEsriLevel(async (l) => l <= 20, 1, 2);
  assert.ok(capped != null && capped <= 20);
});

test("the zoom stop: the last map zoom at which the deepest real level is the one requested", () => {
  // a 256-px raster on the 512-px map, rounded: map zoom z asks for level round(z + 1)
  for (const deepest of [13, 17, 19]) {
    const stop = esriZoomStop(deepest);
    assert.equal(Math.round(stop + 1), deepest, `at the stop the map asks for level ${deepest}`);
    assert.equal(Math.round(stop + 0.03 + 1), deepest + 1, "just past the edge it would ask for the missing level");
  }
  // the date line reads the drawn level's zoom
  assert.equal(drawnEsriZoom(17, esriZoomStop(13)), esriZoomStop(13));
  assert.equal(drawnEsriZoom(9, esriZoomStop(13)), 9);
  assert.equal(drawnEsriZoom(17, null), 17);
});
