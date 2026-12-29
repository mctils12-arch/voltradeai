// Ocean sensors layer (client/src/lib/oceanSensors.ts). Run:
// npx tsx --test client/src/lib/oceanSensors.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  SENSOR_KIND_ORDER, SENSOR_KIND_ICON, SENSOR_KIND_COLOR, SENSOR_KIND_LABEL, SENSOR_KIND_LEGEND, SENSOR_KIND_NAME, SENSOR_NAMES_FROM, OCEAN_SENSORS_MAX_FEATURES, OCEAN_SENSORS_LAYER_ID,
  OCEAN_SENSORS_SOURCE_ID, OCEAN_SENSORS_ATTRIBUTION, sensorFeatures, sensorLayerDef, addSensorLayer, removeSensorLayer, sensorDetail,
  sensorStatusNote, ageWords, type SensorDoc,
} from "./oceanSensors.ts";
import { iconNames } from "./mapIcons.ts";
import { creditsIn } from "./credits.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const doc: SensorDoc = JSON.parse(readFileSync(path.resolve(here, "../../public/ocean/ocean_sensors.json"), "utf8"));
const BUILD_PY = readFileSync(path.resolve(here, "../../../scripts/ocean_sensors_build.py"), "utf8");

test("SYMBOLS NOT DOTS: every kind has its own registry glyph, colour and label, all distinct", () => {
  const names = new Set(iconNames());
  for (const k of SENSOR_KIND_ORDER) {
    assert.ok(names.has(SENSOR_KIND_ICON[k]), `${k}: ${SENSOR_KIND_ICON[k]} not in the icon registry`);
    assert.match(SENSOR_KIND_COLOR[k], /^#[0-9a-f]{6}$/i);
    assert.ok(SENSOR_KIND_LABEL[k].length > 8);
  }
  assert.equal(new Set(SENSOR_KIND_ORDER.map((k) => SENSOR_KIND_ICON[k])).size, SENSOR_KIND_ORDER.length);
  assert.equal(new Set(SENSOR_KIND_ORDER.map((k) => SENSOR_KIND_COLOR[k])).size, SENSOR_KIND_ORDER.length);
  assert.ok(!SENSOR_KIND_ORDER.some((k) => SENSOR_KIND_ICON[k] === "vt-buoy"), "never the NDBC buoy glyph");
});

test("kinds and cap equal the build script's", () => {
  assert.match(BUILD_PY, new RegExp(`^MAX_FEATURES = ${OCEAN_SENSORS_MAX_FEATURES}\\b`, "m"));
  const m = BUILD_PY.match(/^KINDS = \(([^)]*)\)/m);
  assert.deepEqual(m![1].split(",").map((x) => x.trim().replace(/"/g, "")).filter(Boolean), [...SENSOR_KIND_ORDER]);
});

test("the committed snapshot: every row a known kind with a position, within the cap, counts match, no DART in the buoy feed", () => {
  const rows = doc.rows || [];
  assert.ok(rows.length > 100 && rows.length <= OCEAN_SENSORS_MAX_FEATURES);
  for (const r of rows) {
    assert.ok(SENSOR_KIND_ORDER.includes(r.k), r.k);
    assert.ok(Math.abs(r.lat) <= 90 && Math.abs(r.lon) <= 180, r.id);
    assert.ok(doc.sources?.[r.src], `${r.id}: source ${r.src} not described`);
  }
  for (const k of SENSOR_KIND_ORDER) assert.equal(doc.counts?.[k], rows.filter((r) => r.k === k).length, k);
  assert.deepEqual((doc as { dart_in_buoys_feed?: string[] }).dart_in_buoys_feed, []);
  assert.equal(sensorFeatures(doc).features.length, rows.length);
});

test("the LIMIT: SOSUS rows are shore stations with an official Navy page, approximate and historical; hydrophones nominal", () => {
  const sosus = (doc.rows || []).filter((r) => r.k === "sosus");
  assert.ok(sosus.length > 0);
  for (const r of sosus) {
    assert.match(r.url || "", /navy\.mil/, `${r.id}: needs an official US Navy page`);
    assert.match(r.approx || "", /approximate/);
    assert.match(r.n || "", /^NAVFAC /);
  }
  const ha = (doc.rows || []).filter((r) => r.k === "hydrophone");
  assert.equal(ha.length, 11);
  for (const r of ha) {
    assert.match(r.approx || "", /nominal/);
    assert.equal(Math.round(r.lat * 10), r.lat * 10, "0.1 degree as published, never refined");
  }
});

test("layer def is style-spec valid, one symbol layer driven by kind", () => {
  const style = { version: 8, sources: { [OCEAN_SENSORS_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [sensorLayerDef()] };
  assert.deepEqual(validateStyleMin(style as never), []);
  const l = sensorLayerDef() as { type: string; layout: Record<string, unknown> };
  assert.equal(l.type, "symbol");
  assert.match(JSON.stringify(l.layout["icon-image"]), /vt-argo-float/);
  // the name is written from zoom 6.5 and gives way to the symbols, and the legend opens with that same name
  assert.deepEqual((l.layout["text-field"] as unknown[]).slice(0, 4), ["step", ["zoom"], "", SENSOR_NAMES_FROM]);
  assert.equal(l.layout["text-optional"], true);
  assert.ok(OCEAN_SENSORS_MAX_FEATURES / 10000 < 1, "a station's sort key stays below every float's");
  for (const k of SENSOR_KIND_ORDER) {
    assert.ok(JSON.stringify(l.layout["text-field"]).includes(SENSOR_KIND_NAME[k]), k);
    assert.ok(SENSOR_KIND_LEGEND[k].startsWith(SENSOR_KIND_NAME[k]), k);
  }
  assert.equal(new Set(Object.values(SENSOR_KIND_NAME)).size, SENSOR_KIND_ORDER.length);
});

test("added and torn down (Law IV), and the attribution is registered", () => {
  const layers = new Map<string, unknown>(), sources = new Map<string, unknown>();
  const map = { getSource: (i: string) => sources.get(i), addSource: (i: string, s: unknown) => { sources.set(i, s); },
    removeSource: (i: string) => { sources.delete(i); }, getLayer: (i: string) => layers.get(i),
    addLayer: (d: { id: string }) => { layers.set(d.id, d); }, removeLayer: (i: string) => { layers.delete(i); } };
  addSensorLayer(map, doc);
  assert.ok(layers.has(OCEAN_SENSORS_LAYER_ID) && sources.has(OCEAN_SENSORS_SOURCE_ID));
  assert.ok(removeSensorLayer(map));
  assert.equal(layers.size + sources.size, 0);
  // every source named in the attribution has a registry row (Credits page)
  for (const part of OCEAN_SENSORS_ATTRIBUTION.split(" · ")) assert.ok(creditsIn(part).length > 0, part);
});

test("cards: a float says it has drifted since it surfaced, with its age; no filler", () => {
  // the clock is the committed snapshot's own build time, so every row's last surfacing is at or
  // before it whatever day the file was rebuilt (a fixed date broke on the first daily rebuild)
  const now = Date.parse(doc.built_at!);
  assert.ok(Number.isFinite(now), "the committed file states built_at");
  const i = (doc.rows || []).findIndex((r) => r.k === "float");
  const c = sensorDetail(i, doc, now, "metric")!;
  const v = (l: string) => c.facts.find((f) => f.label === l)?.value || "";
  assert.match(v("Last surfaced"), /UTC \(\d+ (h|d|min) ago\): it has drifted since/);
  assert.match(c.body, /International Argo Program/);
  for (const r of [0, ...SENSOR_KIND_ORDER.map((k) => (doc.rows || []).findIndex((x) => x.k === k))]) {
    const card = sensorDetail(r, doc, now)!;
    assert.ok(!/\bundefined\b|NaN|\bnull\b/.test(JSON.stringify(card)), `filler on ${card.title}`);
  }
});

test("cards: ties are real and stated (hydrophone cable to shore, OOI at an NDBC buoy's site), depth in the user's units", () => {
  const ha = (doc.rows || []).findIndex((r) => r.k === "hydrophone" && r.sub === "hydrophone");
  assert.match(sensorDetail(ha, doc)!.facts.find((f) => f.label === "Cable to shore")?.value || "", /20 - 200 km/);
  const tp = (doc.rows || []).findIndex((r) => r.k === "hydrophone" && r.sub === "t-phase");
  assert.equal(sensorDetail(tp, doc)!.facts.find((f) => f.label === "Cable to shore"), undefined);
  const co = (doc.rows || []).findIndex((r) => !!r.ndbc);
  if (co >= 0) assert.match(sensorDetail(co, doc)!.facts.find((f) => f.label === "Same site as")?.value || "", /NDBC buoy \d+/);
  const mars = (doc.rows || []).findIndex((r) => r.id === "MARS");
  assert.match(sensorDetail(mars, doc, Date.now(), "imperial")!.facts.find((f) => f.label === "Depth")?.value || "", /ft/);
  assert.match(sensorDetail(mars, doc, Date.now(), "metric")!.facts.find((f) => f.label === "Depth")?.value || "", /891 m/);
});

test("status note carries counts and data age; age words", () => {
  const n = sensorStatusNote(doc);
  assert.match(n, /Snapshot built \d{4}-\d{2}-\d{2}/);
  assert.match(n, /buoys layer/);
  assert.equal(ageWords("2026-12-15T22:00:00Z", Date.parse("2026-12-16T00:00:00Z")), "2 h ago");
  assert.equal(ageWords("2026-12-10T00:00:00Z", Date.parse("2026-12-16T00:00:00Z")), "6 d ago");
  assert.equal(ageWords(null), null);
});

test("cards: a short source tag per source, and names without stray spaces", () => {
  const seen = new Set<string>();
  for (const k of SENSOR_KIND_ORDER) {
    const i = (doc.rows || []).findIndex((r) => r.k === k);
    const c = sensorDetail(i, doc)!;
    assert.ok(c.sourceTag.length <= 20, c.sourceTag);
    assert.equal(c.title, c.title.trim());
    seen.add(c.sourceTag);
  }
  assert.ok(seen.size >= 6);
});

test("an Argo float's depths follow the units setting", async () => {
  const { whatItIs } = await import("./oceanSensors.ts");
  assert.match(whatItIs("float", "metric"), /about 1,000 m deep, dives to 2,000 m,/);
  assert.match(whatItIs("float", "imperial"), /about 3,300 ft deep, dives to 6,600 ft,/);
  assert.doesNotMatch(whatItIs("float", "imperial"), /\d m\b/);
});
