import { test } from "node:test";
import assert from "node:assert/strict";
import {
  dcFeatures, dcLayerDef, addDataCenterLayer, removeDataCenterLayer, dataCenterDetail, dataCenterStatusNote,
  dcOperatorClass, osmUrl, voltageWords, distWords, DATA_CENTER_MAX_FEATURES, DATA_CENTER_LAYER_ID,
  DATA_CENTER_SOURCE_ID, DC_ICON, DC_COLOR, DC_COVERAGE_NOTE, DC_SUBSTATION_NOTE, type DcDoc,
} from "./dataCenters.ts";
import { fmtSquareMeters } from "./units.ts";
import { readFileSync } from "node:fs";

const DOC: DcDoc = {
  built_at: "2026-12-16T06:00:00Z", as_of: { osm: "2026-12-15T21:00:00Z" }, substation_radius_m: 5000,
  count: 3, with_operator: 1, with_substation: 1, with_hv_substation: 1,
  rows: [
    { k: "outline", o: "w10", lat: 39.00027, lon: -77.47942, n: "DC11", op: "Equinix", city: "Ashburn", cc: "US", a: 6000,
      ed: "2026-01-01", tg: ["building=data_center"], m: ["n20"], web: "equinix.com", pw: ["telecom:power=60 MW"],
      sub: { o: "n3", t: "minor_distribution", d: 120 },
      subhv: { o: "n2", n: "Beaumeade", v: "230000;34500", t: "transmission", d: 640 } },
    { k: "point", o: "n21", lat: 39.018, lon: -77.48, tg: ["telecom=data_centre"] },
    { k: "point", o: "n22", lat: 999, lon: 0 },
  ],
};

test("features carry only the row index and colour class; bad positions are dropped; the cap is declared", () => {
  const fc = dcFeatures(DOC);
  assert.equal(fc.features.length, 2);
  assert.deepEqual((fc.features[0] as { properties: unknown }).properties, { i: 0, c: "named" });
  assert.deepEqual((fc.features[1] as { properties: unknown }).properties, { i: 1, c: "unnamed" });
  const many: DcDoc = { rows: Array.from({ length: DATA_CENTER_MAX_FEATURES + 5 }, (_, i) => ({ k: "point" as const, o: `n${i}`, lat: 1, lon: 1 })) };
  assert.equal(dcFeatures(many).features.length, DATA_CENTER_MAX_FEATURES, "downsampled to the declared cap");
});

test("the cap equals the build script's MAX_FEATURES", () => {
  const py = readFileSync(new URL("../../../scripts/data_centers_build.py", import.meta.url), "utf8");
  assert.match(py, new RegExp(`MAX_FEATURES = ${DATA_CENTER_MAX_FEATURES}\\b`));
});

test("one symbol (the data-center glyph), colour = operator mapped or not", () => {
  const def = dcLayerDef() as { type: string; layout: Record<string, unknown>; paint: Record<string, unknown> };
  assert.equal(def.type, "symbol");
  assert.equal(def.layout["icon-image"], DC_ICON);
  assert.deepEqual(def.paint["icon-color"], ["match", ["get", "c"], "named", DC_COLOR.named, DC_COLOR.unnamed]);
  assert.equal(dcOperatorClass({ op: "  " }), "unnamed");
  const icons = readFileSync(new URL("./mapIcons.ts", import.meta.url), "utf8");
  assert.ok(icons.includes(`"${DC_ICON}": () => draw(`), "the glyph is in the icon registry the legend reads");
});

test("add and teardown: layer and source added once, removed on toggle-off", () => {
  const sources = new Map<string, unknown>(); const layers = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addDataCenterLayer(map, DOC); addDataCenterLayer(map, DOC);
  assert.equal(sources.size, 1); assert.equal(layers.size, 1);
  assert.ok(sources.has(DATA_CENTER_SOURCE_ID) && layers.has(DATA_CENTER_LAYER_ID));
  assert.equal(removeDataCenterLayer(map), true);
  assert.equal(sources.size, 0); assert.equal(layers.size, 0);
  assert.equal(removeDataCenterLayer({ ...map, getLayer: () => { throw new Error("style gone"); } }), false);
});

test("card: provenance, licence, position confidence, nearest-substation caveat, units", () => {
  const c = dataCenterDetail(0, DOC, "metric")!;
  assert.equal(c.title, "DC11");
  assert.equal(c.sourceTag, "OSM");
  assert.equal(c.sourceUrl, "https://www.openstreetmap.org/way/10");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f.Operator, "Equinix");
  assert.match(f["Nearest mapped high-voltage substation"], /^Beaumeade, 230 kV \/ 34\.5 kV, transmission substation: 640 m away \(nearest mapped, not a confirmed feed; ≥100 kV/);
  assert.match(f["Nearest mapped substation (any)"], /^unnamed, minor distribution substation: 120 m away \(nearest mapped, not a confirmed feed; often a local distribution substation\)/);
  assert.deepEqual(c.stats[0], { label: "HV substation", value: "640 m" });
  assert.equal(c.stats.length, 2, "two chips: they fit a 390 px card");
  const same = dataCenterDetail(0, { ...DOC, rows: [{ ...DOC.rows![0], sub: DOC.rows![0].subhv }] }, "metric")!;
  assert.equal(same.facts.find((x) => x.label === "Nearest mapped substation (any)")?.value, "the high-voltage substation above");
  assert.match(f.Position, /inside the building or site outline/);
  assert.match(f["Mapped footprint"], /6,000 m²/);
  assert.equal(f["Last edit in OSM"], "2026-01-01");
  assert.match(f.Source, /© OpenStreetMap contributors, ODbL.*2026-12-15/);
  assert.ok(c.body.includes(DC_COVERAGE_NOTE) && /ODbL/.test(c.body));
  const imp = dataCenterDetail(0, DOC, "imperial")!;
  const fi = Object.fromEntries(imp.facts.map((x) => [x.label, x.value]));
  assert.match(fi["Nearest mapped high-voltage substation"], /2100 ft away/);
  assert.match(fi["Mapped footprint"], /64,600 sq ft/);
  const p = dataCenterDetail(1, DOC, "metric")!;
  const fp = Object.fromEntries(p.facts.map((x) => [x.label, x.value]));
  assert.equal(p.title, "Data center (unnamed in OSM)");
  assert.equal(fp.Operator, "not in OSM");
  assert.doesNotMatch(JSON.stringify([c, p]), /RAW|research\/|\.md/, "no working notes on the card");
  assert.match(fp.Position, /^39\.01800, -77\.48000 — position approximate: a single point placed by a mapper, with no building outline/);
  assert.match(fp["Nearest mapped substation (any)"], /^none mapped within 5\.0 km$/);
  assert.match(fp["Nearest mapped high-voltage substation"], /^none mapped within 5\.0 km/);
  assert.equal(dataCenterDetail(9, DOC), null);
});

test("helpers", () => {
  assert.equal(osmUrl("n5"), "https://www.openstreetmap.org/node/5");
  assert.equal(osmUrl("r7"), "https://www.openstreetmap.org/relation/7");
  assert.equal(osmUrl("x"), null);
  assert.equal(voltageWords("400000"), "400 kV");
  assert.equal(voltageWords("medium"), "medium");
  assert.equal(voltageWords(undefined), null);
  assert.equal(distWords(1500, "metric"), "1.5 km");
  assert.equal(distWords(1500, "imperial"), "0.9 mi");
  assert.equal(fmtSquareMeters(450, "metric"), "450 m²");
  assert.equal(fmtSquareMeters(null, "metric"), "no data");
});

test("status note: counts, data age and the coverage caveat (Law V)", () => {
  const s = dataCenterStatusNote(DOC, "metric");
  assert.match(s, /^3 data centers mapped in OSM \(1 with an operator; 1 with a mapped high-voltage substation within 5\.0 km\)/);
  assert.match(s, /OSM data of 2026-12-15, snapshot built 2026-12-16/);
  assert.ok(s.endsWith(DC_COVERAGE_NOTE));
  assert.ok(DC_SUBSTATION_NOTE.includes("not a confirmed feed"));
});
