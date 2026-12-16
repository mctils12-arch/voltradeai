// 3D FAA airspace helpers (client/src/lib/airspace3d.ts). Run:
// npx tsx --test client/src/lib/airspace3d.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  AIRSPACE_CLASSES, AIRSPACE_CLASS_COLOR, AIRSPACE_CLASS_LABEL, AIRSPACE_ICON, AIRSPACE_SOURCE_ID, AIRSPACE_VOLUME_LAYER,
  AIRSPACE_FOOT_LAYER, AIRSPACE_FOOT_D_LAYER, AIRSPACE_RIM_LAYER, AIRSPACE_CLICK_LAYERS,
  volumeLayerDef, footprintLayerDefs, heightKeys, simplifyRing, lonLatToMerc, rimArcs, cycleInfo, airspaceStatusNote,
  airspaceCard, addAirspaceLayers, removeAirspaceLayers, redatumAirspace, drawnAirspaceDoc, dispose, fmtLimitFt, maxFeatures, vramBudget,
  type AirspaceDoc, type AirspaceProps,
} from "./airspace3d.ts";
import { iconNames } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const doc: AirspaceDoc = JSON.parse(readFileSync(path.resolve(here, "../../public/airspace/class_bcd.json"), "utf8"));

const sq = (lon: number, lat: number, d = 0.1) => [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]];
function props(over: Partial<AirspaceProps> = {}): AirspaceProps {
  return {
    oid: 1, cls: "B", name: "NEW YORK CLASS B", sector: "AREA E", ident: "JFK", icao: "KJFK", city: "NEW YORK", state: "NY",
    floor_ft: 1500, ceil_ft: 7000, floor_sfc: false, floor_basis: "msl", ceil_basis: "msl", ground_ft: 13,
    lo_raw: "1500 FT MSL", hi_raw: "7000 FT MSL (to and including)", hours: "H24", hours_rmk: null,
    base_m: 457.2, top_m: 2133.6, base_ag_m: 453.2, top_ag_m: 2129.6, ...over,
  };
}
const tiny = (ps: AirspaceProps[]): AirspaceDoc => ({
  type: "FeatureCollection",
  meta: { chart_cycle: "2026-10-29", next_chart_cycle: "2026-12-24", airac: "2611", counts: { B: 1, C: 0, D: 0 }, left_out: { not_us_class_bcd: 191, exclusion_area: 5 } },
  features: ps.map((p) => ({ type: "Feature" as const, properties: p, geometry: { type: "Polygon" as const, coordinates: [sq(-74, 40.6)] } })),
});

test("one colour and one label per class, FAA chart convention, a registered SDF symbol for the legend", () => {
  assert.equal(new Set(AIRSPACE_CLASSES.map((c) => AIRSPACE_CLASS_COLOR[c])).size, 3);
  assert.match(AIRSPACE_CLASS_LABEL.B, /blue/);
  assert.match(AIRSPACE_CLASS_LABEL.C, /magenta/);
  assert.match(AIRSPACE_CLASS_LABEL.D, /dashed/);
  assert.ok(iconNames().includes(AIRSPACE_ICON), "legend symbol comes from the map's own icon registry");
});

test("layer defs validate against the MapLibre style spec, in both datums", () => {
  for (const terrain of [false, true]) {
    const layers = [volumeLayerDef(terrain), ...footprintLayerDefs()];
    const errs = validateStyleMin({ version: 8, sources: { [AIRSPACE_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers } as never);
    assert.deepEqual(errs.map((e: { message: string }) => e.message), []);
  }
  // terrain on: heights above the field (MapLibre adds the terrain under the shape)
  assert.deepEqual(heightKeys(true), { base: "base_ag_m", top: "top_ag_m" });
  assert.deepEqual(heightKeys(false), { base: "base_m", top: "top_m" });
  const v = volumeLayerDef(true) as { paint: Record<string, unknown> };
  assert.deepEqual(v.paint["fill-extrusion-height"], ["get", "top_ag_m"]);
  // D's footprint is the dashed one, as on the chart
  const [solid, dashed] = footprintLayerDefs() as Array<{ id: string; paint: Record<string, unknown> }>;
  assert.equal(solid.id, AIRSPACE_FOOT_LAYER);
  assert.equal(dashed.id, AIRSPACE_FOOT_D_LAYER);
  assert.ok(Array.isArray(dashed.paint["line-dasharray"]) && !("line-dasharray" in solid.paint));
  assert.ok(AIRSPACE_CLICK_LAYERS.includes(AIRSPACE_VOLUME_LAYER));
  // ONE extrusion layer coloured by class (a translucent extrusion layer costs two full passes)
  const col = (volumeLayerDef(false) as { paint: Record<string, unknown> }).paint["fill-extrusion-color"] as unknown[];
  assert.equal(col[0], "match");
  for (const c of AIRSPACE_CLASSES) assert.ok(col.includes(AIRSPACE_CLASS_COLOR[c]));
});

test("Douglas-Peucker keeps the corners and drops collinear points", () => {
  const ring = [[0, 0], [0.5, 0], [1, 0], [1, 1], [0, 1], [0, 0]];
  assert.deepEqual(simplifyRing(ring, 0.01), [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]);
  assert.deepEqual(lonLatToMerc(0, 0), [0.5, 0.5]);
  const [x, y] = lonLatToMerc(-74, 40.7);
  assert.ok(x > 0.29 && x < 0.3 && y > 0.37 && y < 0.38);
});

test("rims: a surface-floored shelf gets only its ceiling rim; heights follow the datum", () => {
  const sfc = props({ oid: 1, floor_ft: 0, floor_sfc: true, floor_basis: "surface", base_m: 0, base_ag_m: 0 });
  const shelf = props({ oid: 2 });
  const flat = rimArcs(tiny([sfc, shelf]), null);
  assert.equal(flat.length, 3, "1 ceiling rim + floor and ceiling rims");
  assert.equal(flat[0].pts[2], Math.fround(2133.6));
  assert.equal(flat[1].pts[2], Math.fround(457.2));
  // terrain on with 2x exaggeration: field elevation x exag + height above the field
  const t = rimArcs(tiny([shelf]), 2);
  assert.ok(Math.abs(t[0].pts[2] - (13 * 0.3048 * 2 + 453.2)) < 0.01);
});

test("cycle: states the chart date and AIRAC, and says so once the next chart date passes", () => {
  const before = cycleInfo(tiny([]).meta, Date.parse("2026-12-16T12:00:00Z"));
  assert.match(before.text, /2026-10-29 \(AIRAC 2611\); next chart date 2026-12-24/);
  assert.equal(before.superseded, false);
  const after = cycleInfo(tiny([]).meta, Date.parse("2026-12-25T00:00:00Z"));
  assert.equal(after.superseded, true);
  assert.match(after.text, /may be one cycle old/);
  assert.equal(cycleInfo({}, 0).text, "chart cycle not stated by the source");
});

test("status line counts, cycle and the shapes left out", () => {
  const s = airspaceStatusNote(tiny([props()]), Date.parse("2026-12-16T12:00:00Z"), 1);
  assert.match(s, /Class B 1 · C 0 · D 0/);
  assert.match(s, /191 foreign shapes/);
  assert.match(s, /5 VFR-corridor exclusions/);
  assert.match(s, /not for navigation/);
});

test("card: feet (aviation convention), the FAA's raw words, field elevation, cycle, and the cake under the click", () => {
  const p = props();
  const other = props({ oid: 9, sector: "AREA A", floor_ft: 0, floor_sfc: true });
  const c = airspaceCard(p, tiny([p]).meta, { nowMs: Date.parse("2026-12-16T12:00:00Z"), terrainOn: false, others: [p, other, { ...other, oid: 10 }], units: "metric" });
  assert.deepEqual(c.stats.map((s) => s.value), ["B", "1,500 ft", "7,000 ft"]);
  assert.deepEqual(c.stats.map((s) => s.label), ["Class", "Floor MSL", "Ceiling MSL"]);
  for (const s of c.stats) assert.ok(s.value.length <= 9, `chip "${s.value}" fits a 390 px phone`);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Floor (FAA)"], "1500 FT MSL");
  assert.equal(f["Ceiling (FAA)"], "7000 FT MSL (to and including)");
  assert.equal(f["In your units"], "457 m to 2134 m MSL");
  assert.match(f["Field elevation"], /^13 ft MSL/);
  assert.match(f["Cycle"], /AIRAC 2611/);
  assert.equal(f["Also at this point"], "B Surface – 7,000 ft MSL (AREA A)", "deduped, never itself");
  assert.match(c.body, /Not for navigation/);
  const t = airspaceCard(props({ ground_ft: null }), {}, { nowMs: 0, terrainOn: true });
  const ft = Object.fromEntries(t.facts.map((x) => [x.label, x.value]));
  assert.equal(ft["Field elevation"], "not published for this airport");
  assert.match(ft["Drawn at"], /above the field elevation/);
  assert.equal(fmtLimitFt(0, true), "Surface");
});

test("add / remove / dispose leave nothing behind (Law IV teardown)", () => {
  const sources = new Map<string, unknown>();
  const layers = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id),
    addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.get(id),
    addLayer: (d: { id: string }) => { layers.set(d.id, d); },
    removeLayer: (id: string) => { layers.delete(id); },
    setPaintProperty: (id: string, name: string, value: unknown) => { paints.push([id, name, value]); },
  };
  const paints: Array<[string, string, unknown]> = [];
  assert.equal(redatumAirspace(map, null), false, "nothing drawn: the caller must load");
  assert.equal(addAirspaceLayers(map, tiny([props()]), null), 1);
  assert.ok(layers.has(AIRSPACE_RIM_LAYER) && layers.has(AIRSPACE_VOLUME_LAYER) && sources.has(AIRSPACE_SOURCE_ID));
  // re-datum in place (terrain toggled): paint properties only, same source, no new layers
  assert.ok(drawnAirspaceDoc());
  assert.equal(redatumAirspace(map, 1.5), true);
  assert.equal(layers.size, 4);
  assert.deepEqual(paints.filter((p) => p[0] === AIRSPACE_VOLUME_LAYER).map((p) => JSON.stringify(p[2])), ['["get","base_ag_m"]', '["get","top_ag_m"]']);
  // a fresh add replaces, never stacks
  addAirspaceLayers(map, tiny([props()]), 1.5);
  assert.equal(layers.size, 4);
  removeAirspaceLayers(map);
  assert.equal(layers.size, 0);
  assert.equal(sources.size, 0);
  addAirspaceLayers(map, tiny([props()]), null);
  dispose();
  assert.equal(layers.size, 0);
  assert.equal(drawnAirspaceDoc(), null);
  dispose(); // idempotent
});

test("Law IV declarations and the committed bake fit them", () => {
  assert.ok(maxFeatures >= doc.features.length, "the cap is a runaway guard, not a silent cut of today's data");
  assert.ok(vramBudget > 0 && vramBudget <= 64);
  for (const f of doc.features.slice(0, 50)) {
    const p = f.properties;
    assert.ok(AIRSPACE_CLASSES.includes(p.cls));
    assert.ok(p.top_m > p.base_m);
  }
  // real check against the chart: the LAX Class B tops out at 10,000 ft MSL ("100/SFC" on the TAC)
  const lax = doc.features.filter((f) => f.properties.name === "LOS ANGELES CLASS B");
  assert.ok(lax.length > 5 && lax.every((f) => f.properties.ceil_ft === 10000));
  assert.ok(airspaceStatusNote(doc, Date.parse("2026-12-16T12:00:00Z"), doc.features.length).includes("AIRAC"));
});
