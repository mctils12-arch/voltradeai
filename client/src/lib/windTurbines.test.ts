// Wind turbines layer (client/src/lib/windTurbines.ts). Run:
// npx tsx --test client/src/lib/windTurbines.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  TURBINE_KIND_ORDER, TURBINE_KIND_ICON, TURBINE_KIND_LABEL, CAP_CLASS_ORDER, CAP_CLASS_COLOR, CAP_CLASS_LABEL,
  WIND_TURBINES_MAX_FEATURES, WIND_TURBINES_LAYER_ID, WIND_TURBINES_SOURCE_ID, WIND_TURBINES_SOURCE_LAYER, WIND_TURBINES_ZOOMS,
  WIND_TURBINES_ATTRIBUTION, NOT_IN_SOURCES, turbineLayerDef, turbineIconExpression, turbineColorExpression, addTurbineLayer,
  removeTurbineLayer, turbineDetail, turbineStatusNote, capClassOf, projectName, fmtCapacity, type TurbineMeta,
} from "./windTurbines.ts";
import { iconNames } from "./mapIcons.ts";
import { creditsIn } from "./credits.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const META = path.resolve(here, "../../public/tiles/wind_turbines.meta.json");
const TILES = path.resolve(here, "../../public/tiles/wind_turbines.pmtiles");
const meta: TurbineMeta & Record<string, any> = JSON.parse(readFileSync(META, "utf8"));
const BUILD_PY = readFileSync(path.resolve(here, "../../../scripts/wind_turbines_build.py"), "utf8");
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("SYMBOLS NOT DOTS: one registry glyph per kind, all distinct and none is the wind PLANT glyph", () => {
  const names = new Set(iconNames());
  for (const k of TURBINE_KIND_ORDER) {
    assert.ok(names.has(TURBINE_KIND_ICON[k]), `${k}: ${TURBINE_KIND_ICON[k]} not in the icon registry`);
    assert.ok(TURBINE_KIND_LABEL[k].length > 8);
  }
  assert.equal(new Set(TURBINE_KIND_ORDER.map((k) => TURBINE_KIND_ICON[k])).size, TURBINE_KIND_ORDER.length);
  assert.ok(!TURBINE_KIND_ORDER.some((k) => TURBINE_KIND_ICON[k] === "vt-wind"), "a turbine is not a power plant");
  const e = turbineIconExpression() as unknown[];
  for (const k of TURBINE_KIND_ORDER) assert.equal(e[e.indexOf(k) + 1], TURBINE_KIND_ICON[k]);
});

test("colour = capacity class, from one table the legend also reads; the build's order matches", () => {
  assert.equal(new Set(CAP_CLASS_ORDER.map((c) => CAP_CLASS_COLOR[c])).size, CAP_CLASS_ORDER.length);
  const e = turbineColorExpression() as unknown[];
  for (const c of CAP_CLASS_ORDER) {
    assert.match(CAP_CLASS_COLOR[c], /^#[0-9a-f]{6}$/i);
    assert.ok(CAP_CLASS_LABEL[c].length > 4);
    assert.equal(e[e.indexOf(c) + 1], CAP_CLASS_COLOR[c]);
  }
  assert.deepEqual(meta.capacity_class_order, [...CAP_CLASS_ORDER]);
  assert.deepEqual(meta.kind_order, [...TURBINE_KIND_ORDER]);
});

test("capClassOf mirrors the build's class bounds", () => {
  assert.equal(capClassOf(null), "unk");
  assert.equal(capClassOf(-9999), "unk");
  assert.equal(capClassOf(660), "lt1");
  assert.equal(capClassOf(1000), "1to2");
  assert.equal(capClassOf(2300), "2to3");
  assert.equal(capClassOf(3999), "3to4");
  assert.equal(capClassOf(4200), "4to6");
  assert.equal(capClassOf(6000), "ge6");
  assert.equal(capClassOf(14000), "ge6");
});

test("one symbol layer on the vector source, valid under the MapLibre style spec", () => {
  const def = turbineLayerDef() as { type: string; "source-layer": string };
  assert.equal(def.type, "symbol");
  assert.equal(def["source-layer"], WIND_TURBINES_SOURCE_LAYER);
  const style = { version: 8 as const, sources: { [WIND_TURBINES_SOURCE_ID]: { type: "vector" as const, url: "pmtiles://x" } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off); a gone style is not an error", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, Record<string, unknown>>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s as Record<string, unknown>); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addTurbineLayer(map, "http://x/tiles/wind_turbines.pmtiles");
  addTurbineLayer(map, "http://x/tiles/wind_turbines.pmtiles");
  assert.deepEqual([...layers.keys()], [WIND_TURBINES_LAYER_ID]);
  assert.equal(sources.get(WIND_TURBINES_SOURCE_ID)?.url, "pmtiles://http://x/tiles/wind_turbines.pmtiles");
  assert.equal(removeTurbineLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
  const broken = { ...map, getLayer: () => { throw new Error("style gone"); } };
  assert.equal(removeTurbineLayer(broken), false);
});

test("Law IV: the declared cap equals the build's, the committed build is under it, the tiles are small enough to commit", () => {
  assert.match(BUILD_PY, new RegExp(`MAX_FEATURES = ${WIND_TURBINES_MAX_FEATURES}\\b`));
  assert.equal(meta.max_features, WIND_TURBINES_MAX_FEATURES);
  assert.ok((meta.summary?.count || 0) > 50000 && (meta.summary?.count || 0) <= WIND_TURBINES_MAX_FEATURES);
  assert.equal(meta.zoom.all_from, WIND_TURBINES_ZOOMS.allFrom);
  assert.equal(meta.zoom.max, WIND_TURBINES_ZOOMS.max);
  assert.ok(statSync(TILES).size < 15 * 1024 * 1024, "tiles under 15 MB");
});

test("the attribution is registered for the credits page", () => {
  assert.ok(creditsIn(WIND_TURBINES_ATTRIBUTION).length >= 1);
});

const confirmed = {
  id: 3123493, n: "25 Mile Creek", y: 2022, mf: "Vestas", md: "V150-4.2", kw: 4200, hh: 105, rd: 150, th: 180.1, st: "OK",
  co: "Ellis County", ca: 3, cl: 3, im: "2023-01-04", is: "Vantor", pn: 60, pc: 250, eia: 65511, faa: "40-097555", k: "onshore", c: "4to6",
};

test("card: every length goes through the unit formatters (metric and imperial)", () => {
  const m = facts(turbineDetail(confirmed, [-99.75696, 36.49125], meta, "metric"));
  assert.equal(m["Hub height"], "105 m");
  assert.equal(m["Rotor diameter"], "150 m");
  assert.equal(m["Total height (to blade tip)"], "180 m");
  const i = facts(turbineDetail(confirmed, [-99.75696, 36.49125], meta, "imperial"));
  assert.equal(i["Hub height"], "344 ft");
  assert.equal(i["Total height (to blade tip)"], "591 ft");
  assert.equal(m["Rated capacity"], "4,200 kW (4.2 MW)");
  assert.match(m["Turbine"], /Vestas V150-4\.2/);
  assert.match(m["Project"], /25 Mile Creek, 60 turbines, 250 MW/);
  assert.match(m["Location confidence"], /^3 of 3\. Full confidence/);
  assert.match(m["Position"], /36\.49125, -99\.75696.*10 m/);
  assert.match(m["Identifiers"], /USWTDB case 3123493 · EIA plant 65511 · FAA obstacle 40-097555/);
  assert.match(m["Source"], /public domain/);
});

test("card: provenance, licence and data age (release + read date) from the meta file", () => {
  const c = turbineDetail(confirmed, [-99.75696, 36.49125], meta, "metric");
  const f = facts(c);
  assert.ok(meta.release && f["Source"].includes(meta.release));
  assert.ok(meta.as_of && f["Source"].includes(`read ${meta.as_of}`));
  assert.equal(c.sourceTag, "USWTDB");
  assert.match(c.body, /10\.5066\/F7TX3DN0/);
  assert.ok(c.stats.length > 0 && c.stats.length <= 4);
});

test("card: an unconfirmed location says so first; missing values read 'not in our sources', never zero", () => {
  const c = turbineDetail({ id: 1, n: "unknown Torrance County", cl: 1, ca: 1, k: "unconfirmed", c: "unk" }, [-105.4, 34.2], meta, "metric");
  assert.equal(c.facts[0].label, "Position");
  assert.match(c.facts[0].value, /NOT confirmed/);
  const f = facts(c);
  assert.equal(f["Rated capacity"], NOT_IN_SOURCES);
  assert.equal(f["Hub height"], NOT_IN_SOURCES);
  assert.match(f["Project"], /Not identified by USWTDB \(no project name; area: Torrance County\)/);
  assert.match(c.subtitle, /NOT confirmed/);
  assert.equal(c.title, "Wind turbine");
});

test("card: offshore turbines say the basemap cannot check them", () => {
  const f = facts(turbineDetail({ ...confirmed, k: "offshore", of: 1 }, [-71.5, 41.1], meta, "metric"));
  assert.match(f["Offshore"], /no imagery at sea/);
  const fed = facts(turbineDetail({ id: 2, n: "unknown NA", k: "offshore", of: 1, cl: 3 }, [-71.1, 41.1], meta, "metric"));
  assert.equal(fed["Where"], "Federal offshore waters (no state)");
  assert.match(fed["Project"], /federal offshore waters/);
});

test("helpers: project names and capacities", () => {
  assert.deepEqual(projectName("unknown Bethel Census Area"), { name: null, unknownArea: "Bethel Census Area" });
  assert.deepEqual(projectName("Elk City"), { name: "Elk City", unknownArea: null });
  assert.equal(fmtCapacity(660), "660 kW (0.66 MW)");
  assert.equal(fmtCapacity(null), null);
});

test("status note: count, release, read date and the US-only coverage", () => {
  const s = turbineStatusNote(meta);
  assert.match(s, /US wind turbines/);
  assert.ok(s.includes(String(meta.as_of)));
  assert.match(s, /United States only/);
});
