// Offshore platforms layer helpers (client/src/lib/offshorePlatforms.ts). Run:
// npx tsx --test client/src/lib/offshorePlatforms.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames } from "./mapIcons.ts";
import {
  PLATFORM_KIND_ORDER, PLATFORM_STATUS_ORDER, PLATFORM_KIND_ICON, PLATFORM_KIND_LABEL, PLATFORM_STATUS_COLOR,
  PLATFORM_MAX_FEATURES, PLATFORM_LAYER_ID, PLATFORM_SOURCE_ID, NOT_IN_SOURCES, platformLayerDef, platformIconExpression,
  platformColorExpression, addPlatformLayer, removePlatformLayer, platformDetail, platformStatusNote,
} from "./offshorePlatforms.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILE = path.resolve(here, "../../public/platforms/offshore_platforms.json");
const doc = JSON.parse(readFileSync(FILE, "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("every kind is a registry symbol with a label; every status a distinct colour", () => {
  const names = iconNames();
  for (const k of PLATFORM_KIND_ORDER) {
    assert.ok(names.includes(PLATFORM_KIND_ICON[k]), `${PLATFORM_KIND_ICON[k]} not in the icon registry`);
    assert.ok(PLATFORM_KIND_LABEL[k].length > 5);
  }
  assert.equal(new Set(PLATFORM_KIND_ORDER.map((k) => PLATFORM_KIND_ICON[k])).size, PLATFORM_KIND_ORDER.length);
  assert.equal(new Set(PLATFORM_STATUS_ORDER.map((s) => PLATFORM_STATUS_COLOR[s])).size, PLATFORM_STATUS_ORDER.length);
});

test("the map expressions are built from the same tables the legend renders", () => {
  const icon = platformIconExpression() as unknown[];
  for (const k of PLATFORM_KIND_ORDER) assert.equal(icon[icon.indexOf(k) + 1], PLATFORM_KIND_ICON[k]);
  const color = platformColorExpression() as unknown[];
  for (const s of PLATFORM_STATUS_ORDER) assert.equal(color[color.indexOf(s) + 1], PLATFORM_STATUS_COLOR[s]);
});

test("the layer is a symbol layer that passes the MapLibre style spec and declutters below its zoom", () => {
  const def = platformLayerDef() as { type: string; layout: Record<string, unknown> };
  assert.equal(def.type, "symbol");
  assert.deepEqual(def.layout["icon-allow-overlap"], ["step", ["zoom"], false, 7, true]);
  assert.deepEqual(def.layout["icon-ignore-placement"], ["step", ["zoom"], false, 7, true]);
  const style = { version: 8 as const, sources: { [PLATFORM_SOURCE_ID]: { type: "geojson" as const, data: { type: "FeatureCollection", features: [] } } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off)", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addPlatformLayer(map, { type: "FeatureCollection", features: [] });
  addPlatformLayer(map, { type: "FeatureCollection", features: [] });
  assert.deepEqual([...layers.keys()], [PLATFORM_LAYER_ID]);
  assert.equal(removePlatformLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("the committed file: under the cap and the size line, every feature typed, counts match", () => {
  assert.ok(doc.features.length <= PLATFORM_MAX_FEATURES);
  assert.ok(statSync(FILE).size < 4 * 1024 * 1024);
  assert.equal(doc.count, doc.features.length);
  assert.deepEqual(doc.kind_order, [...PLATFORM_KIND_ORDER]);
  assert.deepEqual(doc.status_order, [...PLATFORM_STATUS_ORDER]);
  const bySrc: Record<string, number> = {};
  for (const f of doc.features) {
    const p = f.properties;
    assert.ok((PLATFORM_KIND_ORDER as readonly string[]).includes(p.k), `kind ${p.k}`);
    assert.ok((PLATFORM_STATUS_ORDER as readonly string[]).includes(p.st), `status ${p.st}`);
    assert.ok(["boem", "sodir", "osm"].includes(p.s));
    const [lon, lat] = f.geometry.coordinates;
    assert.ok(Math.abs(lon) <= 180 && Math.abs(lat) <= 90);
    bySrc[p.s] = (bySrc[p.s] || 0) + 1;
  }
  assert.deepEqual(bySrc, doc.counts.by_source);
});

test("card: a BOEM complex states what it is, where its facts come from, and what the register does not hold", () => {
  const c = platformDetail({ s: "boem", k: "floating", st: "standing", n: "GC 640 A", op: "Shell Offshore Inc.", ty: "Tension leg platform",
    ns: 1, in: "2002-03-01", dm: 1311, mn: "yes", hp: "yes", rf: "BOEM complex 23859", o: "way/123" }, "metric");
  const f = facts(c);
  assert.equal(c.title, "GC 640 A");
  assert.equal(f["What it is"], "Floating production unit (FPSO, semi, spar, TLP)");
  assert.equal(f.Operator, "Shell Offshore Inc. (BOEM)");
  // what no source states is one row, not a row each
  assert.equal(f["Not published"], "owners, what it produces, production volume (in the sources we use)");
  assert.ok(!Object.values(f).includes(NOT_IN_SOURCES));
  assert.match(f.Status, /no removal recorded/);
  assert.equal(f["Water depth"], "1311 m (BOEM, published in feet)");
  assert.equal(facts(platformDetail({ s: "boem", k: "fixed", dm: 1311 }, "imperial"))["Water depth"], "4301 ft (BOEM, published in feet)");
  assert.equal(f["Installed / start-up"], "2002");
  assert.match(c.body, /openstreetmap\.org\/way\/123/);
  assert.match(c.body, /NAD27/);
  assert.match(c.body, /Mobile drilling rigs are not shown/);
  assert.ok(!/\bunknown\b|NaN|undefined|\bnull\b/i.test(JSON.stringify(c)));
});

test("card: Sodir and OSM records name their own sources; no production figure is ever made up", () => {
  const s = platformDetail({ s: "sodir", k: "subsea", st: "in_service", n: "BLANE", ph: "In Service", op: "Repsol Norge AS",
    fn: "Oil Producer", u: "https://factpages.sodir.no/facility/pageview/fixed/all/373068", fd: "BLANE", dm: 74 }, "metric");
  const fs = facts(s);
  assert.equal(fs.Status, "In Service (Sodir)");
  assert.equal(fs["What it produces"], "Oil Producer (Sodir functions)");
  assert.equal(s.sourceUrl, "https://factpages.sodir.no/facility/pageview/fixed/all/373068");
  assert.match(s.body, /NLOD/);
  const o = platformDetail({ s: "osm", k: "unstated", st: "inactive", pr: "oil and gas", o: "node/9" }, "metric");
  const fo = facts(o);
  assert.equal(o.title, "Platform, structure type not stated");
  assert.equal(fo["What it produces"], "oil and gas (OSM)");
  assert.match(fo["Not published"], /operator/);
  assert.equal(o.sourceUrl, "https://www.openstreetmap.org/node/9");
  for (const c of [s, o]) { assert.equal(facts(c)["Production volume"], undefined); assert.match(facts(c)["Not published"], /production volume/); }
});

test("status line carries counts by source and the data's age (Law V)", () => {
  const n = platformStatusNote(doc);
  assert.match(n, /BOEM \d/);
  assert.match(n, /Sodir \d/);
  assert.match(n, /OSM as of \d{4}-\d{2}-\d{2}/);
  assert.match(n, /Mobile drilling rigs not shown/);
});
