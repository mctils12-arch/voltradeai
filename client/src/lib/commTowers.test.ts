// Communication towers layer (client/src/lib/commTowers.ts). Run:
// npx tsx --test client/src/lib/commTowers.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  TOWER_CLASS_ORDER, TOWER_CLASS_ICON, TOWER_CLASS_LABEL, HEIGHT_CLASS_MIN_M, HEIGHT_CLASS_COLOR, COMM_TOWERS_MAX_FEATURES,
  COMM_TOWERS_LAYER_ID, COMM_TOWERS_SOURCE_ID, COMM_TOWERS_SOURCE_LAYER, COMM_TOWERS_ATTRIBUTION, COMM_TOWERS_FULL_ZOOM, COMM_TOWERS_TILES,
  NOT_IN_SOURCES, towerClass, heightClassOf, heightLegendRows, towerLayerDef, addTowerLayer, removeTowerLayer, towerDetail,
  towerStatusNote, shortDate, structureWords, ownerWords, registrationUrl, type TowerMeta,
} from "./commTowers.ts";
import { iconNames } from "./mapIcons.ts";
import { creditsIn } from "./credits.ts";
import { tilePath } from "./tilePath.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const meta: TowerMeta & Record<string, unknown> = JSON.parse(readFileSync(path.resolve(here, "../../public/tiles/comm_towers.meta.json"), "utf8"));
const TILES = path.resolve(here, "../../public/tiles/comm_towers.pmtiles");
const BUILD_PY = readFileSync(path.resolve(here, "../../../scripts/comm_towers_build.py"), "utf8");
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

// a z9 (full) feature as the tiles carry it, and a low-zoom (overview) one
const FULL = { r: "1330784", u: "2731294", s: "C", c: 0, ty: "LTOWER", h: 74.7, a: 1169.2, g: 1094.5, hc: 1, dc: "2026-07-22",
  fs: "2025-AEA-2220-OE", ml: "FAA AC 70/7460-1M, chapters 4, 8, 15", st: "VA", o: "ARRAY DIGITAL INFRASTRUCTURE, INC." };
const SLIM = { s: "G", c: 4, h: 330.7, hc: 3, zg: 0 };

test("SYMBOLS NOT DOTS: every structure class has its own registry glyph and label; colours by height are distinct", () => {
  const names = new Set(iconNames());
  for (const k of TOWER_CLASS_ORDER) {
    assert.ok(names.has(TOWER_CLASS_ICON[k]), `${k}: ${TOWER_CLASS_ICON[k]} not in the icon registry`);
    assert.ok(TOWER_CLASS_LABEL[k].length > 8);
  }
  assert.equal(new Set(TOWER_CLASS_ORDER.map((k) => TOWER_CLASS_ICON[k])).size, TOWER_CLASS_ORDER.length);
  assert.equal(new Set(HEIGHT_CLASS_COLOR).size, HEIGHT_CLASS_COLOR.length);
  assert.equal(HEIGHT_CLASS_COLOR.length, HEIGHT_CLASS_MIN_M.length);
});

test("classes, height classes, cap and full zoom equal the build script's and the meta file's", () => {
  assert.deepEqual(meta.class_order, [...TOWER_CLASS_ORDER]);
  assert.deepEqual(meta.height_classes_m, [...HEIGHT_CLASS_MIN_M]);
  assert.match(BUILD_PY, new RegExp(`^MAX_FEATURES = ${COMM_TOWERS_MAX_FEATURES}\\b`, "m"));
  assert.match(BUILD_PY, new RegExp(`^FULL_ZOOM = ${COMM_TOWERS_FULL_ZOOM}\\b`, "m"));
  assert.match(BUILD_PY, /-l", "towers"/);
  assert.equal(COMM_TOWERS_SOURCE_LAYER, "towers");
});

test("the committed build: within the cap, only built or granted, counts add up, archive small enough to commit", () => {
  const s = meta.summary!;
  assert.ok((s.count || 0) > 100000 && (s.count || 0) <= COMM_TOWERS_MAX_FEATURES, String(s.count));
  assert.equal((s.by_status?.constructed || 0) + (s.by_status?.granted || 0), s.count);
  assert.equal(Object.values(s.by_class || {}).reduce((a, b) => a + (b || 0), 0), s.count);
  assert.match(String(meta.source_date), /^\d{4}-\d{2}-\d{2}$/);
  const size = statSync(TILES).size;
  assert.ok(size < 20_000_000, `archive ${size} bytes`);
  assert.equal(tilePath(COMM_TOWERS_TILES), "/tiles/comm_towers.pmtiles", "served from the repo, not the bucket");
});

test("height classes and legend rows go through the units formatters", () => {
  assert.equal(heightClassOf(30), 0);
  assert.equal(heightClassOf(61), 1);
  assert.equal(heightClassOf(60.9), 0);
  assert.equal(heightClassOf(200), 2);
  assert.equal(heightClassOf(627.8), 3);
  assert.equal(heightClassOf(null), 0);
  const imp = heightLegendRows("imperial").map((r) => r.label).join(" | ");
  const met = heightLegendRows("metric").map((r) => r.label).join(" | ");
  assert.match(imp, /^Under 200 ft tall \| 200 ft to 500 ft \| 500 ft to 1000 ft \| 1000 ft and taller$/);
  assert.match(met, /61 m/); assert.match(met, /305 m and taller/);
  assert.doesNotMatch(imp, / m\b/);
});

test("layer def is style-spec valid: one symbol layer, glyph by class, colour by height, granted faded", () => {
  const style = { version: 8, sources: { [COMM_TOWERS_SOURCE_ID]: { type: "vector", tiles: ["https://x/{z}/{x}/{y}.pbf"] } }, layers: [towerLayerDef()] };
  assert.deepEqual(validateStyleMin(style as never), []);
  const l = towerLayerDef() as { type: string; layout: Record<string, unknown>; paint: Record<string, unknown> };
  assert.equal(l.type, "symbol");
  for (const k of TOWER_CLASS_ORDER) assert.match(JSON.stringify(l.layout["icon-image"]), new RegExp(TOWER_CLASS_ICON[k]));
  assert.match(JSON.stringify(l.paint["icon-opacity"]), /"G"/);
  for (const c of HEIGHT_CLASS_COLOR) assert.match(JSON.stringify(l.paint["icon-color"]), new RegExp(c));
});

test("added and torn down (Law IV), and the attribution is registered", () => {
  const layers = new Map<string, unknown>(), sources = new Map<string, unknown>();
  const map = { getSource: (i: string) => sources.get(i), addSource: (i: string, s: unknown) => { sources.set(i, s); },
    removeSource: (i: string) => { sources.delete(i); }, getLayer: (i: string) => layers.get(i),
    addLayer: (d: { id: string }) => { layers.set(d.id, d); }, removeLayer: (i: string) => { layers.delete(i); } };
  addTowerLayer(map, "https://example.test/tiles/comm_towers.pmtiles");
  addTowerLayer(map, "https://example.test/tiles/comm_towers.pmtiles"); // idempotent
  assert.ok(layers.has(COMM_TOWERS_LAYER_ID) && sources.has(COMM_TOWERS_SOURCE_ID));
  assert.match(JSON.stringify(sources.get(COMM_TOWERS_SOURCE_ID)), /pmtiles:\/\/https:\/\/example\.test/);
  assert.ok(removeTowerLayer(map));
  assert.equal(layers.size + sources.size, 0);
  const ids = creditsIn(COMM_TOWERS_ATTRIBUTION).map((c) => c.id);
  assert.ok(ids.includes("fcc-asr"), ids.join(","));
});

test("full card: every requested field, heights in the user's units, registration link from the USI, no filler", () => {
  const c = towerDetail(FULL, meta, "imperial");
  const f = facts(c);
  assert.equal(c.title, "Antenna structure 1330784");
  assert.equal(f.Owner, "ARRAY DIGITAL INFRASTRUCTURE, INC.");
  assert.match(f["Overall height above ground"], /^245 ft$/);
  assert.match(f["Height above mean sea level"], /ft$/);
  assert.match(f["Ground elevation"], /ft$/);
  assert.equal(f["FAA study number"], "2025-AEA-2220-OE");
  assert.match(f["Painting and lighting"], /70\/7460-1M/);
  assert.equal(f["Date constructed"], "2026-07-22");
  assert.match(f.Structure, /Lattice tower \(LTOWER\)/);
  assert.match(f.Position, /NAD83/);
  assert.match(f.Source, new RegExp(String(meta.source_date)));
  assert.equal(c.links[0].href, "https://wireless2.fcc.gov/UlsApp/AsrSearch/asrRegistration.jsp?regKey=2731294");
  assert.ok(c.stats.some((s) => s.label === "FCC file" && s.value === shortDate(meta.source_date)), "data age chip (Law V)");
  assert.equal(shortDate("2026-12-13"), "Dec 13");
  assert.match(facts(towerDetail(FULL, meta, "metric"))["Overall height above ground"], /^75 m$/);
  assert.ok(!/\bundefined\b|NaN|\bnull\b/.test(JSON.stringify(c)));
});

test("overview card at low zoom says what it lacks; granted and array positions are labelled", () => {
  const c = towerDetail(SLIM, meta, "metric");
  const f = facts(c);
  assert.equal(c.title, "Antenna structure");
  assert.match(f.More, new RegExp(`level ${COMM_TOWERS_FULL_ZOOM}`));
  assert.match(f.Status, /not yet reported built/);
  assert.match(f.Position, /approximate/);
  assert.equal(f.Owner, undefined);
  assert.ok(!/\bundefined\b|NaN|\bnull\b/.test(JSON.stringify(c)));
});

test("privacy: individuals are never named; codes in words", () => {
  assert.equal(ownerWords({ oc: 1 }), "Individual owner (name not shown)");
  assert.match(ownerWords({ oc: 2 }), /^Owner not shown/);
  assert.equal(ownerWords({}), NOT_IN_SOURCES);
  assert.equal(towerClass(99), "other");
  assert.equal(towerClass("2"), "mono");
  assert.equal(structureWords("3TA2"), "Tower 2 of a 3-tower antenna array (3TA2)");
  assert.equal(structureWords("2GTA1"), "Tower 1 of a 2-guyed tower antenna array (2GTA1)");
  assert.equal(structureWords(""), null);
  assert.equal(registrationUrl({ u: "12; drop" }), null);
});

test("status note: counts, the FCC file date, privacy rule", () => {
  const n = towerStatusNote(meta, "imperial");
  assert.match(n, /FCC weekly file of \d{4}-\d{2}-\d{2}/);
  assert.match(n, /granted and faded/);
  assert.match(n, /organisation/);
  assert.match(n, /tallest \d+ ft/);
});

test("a tower standing in another state than its record names is called uncertain, others are not", () => {
  const bad = towerDetail({ r: "1029242", s: "C", c: 0, st: "KS", h: 90 });
  assert.match(bad.subtitle, /location uncertain/);
  assert.match(bad.body, /record says KS/);
  assert.doesNotMatch(towerDetail({ r: "1240696", s: "C", c: 0, st: "AK", h: 24 }).subtitle, /uncertain/);
});
