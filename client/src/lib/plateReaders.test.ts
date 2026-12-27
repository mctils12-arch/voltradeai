// License plate readers layer (client/src/lib/plateReaders.ts). Run:
// npx tsx --test client/src/lib/plateReaders.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  READER_MAKER_ORDER, READER_MAKER_COLOR, READER_MAKER_LABEL, READER_FACING_ORDER, READER_FACING_ICON, READER_FACING_LABEL,
  PLATE_READERS_MAX_FEATURES, PLATE_READERS_ALL_FROM_ZOOM, PLATE_READERS_SOURCE_ID, PLATE_READERS_LAYER_ID,
  PLATE_READERS_SOURCE_LAYER, PLATE_READERS_TILES, PLATE_READERS_ATTRIBUTION, LOCATION_ONLY_NOTE, VOLUNTEER_NOTE, NOT_MAPPED,
  readerLayerDef, addReaderLayer, removeReaderLayer, readerDetail, readerStatusNote, facingWords, compassWord, osmNodeUrl, dateWords,
  type ReaderMeta,
} from "./plateReaders.ts";
import { iconNames } from "./mapIcons.ts";
import { creditsIn } from "./credits.ts";
import { tilePath } from "./tilePath.ts";
import { CAMERA_LAYER_PREFIX } from "./cameras.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");
const meta: ReaderMeta & { maker_order?: string[]; zoom?: { all_from: number } } =
  JSON.parse(readFileSync(path.join(root, "client/public/tiles/plate_readers.meta.json"), "utf8"));
const BUILD_PY = readFileSync(path.join(root, "scripts/plate_readers_build.py"), "utf8");
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

const FULL = { id: 14101990001, mf: "Flock Safety", mk: "flock", md: "Falcon", op: "Example Police Department", d: 270, ed: "2026-08-18" };
const BARE = { id: 42, mk: "none" };

test("SYMBOLS NOT DOTS: each facing kind has its own registry glyph; maker colours are distinct", () => {
  const names = new Set(iconNames());
  for (const k of READER_FACING_ORDER) { assert.ok(names.has(READER_FACING_ICON[k]), k); assert.ok(READER_FACING_LABEL[k]); }
  assert.equal(new Set(READER_FACING_ORDER.map((k) => READER_FACING_ICON[k])).size, READER_FACING_ORDER.length);
  assert.equal(new Set(READER_MAKER_ORDER.map((k) => READER_MAKER_COLOR[k])).size, READER_MAKER_ORDER.length);
  for (const k of READER_MAKER_ORDER) assert.ok(READER_MAKER_LABEL[k]);
});

test("maker order, cap, zoom and source layer equal the build's", () => {
  assert.deepEqual(meta.maker_order, [...READER_MAKER_ORDER]);
  assert.equal(meta.zoom?.all_from, PLATE_READERS_ALL_FROM_ZOOM);
  assert.match(BUILD_PY, new RegExp(`^MAX_FEATURES = ${PLATE_READERS_MAX_FEATURES}\\b`, "m"));
  assert.ok(BUILD_PY.includes(`"-l", "${PLATE_READERS_SOURCE_LAYER}"`));
  assert.equal(tilePath(PLATE_READERS_TILES), "/tiles/plate_readers.pmtiles", "served from the repo, not the bucket");
});

test("layer def is style-spec valid and turns the icon to the mapped facing", () => {
  const style = { version: 8, sources: { [PLATE_READERS_SOURCE_ID]: { type: "vector", tiles: ["https://x/{z}/{x}/{y}.pbf"] } }, layers: [readerLayerDef()] };
  assert.deepEqual(validateStyleMin(style as never), []);
  const l = readerLayerDef() as { layout: Record<string, unknown> };
  assert.match(JSON.stringify(l.layout["icon-rotate"]), /"d"/);
  assert.equal(l.layout["icon-rotation-alignment"], "map");
  for (const k of READER_FACING_ORDER) assert.ok(JSON.stringify(l.layout["icon-image"]).includes(READER_FACING_ICON[k]));
});

test("added once and torn down (Law IV); the OSM and DeFlock credits are both on screen", () => {
  const layers = new Map<string, unknown>(), sources = new Map<string, unknown>();
  const map = { getSource: (i: string) => sources.get(i), addSource: (i: string, s: unknown) => { sources.set(i, s); },
    removeSource: (i: string) => { sources.delete(i); }, getLayer: (i: string) => layers.get(i),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (i: string) => { layers.delete(i); } };
  addReaderLayer(map, "https://example.test/tiles/plate_readers.pmtiles");
  addReaderLayer(map, "https://example.test/tiles/plate_readers.pmtiles");
  assert.ok(layers.has(PLATE_READERS_LAYER_ID) && sources.has(PLATE_READERS_SOURCE_ID));
  assert.ok(removeReaderLayer(map));
  assert.equal(layers.size + sources.size, 0);
  const c = creditsIn(PLATE_READERS_ATTRIBUTION);
  for (const id of ["openstreetmap", "deflock"]) assert.equal(c.find((x) => x.id === id)?.on_screen, "required", id);
});

test("full card: maker, model, operator, facing, last edit, OSM link, and what it is not", () => {
  const c = readerDetail(FULL, meta);
  const f = facts(c);
  assert.equal(c.title, "Flock Safety license plate reader");
  assert.equal(f.Maker, "Flock Safety");
  assert.equal(f.Model, "Falcon");
  assert.equal(f.Operator, "Example Police Department");
  assert.equal(f.Faces, "west (270°)");
  assert.equal(f["Last edited in OpenStreetMap"], "Aug 18, 2026");
  assert.ok(f.Source.includes(`data of ${dateWords(meta.osm_base)}`), "data age (Law V)");
  assert.equal(c.links[0].href, "https://www.openstreetmap.org/node/14101990001");
  assert.ok(c.body.includes(LOCATION_ONLY_NOTE) && c.body.includes(VOLUNTEER_NOTE));
  assert.match(c.subtitle, /location only, no live view$/);
  assert.equal(c.peek, "Faces west · location only");
  assert.match(LOCATION_ONLY_NOTE, /no live view and no plate data/);
});

test("bare card says what is not mapped; no filler", () => {
  const c = readerDetail(BARE, null);
  const f = facts(c);
  assert.equal(c.title, "License plate reader");
  assert.equal(f.Maker, NOT_MAPPED); assert.equal(f.Operator, NOT_MAPPED); assert.equal(f.Faces, NOT_MAPPED);
  assert.equal(f.Model, undefined);
  assert.ok(!/\bundefined\b|NaN|\bnull\b/.test(JSON.stringify(c)));
});

test("facing words: one, north as 0, several, an arc, junk", () => {
  assert.equal(facingWords({ d: 0 }), "north (0°)");
  assert.equal(facingWords({ ds: "90;270" }), "east (90°), west (270°)");
  assert.equal(facingWords({ d: 67.5, ds: "45-90" }), "between northeast (45°) and east (90°)");
  assert.equal(facingWords({ ds: "x" }), "x");
  assert.equal(compassWord(359), "north");
  assert.equal(osmNodeUrl({ id: "1/../x" }), null);
  assert.equal(dateWords("2026-13-01"), null);
});

test("status note: count, data date, volunteers, sample; 'All cameras' never switches it on", () => {
  const n = readerStatusNote(meta);
  assert.ok(n.startsWith(`${meta.summary!.count!.toLocaleString("en-US")} license plate readers`));
  assert.match(n, /data of [A-Z][a-z]{2} \d+, \d{4}/);
  assert.ok(n.includes(VOLUNTEER_NOTE) && n.includes(LOCATION_ONLY_NOTE));
  const reg = JSON.parse(readFileSync(path.join(root, "datacore/layers.json"), "utf8")) as { layers: { id: string; group: string; description: string }[] };
  const l = reg.layers.find((x) => x.id === "plate_readers")!;
  assert.equal(l.group, "cameras");
  assert.ok(!l.id.startsWith(CAMERA_LAYER_PREFIX));
  assert.ok(l.description.startsWith(meta.summary!.count!.toLocaleString("en-US")), "registry count matches the build");
});
