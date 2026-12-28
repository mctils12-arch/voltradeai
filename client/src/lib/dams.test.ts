// US dams layer helpers (client/src/lib/dams.ts). Run:
// npx tsx --test client/src/lib/dams.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames, twoToneIcon } from "./mapIcons.ts";
import {
  DAM_KIND_ORDER, DAM_HAZARD_ORDER, DAM_KIND_ICON, DAM_KIND_LABEL, DAM_HAZARD_COLOR, DAM_HAZARD_LABEL, DAM_KIND_OF_TYPE,
  DAM_MAX_FEATURES, DAM_LAYER_ID, DAM_SOURCE_ID, DAM_SOURCE_LAYER, DAM_DECLUTTER_BELOW_ZOOM, DAM_ZOOMS, NOT_STATED,
  damLayerDef, damIconExpression, damColorExpression, addDamLayer, removeDamLayer, damDetail, damStatusNote,
  damKindOfType, damPositionConfidence, fmtStorage, fmtDischarge, compact,
} from "./dams.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const META = path.resolve(here, "../../public/tiles/dams.meta.json");
const TILES = path.resolve(here, "../../public/tiles/dams.pmtiles");
const meta = JSON.parse(readFileSync(META, "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
const HZ_FACT = "Hazard potential if the dam failed (not a condition rating)";

test("every kind is a registry symbol with a label; every hazard class a distinct colour and label", () => {
  const names = iconNames();
  for (const k of DAM_KIND_ORDER) {
    assert.ok(names.includes(DAM_KIND_ICON[k]), `${DAM_KIND_ICON[k]} not in the icon registry`);
    assert.ok(DAM_KIND_LABEL[k].length > 5);
  }
  assert.equal(new Set(DAM_KIND_ORDER.map((k) => DAM_KIND_ICON[k])).size, DAM_KIND_ORDER.length);
  assert.equal(new Set(DAM_HAZARD_ORDER.map((h) => DAM_HAZARD_COLOR[h])).size, DAM_HAZARD_ORDER.length);
  for (const h of DAM_HAZARD_ORDER) assert.ok(DAM_HAZARD_LABEL[h].length > 5);
});

test("the map expressions are built from the same tables the legend renders", () => {
  const icon = damIconExpression() as unknown[];
  for (const [ty, k] of Object.entries(DAM_KIND_OF_TYPE)) assert.equal(icon[icon.indexOf(ty) + 1], DAM_KIND_ICON[k]);
  assert.equal(icon[icon.length - 1], DAM_KIND_ICON.other);
  const color = damColorExpression() as unknown[];
  for (const h of DAM_HAZARD_ORDER) assert.equal(color[color.indexOf(h) + 1], DAM_HAZARD_COLOR[h]);
  // the picture drawn is the dam's type in its hazard colour, holding blue water: every colour must be #rrggbb
  const def = damLayerDef() as { layout: Record<string, unknown> };
  assert.deepEqual(def.layout["icon-image"], twoToneIcon(icon, color));
  for (const h of DAM_HAZARD_ORDER) assert.match(DAM_HAZARD_COLOR[h], /^#[0-9a-f]{6}$/i);
});

test("kind decode matches the build's table", () => {
  const py = readFileSync(path.resolve(here, "../../../scripts/dams_build.py"), "utf8");
  for (const [ty, k] of Object.entries(DAM_KIND_OF_TYPE)) assert.match(py, new RegExp(`"${ty}": "${k}"`));
  assert.equal(damKindOfType("Timber Crib"), "other");
  assert.equal(damKindOfType(undefined), "other");
  assert.deepEqual(meta.kind_order, [...DAM_KIND_ORDER]);
  assert.deepEqual(meta.hazard_order, [...DAM_HAZARD_ORDER]);
});

test("the layer is a vector symbol layer that passes the MapLibre style spec and declutters below its zoom", () => {
  const def = damLayerDef() as { type: string; "source-layer": string; layout: Record<string, unknown>; paint: Record<string, unknown> };
  assert.equal(def.type, "symbol");
  assert.equal(def["source-layer"], DAM_SOURCE_LAYER);
  assert.deepEqual(def.layout["icon-allow-overlap"], ["step", ["zoom"], false, DAM_DECLUTTER_BELOW_ZOOM, true]);
  const style = { version: 8 as const, sources: { [DAM_SOURCE_ID]: { type: "vector" as const, url: "pmtiles://x" } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
  assert.ok(Array.isArray(def.paint["icon-opacity"]), "approximate positions are drawn faded");
});

test("add then remove leaves nothing behind (teardown on toggle-off), and add is idempotent", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, { url?: string }>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s as { url?: string }); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addDamLayer(map, "https://x/tiles/dams.pmtiles");
  addDamLayer(map, "https://x/tiles/dams.pmtiles");
  assert.deepEqual([...layers.keys()], [DAM_LAYER_ID]);
  assert.equal(sources.get(DAM_SOURCE_ID)?.url, "pmtiles://https://x/tiles/dams.pmtiles");
  assert.equal(removeDamLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
  assert.equal(removeDamLayer({ ...map, getLayer: () => { throw new Error("style gone"); } }), false);
});

test("the committed tiles: under the cap, under the size line, gates match the build", () => {
  assert.ok(meta.summary.count <= DAM_MAX_FEATURES);
  assert.ok(meta.summary.count > 80000, "the whole national file, not the truncated CSV");
  assert.ok(statSync(TILES).size < 16 * 1024 * 1024);
  assert.equal(meta.zoom.max, DAM_ZOOMS.max);
  assert.equal(meta.zoom.all, DAM_ZOOMS.all);
  assert.match(meta.source_date, /^\d{4}-\d{2}-\d{2}$/);
});

test("card: hazard is labelled as consequence-if-failed, heights go through the units formatters", () => {
  const p = { id: "TN08903", n: "Cherokee Dam", st: "TN", co: "Grainger", rv: "Holston River", ow: "Federal", pp: "Hydroelectric",
    pu: "Hydroelectric;Flood Risk Reduction", hy: 1, ty: "Concrete", yc: 1941, dh: 175, nh: 175, sto: 1544000, md: 520000,
    hz: "H", ca: "S", cad: "2024-01-01", ins: "2024-06-04", fr: 1, du: "2026-10-06", zg: 0, pq: 4 };
  const m = damDetail(p, "2026-12-16", "metric");
  const f = facts(m);
  assert.equal(m.title, "Cherokee Dam");
  assert.match(f[HZ_FACT], /loss of life probable if it failed/);
  assert.match(m.body, /not a condition rating/);
  assert.equal(f["NID height"], "53 m (published in feet)");
  assert.equal(facts(damDetail(p, null, "imperial"))["NID height"], "175 ft (published in feet)");
  assert.match(f["NID storage"], /million m³ \(1,544,000 acre-ft\)/);
  assert.equal(facts(damDetail(p, null, "imperial"))["NID storage"], "1,544,000 acre-ft");
  assert.equal(f["Condition assessment"], "Satisfactory (assessed 2024-01-01)");
  assert.equal(f["Federally regulated"], "yes");
  assert.equal(f["All purposes"], "Hydroelectric, Flood Risk Reduction");
  assert.match(m.body, /Power plants layer/);
  assert.match(m.body, /does not match a dam to a plant/);
  assert.equal(f["Data as of"], "2026-12-16 (NID national file)");
  assert.equal(m.stats.length, 4);
  assert.equal(m.stats[0].value, "High");
  assert.deepEqual(m.stats[2], { label: "STORAGE M³", value: "1.9B" });
  assert.deepEqual(damDetail(p, null, "imperial").stats[2], { label: "ACRE-FT", value: "1.5M" });
  for (const st of m.stats) assert.ok(st.value.length <= 8, `chip "${st.value}" fits a phone`);
  assert.ok(!/NaN|undefined|\bnull\b/i.test(JSON.stringify(m)));
});

test("card: missing fields say so; an unpublished condition is never shown as a rating; approximate positions are labelled", () => {
  const c = damDetail({ id: "IA02673", n: "English Bench Watershed Site 8", hz: "L", pq: 2, fr: 0 }, "2026-12-16", "imperial");
  const f = facts(c);
  assert.equal(f["Condition assessment"], "not published in the NID's public file");
  assert.equal(f["NID height"], NOT_STATED);
  assert.equal(f["Dam type"], NOT_STATED);
  assert.equal(f["Last inspection"], "not published");
  assert.match(f.Position, /Position approximate.*2 decimals/);
  assert.match(c.body, /Drawn faded/);
  assert.doesNotMatch(c.body, /Power plants layer/, "no hydro tie claimed without the NID's purpose flag");
  assert.equal(damPositionConfidence(0).approximate, true);
  assert.equal(damPositionConfidence(4).approximate, false);
  assert.equal(damDetail({}, null, "metric").title, "Dam");
  assert.ok(!/NaN|undefined|\bnull\b/i.test(JSON.stringify(c)));
});

test("card: the folded line says what the dam is; a pond is not shown as a bare hazard and height", () => {
  const pond = { id: "NC07596", n: "Phoenix Rising Dam", st: "NC", ow: "Private", pp: "Debris Control", ty: "Earth", hz: "S", pq: 3 };
  assert.equal(damDetail(pond).peek, "Earth dam · Debris Control · Private owner");
  assert.match(damDetail(pond).subtitle, /Debris Control/);
  const lost = damDetail({ ...pond, id: "WV02502", st: "WV" });
  assert.match(lost.peek, /Location uncertain$/);
  assert.match(facts(lost).Position, /record says WV/);
  assert.match(lost.body, /Drawn faded/);
});

test("storage and discharge convert only for metric viewers and keep the published unit", () => {
  assert.equal(fmtStorage(100, "imperial"), "100 acre-ft");
  assert.equal(fmtStorage(100, "metric"), "123,348 m³ (100 acre-ft)");
  assert.equal(fmtDischarge(1000, "imperial"), "1,000 ft³/s");
  assert.equal(fmtDischarge(1000, "metric"), "28 m³/s (1,000 ft³/s)");
  assert.equal(fmtStorage(null, "metric"), null);
});

test("compact chip numbers", () => {
  assert.equal(compact(1544000), "1.5M");
  assert.equal(compact(585800), "586k");
  assert.equal(compact(2778), "2.8k");
  assert.equal(compact(120), "120");
});

test("status line carries counts by hazard and the data's date (Law V)", () => {
  const n = damStatusNote(meta);
  assert.match(n, /US dams \(USACE NID, national file of \d{4}-\d{2}-\d{2}\)/);
  assert.match(n, /high, .* significant, .* low, .* undetermined hazard potential/);
  assert.match(n, /not condition/);
});
