import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  addOutageLayers, removeOutageLayers, bandOf, countyShapes, dispose, fmtShare, maxFeatures, outageDetail, outageLayerDefs, outageSources, outageStatusNote,
  shortCount, vramBudget, OUTAGE_BANDS, OUTAGE_FILL_ID, OUTAGE_ICON, OUTAGE_ID, OUTAGE_LINE_ID, OUTAGE_PT_ID, OUTAGE_SYM_ID, type OutageDoc,
} from "./powerOutages.ts";
import { CHOROPLETHS, choroplethFillOpacity } from "./choroplethStyle.ts";
import { verifyLayerContract } from "../render/layerContract.ts";

const root = new URL("../../../", import.meta.url);
const shapes = countyShapes(JSON.parse(readFileSync(new URL("datacore/cdc_cancer/counties-10m.topo.json", root), "utf8")));
const NOW = Date.parse("2026-12-27T22:45:00Z");
const DOC: OutageDoc = {
  read_at: "2026-12-27T22:40:39.478Z", count: 4, out: 10562, old_out: 17415, old_counties: 127, error: null,
  counties: [
    { fips: "23009", out: 7093, customers: 47335, pct: 14.98, utilities: [{ name: "Versant Power", out: 7093, etr: "2026-12-28T03:00:00.000Z", old: false }] },
    { fips: "41053", out: 3466, customers: 42162, pct: 8.22, utilities: [{ name: "Salem Electric - (OR)", out: 3451, etr: null, old: false }, { name: null, out: 15, etr: null, old: true }] },
    { fips: "01001", out: 2, customers: null, pct: null, utilities: [] },
    { fips: "09110", out: 1, customers: 400000, pct: 0.0003, utilities: [] },
  ],
};
const OPACITY = choroplethFillOpacity(CHOROPLETHS.power_outages);

test("Law IV contract: maxFeatures, vramBudget and dispose", () => {
  assert.deepEqual(verifyLayerContract("powerOutages", { maxFeatures, vramBudget, dispose }), []);
  assert.ok(shapes.size <= maxFeatures);
});

test("shapes carry the county's name and state, and a middle inside its box", () => {
  const h = shapes.get("23009")!;
  assert.deepEqual([h.name, h.state], ["Hancock County", "Maine"]);
  assert.deepEqual(["22071", "24510", "51510", "02020", "11001", "24005"].map((f) => shapes.get(f)!.name), ["Orleans Parish", "Baltimore", "Alexandria", "Anchorage", "District of Columbia", "Baltimore County"]);
  assert.ok(h.center[0] > -69 && h.center[0] < -67.8 && h.center[1] > 44 && h.center[1] < 45.3, String(h.center));
});

test("bands: the share picks the color, an unknown share never looks like a small one", () => {
  assert.deepEqual([null, 0, 0.99, 1, 3, 10, 25, 50, 100].map(bandOf), [-1, 0, 0, 1, 2, 3, 4, 5, 5]);
  assert.equal(new Set(OUTAGE_BANDS.map((b) => b.color)).size, OUTAGE_BANDS.length);
});

test("only counties with an outage are drawn, the big ones with a symbol, and a county without a shape is counted", () => {
  const s = outageSources(DOC, shapes);
  assert.equal(s.areas.features.length, 3); assert.equal(s.points.features.length, 2); assert.equal(s.undrawn, 1);
});

test("the fill follows the shared rule and the symbol exists", () => {
  const defs = outageLayerDefs(OPACITY);
  assert.deepEqual(defs.map((d) => d.id), [OUTAGE_FILL_ID, OUTAGE_LINE_ID, OUTAGE_SYM_ID]);
  assert.deepEqual((defs[0].paint as Record<string, unknown>)["fill-opacity"], OPACITY);
  assert.ok(readFileSync(new URL("client/src/lib/mapIcons.ts", root), "utf8").includes(`"${OUTAGE_ICON}": () => draw`));
});

test("the card names the county, its utilities and when power is expected back; an old row is not counted", () => {
  const c = outageDetail("23009", DOC, shapes, { mode: "utc" })!;
  assert.equal(c.title, "Hancock County, Maine"); assert.equal(c.subtitle, "7,093 customers without power");
  assert.match(c.facts[0].value, /^7,093 out, the utility expects power back by 2026-12-28 /);
  assert.deepEqual(c.stats.map((s) => s.value), ["7,093", "15%"]);
  assert.match(outageDetail("41053", DOC, shapes)!.facts[1].value, /not counted/);
  assert.equal(outageDetail("01001", DOC, shapes)!.stats[1].value, "not known");
  assert.equal(outageDetail("48001", DOC, shapes), null);
});

test("words: counts, shares and the status line", () => {
  assert.deepEqual([5, 940, 1200, 9949, 9950, 38400].map(shortCount), ["5", "940", "1.2k", "9.9k", "10k", "38k"]);
  assert.deepEqual([0.02, 0.54, 15].map(fmtShare), ["under 0.1%", "0.5%", "15%"]);
  const n = outageStatusNote(DOC, 1, NOW);
  assert.match(n, /10,562 customers without power in 4 counties, read 4 min ago/);
  assert.match(n, /17,415 more in 127 counties come from old readings/); assert.match(n, /no utility there publishes one/); assert.match(n, /not drawn: 1/);
});

test("adding twice updates in place, removing clears everything", () => {
  const src = new Map<string, { data: unknown; setData(d: unknown): void }>(), lay: string[] = [];
  const map = {
    getSource: (id: string) => src.get(id), addSource: (id: string, s: { data: unknown }) => { const o = { data: s.data, setData(d: unknown) { o.data = d; } }; src.set(id, o); }, removeSource: (id: string) => { src.delete(id); },
    getLayer: (id: string) => lay.includes(id), addLayer: (d: { id: string }) => { lay.push(d.id); }, removeLayer: (id: string) => { lay.splice(lay.indexOf(id), 1); },
  } as never;
  addOutageLayers(map, DOC, shapes, OPACITY); addOutageLayers(map, { ...DOC, counties: DOC.counties!.slice(0, 1) }, shapes, OPACITY);
  assert.deepEqual([...src.keys()].sort(), [OUTAGE_ID, OUTAGE_PT_ID].sort()); assert.equal(lay.length, 3);
  assert.equal((src.get(OUTAGE_ID)!.data as { features: unknown[] }).features.length, 1);
  assert.equal(removeOutageLayers(map), true); assert.equal(src.size + lay.length, 0);
});
