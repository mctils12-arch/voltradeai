// The FAA airport diagram in the site's colours (airportDiagram.ts) and the lit landing runway
// (landingRunwayLayer.ts). Run: npx tsx --test client/src/lib/air/airportDiagram.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { editionWords, inkOnly, parseDiagram, runwayInCrop } from "./airportDiagram";
import { DIAGRAM_OPACITY, LYR_CORE, LYR_DIAGRAM, LYR_GLOW, LandingRunwayLayer, SRC_RUNWAY } from "./landingRunwayLayer";

const raw = {
  placed: true, airport: "KCLT", name: "AIRPORT DIAGRAM", url: "/api/data/plates/cycle/2613/KCLT/X.PDF", cycle: "2613", from: "0901Z  12/24/26", to: "0901Z  01/21/27",
  page: { width: 400, height: 600 }, crop: { x0: 50, y0: 100, x1: 350, y1: 460 }, corners: [[-80.97, 35.23], [-80.93, 35.23], [-80.93, 35.2], [-80.97, 35.2]],
  ends: [{ id: "01L", x: 80, y: 130 }, { id: "19R", x: 70, y: 420 }], notForNavigation: "NOT FOR NAVIGATION",
};
test("a placed chart is read; one that is not placed, or not from this site, is nothing", () => {
  const d = parseDiagram(raw); assert.ok(d);
  assert.deepEqual(runwayInCrop(d, ["01L", "19R"]), [[30, 330], [20, 40]], "origin top left, as the picture is drawn");
  assert.equal(runwayInCrop(d, ["18", "36"]), null);
  assert.equal(editionWords(d), "FAA airport diagram, Dec 24 to Jan 21");
  assert.equal(editionWords({ cycle: "2613", from: null, to: "?" }), "FAA airport diagram, edition 2613");
  for (const bad of [null, { ...raw, placed: false }, { ...raw, url: "https://elsewhere.example/x.pdf" }, { ...raw, corners: [[1, 2]] }, { ...raw, crop: { x0: 5, y0: 5, x1: 5, y1: 9 } }, { ...raw, ends: [{ id: 1 }] }]) assert.equal(parseDiagram(bad), null);
});
test("ink: black stays solid, gray goes half, paper and clear pixels go away, in the site's colour", () => {
  const px = new Uint8ClampedArray([0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255, 0, 0, 0, 0]);
  inkOnly(px, [179, 194, 216]);
  assert.deepEqual([px[3], px[7], px[11], px[15]], [255, 157, 0, 0]); assert.deepEqual(Array.from(px.slice(0, 3)), [179, 194, 216]);
});

function fakeMap() {
  const sources = new Map<string, { data?: unknown; setData(d: unknown): void }>(), layers = new Map<string, { before?: string }>(), paint = new Map<string, unknown>();
  return { sources, layers, paint,
    getSource: (id: string) => sources.get(id), removeSource: (id: string) => { sources.delete(id); },
    addSource: (id: string, s: { data?: unknown }) => { const x = { data: s.data, setData(d: unknown) { x.data = d; } }; sources.set(id, x); },
    getLayer: (id: string) => layers.get(id), removeLayer: (id: string) => { layers.delete(id); }, addLayer: (l: { id: string }, before?: string) => { layers.set(l.id, { before }); },
    setPaintProperty: (id: string, _p: string, v: unknown) => { paint.set(id, v); } };
}
test("the lit runway: drawn over the chart, put back after a basemap change, and gone after dispose", () => {
  let tick: (() => void) | null = null, off = 0;
  const loop = { register: (fn: () => void) => { tick = fn; return () => { off++; }; } };
  const m = fakeMap(), l = new LandingRunwayLayer(m as never, { loop: loop as never, color: (t) => t });
  l.setDiagram({ canvas: { width: 10, height: 10 }, corners: raw.corners as Array<[number, number]> });
  assert.equal(m.paint.get(LYR_DIAGRAM), 0, "no runway yet: the chart stays clear");
  l.setRunway([[-80.965, 35.2], [-80.967, 35.225]]);
  assert.equal(m.layers.get(LYR_DIAGRAM)?.before, LYR_GLOW); assert.equal(m.paint.get(LYR_DIAGRAM), DIAGRAM_OPACITY); assert.equal(m.paint.get(LYR_CORE), 0.95);
  assert.equal((m.sources.get(SRC_RUNWAY)?.data as { features: unknown[] }).features.length, 1);
  m.layers.clear(); m.sources.clear();
  for (let i = 0; i < 30; i++) (tick as unknown as () => void)();
  assert.ok(m.layers.get(LYR_CORE) && m.layers.get(LYR_DIAGRAM));
  l.setRunway(null); assert.equal(m.paint.get(LYR_CORE), 0);
  l.dispose(); assert.equal(m.layers.size + m.sources.size, 0); assert.equal(off, 1);
  l.setRunway([[0, 0], [1, 1]]); assert.equal(m.layers.size, 0, "nothing after dispose");
});
