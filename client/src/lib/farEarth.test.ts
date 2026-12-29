// Run: npx tsx --test client/src/lib/farEarth.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { farEarth, farNow, type FarMap } from "./farEarth.ts";

function fake(layers: Record<string, { type: string; paint?: Record<string, unknown> }>) {
  let writes = 0;
  const map: FarMap = {
    getLayersOrder: () => Object.keys(layers),
    getLayer: (id) => (layers[id] ? { id, type: layers[id].type } : undefined),
    getPaintProperty: (id, p) => layers[id].paint?.[p],
    setPaintProperty: (id, p, v) => { writes++; (layers[id].paint ??= {})[p] = v; },
  };
  return { map, layers, writes: () => writes };
}
const zoomed = ["interpolate", ["linear"], ["zoom"], 3, 0.4, 8, 1];

test("far out every mark on the ground fades, and each gets its own value back", () => {
  const f = fake({
    imagery: { type: "raster", paint: { "raster-opacity": 1 } },
    "borders-country": { type: "line", paint: { "line-opacity": 0.7 } },
    "daynight-shade": { type: "fill", paint: { "fill-opacity": 0.4 } },
    "wx-wind-arrows": { type: "symbol", paint: { "icon-opacity": zoomed } },
    "grid-hv": { type: "line", paint: { "line-opacity": 0.8 } },
    "aircraft-sym": { type: "symbol", paint: { "icon-opacity": 0.95 } },
    "trail-line": { type: "line" }, "satellites-3d": { type: "custom" },
  });
  const far = farEarth(f.map, new Set(["aircraft-sym"]));
  far.set(true);
  assert.equal(f.layers["wx-wind-arrows"].paint!["icon-opacity"], 0);
  assert.equal(f.layers["wx-wind-arrows"].paint!["text-opacity"], 0, "the wind numbers");
  assert.equal(f.layers["grid-hv"].paint!["line-opacity"], 0);
  assert.equal(f.layers["borders-country"].paint!["line-opacity"], 0.7);
  assert.equal(f.layers["daynight-shade"].paint!["fill-opacity"], 0.4);
  assert.equal(f.layers["aircraft-sym"].paint!["icon-opacity"], 0.95, "planes have their own fade");
  assert.equal(f.layers["trail-line"].paint, undefined, "the picked plane's trail");
  const n = f.writes();
  far.set(true); far.refresh();
  assert.equal(f.writes(), n, "nothing is written while nothing changes");
  far.set(false);
  assert.deepEqual(f.layers["wx-wind-arrows"].paint!["icon-opacity"], zoomed);
  assert.equal(f.layers["wx-wind-arrows"].paint!["text-opacity"], undefined, "back to the default");
  assert.equal(f.layers["grid-hv"].paint!["line-opacity"], 0.8);
});

test("a layer that arrives while far out fades too; a value set meanwhile is kept", () => {
  const f = fake({ a: { type: "circle", paint: { "circle-opacity": 0.5 } } });
  const far = farEarth(f.map, new Set());
  far.set(true);
  f.layers.b = { type: "symbol", paint: { "icon-opacity": 0.9 } };
  far.refresh();
  assert.equal(f.layers.b.paint!["icon-opacity"], 0);
  f.layers.a.paint!["circle-opacity"] = 0.3; // the viewer moved the layer's own slider
  far.release();
  assert.equal(f.layers.a.paint!["circle-opacity"], 0.3);
  assert.equal(f.layers.b.paint!["icon-opacity"], 0.9);
});

test("farNow has some give around the height", () => {
  assert.equal(farNow(false, 0.5), false);
  assert.equal(farNow(true, 0.5), true);
  assert.equal(farNow(false, 0.4), true);
  assert.equal(farNow(true, 0.7), false);
});
