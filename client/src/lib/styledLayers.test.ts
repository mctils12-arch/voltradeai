// styledLayers.test.ts — a layer's styling is worked out again only when something it goes by has changed (loadedMap.ts C):
// MapLibre's own style and layers, every layer worked out on every frame, beside it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { styleActiveLayersOnly } from "./loadedMap.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "styled-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { Style: "style/style.ts", createStyleLayer: "style/create_style_layer.ts", EvaluationParameters: "style/evaluation_parameters.ts", ZoomHistory: "style/zoom_history.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const load = async (): Promise<Any> => import(join(dir, "ml.mjs"));
const rnd0 = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

test("every layer is styled as if all of them were worked out on every frame, for half the work", async () => {
  const { Style, createStyleLayer, EvaluationParameters, ZoomHistory } = await load();
  const specs = [
    { id: "f", type: "fill", source: "a", paint: { "fill-color": ["interpolate", ["linear"], ["zoom"], 2, "#ff0000", 9, "#0000ff"], "fill-opacity": 0.5 } },
    { id: "p", type: "fill", source: "a", paint: { "fill-pattern": ["step", ["zoom"], "dots", 6, "bars"] } },
    { id: "l", type: "line", source: "a", paint: { "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 3, 1, 12, 20], "line-dasharray": [2, 1] }, layout: { "line-cap": "round" } },
    { id: "s", type: "symbol", source: "b", layout: { "text-field": ["get", "name"], "text-size": ["interpolate", ["linear"], ["zoom"], 3, 8, 12, ["get", "size"]], "icon-image": ["image", ["global-state", "icon"]] }, paint: { "text-color": ["get", "color"] } },
    { id: "c", type: "circle", source: "c", paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 2, 12, 9] } },
    { id: "bg", type: "background", paint: { "background-color": "#111" } },
  ];
  const make = (ours: boolean) => {
    const tiles: Record<string, Record<string, object>> = { a: { t: {} }, b: { t: {} }, c: {} };
    const mgr = (id: string) => ({ used: true, fire() {}, _inViewTiles: { get _tiles() { return tiles[id]; }, getAllIds: () => Object.keys(tiles[id]), getTileById: () => undefined } });
    const part = () => ({ updateTransitions() {}, recalculate() {} }), global = { icon: "dot" };
    const style: Any = Object.create(Style.prototype);
    Object.assign(style, { _loaded: true, _changed: false, _updatedLayers: {}, _removedLayers: {}, _updatedSources: {}, _updatedPaintProps: {}, _changedImages: {}, _availableImages: ["dot"], _globalState: global, _order: specs.map((s) => s.id), tileManagers: { a: mgr("a"), b: mgr("b"), c: mgr("c") }, light: part(), sky: part(), projection: part(), fire() {}, _updateWorkerLayers() {}, _reloadSource() {}, _updateTilesForChangedImages() {}, _updateTilesForChangedGlyphs() {}, _updateSources() {} });
    style._layers = Object.fromEntries(specs.map((s) => [s.id, createStyleLayer(structuredClone(s) as never, global)]));
    let worked = 0;
    for (const l of Object.values(style._layers) as Any[]) { const p = Object.getPrototypeOf(l); if (!p.counted) { const stock = p.recalculate; p.counted = true; p.recalculate = function (...a: unknown[]) { (this as Any).tally?.(); return stock.apply(this, a); }; } l.tally = () => { worked++; }; }
    if (ours) styleActiveLayersOnly({ style });
    return { style, tiles, worked: () => worked };
  };
  const mine = make(true), all = make(false), history = new ZoomHistory(), rnd = rnd0(7);
  let zoom = 5, now = 1000;
  const seen = (l: Any) => { const of = (e: Any) => Object.fromEntries(Object.entries(e?._values ?? {}).map(([k, v]: Any) => [k, v?.value?.kind ? [v.value.kind, v.value.kind === "constant" ? v.value.value : v.parameters.zoom] : v])); return JSON.stringify([of(l.paint), of(l.layout), l._crossfadeParameters]); };
  const both = (f: (s: Any, tiles: Any) => void) => { f(mine.style, mine.tiles); f(all.style, all.tiles); };
  for (let i = 0; i < 1500; i++) {
    const e = rnd();
    if (e < 0.1) zoom = Math.max(2, Math.min(12, zoom + (rnd() - 0.5) * 2)); // most frames pan or stand
    else if (e < 0.14) { const c = `#${Math.floor(rnd() * 4096).toString(16).padStart(3, "0")}`, id = ["f", "s", "c", "bg"][Math.floor(rnd() * 4)], prop = { f: "fill-color", s: "text-halo-color", c: "circle-color", bg: "background-color" }[id]; both((s) => { s._layers[id].setPaintProperty(prop, c); s._changed = true; s._updatedPaintProps[id] = true; }); }
    else if (e < 0.17) { const v = Math.floor(rnd() * 5); both((s) => { s._layers.s.setLayoutProperty("symbol-spacing", 200 + v); s._layers.l.setLayoutProperty("line-cap", v % 2 ? "butt" : "round"); s._changed = true; s._updatedLayers.s = s._updatedLayers.l = true; }); }
    else if (e < 0.19) both((s) => { s._availableImages = i % 2 ? ["dot", "bars"] : ["dot", "dots"]; s._changed = true; s._changedImages.x = true; });
    else if (e < 0.21) both((s) => { s._globalState.icon = i % 2 ? "bars" : "dot"; s._changed = true; });
    else if (e < 0.25) both((_s, t) => { if (t.c.t) delete t.c.t; else t.c.t = {}; });
    else if (e < 0.26) both((s) => { const g = s._globalState; s._layers.f = createStyleLayer(structuredClone({ ...specs[0], paint: { "fill-color": "#0f0" } }) as never, g); s._changed = true; s._updatedLayers.f = true; });
    now += 16 + rnd() * 40; history.update(zoom, now);
    const p = () => new EvaluationParameters(zoom, { now, fadeDuration: 300, zoomHistory: history, transition: { duration: 300, delay: 0 } });
    both((s) => { s.update(p()); s._updateSources(); });
    for (const id of mine.style._order) if (id !== "c" || mine.tiles.c.t) { assert.equal(seen(mine.style._layers[id]), seen(all.style._layers[id]), `frame ${i}, ${id}`); }
  }
  assert.ok(mine.worked() < all.worked() / 2, `${mine.worked()} of ${all.worked()}`);
});
