// labelRounds.test.ts — MapLibre's own Style and rounds of label placement; only the fitting of one tile's labels is made up, and takes 1 ms.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { installLabelRounds, LATEST } from "./labelRounds.ts";

const require = createRequire(import.meta.url), ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src"), ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "labelrounds-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: [["Placement", "symbol/placement.ts"], ["Style", "style/style.ts"], ["MercatorTransform", "geo/projection/mercator_transform.ts"], ["setNow", "util/time_control.ts"]].map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;

async function rig(ours: boolean, layers = 40) {
  const M: Any = await import(`${join(dir, "ml.mjs")}?${++copies}`);
  let time = 1000, work = 0;
  const at = (t: number) => { time = t; M.setNow(t); };
  at(time);
  const P = M.Placement.prototype;
  P.getBucketParts = function (parts: Any[], layer: Any) { parts.push(layer); };
  P.placeLayerBucketPart = function (this: Any, layer: Any) { (this.had ??= []).push(layer.id); work++; at(time + 1); };
  P.updateLayerOpacities = function (this: Any, layer: Any) { this.placements[layer.no] ??= { text: true, icon: true, skipFade: false }; };
  const layer = (no: number) => ({ id: `l${no}`, no, type: "symbol", source: "s", layout: { get: () => ({ isConstant: () => true }) } });
  const style: Any = Object.assign(Object.create(M.Style.prototype), {
    _order: [], _layers: {}, map: { terrain: null }, _layerOrderChanged: false, projection: { name: "globe" }, tileManagers: { s: { getRenderableIds: () => [1], getTileByID: () => ({ tileID: { overscaledZ: 5, isLessThan: () => false } }) } },
    crossTileSymbolIndex: { addLayer: () => false, pruneUnusedLayers() {} },
  });
  let made = 0;
  const add = (where = style._order.length) => { const l = layer(++made); style._layers[l.id] = l; style._order.splice(where, 0, l.id); style._layerOrderChanged = true; };
  const drop = (i: number) => { const [id] = style._order.splice(i, 1); delete style._layers[id]; style._layerOrderChanged = true; };
  for (let i = 0; i < layers; i++) add();
  const transform = new M.MercatorTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 60, renderWorldCopies: true });
  transform.resize(500, 500); transform.setZoom(10);
  const r = ours ? installLabelRounds({ style }, () => time) : null;
  /** one frame, 16 ms and its work after the last: the layers whose labels it fitted */
  const frame = (full = false, fade = 150): number => { work = 0; at(time + 16); style._updatePlacement(transform, false, fade, true, full); return work; };
  /** frames until a round is over that began after now; the most any of them did */
  const settle = (): { most: number; frames: number } => { const was = style.placement; let most = 0, frames = 0; while (style.placement === was && frames < 400) { most = Math.max(most, frame()); frames++; } return { most, frames }; };
  return { M, style, add, drop, frame, settle, r, time: () => time };
}
const all = (style: Any) => style._order.slice().reverse();

test("turning from flat to round: MapLibre fits all labels in that frame, ours over several, and each layer gets its turn once", async () => {
  const stock = await rig(false), ours = await rig(true);
  for (const m of [stock, ours]) { assert.equal(m.frame(), 40, "the first labels: at once"); for (let i = 0; i < 30; i++) m.frame(); }
  while (!stock.style.pauseablePlacement.isDone()) stock.frame();
  while (!ours.style.pauseablePlacement.isDone()) ours.frame();
  const before = ours.style.placement;
  assert.equal(stock.frame(true), 40);
  assert.ok(ours.frame(true) <= 4);
  assert.equal(ours.style.placement, before, "the labels on the map stay until the next are ready");
  const s = ours.settle();
  assert.ok(s.most <= 4 && s.frames < 40, JSON.stringify(s));
  assert.deepEqual(ours.style.placement.had, all(ours.style));
  assert.deepEqual(ours.r!.spread(), { turned: 1, layers: 0 });
});

test("a layer added, taken off or moved: the round begins again with the list as it is now, over several frames, also from rest", async () => {
  const m = await rig(true);
  m.frame();
  for (const change of [() => m.add(), () => m.add(3), () => m.drop(0), () => { m.drop(20); m.add(5); }]) for (const rest of [0, 5, 400]) { // in the middle of a round, and long after one
    for (let i = 0; i < rest; i++) m.frame();
    change();
    const s = m.settle();
    assert.ok(s.most <= 4, `${s.most} layers in one frame`);
    assert.deepEqual(m.style.placement.had, all(m.style), "every layer of the new list, once");
  }
  assert.equal(m.r!.spread().layers, 12);
});

test("a list that changes on every frame still gets a round through, and most frames stay short", async () => {
  const m = await rig(true); m.frame();
  let was = m.style.placement, last = m.time(), longest = 0, full = 0, frames = 0;
  for (let i = 0; i < 400; i++) { m.add(Math.floor(i / 3)); m.drop(0); if (m.frame() > 4) full++; frames++; if (m.style.placement !== was) { longest = Math.max(longest, m.time() - last); last = m.time(); was = m.style.placement; } }
  assert.ok(longest > LATEST && longest <= LATEST + 80, `${longest} ms without new labels`);
  assert.ok(full > 3 && full < frames / 20, `${full} of ${frames} frames did it all`);
});

test("the switch between globe and flat by hand, and a map that doesn't fade, go MapLibre's way; so does everything after undo", async () => {
  const m = await rig(true); m.frame(); for (let i = 0; i < 30; i++) m.frame();
  m.style.projection = { name: "mercator" };
  assert.equal(m.frame(true), 40, "another projection: at once");
  assert.ok(m.frame(true) <= 4, "the same one again");
  m.add(); assert.equal(m.frame(false, 0), 41);
  m.r!.undo(); m.add(); assert.equal(m.frame(), 42);
  for (const nothing of [null, {}, { style: {} }, { style: { _updatePlacement() {} } }]) installLabelRounds(nothing).undo();
});

test("contract with the installed maplibre-gl, and the page switches it on before the others", () => {
  const style = ml("style/style.ts"), map = ml("ui/map.ts"), pause = ml("style/pauseable_placement.ts");
  assert.match(style, /this\._layerOrderChanged = false;/);
  assert.match(style, /forceFullPlacement \|\|= this\._layerOrderChanged \|\| fadeDuration === 0;\s*if \(forceFullPlacement \|\| !this\.pauseablePlacement \|\|/);
  assert.match(style, /_updatePlacement\(transform: ITransform, showCollisionBoxes: boolean, fadeDuration: number, crossSourceCollisions: boolean, forceFullPlacement: boolean = false\)/);
  assert.match(map, /this\.style\?\._updatePlacement\(this\.transform, this\.showCollisionBoxes, fadeDuration, this\._crossSourceCollisions, globeRenderingChanged\)/);
  assert.match(map, /const globeRenderingChanged = this\.style\.projection\?\.transitionState > 0 !== isGlobeRendering;/);
  assert.match(style, /if \(this\.projection\.name === resolvedProjection\.type\) \{\s*return;/); // another projection is another object
  assert.match(pause, /this\._forceFullPlacement \? false : \(now\(\) - startTime\) > 2/);
  const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8"), i = page.indexOf("installLabelRounds(map);");
  assert.ok(i > 0 && i < page.indexOf("installLoadedMap(map);"));
});
