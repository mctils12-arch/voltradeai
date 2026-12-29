// labelStage.test.ts — MapLibre's own rounds of label placement, with the end of each made ready over several frames.
// The collision test itself is replaced by a made-up one, so that a round's outcome is known.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { FRAMES, installLabelStage, MAX_MS, MIN_MS } from "./labelStage.ts";
import { installLabelWrite } from "./labelWrite.ts";
import { installLabelUpdateFilter } from "./manyLayers.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "labelstage-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { Placement: "symbol/placement.ts", "SymbolInstanceArray, SymbolOpacityArray, PlacedSymbolArray": "data/array_types.g.ts", Style: "style/style.ts", MercatorTransform: "geo/projection/mercator_transform.ts", setNow: "util/time_control.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;
/** MapLibre afresh: its classes are patched */
const load = async (): Promise<Any> => import(`${join(dir, "ml.mjs")}?${++copies}`);
const rnd = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
/** the same number for the same three, whoever asks */
const dice = (a: number, b: number, c: number) => { const x = Math.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453; return x - Math.floor(x); };

interface Kind { layout?: Record<string, unknown>; has?: string[]; vertical?: boolean; text?: boolean }
const KINDS: Kind[] = [{}, { layout: { "text-allow-overlap": true, "icon-allow-overlap": true } }, { layout: { "icon-allow-overlap": true, "text-optional": true } }, { has: ["text-variable-anchor"] }, { vertical: true }, { text: false }];

/** one tile of a layer; the same seed gives the same tile */
function bucket(M: Any, layer: number, id: number, n: number, first: number): Any {
  const r = rnd(id * 97 + 5), kind = KINDS[layer % KINDS.length], sym = new M.SymbolInstanceArray(), tp = new M.PlacedSymbolArray(), ip = new M.PlacedSymbolArray();
  let tv = 0, iv = 0, sent = 0;
  const put = (a: Any) => a.emplaceBack(...Array(16).fill(0));
  for (let i = 0; i < n; i++) {
    const letters = kind.text !== false && r() < 0.8 ? 1 + Math.floor(r() * 6) : 0, up = letters && kind.vertical ? letters : 0, icon = r() < 0.7 ? 4 : 0;
    const side = letters ? put(tp) : -1, upAt = up ? put(tp) : -1, iconAt = icon ? put(ip) : -1;
    sym.emplaceBack(0, 0, side, side, side, upAt, iconAt, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, i, letters * 4, up * 4, icon, 0, 0, first + i, 0, 0, 0, 0);
    tv += (letters + up) * 4; iv += icon;
  }
  const letters = (placed: Any, v: number) => ({ opacityVertexArray: new M.SymbolOpacityArray(), layoutVertexArray: { length: v }, placedSymbolArray: placed, hasVisibleVertices: false, opacityVertexBuffer: { updateData: (a: Any) => { assert.equal(a.length, v / 4); sent++; } } });
  const values: Record<string, unknown> = { "icon-text-fit": "none", ...kind.layout };
  return { bucketInstanceId: id, layerIds: [`layer${layer}`], symbolInstances: sym, text: letters(tp, tv), icon: letters(ip, iv), sorted: 0, featureSortOrder: [id], allowVerticalPlacement: !!kind.vertical, sent: () => sent,
    layers: [{ id: `layer${layer}`, layout: { get: (k: string) => values[k] ?? false }, _unevaluatedLayout: { hasValue: (k: string) => !!kind.has?.includes(k) } }],
    hasTextData: () => tv > 0, hasIconData: () => iv > 0, hasIconCollisionBoxData: () => false, hasTextCollisionBoxData: () => false, sortFeatures(this: Any) { this.sorted++; } };
}
const list = (b: Any) => [...b.text.opacityVertexArray.uint32.subarray(0, b.text.opacityVertexArray.length), "|", ...b.icon.opacityVertexArray.uint32.subarray(0, b.icon.opacityVertexArray.length)].join();
const marks = (b: Any) => [b.text, b.icon].map((l: Any) => Array.from({ length: l.placedSymbolArray.length }, (_, i) => l.placedSymbolArray.get(i).hidden).join("")).join("|") + ` ${b.text.hasVisibleVertices} ${b.icon.hasVisibleVertices}`;

const LAYERS = 12, SIZE = 40;
async function rig(ours: boolean, { size = SIZE, tick = 1.1 } = {}) {
  const M = await load();
  let time = 1000, ticks = 0, round = 0;
  M.setNow(time);
  const order = Array.from({ length: LAYERS }, (_, i) => `layer${i}`);
  const layers = Object.fromEntries(order.map((id, i) => [id, { id, type: "symbol", source: `s${i}`, layout: { get: () => ({ isConstant: () => true }) } }]));
  const tiles = new Map<string, Any[]>(order.map((_, i) => [`s${i}`, []]));
  let made = 0;
  const tile = (layer: number, n = size) => { const id = ++made, b = bucket(M, layer, id, n, id * 100000); return { id, layer, n, first: id * 100000, tileID: { overscaledZ: 5, isLessThan: () => false, key: id }, latestFeatureIndex: {}, getBucket: (l: Any) => (l.id === `layer${layer}` ? b : undefined), bucket: b }; };
  for (let i = 0; i < LAYERS; i++) for (let k = 0; k < 2; k++) tiles.get(`s${i}`)!.push(tile(i));
  const held = new Map<string, string>();
  const style: Any = Object.assign(Object.create(M.Style.prototype), {
    _order: order, _layers: layers, map: { terrain: null }, _layerOrderChanged: false, placement: undefined, pauseablePlacement: undefined,
    tileManagers: Object.fromEntries([...tiles.keys()].map((s) => [s, { getRenderableIds: () => tiles.get(s)!.map((_, i) => i), getTileByID: (i: number) => tiles.get(s)![i] }])),
    crossTileSymbolIndex: { layerIndexes: { a: {} }, addLayer: (l: Any, t: Any[]) => { const k = t.map((x) => `${x.id}:${x.first}`).join(); const c = held.get(l.id) !== k; held.set(l.id, k); return c; }, pruneUnusedLayers() {} },
  });
  // the made-up collision test: two rounds agree on most labels
  const P = M.Placement.prototype;
  P.getBucketParts = function (this: Any, parts: Any[], layer: Any, t: Any) { this.no ??= ++round; const b = t.getBucket(layer); if (b) parts.push(b); };
  const still = { on: false }; // every round as the one before
  P.placeLayerBucketPart = function (this: Any, b: Any) {
    const no = still.on ? 1 : this.no;
    for (let s = 0; s < b.symbolInstances.length; s++) {
      const id = b.symbolInstances.get(s).crossTileID, was = Math.floor((no + dice(id, 1, 0) * 4) / 4);
      if (dice(id, was, 9) < 0.04) continue; // out of the picture for now
      this.placements[id] = { text: dice(id, was, 2) < 0.7, icon: dice(id, was, 3) < 0.7, skipFade: dice(id, was, 4) < 0.1 };
      if (b.allowVerticalPlacement) this.placedOrientations[id] = dice(id, was, 5) < 0.5 ? 1 : 2;
    }
    this.retainedQueryData[b.bucketInstanceId] ??= {};
  };
  const transform = new M.MercatorTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 60, renderWorldCopies: true });
  transform.resize(500, 500); transform.setZoom(5);
  const place = (full = false) => style._updatePlacement(transform, false, 300, true, full);
  place(true); // the first round, all at once
  const filter = ours ? installLabelUpdateFilter({ style }) : null;
  let stage: ReturnType<typeof installLabelStage> | null = null;
  const begin = () => { if (ours && !stage) { installLabelWrite(style.placement); stage = installLabelStage(style, () => time + (ticks += tick)); } };
  begin();
  return { M, style, transform, tiles, tile, place, filter, stage: () => stage!, layers, still, order, time: () => time, frame(ms: number, full = false) { time += ms; ticks = 0; M.setNow(time); return place(full); }, last: () => ticks };
}

test("each round comes out as MapLibre's own end of it would, for every corner, mark and state, with tiles coming and going", async () => {
  const a = await rig(true), S = await load(), r = rnd(4), P = S.Placement.prototype, ours = a.M.Placement.prototype, fade = ours.symbolFadeChange;
  let step = 0;
  ours.symbolFadeChange = function (this: Any, t: number) { return (step = fade.call(this, t)); };
  let rounds = 0, split = 0, frames = 0, begun = 0, snapshot: Any = null, was = a.style.placement, faded = 0, gone = 0;
  for (let f = 0; f < 700; f++) {
    // after a zoom out the next round doesn't wait for the last one's fade
    if (f % 12 === 11) a.transform.setZoom(a.transform.zoom < 3 ? 12 : a.transform.zoom - 0.9);
    // tiles arrive, leave, or a layer is left empty for a while
    if (r() < 0.12) { const i = Math.floor(r() * LAYERS), t = a.tiles.get(`s${i}`)!; if (r() < 0.6 && t.length < 4) t.push(a.tile(i)); else t.shift(); }
    // a tile's labels get other numbers, as when a neighbour that holds the same ones arrives
    if (r() < 0.25) { const all = [...a.tiles.values()].flat(), t = all[Math.floor(r() * all.length)]; if (t) { t.first = Math.floor(t.first / 100000) * 100000 + (t.first % 100000 ? 0 : 500); for (let i = 0; i < t.n; i++) t.bucket.symbolInstances.get(i).crossTileID = t.first + i; } }
    const before = { ...a.style.placement.opacities }, offsets = a.style.placement;
    const more = a.frame(12 + r() * 30);
    frames++;
    // the frame a round's end began in: what the labels were just before
    const p = a.style.pauseablePlacement;
    if (p._currentPlacementIndex < 0 && !p._stageSeen) { p._stageSeen = true; snapshot = before; begun = f; }
    if (a.style.placement === was) { assert.ok(more || a.style.placement.stale); continue; }
    rounds++; if (f > begun) split++;
    const now = a.style.placement;
    const oracle = Object.create(P);
    Object.assign(oracle, { transform: now.transform, prevPlacement: Object.assign(Object.create(P), { opacities: snapshot, variableOffsets: offsets.variableOffsets, placedOrientations: offsets.placedOrientations, commitTime: was.commitTime, prevZoomAdjustment: was.prevZoomAdjustment, fadeDuration: 300, transform: was.transform, lastPlacementChangeTime: was.lastPlacementChangeTime }),
      placements: now.placements, opacities: {}, variableOffsets: {}, placedOrientations: Object.fromEntries(Object.entries(now.placedOrientations).filter(([id]) => now.placements[id])), retainedQueryData: {}, collisionCircleArrays: {}, collisionBoxArrays: new Map(), fadeDuration: 300 });
    // how far the fades have come is the one thing worked out beforehand: the same for both
    oracle.prevPlacement.symbolFadeChange = () => step;
    const at = a.time();
    P.commit.call(oracle, at);
    assert.equal(now.commitTime, a.time());
    assert.equal(now.lastPlacementChangeTime === a.time(), oracle.lastPlacementChangeTime === at, "the same answer to whether anything changed");
    for (let i = 0; i < LAYERS; i++) {
      const shown = a.tiles.get(`s${i}`)!, twins = shown.map((t) => ({ ...t, bucket: bucket(S, i, t.id, t.n, t.first) }));
      for (const t of twins) t.getBucket = (l: Any) => (l.id === `layer${i}` ? t.bucket : undefined);
      P.updateLayerOpacities.call(oracle, a.layers[`layer${i}`], twins);
      shown.forEach((t, k) => {
        assert.equal(list(t.bucket), list(twins[k].bucket), `round ${rounds}, layer ${i}, tile ${t.id}`);
        assert.equal(marks(t.bucket), marks(twins[k].bucket));
      });
    }
    // a tile that left while the end was made ready has had its labels counted, as one that leaves a moment later does
    const here = new Set([...a.tiles.values()].flat().map((t) => t.first / 500));
    for (const id in now.opacities) if (!oracle.opacities[id]) { gone++; assert.ok(!here.has(Math.floor(+id / 500)), id); }
    for (const id in oracle.opacities) for (const k of ["text", "icon"]) { assert.ok(now.opacities[id][k].opacity === oracle.opacities[id][k].opacity); assert.equal(now.opacities[id][k].placed, oracle.opacities[id][k].placed); if (oracle.opacities[id][k].opacity % 1) faded++; }
    assert.deepEqual(now.placedOrientations, oracle.placedOrientations);
    was = now;
  }
  const s = a.stage().stats();
  if (process.env.SHOW) console.log({ rounds, split, frames, faded, gone, ...s });
  assert.ok(rounds > 40 && split > rounds * 0.8 && faded > 1000, JSON.stringify({ rounds, split, faded }));
  assert.ok(s.ready > s.ended * LAYERS * 0.5, JSON.stringify(s));
});

test("no frame takes the whole end of a round, it takes only a few, and the guess of the hand-over is a good one", async () => {
  const a = await rig(true, { tick: 1.6 });
  const spent: number[] = [], off: number[] = [], long: number[] = [], P = a.M.Placement.prototype, fade = P.symbolFadeChange;
  let step = 0;
  P.symbolFadeChange = function (this: Any, t: number) { return (step = fade.call(this, t)); };
  let since = -1, was = a.style.placement;
  for (let f = 0; f < 400; f++) {
    a.frame(25);
    const p = a.style.pauseablePlacement;
    if (p._currentPlacementIndex < 0 && !p._stageSeen) { p._stageSeen = true; since = f; }
    if (f > 60) spent.push(a.last());
    if (a.style.placement !== was) {
      if (f > 60) { long.push(f - since + 1); off.push(Math.abs(step - fade.call(was, a.time())) * 300); }
      was = a.style.placement;
    }
  }
  assert.ok(long.length > 15);
  assert.ok(Math.max(...long) <= FRAMES + 1, `${long}`);
  assert.ok(Math.max(...spent) <= MAX_MS + 5, `${Math.max(...spent)} ms of work in one frame`);
  assert.ok(Math.max(...off) <= 26, `the hand-over came ${Math.max(...off)} ms from where it was expected`);
  assert.ok(MIN_MS < MAX_MS);
});

test("a round that must be done at once is, collision drawing is left alone, and undo in the middle leaves MapLibre to finish", async () => {
  const a = await rig(true);
  const ended = () => a.stage().stats().ended;
  a.frame(400, true);
  assert.equal(ended(), 0, "a full round goes MapLibre's way");
  assert.equal(a.style.placement.commitTime, a.time());
  for (let f = 0; f < 60 && !ended(); f++) a.frame(30);
  assert.ok(ended());
  // rounds that change nothing: the map may go to rest
  a.still.on = true;
  for (let f = 0; f < 80; f++) a.frame(30);
  const quiet = a.style.placement, since = quiet.lastPlacementChangeTime;
  assert.ok(since < quiet.commitTime - 300, "not counted as a change");
  assert.ok(ended() > 3);
  a.still.on = false;
  // stop in the middle of an end
  let f = 0;
  while (f++ < 200) { a.frame(30); const p = a.style.pauseablePlacement; if (p._currentPlacementIndex < 0 && !p.isDone()) break; }
  assert.ok(f < 200, "caught one under way");
  const old = a.style.placement, n = ended();
  a.stage().undo();
  a.frame(30);
  assert.notEqual(a.style.placement, old, "handed over by MapLibre");
  assert.equal(ended(), n);
  assert.equal(a.style.placement.commitTime, a.time());
  for (const nothing of [null, {}, { placement: {} }, { pauseablePlacement: {}, placement: {}, crossTileSymbolIndex: {} }]) installLabelStage(nothing).undo();
});

test("contract with the installed maplibre-gl", () => {
  const style = ml("style/style.ts"), pause = ml("style/pauseable_placement.ts"), place = ml("symbol/placement.ts");
  assert.match(style, /this\.pauseablePlacement\.continuePlacement\(this\._order, this\._layers, layerTiles\);\s*if \(this\.pauseablePlacement\.isDone\(\)\) \{\s*this\.placement = this\.pauseablePlacement\.commit\(now\(\)\);/);
  assert.match(style, /if \(placementCommitted \|\| symbolBucketsChanged\) \{\s*for \(const layerID of this\._order\) \{/);
  assert.match(pause, /while \(this\._currentPlacementIndex >= 0\)/);
  assert.match(pause, /commit\(now: number\) \{\s*this\.placement\.commit\(now\);\s*return this\.placement;/);
  // everything commit() leaves behind is set here
  const commit = place.slice(place.indexOf("    commit(now: number)"), place.indexOf("    updateLayerOpacities("));
  assert.deepEqual([...new Set([...commit.matchAll(/this\.(\w+)(?:\[\w+\])? =(?!=)/g)].map((m) => m[1]))].sort(), ["commitTime", "lastPlacementChangeTime", "opacities", "placedOrientations", "prevZoomAdjustment", "variableOffsets", "zoomAtLastRecencyCheck"]);
  const loaded = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "loadedMap.ts"), "utf8");
  assert.match(loaded, /undo\.push\(installLabelWrite\(st\.placement\)\);\s*const stage = installLabelStage\(st\);[^\n]*\n\s*undo\.push\(stage\.on \? stage\.undo : writeChangedLabels\(st\)\);/);
});
