// labelMatch.test.ts — MapLibre's own index beside ours, over long random walks: two symbols must share a number exactly where they do there.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { asText, installLabelMatch, NumberPool } from "./labelMatch.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "labelmatch-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { CrossTileSymbolIndex: "symbol/cross_tile_symbol_index.ts", SymbolInstanceArray: "data/array_types.g.ts", OverscaledTileID: "tile/tile_id.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const load = async (n: string): Promise<Any> => import(`${join(dir, "ml.mjs")}?${n}`); // a module each: the change goes on a class
const S = await load("stock"), O = await load("ours");

let seed = 5;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
type P = [number, number, number];
/** points in one z4 tile, 0 to 1, in clumps, some at the very same place, with `names` different names */
function points(n: number, names: number, clump = 0.05): P[] {
  const out: P[] = [];
  while (out.length < n) {
    const x = rnd(), y = rnd();
    for (let i = 0; i < 40; i++) { const p: P = [x + (rnd() + rnd() - 1) * clump, y + (rnd() + rnd() - 1) * clump, Math.floor(rnd() * names)]; if (p[0] < 0 || p[1] < 0 || p[0] >= 1 || p[1] >= 1) continue; out.push(p); if (rnd() < 0.1) out.push([p[0], p[1], p[2]]); }
  }
  return out;
}
const T = (M: Any, z: number, x: number, y: number, wrap: number, pts: P[], over: number) => {
  const n = 2 ** (z - 4), a = new M.SymbolInstanceArray();
  for (const [px, py, k] of pts) { const u = px * n - x, v = py * n - y; if (u >= 0 && v >= 0 && u < 1 && v < 1) a.emplaceBack(Math.floor(u * 8192), Math.floor(v * 8192), 0, 0, 0, 0, 0, 0, k, ...Array(20).fill(0)); }
  const bucket: Any = { symbolInstances: a, layerIds: ["p"] };
  return { tileID: new M.OverscaledTileID(z + over, wrap, z, 4 * n + x, 6 * n + y), getBucket: () => bucket, bucket };
};
const numbers = (t: Any) => { const s = t.bucket.symbolInstances, o: number[] = []; for (let i = 0; i < s.length; i++) o.push(s.get(i).crossTileID); return o; };

/** what a label placement leaves of a map's numbers: random ones it still shows, for a few rounds */
function rounds(style: Any) {
  return () => {
    const old = style.placement?.opacities ?? {}, opacities: Any = {}, placements: Any = {};
    for (const li of Object.values(style.crossTileSymbolIndex.layerIndexes) as Any[]) for (const z in li.indexes) for (const k in li.indexes[z]) for (const n of li.indexes[z][k].numbers) { placements[n] = {}; opacities[n] = {}; }
    for (const n in old) if (rnd() < 0.4) opacities[n] ??= {};
    style.placement = { opacities, placements, variableOffsets: {}, placedOrientations: {} };
    style.pauseablePlacement = { placement: rnd() < 0.5 ? style.placement : { opacities: {}, placements: {}, variableOffsets: {}, placedOrientations: {} } };
  };
}

test("the same symbols share a number over 60 random walks: zooming in, out, several levels at once, tiles replaced, round the world; numbers come back only when nothing is left of them", () => {
  let symbols = 0, shared = 0, again = 0, top = 0, stockTop = 0;
  for (let walk = 0; walk < 60; walk++) {
    const pts = points([300, 2000, 6000][walk % 3], [1, 3, 40, 5000][walk % 4], walk % 5 ? 0.05 : 0.004);
    const a = new S.CrossTileSymbolIndex(), b = new O.CrossTileSymbolIndex(), style: Any = { crossTileSymbolIndex: b }, undo = installLabelMatch({ style }), round = rounds(style);
    const pair = new Map<number, number>(); // ours to MapLibre's
    assert.deepEqual(Object.keys(b.layerIndexes), []);
    let held: { key: string; s: Any; o: Any }[] = [], lng = 0, z = 9, cx = rnd(), cy = rnd(), mark = 0;
    for (let step = 0; step < 14; step++) {
      z = Math.max(4, Math.min(11, z + Math.round(rnd() * 7 - 4))); cx = Math.min(0.99, Math.max(0, cx + (rnd() - 0.5) * 0.1)); cy = Math.min(0.99, Math.max(0, cy + (rnd() - 0.5) * 0.1));
      const n = 2 ** (z - 4), wrap = Math.round(lng / 360), over = z === 11 ? step % 2 : 0;
      if (rnd() < 0.3) held = held.filter(() => rnd() < 0.5);
      if (rnd() < 0.2 && held.length) held.splice(Math.floor(rnd() * held.length), 1); // comes back below as a new version, if it is in view
      for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) {
        const x = Math.floor(cx * n) + i, y = Math.floor(cy * n) + j, key = `${z}/${x}/${y}/${wrap}/${over}`;
        if (x < 0 || y < 0 || x >= n || y >= n || held.some((t) => t.key === key)) continue;
        held.push({ key, s: T(S, z, x, y, wrap, pts, over), o: T(O, z, x, y, wrap, pts, over) });
      }
      held = held.slice(-24);
      if (rnd() < 0.1) lng += rnd() < 0.5 ? 360 : -360;
      const before = a.crossTileIDs.maxCrossTileID, kept = new Set([style.placement, style.pauseablePlacement?.placement].flatMap((r) => (r ? [...Object.keys(r.opacities), ...Object.keys(r.placements)] : [])).map(Number));
      const ra = a.addLayer({ id: "p" }, held.map((t) => t.s), lng), rb = b.addLayer({ id: "p" }, held.map((t) => t.o), lng);
      assert.equal(rb, ra);
      for (const t of held) { const na = numbers(t.s), nb = numbers(t.o); na.forEach((v, i) => {
        const o = nb[i], was = pair.get(o); symbols++;
        if (v <= before) { shared++; assert.equal(was, v, `walk ${walk}, step ${step}, ${t.key}: number ${o} stood for ${was}`); }
        else if (was !== v) { if (o <= mark) again++; assert.ok(!kept.has(o), `number ${o} was still showing`); pair.set(o, v); }
      }); }
      const both = new Map<number, number>(); for (const t of held) { const na = numbers(t.s), nb = numbers(t.o); na.forEach((v, i) => { assert.equal(both.get(v) ?? nb[i], nb[i]); both.set(v, nb[i]); }); }
      assert.equal(new Set(both.values()).size, both.size, "two symbols with one number");
      mark = b.crossTileIDs.maxCrossTileID;
      if (rnd() < 0.7) round();
    }
    top += b.crossTileIDs.maxCrossTileID; stockTop += a.crossTileIDs.maxCrossTileID;
    undo();
  }
  assert.ok(again > 5000 && top < stockTop * 0.9, `${again} numbers used again, ${top} against ${stockTop}`);
  assert.ok(symbols > 100_000 && shared > symbols * 0.5, `${symbols} symbols, ${shared} kept a number`);
});

test("in a long session the numbers stay near what is on the map", () => {
  const pts = points(6000, 30), b = new O.CrossTileSymbolIndex(), style: Any = { crossTileSymbolIndex: b, _order: ["p"] }, undo = installLabelMatch({ style }), round = rounds(style);
  let most = 0, given = 0;
  for (let step = 0; step < 120; step++) {
    const z = 4 + (step % 4), n = 2 ** (z - 4), tiles: Any[] = [];
    for (let x = 0; x < Math.min(n, 3); x++) for (let y = 0; y < Math.min(n, 3); y++) tiles.push(T(O, z, (x + step) % n, y, 0, pts, 0));
    b.addLayer({ id: "p" }, tiles, 0); round();
    const live = tiles.reduce((s, t) => s + t.bucket.symbolInstances.length, 0); most = Math.max(most, live); given += live;
    if (step === 60) { b.pruneUnusedLayers([]); assert.deepEqual(Object.keys(b.layerIndexes), []); round(); round(); } // the layer is switched off and on
  }
  assert.ok(b.crossTileIDs.maxCrossTileID < most * 4 && given > most * 40, `up to ${b.crossTileIDs.maxCrossTileID} for ${most} at once`);
  undo();
});

test("nothing is lost when a tile gets new data, or its layer goes off the map", () => {
  const b = new O.CrossTileSymbolIndex(), style: Any = { crossTileSymbolIndex: b }, undo = installLabelMatch({ style }), round = rounds(style);
  const pts = points(800, 1), moved = pts.map(([x, y]): P => [x, y, 7]); let n = 0;
  for (let i = 0; i < 12; i++) {
    b.addLayer({ id: "p" }, [T(O, 4, 0, 0, 0, i % 2 ? moved : pts, 0)], 0); // no name in common: all new
    for (let r = 0; r < 25; r++) round(); // every fade ends
    if (i > 5) { b.pruneUnusedLayers([]); for (let r = 0; r < 25; r++) round(); }
    if (i === 1) n = b.crossTileIDs.maxCrossTileID;
  }
  assert.equal(b.crossTileIDs.maxCrossTileID, n); undo();
});

test("a number waits: for its tiles, for its fade, and for the round that was being placed when it went", () => {
  const style: Any = { placement: {}, pauseablePlacement: { placement: {} } }, pool = new NumberPool(() => style); let last = 5;
  const fresh = { generate: () => ++last }, take = () => pool.take(fresh), next = () => { style.placement = style.pauseablePlacement.placement; style.pauseablePlacement = { placement: {} }; };
  const two = new Uint32Array([1, 2]), one = new Uint32Array([1]), far = new Uint32Array([70000]);
  pool.hold(two); pool.hold(one); pool.hold(far); pool.letGo(two);
  assert.equal(take(), 6, "2 may still be placed by the round under way");
  style.pauseablePlacement.placement.placements = { 2: {} }; next();
  assert.equal(take(), 7, "it shows");
  next(); style.placement.opacities = { 2: {} };
  assert.equal(take(), 8, "it fades");
  next(); assert.equal(take(), 2); assert.equal(take(), 9, "1 is still held by the other tile");
  pool.letGo(one); next(); pool.hold(one);
  assert.equal(take(), 10, "held again before anyone took it"); pool.letGo(one); pool.letGo(far); next();
  assert.deepEqual([take(), take(), take()].sort((a, b) => a - b), [1, 11, 70000]);
  assert.equal(new NumberPool(() => undefined).take(fresh), 12, "without a map: only new ones");
});

test("far faster where it hurts: the widest tile over many finer ones", () => {
  const pts = points(15000, 1), time = (M: Any, ours: boolean) => {
    const index = new M.CrossTileSymbolIndex(), undo = ours ? installLabelMatch({ style: { crossTileSymbolIndex: index } }) : () => undefined;
    let best = Infinity;
    for (let r = 0; r < 4; r++) {
      const fine: Any[] = []; for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) fine.push(T(M, 7, x, y, 0, pts, 0));
      index.addLayer({ id: `l${r}` }, fine.map((t) => ((t.bucket.layerIds = [`l${r}`]), t)), 0);
      const wide = T(M, 4, 0, 0, 0, pts, 0); wide.bucket.layerIds = [`l${r}`];
      const t0 = performance.now(); index.addLayer({ id: `l${r}` }, [...fine, wide], 0); best = Math.min(best, performance.now() - t0);
    }
    undo();
    return best;
  };
  const stock = time(S, false), ours = time(O, true);
  assert.ok(ours < stock / 2, `${ours.toFixed(1)} ms against ${stock.toFixed(1)}`);
});

test("a new tile under one that holds a whole country: the same numbers as MapLibre, in a small part of the time", () => {
  // like the power plants: 14,000 symbols of 8 kinds on a few hundred grid points of the widest tile, which stays while others come
  const pts = points(14_000, 8, 0.02).map(([x, y, k]): P => [0.3 + x * 0.12, 0.4 + y * 0.08, k]);
  const run = (M: Any, ours: boolean) => {
    const index = new M.CrossTileSymbolIndex(), undo = ours ? installLabelMatch({ style: { crossTileSymbolIndex: index } }) : () => undefined, wide = T(M, 4, 0, 0, 0, pts, 0), out: number[][] = [];
    index.addLayer({ id: "p" }, [wide], 0);
    let ms = 0;
    for (const z of [8, 9, 10, 8]) {
      const n = 2 ** (z - 4), fine: Any[] = [];
      for (let x = Math.floor(0.3 * n); x <= 0.42 * n; x++) for (let y = Math.floor(0.4 * n); y <= 0.48 * n; y++) fine.push(T(M, z, x, y, 0, pts, 0));
      const t0 = performance.now(); index.addLayer({ id: "p" }, [wide, ...fine], 0); ms += performance.now() - t0;
      for (const t of fine) out.push(numbers(t));
    }
    undo();
    return { ms, out };
  };
  const stock = run(S, false), ours = run(O, true);
  assert.ok(ours.out.reduce((a, o) => a + o.length, 0) > 50_000);
  assert.deepEqual(ours.out, stock.out);
  assert.ok(ours.ms < stock.ms / 2.5, `${ours.ms.toFixed(1)} ms against ${stock.ms.toFixed(1)}`);
});

test("undone, or without the internals it stands on, MapLibre is as it was; and the page switches it on", () => {
  const index = new O.CrossTileSymbolIndex(), undo = installLabelMatch({ style: { crossTileSymbolIndex: index } }), t = T(O, 5, 0, 0, 0, points(500, 2), 0);
  index.addLayer({ id: "p" }, [t], 0);
  assert.equal(typeof index.layerIndexes.p.indexes[5][t.tileID.key].findMatches, "undefined");
  undo();
  const again = T(O, 5, 0, 0, 0, points(500, 2), 0); index.addLayer({ id: "p" }, [again], 0);
  assert.equal(typeof index.layerIndexes.p.indexes[5][again.tileID.key].findMatches, "function");
  assert.equal(installLabelMatch(null)(), undefined);
  assert.equal(installLabelMatch({ style: { crossTileSymbolIndex: { layerIndexes: {}, addLayer() { return false; } } } })(), undefined);
  const arrays = readFileSync(join(ML, "data/array_types.g.ts"), "utf8").split("class SymbolInstanceStruct")[1].slice(0, 3500);
  assert.match(arrays, /get anchorX\(\) \{ return this\._structArray\.int16\[this\._pos2 \+ 0\]/); assert.match(arrays, /get anchorY\(\) \{ return this\._structArray\.int16\[this\._pos2 \+ 1\]/);
  assert.match(arrays, /get key\(\) \{ return this\._structArray\.uint16\[this\._pos2 \+ 8\]/); assert.match(arrays, /get crossTileID\(\) \{ return this\._structArray\.uint32\[this\._pos4 \+ 12\]/);
  const source = readFileSync(join(ML, "symbol/cross_tile_symbol_index.ts"), "utf8");
  assert.match(source, /roundingFactor = 512 \/ EXTENT \/ 2;/); assert.match(source, /KDBUSH_THRESHHOLD = 128;/);
  assert.match(readFileSync(join(ML, "symbol/symbol_layout.ts"), "utf8"), /anchor\.x < 0 \|\| anchor\.x >= EXTENT \|\| anchor\.y < 0 \|\| anchor\.y >= EXTENT/, "no symbol outside its tile");
  assert.match(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8"), /installLabelMatch\(map\);/);
});

test("asText orders numbers as their text does", () => {
  const n = [0, 1, 2, 9, 10, 11, 19, 20, 99, 100, 101, 109, 110, 127, 999, 1000, 1001, 9999, 10_000, 12_345, 14_137, 99_999, 100_000, 123_456, 999_999, 1_000_000, 9_999_999, ...Array.from({ length: 400 }, () => Math.floor(10 ** (rnd() * 7)))];
  for (const a of n) for (const b of n) assert.equal(asText(a) < asText(b), `${a}` < `${b}`, `${a} ${b}`);
});
