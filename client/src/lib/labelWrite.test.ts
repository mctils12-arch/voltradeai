// labelWrite.test.ts — MapLibre's own writer beside ours, on its own lists, through rounds of fades.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { installLabelWrite } from "./labelWrite.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "labelwrite-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { Placement: "symbol/placement.ts", "SymbolInstanceArray, SymbolOpacityArray, PlacedSymbolArray": "data/array_types.g.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const load = async (n: string): Promise<Any> => import(`${join(dir, "ml.mjs")}?${n}`);
const S = await load("stock"), O = await load("ours");

const rnd = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
interface Kind { text?: boolean; icon?: boolean; layout?: Record<string, unknown>; has?: string[]; vertical?: boolean; twins?: boolean }

/** one tile of `n` symbols: letters 1 to 9 each, up to three sides for a text, an icon, some of both */
function bucket(M: Any, n: number, id: number, kind: Kind, r: () => number): Any {
  const sym = new M.SymbolInstanceArray(), tp = new M.PlacedSymbolArray(), ip = new M.PlacedSymbolArray(), sent: string[] = [];
  let tv = 0, iv = 0;
  const put = (a: Any) => a.emplaceBack(...Array(16).fill(0));
  for (let i = 0; i < n; i++) {
    const letters = kind.text && r() < 0.9 ? 1 + Math.floor(r() * 9) : 0, up = letters && kind.vertical ? letters : 0, icon = kind.icon && r() < 0.9 ? (r() < 0.2 ? 8 : 4) : 0, iconUp = icon && kind.vertical ? 4 : 0;
    const side = letters ? put(tp) : -1, three = letters && r() < 0.2, side2 = three ? put(tp) : side, side3 = three ? put(tp) : side;
    const upAt = up ? put(tp) : -1, iconAt = icon ? put(ip) : -1, iconUpAt = iconUp ? put(ip) : -1;
    const number = kind.twins && r() < 0.2 ? id * 1000 + Math.floor(r() * i) : id * 1000 + i;
    sym.emplaceBack(0, 0, side, side2, side3, upAt, iconAt, iconUpAt, 0, 0, 0, 0, 0, 0, 0, 0, 0, i, letters * 4, up * 4, icon, iconUp, 0, number, 0, 0, 0, 0);
    tv += (letters + up) * 4; iv += icon + iconUp;
  }
  const letters = (placed: Any, v: number, name: string) => ({ opacityVertexArray: new M.SymbolOpacityArray(), layoutVertexArray: { length: v }, placedSymbolArray: placed, hasVisibleVertices: false,
    opacityVertexBuffer: { updateData: (a: Any) => { assert.equal(a.length, v / 4); sent.push(name); } } });
  const values: Record<string, unknown> = { "icon-text-fit": "none", ...kind.layout };
  return { bucketInstanceId: id, symbolInstances: sym, text: letters(tp, tv, "text"), icon: letters(ip, iv, "icon"), sent, sorted: 0, featureSortOrder: [id], allowVerticalPlacement: !!kind.vertical,
    layers: [{ id: "L", layout: { get: (k: string) => values[k] ?? false }, _unevaluatedLayout: { hasValue: (k: string) => !!kind.has?.includes(k) } }],
    hasTextData: () => tv > 0, hasIconData: () => iv > 0, hasIconCollisionBoxData: () => false, hasTextCollisionBoxData: () => false, sortFeatures(this: Any) { this.sorted++; } };
}
const show = (b: Any) => ({ t: [...b.text.opacityVertexArray.uint32.subarray(0, b.text.opacityVertexArray.length)], k: [...b.icon.opacityVertexArray.uint32.subarray(0, b.icon.opacityVertexArray.length)],
  th: Array.from({ length: b.text.placedSymbolArray.length }, (_, i) => [b.text.placedSymbolArray.get(i).hidden, b.text.placedSymbolArray.get(i).crossTileID]), kh: Array.from({ length: b.icon.placedSymbolArray.length }, (_, i) => b.icon.placedSymbolArray.get(i).hidden),
  see: [b.text.hasVisibleVertices, b.icon.hasVisibleVertices], sorted: b.sorted });

/** rounds of placement over three tiles of one layer; some symbols come without a state */
function run(M: Any, kind: Kind, ours: boolean) {
  const r = rnd(11), tiles = [1, 2, 3].map((id) => bucket(M, 60, kind.twins && id === 3 ? 2 : id, kind, r)), out: Any[] = [];
  if (kind.twins) tiles[2].bucketInstanceId = 3;
  let prev: Any = null, undo = () => {};
  for (let i = 0; i < 25; i++) {
    const p = Object.create(M.Placement.prototype);
    Object.assign(p, { transform: { zoom: 4, bearingInRadians: 0 }, prevPlacement: prev, placements: {}, opacities: {}, variableOffsets: {}, placedOrientations: {}, retainedQueryData: { 1: {}, 2: {} }, collisionCircleArrays: {}, collisionBoxArrays: new Map(), fadeDuration: 300, zoomAtLastRecencyCheck: 4, stale: false });
    for (const b of tiles) for (let s = 0; s < b.symbolInstances.length; s++) {
      const id = b.symbolInstances.get(s).crossTileID, calm = i > 15, known = calm || r() > (i < 3 ? 0.5 : 0.05);
      if (known) p.placements[id] = { text: calm || r() < 0.8, icon: calm || r() < 0.8, skipFade: r() < 0.1 };
      if (kind.has && known) p.variableOffsets[id] = { anchor: r() < 0.5 ? "left" : "right" };
      if (kind.vertical && known) p.placedOrientations[id] = r() < 0.5 ? 1 : 2;
    }
    p.commit(1000 + i * (i > 15 ? 400 : 90));
    if (ours && !i) undo = installLabelWrite(p);
    const seen = {};
    for (const b of tiles) { b.sent.length = 0; p.updateBucketOpacities(b, {}, seen, null); }
    out.push({ tiles: tiles.map(show), query: p.retainedQueryData, defaults: Object.keys(p.opacities).length, sent: tiles.reduce((a, b) => a + b.sent.length, 0) });
    prev = p;
  }
  undo();
  return out;
}

const KINDS: Record<string, Kind> = {
  names: { text: true }, icons: { icon: true }, both: { text: true, icon: true }, "one symbol twice": { text: true, icon: true, twins: true },
  "shown over others": { text: true, icon: true, layout: { "text-allow-overlap": true, "icon-allow-overlap": true } },
  "icons over others, text optional": { text: true, icon: true, layout: { "icon-allow-overlap": true, "text-optional": true } },
  "names over others, icon optional": { text: true, icon: true, layout: { "text-allow-overlap": true, "icon-optional": true } },
  "changing sides, left to MapLibre": { text: true, has: ["text-variable-anchor"] }, "top to bottom, left to MapLibre": { text: true, icon: true, vertical: true },
};
for (const [name, kind] of Object.entries(KINDS)) test(`${name}: every corner, every hidden mark and every flag as MapLibre writes them`, () => {
  const a = run(S, kind, false), b = run(O, kind, true);
  for (let i = 0; i < a.length; i++) { const { sent: x, ...p } = a[i], { sent: y, ...q } = b[i]; assert.deepEqual(q, p, `round ${i}`); assert.ok(y <= x); }
  if (!name.includes("MapLibre")) assert.equal(b[b.length - 1].sent, 0, "a tile that comes out as it was is not sent again");
});

test("far less work, and undo", () => {
  const time = (M: Any, ours: boolean) => {
    const b = bucket(M, 8000, 1, { text: true, icon: true }, rnd(3)), p = Object.create(M.Placement.prototype);
    Object.assign(p, { transform: { bearingInRadians: 0 }, placements: {}, opacities: {}, variableOffsets: {}, placedOrientations: {}, retainedQueryData: {}, collisionCircleArrays: {}, collisionBoxArrays: new Map() });
    for (let s = 0; s < 8000; s++) p.placements[1000 + s] = { text: s % 3 > 0, icon: s % 4 > 0 };
    p.commit(0);
    const undo = ours ? installLabelWrite(p) : () => {}, T: number[] = [];
    for (let i = 0; i < 30; i++) { const t = performance.now(); p.updateBucketOpacities(b, {}, {}, null); T.push(performance.now() - t); }
    undo();
    return Math.min(...T); // the run nothing else got in the way of
  };
  // a third of the time when alone; GitHub's machines, with everything else at once, have shown just over half
  const a = Math.min(time(S, false), time(S, false)), b = Math.min(time(O, true), time(O, true));
  assert.ok(b < a * 0.7, `${a.toFixed(2)} to ${b.toFixed(2)} ms`);
  if (process.env.SHOW) console.log(a, b);
  const own = O.Placement.prototype.updateBucketOpacities, p = Object.create(O.Placement.prototype);
  installLabelWrite(p)(); assert.equal(O.Placement.prototype.updateBucketOpacities, own);
  installLabelWrite(null)(); installLabelWrite({})();
});

test("the page has it", () => {
  assert.match(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "loadedMap.ts"), "utf8"), /undo\.push\(installLabelWrite\(st\.placement\), writeChangedLabels\(st\)\)/);
});
