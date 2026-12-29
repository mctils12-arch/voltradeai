// nameDraw.test.ts — MapLibre's own painter on a stand-in graphics card that keeps every setting; both ways must draw the same things with the same settings.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createPlaces, installNameDraw } from "./nameDraw.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "namedraw-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { Painter: "render/painter.ts", createStyleLayer: "style/create_style_layer.ts", SymbolBuffers: "data/bucket/symbol_bucket.ts", ProgramConfigurationSet: "data/program_configuration.ts", OverscaledTileID: "tile/tile_id.ts", GlobeTransform: "geo/projection/globe_transform.ts",
  MercatorTransform: "geo/projection/mercator_transform.ts", GlobeProjection: "geo/projection/globe_projection.ts", MercatorProjection: "geo/projection/mercator_projection.ts", LngLat: "geo/lng_lat.ts", EvaluationParameters: "style/evaluation_parameters.ts", ZoomHistory: "style/zoom_history.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, loader: { ".glsl": "text" }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker", "ImageBitmap"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
Object.assign(globalThis, { WebGL2RenderingContext: class { static [Symbol.hasInstance]() { return true; } } });

/** A graphics card that draws nothing, keeps every setting, and writes all of them down at each draw. */
function card() {
  let ids = 0, unit = 0, program: Any = null, vao: Any = null, calls = 0;
  const draws: string[] = [], on: Record<string, Any> = {}, set: Record<string, Any> = {}, tex: Record<number, Any> = {}, buffers: Record<string, Any> = {};
  const list = (v: Any) => Array.from(v as number[]);
  const does: Record<string, (...a: Any[]) => Any> = {
    getShaderParameter: () => true, getProgramParameter: () => true, isContextLost: () => false, getExtension: () => ({}), getContextAttributes: () => ({}), getParameter: (p) => (p === "MAX_TEXTURE_SIZE" ? 8192 : [0, 0, 1, 1]),
    createProgram: () => ({ id: ++ids, u: {} as Record<string, Any> }), createVertexArray: () => ({ id: ++ids, a: {} as Record<string, Any> }), createBuffer: () => ({ id: ++ids }), createTexture: () => ({ id: ++ids }),
    getUniformLocation: (p, name) => ({ p, name }), useProgram: (p) => { program = p; }, bindVertexArray: (v) => { vao = v; }, activeTexture: (u) => { unit = u; }, bindTexture: (_t, x) => { tex[unit] = x?.id; },
    bindBuffer: (t, b) => { buffers[t] = b?.id; if (vao && t === "ELEMENT_ARRAY_BUFFER") vao.a.index = b?.id; }, enableVertexAttribArray: (i) => { vao.a[`on${i}`] = 1; }, vertexAttribPointer: (i, ...r) => { vao.a[i] = [buffers.ARRAY_BUFFER, ...r]; }, vertexAttribIPointer: (i, ...r) => { vao.a[i] = [buffers.ARRAY_BUFFER, ...r]; },
    enable: (c) => { on[c] = 1; }, disable: (c) => { on[c] = 0; }, texParameteri: (_t, k, v) => { set[`${tex[unit]}.${k}`] = v; },
    drawElements: (...a) => { draws.push(JSON.stringify({ a, program: program.id, u: Object.entries(program.u).sort(), attrs: vao.a, on, set, tex })); },
  };
  for (const n of ["uniform1i", "uniform1f", "uniform2f", "uniform3f", "uniform4f"]) does[n] = (l, ...v) => { if (!l) return; assert.equal(l.p, program, "a setting for the program in use"); l.p.u[l.name] = v; };
  does.uniformMatrix4fv = (l, _t, v) => { if (!l) return; assert.equal(l.p, program); l.p.u[l.name] = list(v); };
  for (const n of ["depthFunc", "depthMask", "depthRange", "stencilFunc", "stencilMask", "stencilOp", "blendFunc", "blendColor", "colorMask", "cullFace", "frontFace", "blendEquation"]) does[n] = (...v) => { set[n] = v; };
  const gl = new Proxy({} as Any, { get(t, k) { if (typeof k === "symbol" || k in t) return t[k]; if (/^drawingBuffer/.test(k)) return 900; if (/^[A-Z0-9_]+$/.test(k)) return t[k] = k; const f = does[k] ?? (() => (k.startsWith("create") ? {} : undefined)); return t[k] = (...a: Any[]) => { calls++; return f(...a); }; } });
  // numbers where the code compares or counts with them
  Object.assign(gl, { ALWAYS: 0x207, KEEP: 0x1e00, BACK: 0x405, CCW: 0x901, FRONT: 0x404, CW: 0x900 });
  return { gl, draws, get calls() { return calls; } };
}

let globeView = true;
function scene(style: Any, o: Any = {}) {
  const c = card(), opt = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false }, t = globeView ? new M.GlobeTransform(opt) : new M.MercatorTransform(opt), zoom = o.zoom ?? 10.4;
  t.resize(1280, 585); t.setZoom(zoom); t.setCenter(new M.LngLat(-80.84, 35.23)); t.setPitch(o.pitch ?? 55); t.setBearing(30);
  const p = new M.Painter(c.gl, t); p.resize(1280, 585, 1.5);
  const depth = { id: "depth" }, terrain = { getElevation: () => 200, getTerrainData: (id: Any) => ({ u_depth: 2, u_terrain: 3, u_terrain_dim: 512, u_terrain_matrix: new Float32Array(16).fill(id.canonical.x % 7), u_terrain_unpack: [1, 2, 3, 4], u_terrain_exaggeration: 1.3, texture: { id: `dem${id.canonical.y % 2}` }, depthTexture: depth, tile: null }) };
  const zh = new M.ZoomHistory(); zh.update(zoom, 0);
  p.style = { map: { terrain: o.flat ? null : terrain }, projection: globeView ? new M.GlobeProjection() : new M.MercatorProjection() };
  p.options = { rotating: false, zooming: !!o.zooming, fadeDuration: o.fade ?? 0 }; p.renderPass = "translucent"; p.currentLayer = 7; p.symbolFadeChange = 0.5; p.depthEpsilon = 1 / 65536; p.opaquePassCutoff = o.cutoff ?? 0;
  const layer = M.createStyleLayer({ id: "towns", type: "symbol", source: "s", layout: { "text-field": "x", "icon-image": "y", ...style.layout }, paint: { "text-color": "#fff", "text-halo-color": "rgba(3,7,13,0.9)", "text-halo-width": 1.3, ...style.paint } }, {});
  layer.recalculate(new M.EvaluationParameters(zoom, { zoomHistory: zh, now: 0, fadeDuration: 150, transition: {} }), []);
  const texture = (n: string) => ({ size: [n.length * 64, 512], bind(f: Any, w: Any) { c.gl.bindTexture(c.gl.TEXTURE_2D, { id: n }); c.gl.texParameteri(0, "MAG", f); c.gl.texParameteri(0, "WRAP", w); } });
  const tiles = new Map<Any, Any>(), x = Math.floor((-80.84 / 360 + 0.5) * 1024), feature = (k: number) => ({ type: 1, id: k, properties: { v: k }, geometry: [] });
  for (let k = 0; k < 9; k++) {
    const old = k > 6, id = old ? new M.OverscaledTileID(9, 0, 9, (x >> 1) + k - 7, 201) : new M.OverscaledTileID(10, 0, 10, x - 1 + (k % 3), 402 + Math.floor(k / 3));
    const some = (pieces: number) => {
      const b = new M.SymbolBuffers(new M.ProgramConfigurationSet([layer], id.overscaledZ));
      for (let s = 0; s < pieces; s++) {
        if (k === 0) b.segments.forceNewSegmentOnNextPrepare(); // a tile with more than one piece can hold
        const seg = b.segments.prepareSegment(4, b.layoutVertexArray, b.indexArray, style.layout?.["symbol-sort-key"] ? (s * 5 + k * 3) % 11 : undefined);
        for (let v = 0; v < 4; v++) { b.layoutVertexArray.emplaceBack(k, s, v, 0, 0, 0, 0, 0, 0, 0, 0, 0); b.dynamicLayoutVertexArray.emplaceBack(k, s, 0); b.opacityVertexArray.emplaceBack(0); }
        b.indexArray.emplaceBack(0, 1, 2); b.indexArray.emplaceBack(1, 2, 3); seg.vertexLength += 4; seg.primitiveLength += 2;
        b.programConfigurations.populatePaintArrays(b.layoutVertexArray.length, feature(k), s, { imagePositions: {}, canonical: id.canonical });
      }
      b.upload(p.context, false, true, false); b.hasVisibleVertices = k !== 4;
      return b;
    };
    const size = o.size ?? { kind: "constant", layoutSize: 11 };
    const bucket = { text: k === 5 ? undefined : some(3), icon: some(2), textSizeData: size, iconSizeData: size, sdfIcons: !!o.sdf && k !== 2, iconsInText: !!o.mixed && k === 3, canOverlap: !!o.overlap, iconsNeedLinear: k === 1, hasTextData: () => true, hasIconData: () => true };
    tiles.set(id, { tileID: id, tileSize: 512, getBucket: () => (k === 6 ? undefined : bucket), glyphAtlasTexture: texture(`glyphs${k}`), imageAtlasTexture: texture(`images-${k}`) });
  }
  const tm = { getTile: (id: Any) => tiles.get(id), map: {} };
  const draw = (rtt = false): string[] => { c.draws.length = 0; p.drawFunctions.symbol(p, tm, layer, [...tiles.keys()], {}, { isRenderingToTexture: rtt }); return c.draws.slice(); };
  return { c, p, t, layer, draw, tiles };
}

const composite = { kind: "composite", minZoom: 10, maxZoom: 11, interpolationType: { name: "exponential", base: 1.4 } };
const byV = ["get", "v"], hot = ["rgb", ["*", 20, byV], 9, 9];
const CASES: [string, Any, Any?][] = [
  ["names with an outline, and icons", {}],
  ["a thin outline: one draw", { paint: { "text-halo-width": 0.8 } }],
  ["no outline", { paint: { "text-halo-width": 0 } }],
  ["an outline by place", { paint: { "text-halo-width": ["*", 0.3, byV] } }],
  ["colors by place, and by place and zoom", { paint: { "text-color": hot, "text-opacity": ["interpolate", ["linear"], ["zoom"], 9, 0.2, 12, byV], "icon-opacity": ["interpolate", ["linear"], ["zoom"], 9, 0.1, 12, 0.7] } }],
  ["icons with a color, over each other, in order", { layout: { "symbol-sort-key": byV, "icon-allow-overlap": true, "icon-size": 1 }, paint: { "icon-color": hot, "icon-halo-width": 2, "icon-halo-color": "#000" } }, { sdf: true, overlap: true }],
  ["icons at their own size, map flat", { layout: { "icon-size": 1 }, paint: { "text-opacity": 0 } }, { pitch: 0, flat: true }],
  ["the same while zooming", { layout: { "icon-size": 1 }, paint: { "icon-opacity": 1 } }, { pitch: 0, zooming: true, fade: 300 }],
  ["lying on the map", { layout: { "text-pitch-alignment": "map", "text-rotation-alignment": "map", "icon-pitch-alignment": "map", "icon-rotation-alignment": "map" } }, { size: composite }],
  ["turned with the map, standing up", { layout: { "text-pitch-alignment": "viewport", "text-rotation-alignment": "map", "icon-pitch-alignment": "viewport", "icon-rotation-alignment": "map" } }, { size: { kind: "source" } }],
  ["below another layer's solid shapes", {}, { cutoff: 9, size: { kind: "camera", minZoom: 10, maxZoom: 11, minSize: 9, maxSize: 14, interpolationType: { name: "linear" } } }],
  ["letters so close that they touch", { layout: { "text-letter-spacing": -0.1 }, paint: { "text-halo-width": 0.5 } }],
];
const STOCK: typeof CASES = [
  ["along a line", { layout: { "symbol-placement": "line", "text-rotation-alignment": "viewport", "icon-rotation-alignment": "viewport" } }],
  ["shifted", { paint: { "text-translate": [3, 4] } }],
  ["lying down but not turned", { layout: { "text-pitch-alignment": "map", "text-rotation-alignment": "viewport" } }],
  ["icons in the text", {}, { mixed: true }],
];

test("every draw is the same: order, program, 40 settings, textures, buffers, blending; globe and flat, twice in a row, turned, into a picture", () => {
  let n = 0;
  for (globeView of [true, false]) for (const [name, style, o] of CASES) {
    const a = scene(style, o), b = scene(style, o);
    a.draw(); b.draw(); // the first draw of a tile also builds its buffers
    assert.deepEqual(b.draw(), a.draw());
    const undo = installNameDraw({ painter: b.p }); b.draw();
    a.draw();
    for (const turn of [0, 0, 12, -40]) for (const rtt of [false, true]) {
      if (turn) { a.t.setBearing(turn); b.t.setBearing(turn); }
      const before = a.draw(rtt), after = b.draw(rtt);
      assert.ok(before.length > 5, `${name}: ${before.length} draws`);
      assert.deepEqual(after, before, name); n += before.length;
    }
    undo(); assert.deepEqual(b.draw(), a.draw(), `${name}, and stock again after it`);
  }
  assert.ok(n > 2000, `${n} draws compared`);
});

test("what it can't do goes to MapLibre, whole", () => {
  globeView = true;
  for (const [name, style, o] of STOCK) {
    const s = scene(style, o); if (name === "along a line") for (const [, t] of s.tiles) { const b = t.getBucket(); if (b) Object.assign(b, { lineVertexArray: { length: 0 } }); }
    let stock = 0; const own = s.p.drawFunctions.symbol;
    s.p.drawFunctions = { ...s.p.drawFunctions, symbol: (...a: Any[]) => { stock++; return name === "along a line" ? undefined : own(...a); } };
    installNameDraw({ painter: s.p }); s.draw(); s.draw(); s.draw();
    assert.equal(stock, 3, name);
  }
  const s = scene({}); let stock = 0; const own = s.p.drawFunctions.symbol;
  s.p.drawFunctions = { ...s.p.drawFunctions, symbol: (...a: Any[]) => { stock++; return own(...a); } };
  installNameDraw({ painter: s.p }); s.draw(); s.draw();
  assert.equal(stock, 1, "only the very first draw, which shows it how MapLibre keeps its buffers");
  s.p.renderPass = "opaque"; s.draw(); assert.equal(stock, 2);
});

test("far less is said to the graphics card", () => {
  globeView = true;
  const s = scene({}); s.draw(); s.draw();
  let n = s.c.calls; s.t.setBearing(31); s.draw(); const before = s.c.calls - n;
  installNameDraw({ painter: s.p }); s.draw(); s.t.setBearing(32);
  n = s.c.calls; s.draw(); const after = s.c.calls - n;
  assert.ok(after < before * 0.85, `${after} calls against ${before}`);
});

test("a tile's place is worked out once a view, and again when the view changes", () => {
  let asked = 0;
  const tr: Any = { zoom: 5, isGlobeRendering: true, modelViewProjectionMatrix: new Float64Array(16).fill(1), getProjectionData: (o: Any) => { asked++; return o; } }, at = createPlaces(), c: Any = { key: "a" };
  assert.equal(at(tr, c, true, 1), at(tr, c, true, 1)); assert.equal(asked, 1);
  assert.notEqual(at(tr, c, false, 1), at(tr, c, true, 1)); assert.equal(asked, 2);
  tr.modelViewProjectionMatrix[13] = 2; at(tr, c, true, 1); assert.equal(asked, 3);
  at(tr, c, true, 0.5); assert.equal(asked, 4);
  tr.isGlobeRendering = false; at(tr, c, true, 0.5); assert.equal(asked, 5);
  at({ ...tr }, c, true, 0.5); assert.equal(asked, 6);
});

test("without the internals it stands on, nothing changes; and the page switches it on", () => {
  assert.equal(installNameDraw(null)(), undefined);
  const painter = { drawFunctions: { symbol() {} } }, was = painter.drawFunctions;
  installNameDraw({ painter }); assert.equal(painter.drawFunctions, was);
  const program = readFileSync(join(ML, "webgl/program.ts"), "utf8"), draw = readFileSync(join(ML, "webgl/draw/draw_symbol.ts"), "utf8");
  assert.equal(program.match(/for \(const \w+ in this\.\w+Uniforms\)|for \(const fieldName in projectionData\)|configuration\.setUniforms\(/g)!.length, 4, "a draw sets these four kinds of settings and no other");
  assert.equal(draw.match(/program\.draw\(/g)!.length, 1);
  assert.match(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8"), /installLineNames\(map\);\s*installNameDraw\(map\);/);
});
