// firstDraws.test.ts — the programs a layer will need, told without drawing it, against
// MapLibre's own layers and draw functions; and the draw nobody sees, on MapLibre's own context.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { drawOnce, NUMBERS, numbersOf, programsOf } from "./firstDraws.ts";
import { buildShadersInBackground } from "./mapOpening.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "first-draws-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = {
  createStyleLayer: "style/create_style_layer.ts", ProgramConfiguration: "data/program_configuration.ts", EvaluationParameters: "style/evaluation_parameters.ts", ZoomHistory: "style/zoom_history.ts",
  drawFill: "webgl/draw/draw_fill.ts", drawLine: "webgl/draw/draw_line.ts", drawCircles: "webgl/draw/draw_circle.ts", drawFillExtrusion: "webgl/draw/draw_fill_extrusion.ts", Context: "webgl/context.ts",
};
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error",
  define: { self: "globalThis", window: "globalThis" }, tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const layerOf = (spec: Any): Any => {
  const l = M.createStyleLayer({ id: "x", source: "s", ...spec }, {});
  l.updateTransitions({ now: 0, transition: { duration: 0, delay: 0 } });
  l.recalculate(new M.EvaluationParameters(9.3, { now: 0, fadeDuration: 0, zoomHistory: Object.assign(new M.ZoomHistory(), { lastIntegerZoom: 9 }), transition: {} }), []);
  return l;
};
const name = ([which, more]: [string, unknown[]]) => `${which} ${(more[0] as Any).cacheKey}`;
/** what MapLibre asks useProgram for when it draws a tile of this layer */
function drawn(l: Any): string[] {
  const asked = new Set<string>(), stop = {};
  const config = Object.assign(new M.ProgramConfiguration(l, 9, () => true), { updatePaintBuffers() { /* */ }, setConstantPatternPositions() { /* */ } });
  const deep: Any = new Proxy(function () { /* */ }, { get: (_, k) => (k === Symbol.toPrimitive ? () => 1 : k === "constantOr" ? undefined : deep), apply: () => deep, construct: () => deep });
  const painter: Any = new Proxy({ renderPass: "translucent", opaquePassEnabledForLayer: () => false, useProgram: (which: string, c: Any) => { asked.add(`${which} ${c.cacheKey}`); throw stop; } } as Any, { get: (t, k) => (k in t ? t[k] : deep) });
  const tiles = { getTile: () => ({ patternsLoaded: () => true, tileID: deep, imageAtlasTexture: { bind() { /* */ }, size: [1, 1] }, getBucket: () => ({ programConfigurations: { get: () => config } }) }) };
  const draw = { fill: M.drawFill, line: M.drawLine, circle: M.drawCircles, "fill-extrusion": M.drawFillExtrusion }[l.type as string] as Any;
  // the outline of an area comes after its inside: stop at the first, then at the second
  for (const pass of l.type === "fill" ? ["inside", "outline"] : ["all"]) {
    if (pass === "outline") { let n = 0; painter.useProgram = (which: string, c: Any) => { asked.add(`${which} ${c.cacheKey}`); if (n++) throw stop; return { draw() { /* */ } }; }; }
    try { draw(painter, tiles, l, [{}], {}); } catch (e) { if (e !== stop) throw e; }
  }
  return [...asked].sort();
}

test("the programs told for a layer are the ones MapLibre asks for when it draws it", () => {
  const byData = ["get", "n"], byZoom = ["interpolate", ["linear"], ["zoom"], 4, 1, 9, 3], both = ["interpolate", ["linear"], ["zoom"], 4, ["get", "n"], 9, 3];
  const specs: Any[] = [
    { type: "circle" }, { type: "circle", paint: { "circle-radius": byData, "circle-color": ["get", "c"] } }, { type: "circle", paint: { "circle-radius": both, "circle-opacity": byZoom } },
    { type: "circle", paint: { "circle-opacity": 0 } }, { type: "circle", paint: { "circle-opacity": 0, "circle-stroke-width": 2 } }, { type: "circle", paint: { "circle-opacity": 0, "circle-stroke-width": 2, "circle-stroke-opacity": 0 } },
    { type: "line" }, { type: "line", paint: { "line-width": byData, "line-color": ["get", "c"] } }, { type: "line", paint: { "line-dasharray": [2, 1] } }, { type: "line", paint: { "line-gradient": ["interpolate", ["linear"], ["line-progress"], 0, "red", 1, "blue"] } },
    { type: "line", paint: { "line-pattern": "p" } }, { type: "line", paint: { "line-width": 0 } }, { type: "line", paint: { "line-opacity": 0 } }, { type: "line", paint: { "line-width": both, "line-offset": byZoom } },
    { type: "fill" }, { type: "fill", paint: { "fill-color": ["get", "c"], "fill-opacity": both } }, { type: "fill", paint: { "fill-antialias": false } }, { type: "fill", paint: { "fill-opacity": 0 } }, { type: "fill", paint: { "fill-outline-color": "red" } },
    { type: "fill", paint: { "fill-pattern": "p" } }, { type: "fill", paint: { "fill-pattern": "p", "fill-outline-color": "red" } },
    { type: "fill-extrusion", paint: { "fill-extrusion-height": byData } }, { type: "fill-extrusion", paint: { "fill-extrusion-opacity": 0 } }, { type: "fill-extrusion", paint: { "fill-extrusion-pattern": "p" } },
  ];
  let some = 0;
  for (const spec of specs) {
    const l = layerOf(spec), told = programsOf(l, M.ProgramConfiguration, 9, () => false).map(name).sort();
    assert.deepEqual(told, drawn(l), JSON.stringify(spec));
    some += told.length;
  }
  assert.ok(some >= 20);
});

test("labels and icons: a program for each, and none for a layer that is off or has neither", () => {
  const of = (layout: Any, sdf = false, extra: Any = {}) => programsOf(Object.assign(layerOf({ type: "symbol", layout }), extra), M.ProgramConfiguration, 9, () => sdf).map((p) => [p[0], (p[1][0] as Any).cacheKey]);
  const text = of({ "text-field": ["get", "name"] }), icon = of({ "icon-image": "tree" });
  assert.equal(text[0][0], "symbolSDF"); assert.match(text[0][1], /text-color/); assert.doesNotMatch(text[0][1], /icon/);
  assert.equal(icon[0][0], "symbolIcon"); assert.match(icon[0][1], /icon-color/); assert.doesNotMatch(icon[0][1], /text/);
  assert.equal(of({ "icon-image": "tree" }, true)[0][0], "symbolSDF");
  assert.equal(of({ "icon-image": ["get", "i"], "text-field": "a" }).length, 2);
  assert.equal(of({}).length, 0);
  assert.equal(of({ "text-field": "a" }, false, { _evaluatedVisibility: "none" }).length, 0);
  for (const type of ["raster", "hillshade", "background", "heatmap"]) assert.equal(programsOf(layerOf({ type }), M.ProgramConfiguration, 9, () => false).length, 0);
  assert.equal(programsOf({ id: "c", type: "custom" }, M.ProgramConfiguration, 9, () => false).length, 0);
  assert.match(ml("data/bucket/symbol_bucket.ts"), /new ProgramConfigurationSet\(this\.layers, this\.zoom, property => property\.startsWith\('text'\)\)/);
  assert.match(ml("webgl/draw/draw_symbol.ts"), /const isSDF = isText \|\| bucket\.sdfIcons;/);
});

/** a graphics context that notes what is asked of it; numbers for its constants */
function noteGl() {
  const did: string[] = [], constants = new Map<string, number>();
  let made = 0;
  const gl: Any = new Proxy({}, { get: (_, k) => {
    if (typeof k !== "string") return undefined;
    if (/^[A-Z][A-Z0-9_]*$/.test(k)) return constants.get(k) ?? constants.set(k, constants.size + 1).get(k);
    if (k === "isContextLost") return () => false;
    if (k === "getExtension" || k === "getContextAttributes") return () => null;
    if (k === "getParameter") return () => 8;
    return (...a: Any[]) => { const show = (x: Any): string => (x && typeof x === "object" ? x.what ?? (x.length !== undefined ? `[${x.length}]` : "{}") : [...constants].find(([, n]) => n === x && typeof x === "number" && /Pointer|bindFramebuffer|Storage|drawArrays|bufferData/.test(k) && x > 40)?.[0] ?? String(x)); did.push(`${k} ${a.map(show).join(" ")}`.trim()); if (k.startsWith("create")) return { what: `${k.slice(6)}${++made}` }; return undefined; };
  } });
  return { gl, did, constants };
}

test("the draw nobody sees: into a picture of its own, with the layer's kinds of numbers, and MapLibre's state is as it was", () => {
  const { gl, did, constants } = noteGl(), context = new M.Context(gl);
  const mine = { what: "map program" }, page = { what: "map picture" }, cells = { what: "map cells" };
  context.program.set(mine); context.bindFramebuffer.set(page); context.bindVertexArray.set(cells); context.viewport.set([0, 0, 900, 500]);
  did.length = 0;
  const calls: Any[] = [], pointer = (at: number, many: number, kind: number, ...r: Any[]) => calls.push([at, many, [...constants].find(([, n]) => n === kind)?.[0], ...r]);
  const watched = new Proxy(gl, { get: (t, k) => (k === "vertexAttribPointer" ? pointer : t[k]) });
  context.gl = watched;
  assert.equal(drawOnce(context, { program: { what: "new" } as Any, attributes: { a_pos_normal: 0, a_data: 1, a_color: 2 } }, "lineSDF"), true);
  assert.deepEqual(calls, [[0, 2, "SHORT", false, 32, 0], [1, 4, "UNSIGNED_BYTE", false, 32, 0], [2, 4, "FLOAT", false, 32, 0]]);
  const at = (s: string) => did.findIndex((d) => d.startsWith(s)), draw = at("drawArrays");
  assert.ok(draw > 0 && did.filter((d) => /^draw/.test(d)).length === 1);
  const pictures = did.map((d, i) => [d, i] as const).filter(([d]) => d.startsWith("bindFramebuffer"));
  assert.match(pictures.filter(([, i]) => i < draw).at(-1)![0], /Framebuffer\d+$/, "its own");
  assert.match(pictures.at(-1)![0], /map picture$/);
  assert.deepEqual([context.program.get(), context.bindFramebuffer.get(), context.bindVertexArray.get(), context.viewport.get()], [mine, page, cells, [0, 0, 900, 500]]);
  assert.match(did.filter((d) => d.startsWith("useProgram")).at(-1)!, /map program/);
  assert.match(did.at(-1)!, /^deleteVertexArray/);
  // the second one makes no new picture
  const before = did.length;
  drawOnce(context, { program: { what: "new2" } as Any, attributes: { a_pos: 0 } }, "circle");
  assert.equal(did.slice(before).filter((d) => /^create(Framebuffer|Buffer|Renderbuffer)/.test(d)).length, 0);
  // and nothing where a piece is missing
  for (const [c, p] of [[undefined, {}], [{ gl: {} }, {}], [context, { program: {}, attributes: {}, failedToCreate: true }], [context, { program: {} }]] as Any[]) assert.equal(drawOnce(c, p, "line"), false);
});

test("contract with the installed maplibre-gl: the kinds of numbers of every value a layer is drawn from", () => {
  const TYPE: Record<string, string> = { Int16: "SHORT", Uint16: "UNSIGNED_SHORT", Uint8: "UNSIGNED_BYTE", Uint32: "UNSIGNED_INT", Float32: "FLOAT" };
  const seen = new Set<string>();
  for (const [file, program] of [["bucket/circle_attributes", "circle"], ["bucket/fill_attributes", "fill"], ["bucket/line_attributes", "line"], ["bucket/line_attributes_ext", "lineGradient"], ["bucket/dash_attributes", "lineSDF"], ["bucket/pattern_attributes", "fillPattern"], ["bucket/fill_extrusion_attributes", "fillExtrusion"], ["bucket/symbol_attributes", "symbolSDF"], ["pos_attributes", "raster"], ["pos3d_attributes", "terrain"]]) {
    const text = ml(`data/${file}.ts`).split("collisionVertexAttributes")[0];
    for (const [part, value] of text.matchAll(/\{\s*name: '(a_\w+)',[^}]*\}/g)) {
      const many = /components: (\d)/.exec(part)![1], kind = /type: '(\w+)'/.exec(part)![1];
      seen.add(value);
      const [n, type] = numbersOf(program, value) ?? [Number(many), "FLOAT"];
      assert.deepEqual([n, type], [Number(many), TYPE[kind]], `${file} ${value}`);
    }
  }
  for (const value of Object.keys(NUMBERS)) assert.ok(seen.has(value), `${value} is still one of MapLibre's`);
  assert.ok(seen.has("a_data") && seen.has("a_projected_pos"));
  // settings that depend on the data are floats, whole patterns and dashes aside
  assert.equal((ml("data/program_configuration.ts").match(/type: 'Float32',/g) ?? []).length, 2);
  assert.match(ml("webgl/vertex_buffer.ts"), /gl\[AttributeType\[member\.type\]\],\s*false,/);
});

test("in spare moments the layers that weren't in view get their programs for both sides, each drawn once", async () => {
  const { gl, did } = noteGl(), context = new M.Context(gl);
  const DONE = 77;
  let next: (() => void) | null = null; const waits: number[] = [];
  const real = new Proxy(gl, { get: (t, k) => (k === "getExtension" ? () => ({ COMPLETION_STATUS_KHR: DONE }) : k === "getProgramParameter" || k === "getShaderParameter" ? () => true : k === "getUniformLocation" ? () => ({}) : t[k]) });
  context.gl = real;
  const circle = layerOf({ type: "circle", id: "dots" }), line = layerOf({ type: "line", id: "far", paint: { "line-dasharray": [2, 1] } }), off = layerOf({ type: "fill", id: "off", layout: { visibility: "none" } });
  Object.assign(off, { _evaluatedVisibility: "none" });
  const projection: Any = { useGlobeRendering: false, _mercatorProjection: { shaderVariantName: "flat" }, _verticalPerspectiveProjection: { shaderVariantName: "globe" }, get shaderVariantName() { return (this.useGlobeRendering ? this._verticalPerspectiveProjection : this._mercatorProjection).shaderVariantName; } };
  const { Program } = await import(join(ML, "webgl/program.ts"));
  const none = { fragmentSource: "", vertexSource: "" };
  const painter: Any = { context, cache: {}, transform: { zoom: 9 }, style: { map: {}, projection, _order: ["dots", "far", "off"], _layers: { dots: circle, far: line, off } },
    useProgram(which: string, c?: Any) {
      const key = `${which}${c?.cacheKey ?? ""}/${this.style.projection.shaderVariantName}`;
      return (this.cache[key] ||= new Program(this.context, { fragmentSource: which, vertexSource: key, staticAttributes: ["in vec2 a_pos"], staticUniforms: [] }, c, () => ({}), false, false, none, "", []));
    },
    render() { painter.useProgram("circle", new M.ProgramConfiguration(circle, 9, () => true)); } };
  buildShadersInBackground({ painter }, { spare: (work, ms) => { next = work; waits.push(ms); return () => { next = null; }; } });
  for (let i = 0; i < 4; i++) painter.render();
  for (let i = 0; i < 400 && next; i++) { const w: () => void = next; next = null; w(); }
  assert.equal(next, null, "and then it is quiet");
  const has = Object.keys(painter.cache).map((k) => k.replace(/\/[uaz]_[^/]*/g, "")).sort();
  assert.deepEqual(has.filter((k) => !/^(atmos|proj|depth)/.test(k)), ["circle/flat", "circle/globe", "lineSDF/flat", "lineSDF/globe"]);
  assert.equal(did.filter((d) => d.startsWith("drawArrays")).length, has.length - 1, "all but the one that was drawn anyway");
  assert.ok(waits.filter((ms) => ms === 250).length === has.length - 1, "with a pause after each");
  // the frame that needs them builds nothing
  const made = did.filter((d) => d.startsWith("linkProgram")).length;
  projection.useGlobeRendering = true;
  painter.useProgram("lineSDF", new M.ProgramConfiguration(line, 5, () => true)); painter.render();
  assert.equal(did.filter((d) => d.startsWith("linkProgram")).length, made);
  // a layer switched on later is seen as soon as the page has built anything else
  painter.style._order.push("late"); painter.style._layers.late = layerOf({ type: "fill", id: "late" });
  painter.useProgram("raster");
  for (let i = 0; i < 400 && next; i++) { const w: () => void = next; next = null; w(); }
  assert.deepEqual(Object.keys(painter.cache).filter((k) => /^fill/.test(k)).map((k) => k.replace(/\/[uaz]_[^/]*/g, "")).sort(), ["fill/flat", "fill/globe", "fillOutline/flat", "fillOutline/globe"]);
});
