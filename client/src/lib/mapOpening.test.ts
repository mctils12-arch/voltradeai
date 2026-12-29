// mapOpening.test.ts — what the page does while the map's layers arrive.
// MapLibre's own classes are used where they can be imported, so these compare
// with the installed library and not with a copy of it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { buildShadersInBackground, installMapOpening, sendPlainData } from "./mapOpening.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const load = (p: string): Promise<any> => import(join(ML, p));
const datamap = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");

// ── A. a layer's data goes to the worker as it is ───────────────────────────

type Posted = { type: string; id: string; data: Record<string, unknown> };
// serialize() asks whether a value is one of the browser's own kinds
(globalThis as Record<string, unknown>).ImageData ??= class ImageData {};
/** a worker connection made of MapLibre's own serialize(), as in util/actor.ts */
async function rig() {
  const { serialize } = await load("util/web_worker_transfer.ts");
  const posted: Posted[] = [];
  const copied = { features: 0 };
  class Actor {
    target = { postMessage: (m: Posted, _options?: unknown) => { posted.push(structuredClone(m)); } };
    sendAsync(message: { type: string; data: Record<string, unknown> }): Promise<string> {
      return new Promise((resolve) => {
        const buffers: unknown[] = [];
        const data = message.data?.data as { features?: unknown[] } | null;
        copied.features += data?.features?.length ?? 0;
        this.target.postMessage({ ...message, id: "1", data: serialize(message.data, buffers) }, { transfer: buffers });
        resolve("answer");
      });
    }
  }
  const actors = [new Actor(), new Actor()];
  return { map: { style: { dispatcher: { actors } } }, actors, posted, copied };
}
const geojson = () => ({
  type: "FeatureCollection",
  features: Array.from({ length: 50 }, (_, i) => ({
    type: "Feature", id: i, geometry: { type: "Point", coordinates: [i, -i / 3] },
    properties: { name: `Plant ${i}`, mw: i * 1.5, off: null, tags: ["a", { b: true }], gone: undefined },
  })),
});

test("sendPlainData: the worker is sent the very message it was sent before, without the hand-made copy", async () => {
  const r = await rig();
  const message = { type: "LD", data: { type: "geojson", source: "plants", data: geojson(), geojsonVtOptions: { maxZoom: 18, cluster: false } } };
  await r.actors[0].sendAsync(message);
  assert.equal(r.copied.features, 50);
  const undo = sendPlainData(r.map);
  const target = r.actors[1].target;
  assert.equal(await r.actors[1].sendAsync(message), "answer");
  assert.deepEqual(r.posted[1], r.posted[0]);
  assert.equal(r.copied.features, 50, "not walked by hand again");
  assert.equal(r.actors[1].target, target, "the connection is as it was");
  assert.equal(message.data.data.features.length, 50, "the caller's message is untouched");
  undo();
  await r.actors[0].sendAsync(message);
  assert.equal(r.copied.features, 100, "undone");
});

test("sendPlainData: a caller may change its data right after sending it", async () => {
  const r = await rig();
  sendPlainData(r.map);
  const data = geojson();
  void r.actors[0].sendAsync({ type: "LD", data: { data } });
  data.features.length = 0;
  assert.equal((r.posted[0].data.data as { features: unknown[] }).features.length, 50);
});

test("sendPlainData: every other message, and data that is an address or a change, goes the stock way", async () => {
  const r = await rig();
  sendPlainData(r.map);
  const seen: unknown[] = [];
  const target = r.actors[0].target;
  target.postMessage = (m: Posted) => { seen.push(m); };
  await r.actors[0].sendAsync({ type: "LT", data: { data: geojson(), uid: 4 } });
  await r.actors[0].sendAsync({ type: "LD", data: { request: { url: "https://x/y.json" }, source: "s" } });
  await r.actors[0].sendAsync({ type: "LD", data: { dataDiff: { removeAll: true }, source: "s" } });
  assert.equal(r.copied.features, 50, "a tile request is copied by MapLibre as before");
  assert.deepEqual(seen.map((m) => Object.keys((m as Posted).data)), [["data", "uid"], ["request", "source"], ["dataDiff", "source"]]);
});

test("sendPlainData: installed once, and nothing when a piece is missing", async () => {
  const r = await rig();
  const undo = sendPlainData(r.map), again = sendPlainData(r.map);
  again();
  await r.actors[0].sendAsync({ type: "LD", data: { data: geojson() } });
  assert.equal(r.copied.features, 0, "the second undo had nothing to undo");
  undo();
  for (const nothing of [null, {}, { style: {} }, { style: { dispatcher: { actors: [] } } }, { style: { dispatcher: { actors: [{}] } } }]) sendPlainData(nothing)();
});

test("contract with the installed maplibre-gl: how a layer's data is sent, and read in the worker", () => {
  assert.match(ml("util/actor_messages.ts"), /loadData = 'LD',/);
  assert.match(ml("source/geojson_source.ts"), /this\.actor\.sendAsync\(\{type: MessageType\.loadData, data: options\}\)/);
  assert.match(ml("source/geojson_source.ts"), /if \(data !== undefined\) \{\s*params\.data = data;/);
  assert.match(ml("util/actor.ts"), /data: serialize\(message\.data, buffers\)\s*\};\s*this\.target\.postMessage\(messageToPost, \{transfer: buffers\}\);/);
  assert.match(ml("util/dispatcher.ts"), /this\.actors\.push\(actor\);/);
  // plain objects gain nothing in serialize(): only a class of MapLibre's own is named
  assert.match(ml("util/web_worker_transfer.ts"), /if \(classRegistryKey !== 'Object'\) \{\s*properties\.\$name = classRegistryKey;/);
});

// ── B. programs for the graphics chip ───────────────────────────────────────

const DONE = 0x91b1;
/** Enough of a graphics context for MapLibre's Program: it notes each question
 *  that would make the page wait for the chip. */
class Gl {
  FRAGMENT_SHADER = 0x8b30; VERTEX_SHADER = 0x8b31; COMPILE_STATUS = 0x8b81; LINK_STATUS = 0x8b82;
  made: { id: number; shaders: { type: number; text: string }[]; at: Record<string, number>; linked: boolean }[] = [];
  done = new Set<number>(); waits: string[] = []; broken = false; lost = false; parallel = true;
  getExtension(name: string) { return this.parallel && name === "KHR_parallel_shader_compile" ? { COMPLETION_STATUS_KHR: DONE } : null; }
  isContextLost() { return this.lost; }
  createProgram() { const p = { id: this.made.length + 1, shaders: [], at: {}, linked: false }; this.made.push(p); return p; }
  createShader(type: number) { return { type, text: "" }; }
  shaderSource(s: { text: string }, text: string) { s.text = text; }
  compileShader() { /* */ }
  deleteShader() { /* */ }
  attachShader(p: Gl["made"][0], s: { type: number; text: string }) { p.shaders.push({ ...s }); }
  bindAttribLocation(p: Gl["made"][0], i: number, name: string) { p.at[name] = i; }
  linkProgram(p: Gl["made"][0]) { p.linked = true; }
  getShaderParameter() { this.waits.push("shader"); return true; }
  getProgramParameter(p: Gl["made"][0], what: number) {
    if (what === DONE) return this.done.has(p.id);
    if (!this.done.has(p.id)) this.waits.push("program");
    return !this.broken;
  }
  getProgramInfoLog() { return "why"; }
  getShaderInfoLog() { return ""; }
  getUniformLocation(p: Gl["made"][0], name: string) { if (!this.done.has(p.id)) this.waits.push("uniform"); return { program: p.id, name }; }
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;
async function shaderRig(over: Partial<Gl> = {}) {
  const { Program } = await load("webgl/program.ts");
  const gl = Object.assign(new Gl(), over);
  const context = { gl };
  const source = { fragmentSource: "f", vertexSource: "v", staticAttributes: ["in vec2 a_pos"], staticUniforms: ["uniform float u_size"] };
  const uniforms = (c: Any, at: Any) => ({ u_size: { gl: c.gl, location: at.u_size } });
  const globe = {
    useGlobeRendering: true, _mercatorProjection: { shaderVariantName: "flat" }, _verticalPerspectiveProjection: { shaderVariantName: "globe" },
    get shaderVariantName() { return (this.useGlobeRendering ? this._verticalPerspectiveProjection : this._mercatorProjection).shaderVariantName; },
  };
  let drawn = 0, freed = 0;
  const painter: Any = {
    context, cache: {}, terrain: "",
    style: { map: {}, projection: globe },
    // the shape of Painter.useProgram
    useProgram(name: string, _configuration?: unknown) {
      const key = `${name}/${this.style.projection.shaderVariantName}${this.terrain}`;
      this.cache[key] ||= new Program(this.context, { ...source, vertexSource: `v ${key}` }, null, uniforms, false, false, { fragmentSource: "", vertexSource: "" }, "", []);
      return this.cache[key];
    },
    render() { for (const name of painter.layers) if (!painter.useProgram(name).failedToCreate) drawn++; },
    layers: ["line"],
  };
  const map: Any = { painter, terrain: { tileManager: { freeRtt: () => { freed++; } } }, _placementDirty: false };
  return { map, painter, gl, context, drawn: () => { const n = drawn; drawn = 0; return n; }, freed: () => freed };
}

test("shaders: a layer's first frame does not wait for its program; it is drawn once the program is ready", async () => {
  const stock = await shaderRig();
  stock.painter.render();
  assert.ok(stock.gl.waits.length >= 3, "MapLibre alone waits for both halves and for the program");

  const r = await shaderRig();
  buildShadersInBackground(r.map);
  r.painter.render();
  assert.deepEqual([r.drawn(), r.gl.waits.length, r.gl.made.length], [0, 0, 1]);
  assert.equal(r.map._placementDirty, true, "the map asks for another frame and is not at rest");
  r.map._placementDirty = false;
  r.painter.render();
  assert.deepEqual([r.drawn(), r.gl.waits.length, r.gl.made.length], [0, 0, 1], "still being built, not begun again");
  r.gl.done.add(1);
  r.map._placementDirty = false;
  r.painter.render();
  assert.deepEqual([r.drawn(), r.gl.waits.length, r.gl.made.length], [1, 0, 2], "drawn with the program that was built (the second is the flat map's, ahead)");
  assert.equal(r.map._placementDirty, false, "and the map may rest");
  assert.equal(r.freed(), 1, "the ground picture made without this line is made again");
  // the same program as MapLibre's own, from the same text
  const mine = r.painter.cache["line/globe"], theirs = stock.painter.cache["line/globe"];
  assert.equal(mine.program, r.gl.made[0]);
  assert.deepEqual({ ...r.gl.made[0] }, { ...stock.gl.made[0] });
  assert.deepEqual(mine.attributes, theirs.attributes);
  assert.deepEqual(mine.fixedUniforms.u_size.location, { program: 1, name: "u_size" });
  assert.equal(mine.fixedUniforms.u_size.gl, r.gl, "it draws with the real context");
  assert.equal(r.painter.context, r.context);
});

test("shaders: what is kept after one draw, the ground and the masks are built at once, as before", async () => {
  for (const name of ["hillshadePrepare", "heatmap", "raster", "terrain", "background", "clippingMask", "sky"]) {
    const r = await shaderRig();
    buildShadersInBackground(r.map);
    r.painter.layers = [name];
    r.painter.render();
    assert.equal(r.drawn(), 1, name);
    assert.equal(r.map._placementDirty, false);
  }
  const icons = await shaderRig();
  buildShadersInBackground(icons.map);
  icons.painter.layers = ["symbolSDF"];
  icons.painter.render(); icons.gl.done.add(1); icons.painter.render();
  assert.equal(icons.drawn(), 1);
  assert.equal(icons.freed(), 0, "labels are not part of the ground picture");
});

test("shaders: terrain switched: a kind of layer that was drawn before does not blink, it is built at once", async () => {
  const r = await shaderRig();
  buildShadersInBackground(r.map);
  r.painter.render();
  r.painter.terrain = "/terrain"; // while the first is being built
  r.painter.render();
  assert.equal(r.drawn(), 0);
  r.gl.done.add(1).add(2);
  r.painter.render();
  assert.equal(r.painter.cache["line/globe/terrain"].program, r.gl.made[1]);
  assert.equal(r.map._placementDirty, true, "left from the frame before");
  r.map._placementDirty = false;
  r.painter.terrain = "";
  r.painter.render();
  assert.equal(r.painter.cache["line/globe"].program, r.gl.made[0], "the first one was kept for whoever asks");
  assert.deepEqual([r.drawn(), r.gl.waits.length, r.map._placementDirty], [2, 0, false]);
  r.painter.terrain = "/other";
  r.painter.render();
  assert.equal(r.drawn(), 1, "drawn in the very frame");
  assert.ok(r.gl.waits.length > 0, "and for that it had to wait, as before");
  assert.equal(r.map._placementDirty, false);
});

test("shaders: the flat map's half is built ahead while the globe is up, and is there when the zoom needs it", async () => {
  const r = await shaderRig();
  buildShadersInBackground(r.map);
  r.painter.layers = ["line", "circle"];
  r.painter.render();
  assert.equal(r.gl.made.length, 2);
  r.gl.done.add(1).add(2);
  r.painter.render(); // draws both, begins one
  assert.equal(r.gl.made.length, 3);
  r.painter.render();
  assert.equal(r.gl.made.length, 4);
  r.painter.render();
  assert.equal(r.gl.made.length, 4, "each once");
  assert.deepEqual(Object.keys(r.painter.cache), ["line/globe", "circle/globe"], "beside the page's own programs");
  assert.match(r.gl.made[2].shaders[1].text, /v line\/flat/);
  r.gl.done.add(3).add(4);
  r.drawn(); r.map._placementDirty = false;
  r.painter.style.projection.useGlobeRendering = false;
  r.painter.render();
  assert.deepEqual([r.drawn(), r.gl.made.length, r.gl.waits.length, r.map._placementDirty], [2, 4, 0, false]);
  assert.equal(r.painter.cache["line/flat"].program, r.gl.made[2]);
});

/** spare moments, handed out by the test */
function moments() {
  let next: (() => void) | null = null;
  return { spare: (work: () => void) => { next = work; return () => { next = null; }; }, waiting: () => !!next, run(n = 1) { for (let i = 0; i < n && next; i++) { const w = next; next = null; w(); } } };
}

test("shaders: in spare moments the other half is built, taken and put where the painter looks: the change asks for nothing", async () => {
  // a line and an icon may wait; the photo, the ground and the hills are built at once, and ahead too
  const layers = ["line", "symbolSDF", "raster", "terrain", "hillshade"];
  const r = await shaderRig(), idle = moments();
  buildShadersInBackground(r.map, { spare: idle.spare });
  r.painter.layers = layers;
  r.painter.render(); // three at once; two are being built
  assert.equal(r.drawn(), 3);
  assert.ok(idle.waiting());
  idle.run(5);
  assert.equal(r.gl.made.filter((p: Any) => /\/flat/.test(p.shaders[1].text)).length, 0, "nothing ahead while a layer waits");
  for (const p of r.gl.made) r.gl.done.add(p.id);
  r.painter.render();
  assert.equal(r.drawn(), 5);
  r.map.isMoving = () => true;
  const before = r.gl.made.length;
  idle.run(5);
  assert.equal(r.gl.made.length, before, "and none while the map moves");
  r.map.isMoving = () => false;
  idle.run(30);
  assert.equal(r.gl.made.length, 10);
  assert.equal(Object.keys(r.painter.cache).length, 5, "not taken before the chip is done");
  for (const p of r.gl.made) r.gl.done.add(p.id);
  r.gl.waits.length = 0;
  idle.run(30);
  assert.equal(idle.waiting(), false, "done, nothing left to look for");
  assert.deepEqual(Object.keys(r.painter.cache).sort(), layers.flatMap((l) => [`${l}/flat`, `${l}/globe`]).sort());
  assert.deepEqual([r.gl.made.length, r.gl.waits.filter((w: string) => w !== "shader").length], [10, 0]);
  // the change: every program is there, and it is the one MapLibre itself would have made
  let asked = 0;
  const parameter = r.gl.getProgramParameter.bind(r.gl), uniform = r.gl.getUniformLocation.bind(r.gl);
  r.gl.getProgramParameter = (...a: Parameters<typeof parameter>) => { asked++; return parameter(...a); };
  r.gl.getUniformLocation = (...a: Parameters<typeof uniform>) => { asked++; return uniform(...a); };
  r.painter.style.projection.useGlobeRendering = false;
  r.painter.render();
  assert.deepEqual([r.drawn(), r.gl.made.length, asked], [5, 10, 0]);
  const stock = await shaderRig();
  stock.painter.style.projection.useGlobeRendering = false;
  stock.painter.layers = layers;
  stock.painter.render();
  for (const l of layers) {
    const mine = r.painter.cache[`${l}/flat`], theirs = stock.painter.cache[`${l}/flat`];
    const plain = (p: Any) => ({ shaders: p.shaders, at: p.at, linked: p.linked });
    assert.deepEqual(plain(mine.program), plain(theirs.program), l);
    assert.deepEqual(mine.attributes, theirs.attributes);
    assert.ok(!mine.failedToCreate);
    assert.equal(mine.fixedUniforms.u_size.gl, r.gl, "it draws with the real context");
    assert.equal(mine.fixedUniforms.u_size.location.program, mine.program.id);
  }
});

test("shaders: what only the globe draws is built ahead on the flat map, once with 3D ground and once without", async () => {
  const r = await shaderRig(), idle = moments();
  r.painter.style.projection.useGlobeRendering = false;
  buildShadersInBackground(r.map, { spare: idle.spare });
  const finish = () => { for (let i = 0; i < 40; i++) { for (const p of r.gl.made) r.gl.done.add(p.id); idle.run(); r.painter.render(); } };
  r.painter.render(); finish();
  const bare = ["atmosphere/globe", "depth/globe", "line/flat", "line/globe", "projectionErrorMeasurement/globe"];
  assert.deepEqual(Object.keys(r.painter.cache).sort(), bare);
  r.painter.style.map.terrain = {}; r.painter.terrain = "/terrain";
  r.painter.render(); finish();
  assert.deepEqual(Object.keys(r.painter.cache).sort(), [...bare, "atmosphere/globe/terrain", "line/flat/terrain", "line/globe/terrain", "projectionErrorMeasurement/globe/terrain"].sort());
  // the change: nothing is built, nothing is asked
  const made = r.gl.made.length; r.gl.waits.length = 0;
  r.painter.style.projection.useGlobeRendering = true; r.painter.layers = ["line", "atmosphere", "projectionErrorMeasurement"];
  r.painter.render();
  assert.deepEqual([r.gl.made.length, r.gl.waits.length], [made, 0]);
  // these are the ones MapLibre draws there and not on the flat map, by these names and nothing else
  assert.match(ml("render/painter.ts"), /if \(renderOptions\.isRenderingGlobe\) \{\s*this\.drawFunctions\.atmosphere\(/);
  assert.match(ml("render/painter.ts"), /if \(renderOptions\.isRenderingGlobe && !this\.style\.map\.terrain\) \{\s*this\._renderTilesDepthBuffer\(\);/);
  assert.match(ml("webgl/draw/draw_sky.ts"), /painter\.useProgram\('atmosphere'\);/);
  assert.match(ml("geo/projection/globe_projection_error_measurement.ts"), /useProgram\('projectionErrorMeasurement'\);/);
});

test("shaders: ground switched on after the start: the programs with ground are built ahead as well", async () => {
  const r = await shaderRig(), idle = moments();
  buildShadersInBackground(r.map, { spare: idle.spare });
  const finish = () => { for (let i = 0; i < 40; i++) { for (const p of r.gl.made) r.gl.done.add(p.id); idle.run(); r.painter.render(); } };
  r.painter.render(); finish();
  // switched while one for the bare map is still on its way: that one waits for the bare map
  r.painter.style.map.terrain = {}; r.painter.terrain = "/terrain";
  r.painter.render(); finish();
  assert.deepEqual(Object.keys(r.painter.cache).sort(), ["line/flat", "line/flat/terrain", "line/globe", "line/globe/terrain"]);
  r.painter.style.projection.useGlobeRendering = false;
  const made = r.gl.made.length;
  r.painter.render();
  assert.equal(r.gl.made.length, made);
});

test("shaders: layers that waited get their programs a few a frame, and all of them", async () => {
  const r = await shaderRig();
  buildShadersInBackground(r.map);
  r.painter.layers = ["line", "circle", "fill", "fillOutline", "symbolSDF", "symbolIcon", "lineSDF", "fillPattern", "linePattern"];
  r.painter.render();
  for (const p of r.gl.made) r.gl.done.add(p.id);
  const frames = [];
  for (let i = 0; i < 4; i++) { r.map._placementDirty = false; r.painter.render(); frames.push(r.drawn()); }
  assert.deepEqual(frames, [4, 8, 9, 9]);
  assert.equal(r.map._placementDirty, false);
});

test("shaders: one built ahead that does not link is left for whoever needs it, and undo ends the looking", async () => {
  const r = await shaderRig(), idle = moments();
  const undo = buildShadersInBackground(r.map, { spare: idle.spare });
  r.painter.layers = ["raster"];
  r.painter.render();
  idle.run(2);
  for (const p of r.gl.made) r.gl.done.add(p.id);
  r.gl.broken = true;
  idle.run(5);
  assert.deepEqual(Object.keys(r.painter.cache), ["raster/globe"]);
  r.painter.style.projection.useGlobeRendering = false;
  assert.throws(() => r.painter.render(), /Program failed to link: why/);
  assert.equal(r.painter.context, r.context);

  const s = await shaderRig(), later = moments();
  const off = buildShadersInBackground(s.map, { spare: later.spare });
  s.painter.layers = ["raster"]; s.painter.render();
  assert.ok(later.waiting());
  off();
  assert.equal(later.waiting(), false);
  undo();
});

test("shaders: a program that does not link still throws, with its reason", async () => {
  const r = await shaderRig({ broken: true });
  buildShadersInBackground(r.map);
  r.painter.render();
  r.gl.done.add(1);
  assert.throws(() => r.painter.render(), /Program failed to link: why/);
  assert.equal(r.painter.context, r.context, "the painter has its context back");
});

test("shaders: a lost context, a browser without the extension, and the undo", async () => {
  const lost = await shaderRig({ lost: true });
  buildShadersInBackground(lost.map);
  lost.painter.render();
  assert.equal(lost.drawn(), 0);
  assert.equal(lost.map._placementDirty, false, "nothing is waited for");

  const old = await shaderRig({ parallel: false });
  const use = old.painter.useProgram, render = old.painter.render;
  buildShadersInBackground(old.map)();
  assert.deepEqual([old.painter.useProgram, old.painter.render], [use, render]);

  const r = await shaderRig();
  const undo = buildShadersInBackground(r.map);
  r.painter.render();
  undo();
  r.painter.render();
  assert.equal(r.drawn(), 1, "MapLibre builds it itself");
  installMapOpening(null)();
  installMapOpening({ painter: {}, style: {} })();
});

test("contract with the installed maplibre-gl: programs", () => {
  const program = ml("webgl/program.ts"), painter = ml("render/painter.ts"), map = ml("ui/map.ts");
  assert.match(program, /const gl = context\.gl;\s*this\.program = gl\.createProgram\(\);/);
  assert.match(program, /if \(this\.failedToCreate\) return;\s*context\.program\.set\(this\.program\);/);
  const made = program.slice(program.indexOf("constructor("), program.indexOf("draw(context"));
  // everything the constructor asks of the context is answered in mapOpening.ts
  const asked = new Set([...made.matchAll(/\bgl\.([a-z]\w+)\(/g)].map((x) => x[1]));
  const here = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "mapOpening.ts"), "utf8");
  for (const f of asked) if (f !== "getShaderInfoLog") assert.match(here, new RegExp(`^    ${f}: `, "m"), f);
  assert.ok(made.indexOf("gl.linkProgram") < made.indexOf("fixedUniforms(context"), "the uniforms come after the link");
  // the globe holds both halves, and one flag says which is up
  const globe = ml("geo/projection/globe_projection.ts");
  assert.match(globe, /return this\.useGlobeRendering \? this\._verticalPerspectiveProjection : this\._mercatorProjection;/);
  assert.match(painter, /const projection = this\.style\.projection;\s*const projectionPrelude = forceSimpleProjection \? shaders\.projectionMercator : projection\.shaderPreludeCode;/);
  assert.match(painter, /const useTerrain = !!this\.style\.map\.terrain;/);
  assert.match(painter, /programConfiguration \? programConfiguration\.cacheKey : ''/);
  assert.match(painter, /this\.cache\[key\] \|\|= new Program\(\s*this\.context,/);
  assert.match(ml("webgl/uniform_binding.ts"), /this\.gl = context\.gl;/);
  assert.match(map, /this\._placementDirty = this\.style\?\._updatePlacement\(/);
  assert.ok(map.indexOf("this._placementDirty = this.style?._updatePlacement(") < map.indexOf("this.painter.render(this.style"), "set before drawing, read after it");
  assert.match(map, /const somethingDirty = this\._sourcesDirty \|\| this\._styleDirty \|\| this\._placementDirty;/);
  assert.match(ml("tile/terrain_tile_manager.ts"), /freeRtt\(tileID\?: OverscaledTileID\) \{/);
});

test("datamap installs it when the map is made, before any layer", () => {
  const at = datamap.indexOf("installMapOpening(map);");
  assert.ok(at > datamap.indexOf("installLoadedMap(map);") && at < datamap.indexOf("(window as any).__vtMap = map;"));
});
