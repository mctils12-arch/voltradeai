// The craft programs build in the background: the map never waits for one,
// planes and ships share one copy, and a program that does not build says why.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import type { CustomRenderMethodInput } from "maplibre-gl";
import { CraftField } from "./craftField.js";
import { beginGlobeProgram, oneShaderKind, beginProgram, craftShaderKind, sharedProgram, takeProgram } from "./programCache.js";

function fakeGl(parallel: boolean) {
  const s = { built: 0, asked: 0, done: false, links: true, lost: null as null | (() => void), gone: false };
  const gl = {
    canvas: { addEventListener: (_n: string, f: () => void) => { s.lost = f; } },
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, LINK_STATUS: 3,
    isContextLost: () => s.gone,
    getExtension: () => (parallel ? { COMPLETION_STATUS_KHR: 9 } : null),
    createProgram: () => ({ n: ++s.built }), createShader: () => ({}), shaderSource() {}, compileShader() {}, attachShader() {}, linkProgram() {}, deleteShader() {}, deleteProgram() {},
    getProgramParameter: (_p: unknown, q: number) => { if (q === 9) return s.done; s.asked++; assert.ok(!parallel || s.done, "asked for the result while the driver was still building: that stops the map"); return s.links; },
    getProgramInfoLog: () => "", getUniformLocation: () => null, getAttribLocation: () => -1, getShaderInfoLog: () => "line 3: no such name",
  } as unknown as WebGL2RenderingContext;
  return { gl, s };
}
const src = () => ({ vert: "v", frag: "f" });

test("a craft program is built in the background, once for every layer that needs it", async () => {
  const { gl, s } = fakeGl(true);
  let woken = 0; const wake = () => { woken++; }, other = () => { woken += 10; };
  assert.equal(sharedProgram(gl, "craft:globe", src, wake), null, "not ready: the plain shapes stay");
  assert.equal(sharedProgram(gl, "craft:globe", src, other), null);
  assert.equal(s.built, 1, "ships and planes share it"); assert.equal(s.asked, 0);
  await new Promise((r) => setTimeout(r, 140));
  assert.equal(woken, 11, "each waiting layer is asked to look again");
  s.done = true;
  const p = sharedProgram(gl, "craft:globe", src, wake);
  assert.ok(p); assert.equal(sharedProgram(gl, "craft:globe", src, wake), p); assert.equal(s.asked, 1);
  assert.equal(sharedProgram(gl, "craft:mercator", src, wake) !== p, true, "each kind has its own");
});

test("without the extension it is ready at once; a lost map starts over", () => {
  const { gl, s } = fakeGl(false), wake = () => {};
  const p = sharedProgram(gl, "craft:x", src, wake);
  assert.ok(p); s.lost?.(); s.gone = true;
  assert.equal(sharedProgram(gl, "craft:x", src, wake), null); s.gone = false;
  const again = sharedProgram(gl, "craft:x", src, wake);
  assert.ok(again); assert.notEqual(again, p, "handles of a lost context are not reused");
});

test("a program that does not build is reported once and leaves the plain shapes", () => {
  const { gl, s } = fakeGl(false), said: string[] = [], was = console.error;
  s.links = false; console.error = (m: string) => { said.push(m); };
  try {
    assert.equal(sharedProgram(gl, "craft:y", src, () => {}), null);
    assert.equal(sharedProgram(gl, "craft:y", src, () => {}), null);
  } finally { console.error = was; }
  assert.equal(s.built, 1, "not rebuilt every frame");
  assert.equal(said.length, 1); assert.match(said[0], /craft:y did not build.*line 3: no such name/);
});

test("a craft field says it can not draw yet instead of waiting", () => {
  const { gl, s } = fakeGl(true);
  const args = { shaderData: { variantName: "t", vertexShaderPrelude: "", define: "" } } as unknown as CustomRenderMethodInput;
  assert.equal(new CraftField().prepare(gl, args, null, () => {}), false);
  assert.equal(new CraftField().prepare(gl, args, null, () => {}), false);
  assert.equal(s.built, 1); assert.equal(s.asked, 0);
});

test("one craft program serves the globe and the flat map, whichever came first", () => {
  const globe = { variantName: "globe", define: "#define GLOBE", vertexShaderPrelude: "g" }, flat = { variantName: "mercator", define: "#define PROJECTION_MERCATOR", vertexShaderPrelude: "m" };
  const zoomedIn = fakeGl(true).gl;
  assert.equal(craftShaderKind(zoomedIn, null, globe), globe);
  assert.equal(craftShaderKind(zoomedIn, null, flat), globe, "crossing to the flat map keeps the program that is built");
  // a map that opens close up asks for the flat kind first
  const map = { style: { projection: { _verticalPerspectiveProjection: { shaderVariantName: "globe", shaderDefine: "#define GLOBE", shaderPreludeCode: { vertexSource: "vec3 projectToSphere();" } } } } };
  const k = craftShaderKind(fakeGl(true).gl, map, flat);
  assert.equal(k.variantName, "globe"); assert.match(k.vertexShaderPrelude, /^const float PI = [\d.]+;\nuniform mat4 u_projection_matrix;\nvec3 projectToSphere/);
  assert.equal(craftShaderKind(fakeGl(true).gl, { style: { projection: {} } }, flat), flat, "a flat-only map keeps the flat one");
  const { gl, s } = fakeGl(false), f = new CraftField();
  assert.ok(f.prepare(gl, { shaderData: globe } as unknown as CustomRenderMethodInput, null, () => {}));
  assert.ok(f.prepare(gl, { shaderData: flat } as unknown as CustomRenderMethodInput, null, () => {}));
  assert.equal(s.built, 1);
});

test("MapLibre still holds its globe where craftShaderKind looks, and a flat frame's fallback matrix is its main one", () => {
  const src = (f: string) => readFileSync(new URL(`../../../../node_modules/maplibre-gl/src/${f}`, import.meta.url), "utf8");
  assert.match(src("geo/projection/globe_projection.ts"), /this\._verticalPerspectiveProjection = new VerticalPerspectiveProjection\(\);/);
  assert.match(src("webgl/draw/draw_custom.ts"), /vertexShaderPrelude: `const float PI = 3\.141592653589793;\\nuniform mat4 u_projection_matrix;\\n\$\{projection\.shaderPreludeCode\.vertexSource\}`/);
  assert.match(src("geo/projection/mercator_transform.ts"), /projectionData\.fallbackMatrix = projectionMatrixScaled;\s*projectionData\.mainMatrix = projectionMatrixScaled;/);
});

test("a 3D layer builds its program once for globe and flat: a fast zoom across never waits for the graphics chip", async () => {
  const globe = { variantName: "globe", define: "#define GLOBE", vertexShaderPrelude: "g" }, flat = { variantName: "mercator", define: "#define PROJECTION_MERCATOR", vertexShaderPrelude: "m" };
  const { VolumeMesh } = await import("../volume/volumeRenderer.js");
  let built = 0, drawn = 0;
  const gl = new Proxy({ canvas: {} } as Record<string, unknown>, { get: (t, k: string) => k in t ? t[k] : k === "createProgram" ? () => ({ n: ++built }) : k === "drawElements" ? () => { drawn++; } : /^[A-Z_0-9]+$/.test(k) ? k : k === "getAttribLocation" ? () => 0 : /^get.*InfoLog/.test(k) ? () => "" : () => ({}) });
  const map = { getContainer: () => ({ clientWidth: 100, clientHeight: 100 }) } as never, mesh = new VolumeMesh("T", map);
  mesh.setGeometry(new Float32Array(21), new Uint32Array([0, 1, 2]));
  const M = Array.from({ length: 16 }, (_, i) => (i % 5 ? 0 : 1)), pd = (t: number) => ({ mainMatrix: M, fallbackMatrix: M, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: t });
  for (const k of [globe, flat, globe, flat]) mesh.render(gl as never, { shaderData: k, defaultProjectionData: pd(k === globe ? 1 : 0) } as never, 1);
  assert.equal(mesh.renderErrors, 0); assert.equal(drawn, 4); assert.equal(built, 1);
  // every other layer of ours that is drawn with MapLibre's shader head does the same; the page hands the 3D planes and flight tracks the one kind
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  for (const made of page.matchAll(/(\S+)new (?:AirLayer|FlightTrackLayer)\(/g)) assert.equal(made[1], "oneShaderKind(");

  for (const f of ["orbital/arcLayer.ts", "orbital/satLayer.ts", "orbital/modelLayer.ts", "air/planCurtainLayer.ts", "air/fleetReplayLayer.ts", "volume/volumeRenderer.ts"]) {
    const src = readFileSync(new URL(`../${f}`, import.meta.url), "utf8");
    assert.match(src, /craftShaderKind\(gl, this\.map, args\.shaderData\)/, f);
  }
});

/** what each program was made of, and what was asked of it */
function noteGl(parallel = true) {
  const s = { made: [] as { src: string[]; linked: boolean; gone: boolean }[], links: true, lost: null as null | (() => void) };
  const gl = {
    canvas: { addEventListener: (_n: string, f: () => void) => { s.lost = f; } }, VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, LINK_STATUS: 3, COMPILE_STATUS: 4,
    isContextLost: () => false, getExtension: () => (parallel ? { COMPLETION_STATUS_KHR: 9 } : null),
    createProgram: () => { const p = { src: [] as string[], linked: false, gone: false }; s.made.push(p); return p; },
    createShader: (type: number) => ({ type, text: "" }), shaderSource: (sh: { text: string }, t: string) => { sh.text = t; }, compileShader() {}, deleteShader() {},
    attachShader: (p: { src: string[] }, sh: { type: number; text: string }) => { p.src[sh.type - 1] = sh.text; }, linkProgram: (p: { linked: boolean }) => { p.linked = true; },
    deleteProgram: (p: { gone: boolean }) => { p.gone = true; }, getProgramParameter: () => s.links, getShaderParameter: () => true,
    getProgramInfoLog: () => "why", getShaderInfoLog: () => "", getUniformLocation: () => ({}), getAttribLocation: () => 0, createBuffer: () => ({}), deleteBuffer() {},
  };
  return { gl: gl as unknown as WebGL2RenderingContext, s };
}

test("a program begun early is handed to one taker, and only for the very same texts", () => {
  const { gl, s } = noteGl();
  beginProgram(gl, "v", "f");
  assert.deepEqual(s.made, [{ src: ["v", "f"], linked: true, gone: false }]);
  assert.equal(takeProgram(gl, "v2", "f"), null);
  assert.equal(takeProgram(gl, "v", "f"), s.made[0]);
  assert.equal(takeProgram(gl, "v", "f"), null, "the taker owns it and may delete it");
  // satellites and space junk: one each; switched on and off without drawing: no pile
  for (let i = 0; i < 6; i++) beginProgram(gl, "v", "f");
  assert.equal(s.made.length, 3);
  assert.notEqual(takeProgram(gl, "v", "f"), takeProgram(gl, "v", "f"));
  beginProgram(gl, "v", "f"); s.links = false;
  assert.equal(takeProgram(gl, "v", "f"), null, "one that did not link is built afresh, which says why");
  assert.equal(s.made[3].gone, true);
  s.links = true; beginProgram(gl, "v", "f"); s.lost!();
  assert.equal(takeProgram(gl, "v", "f"), null, "a restored map starts over");
  const old = noteGl(false);
  beginProgram(old.gl, "v", "f"); beginProgram({} as WebGL2RenderingContext, "v", "f");
  assert.equal(old.s.made.length, 0, "without the extension it would be waited for: left to the first draw");
});

test("satellites, orbits and the caps begin theirs when they are added, and draw with that very program", async () => {
  const globe = { variantName: "globe", define: "#define GLOBE", vertexShaderPrelude: "const float PI = 3.141592653589793;\nuniform mat4 u_projection_matrix;\nPRE" };
  const map = { style: { projection: { _verticalPerspectiveProjection: { shaderVariantName: "globe", shaderDefine: "#define GLOBE", shaderPreludeCode: { vertexSource: "PRE" } } } }, on() {}, off() {}, triggerRepaint() {}, getCanvas: () => ({}) };
  const [{ SatLayer }, { ArcLayer }, { SatModelLayer }, { PoleCapLayer }] = await Promise.all([import("../orbital/satLayer.js"), import("../orbital/arcLayer.js"), import("../orbital/modelLayer.js"), import("../poleCapLayer.js")]);
  for (const layer of [new SatLayer(), new ArcLayer(), new SatModelLayer(), new PoleCapLayer()]) {
    const { gl, s } = noteGl();
    layer.onAdd(map as never, gl);
    assert.equal(s.made.length, 1, layer.id);
    assert.ok(s.made[0].linked);
    const l = layer as unknown as { program: unknown; compile(gl: unknown, ...kind: string[]): void };
    l.compile(gl, globe.vertexShaderPrelude, globe.define, globe.variantName); // as the globe's own frame gives them
    assert.equal(l.program, s.made[0], layer.id);
    assert.equal(s.made.length, 1);
  }
  const { gl, s } = noteGl();
  beginGlobeProgram(gl, { style: {} }, (a, b) => a + b, "f");
  assert.equal(s.made.length, 0, "a flat-only map: the first draw builds it, as before");
});

test("plane silhouettes and flight tracks build once: they are always handed the globe's kind, and nothing else about the frame changes", async () => {
  const globe = { variantName: "globe", define: "#define GLOBE", vertexShaderPrelude: "g" }, flat = { variantName: "mercator", define: "#define PROJECTION_MERCATOR", vertexShaderPrelude: "m" };
  const map = { style: { projection: { _verticalPerspectiveProjection: { shaderVariantName: "globe", shaderDefine: "#define GLOBE", shaderPreludeCode: { vertexSource: "PRE" } } } } };
  const seen: unknown[][] = [], { gl } = noteGl();
  class L { n = 0; render(_gl: unknown, args: { shaderData: { variantName: string }; farZ: number }) { this.n++; seen.push([this, args.shaderData.variantName, args.farZ]); } }
  const l = oneShaderKind(new L() as never, map) as unknown as L, args = { shaderData: flat, farZ: 7 };
  l.render(gl, args); l.render(gl, { shaderData: globe, farZ: 8 }); l.render(gl, args);
  assert.deepEqual(seen.map((s) => s.slice(1)), [["globe", 7], ["globe", 8], ["globe", 7]]);
  assert.ok(seen.every((s) => s[0] === l) && l.n === 3); assert.equal(args.shaderData, flat, "MapLibre's own frame is left as it is");
  const alone = oneShaderKind(new L() as never, { style: {} }) as unknown as L, other = noteGl();
  alone.render(other.gl, args); assert.equal(seen[3][1], "mercator", "a flat-only map keeps its own");
});

test("the first question about a program begun early is asked in a spare moment, once it is finished", async (t) => {
  const { gl, s } = noteGl(), asked: string[] = [];
  let done = false;
  Object.assign(gl, { isProgram: (p: { gone: boolean }) => !p.gone, getUniformLocation: () => { asked.push("places"); return null; }, getProgramParameter: (_p: unknown, what: number) => { if (what === 9) return done; asked.push("linked"); return true; } });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const had = (globalThis as { window?: unknown }).window;
  (globalThis as { window?: unknown }).window = { setTimeout, clearTimeout };
  try {
    beginProgram(gl, "a", "f"); beginProgram(gl, "b", "f");
    t.mock.timers.tick(1000); assert.deepEqual(asked, [], "not while the browser still builds: that would wait for it");
    done = true;
    t.mock.timers.tick(250); assert.deepEqual(asked, ["linked", "places"], "one at a time");
    t.mock.timers.tick(250); assert.equal(asked.length, 4);
    t.mock.timers.tick(5000); assert.equal(asked.length, 4, "and only once");
    beginProgram(gl, "c", "f"); const c = takeProgram(gl, "c", "f"); gl.deleteProgram(c); asked.length = 0;
    t.mock.timers.tick(1000); assert.deepEqual(asked, [], "one that is gone is not asked about");
    done = false; beginProgram(gl, "d", "f"); let left = 0;
    Object.assign(gl, { getProgramParameter: () => { left++; return false; } });
    for (let i = 0; i < 200; i++) t.mock.timers.tick(250);
    assert.ok(left > 40 && left <= 80, `given up in the end: ${left}`);
  } finally { (globalThis as { window?: unknown }).window = had; }
  assert.equal(s.made.length, 4);
});
