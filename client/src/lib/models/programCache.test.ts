// The craft programs build in the background: the map never waits for one,
// planes and ships share one copy, and a program that does not build says why.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import type { CustomRenderMethodInput } from "maplibre-gl";
import { CraftField } from "./craftField.js";
import { craftShaderKind, sharedProgram } from "./programCache.js";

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
