// The craft programs build in the background: the map never waits for one,
// planes and ships share one copy, and a program that does not build says why.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { CustomRenderMethodInput } from "maplibre-gl";
import { CraftField } from "./craftField.js";
import { sharedProgram } from "./programCache.js";

function fakeGl(parallel: boolean) {
  const s = { built: 0, asked: 0, done: false, links: true, lost: null as null | (() => void), gone: false };
  const gl = {
    canvas: { addEventListener: (_n: string, f: () => void) => { s.lost = f; } },
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, LINK_STATUS: 3,
    isContextLost: () => s.gone,
    getExtension: () => (parallel ? { COMPLETION_STATUS_KHR: 9 } : null),
    createProgram: () => ({ n: ++s.built }), createShader: () => ({}), shaderSource() {}, compileShader() {}, attachShader() {}, linkProgram() {}, deleteShader() {}, deleteProgram() {},
    getProgramParameter: (_p: unknown, q: number) => { if (q === 9) return s.done; s.asked++; assert.ok(!parallel || s.done, "asked for the result while the driver was still building: that stops the map"); return s.links; },
    getProgramInfoLog: () => "", getShaderInfoLog: () => "line 3: no such name",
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
  assert.equal(sharedProgram(gl, "craft:mercator", src, wake) !== p, true, "each projection has its own");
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
  assert.equal(new CraftField().prepare(gl, args, () => {}), false);
  assert.equal(new CraftField().prepare(gl, args, () => {}), false);
  assert.equal(s.built, 1); assert.equal(s.asked, 0);
});
