import { test } from "node:test";
import assert from "node:assert/strict";
import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import {
  VolumeMesh, VOLUME_FRAG_SRC, VOLUME_MAX_RENDER_ERRORS, VOLUME_STRIDE, VOLUME_VERT_SRC, volumeLodTarget,
} from "./volumeRenderer.ts";
import { SLAB_STRIDE } from "../gnssCloud/gnssCloudModel.ts";
import { SHELL_STRIDE } from "../auroraShell/auroraShellModel.ts";

// ── a recording WebGL2 stand-in: every call is logged by name ───────────────
function fakeGl(opts: { failCompile?: boolean; throwOnDraw?: boolean } = {}) {
  const calls: string[] = [];
  const live = { buffers: 0, programs: 0, shaders: 0 };
  const state: Record<string, boolean> = {};
  let depthMask: boolean | null = null;
  const gl = {
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4, ARRAY_BUFFER: 5, ELEMENT_ARRAY_BUFFER: 6,
    STATIC_DRAW: 7, FLOAT: 8, BLEND: 9, SRC_ALPHA: 10, ONE_MINUS_SRC_ALPHA: 11, DEPTH_TEST: 12, CULL_FACE: 13,
    TRIANGLES: 14, UNSIGNED_INT: 15,
    createShader: () => { calls.push("createShader"); live.shaders++; return {}; },
    shaderSource: () => {}, compileShader: () => {},
    getShaderParameter: () => !opts.failCompile,
    getShaderInfoLog: () => "bad shader",
    deleteShader: () => { live.shaders--; },
    createProgram: () => { calls.push("createProgram"); live.programs++; return {}; },
    attachShader: () => {}, linkProgram: () => {},
    getProgramParameter: () => true, getProgramInfoLog: () => "",
    deleteProgram: () => { calls.push("deleteProgram"); live.programs--; },
    getAttribLocation: (_p: unknown, n: string) => (n === "a_pos" ? 0 : 1),
    getUniformLocation: (_p: unknown, n: string) => ({ n }),
    createBuffer: () => { calls.push("createBuffer"); live.buffers++; return {}; },
    deleteBuffer: () => { calls.push("deleteBuffer"); live.buffers--; },
    bindBuffer: () => {},
    bufferData: (target: number) => { calls.push(target === 5 ? "uploadVerts" : "uploadIndices"); },
    useProgram: () => {},
    uniformMatrix4fv: () => {}, uniform4f: () => {},
    uniform1f: (u: { n: string }, v: number) => { calls.push(`${u.n}=${v}`); },
    enableVertexAttribArray: () => {}, disableVertexAttribArray: () => {}, vertexAttribPointer: () => {},
    enable: (c: number) => { state[c] = true; }, disable: (c: number) => { state[c] = false; },
    blendFunc: () => {}, depthMask: (b: boolean) => { depthMask = b; },
    drawElements: (_m: number, n: number) => { if (opts.throwOnDraw) throw new Error("lost"); calls.push(`draw:${n}`); },
  };
  return { gl: gl as unknown as WebGL2RenderingContext, calls, live, state, depth: () => depthMask };
}

function fakeMap() {
  return { getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }) } as unknown as MapLibreMap;
}

const IDENT = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
function args(variant = "mercator"): CustomRenderMethodInput {
  return {
    shaderData: { variantName: variant, vertexShaderPrelude: "// prelude", define: "" },
    defaultProjectionData: {
      mainMatrix: IDENT, fallbackMatrix: IDENT, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0,
    },
  } as unknown as CustomRenderMethodInput;
}

/** one quad: two triangles, VOLUME_STRIDE floats per vertex */
function quad(): { verts: Float32Array; indices: Uint32Array } {
  const v: number[] = [];
  for (const [x, y] of [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]) v.push(x, y, 1000, 1, 0, 0, 0.5);
  return { verts: new Float32Array(v), indices: new Uint32Array([0, 1, 2, 0, 2, 3]) };
}

test("both volume layers' buffers use the shared vertex layout", () => {
  assert.equal(VOLUME_STRIDE, 7);
  assert.equal(SLAB_STRIDE, VOLUME_STRIDE);
  assert.equal(SHELL_STRIDE, VOLUME_STRIDE);
});

test("shader: projected through vtProject3D at the vertex height; far side of the globe culled", () => {
  const src = VOLUME_VERT_SRC("// prelude", "#define GLOBE");
  assert.match(src, /^#version 300 es\n\/\/ prelude\n#define GLOBE/);
  assert.match(src, /vtProject3D\(a_pos\.xy, a_pos\.z\)/);
  assert.match(src, /v_cull = 1\.0/);
  assert.match(VOLUME_FRAG_SRC, /discard/);
});

test("nothing is compiled or drawn before there is geometry", () => {
  const f = fakeGl();
  const m = new VolumeMesh("T", fakeMap());
  m.onAdd(f.gl);
  m.render(f.gl, args(), 1);
  assert.deepEqual(f.calls, []);
  assert.equal(m.frameProj.valid, false);
  assert.equal(m.screenPoint(0, 0, 0), null, "no projection before the first drawn frame");
  assert.equal(m.projector(), null);
});

test("one compile per projection variant; buffers uploaded only when the geometry changed", () => {
  const f = fakeGl();
  const m = new VolumeMesh("T", fakeMap());
  m.onAdd(f.gl);
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  assert.equal(m.triangleCount(), 2);
  m.render(f.gl, args(), 1);
  m.render(f.gl, args(), 1);
  assert.equal(f.calls.filter((c) => c === "createProgram").length, 1);
  assert.equal(f.calls.filter((c) => c === "uploadVerts").length, 1, "the camera moving never re-uploads (Law I)");
  assert.equal(f.calls.filter((c) => c === "draw:6").length, 2);
  m.render(f.gl, args("globe"), 1);
  assert.equal(f.calls.filter((c) => c === "createProgram").length, 2, "a projection change recompiles");
  assert.equal(f.calls.filter((c) => c === "deleteProgram").length, 1, "the old program is freed");
  m.setGeometry(g.verts, g.indices);
  m.render(f.gl, args("globe"), 1);
  assert.equal(f.calls.filter((c) => c === "uploadVerts").length, 3, "new geometry is uploaded once");
});

test("a layer that can build its arrays again: they are let go of once uploaded, and built again for a new graphics context", () => {
  const f = fakeGl(), m = new VolumeMesh("T", fakeMap()), held = m as unknown as { verts: unknown; indices: unknown };
  let built = 0;
  const g = quad(), count = (c: string) => f.calls.filter((x) => x === c).length;
  m.onAdd(f.gl);
  m.setGeometry(g.verts, g.indices, () => { built++; return quad(); });
  assert.ok(held.verts, "kept until the first frame");
  m.render(f.gl, args(), 1);
  m.render(f.gl, args(), 1);
  assert.deepEqual([held.verts, held.indices, m.triangleCount(), built], [null, null, 2, 0]);
  assert.equal(count("draw:6"), 2, "drawn from the chip's own copy");
  m.render(f.gl, args("globe"), 1);
  assert.deepEqual([count("createProgram"), count("uploadVerts"), built], [2, 1, 0], "a new program needs no new corners");
  m.onRemove(f.gl); m.onAdd(f.gl); // what MapLibre does around a lost graphics context
  m.render(f.gl, args(), 1);
  assert.deepEqual([built, count("uploadVerts"), count("draw:6"), held.verts], [1, 2, 4, null]);
  m.setGeometry(g.verts, g.indices); // without the way back the arrays stay
  m.render(f.gl, args(), 1);
  assert.equal(held.verts, g.verts);
  m.dispose();
  assert.deepEqual([m.triangleCount(), f.live.buffers], [0, 0]);
});

test("draw state: blended, both faces, no depth write or test", () => {
  const f = fakeGl();
  const m = new VolumeMesh("T", fakeMap());
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  m.render(f.gl, args(), 0.8);
  assert.equal(f.state[9], true, "BLEND on");
  assert.equal(f.state[12], false, "DEPTH_TEST off");
  assert.equal(f.state[13], false, "CULL_FACE off");
  assert.equal(f.depth(), false, "no depth write");
  assert.ok(f.calls.includes("u_alpha=0.8"), "the layer's fade reaches the shader");
});

test("faded out: the frame's projection is still captured for picks, nothing drawn", () => {
  const f = fakeGl();
  const m = new VolumeMesh("T", fakeMap());
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  m.render(f.gl, args(), 0);
  assert.equal(f.calls.some((c) => c.startsWith("draw:")), false);
  assert.equal(m.frameProj.valid, true);
  const p = m.screenPoint(0, 0, 0, false);
  assert.ok(p && Number.isFinite(p.x) && Number.isFinite(p.y));
  assert.ok(m.projector(), "a projector exists once a frame captured the projection");
});

test("a render failure frees the GL objects, is counted, and stops after the cap; the map continues", () => {
  const f = fakeGl({ throwOnDraw: true });
  const m = new VolumeMesh("T", fakeMap());
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  const origError = console.error;
  console.error = () => {};
  try {
    for (let i = 0; i < VOLUME_MAX_RENDER_ERRORS + 4; i++) m.render(f.gl, args(), 1);
  } finally { console.error = origError; }
  assert.equal(m.renderErrors, VOLUME_MAX_RENDER_ERRORS + 1, "it gives up after the cap rather than throwing every frame");
  assert.deepEqual({ b: f.live.buffers, p: f.live.programs }, { b: 0, p: 0 }, "nothing leaked across failures");
});

test("a shader that fails to compile is a counted failure, not a crash", () => {
  const f = fakeGl({ failCompile: true });
  const m = new VolumeMesh("T", fakeMap());
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  const origError = console.error;
  console.error = () => {};
  try { m.render(f.gl, args(), 1); } finally { console.error = origError; }
  assert.equal(m.renderErrors, 1);
  assert.equal(f.live.shaders, 0, "the failed shader is deleted");
});

test("teardown (Law IV): every GL object freed, idempotent, late geometry ignored", () => {
  const f = fakeGl();
  const m = new VolumeMesh("T", fakeMap());
  m.onAdd(f.gl);
  const g = quad();
  m.setGeometry(g.verts, g.indices);
  m.render(f.gl, args(), 1);
  assert.deepEqual({ b: f.live.buffers, p: f.live.programs }, { b: 2, p: 1 });
  m.onRemove(f.gl); // MapLibre removing the custom layer
  m.dispose();
  m.dispose();
  assert.deepEqual({ b: f.live.buffers, p: f.live.programs }, { b: 0, p: 0 });
  assert.equal(m.triangleCount(), 0);
  m.setGeometry(g.verts, g.indices);
  assert.equal(m.triangleCount(), 0, "a disposed mesh takes no new geometry");
  const before = f.calls.length;
  m.render(f.gl, args(), 1);
  assert.equal(f.calls.length, before, "a disposed mesh draws nothing");
});

test("geometry that is not whole vertices is refused", () => {
  const m = new VolumeMesh("T", fakeMap());
  assert.throws(() => m.setGeometry(new Float32Array(VOLUME_STRIDE + 1), new Uint32Array([0])), /multiple of 7/);
});

test("LOD target: the registry envelope's opacity; a map that cannot say its altitude does not throw", () => {
  const broken = { getZoom: () => { throw new Error("no"); } } as unknown as MapLibreMap;
  const r = volumeLodTarget(broken, { camMinKm: 800, fadeBandKm: 1200 });
  assert.equal(r.camKm, null);
  assert.ok(r.target >= 0 && r.target <= 1);
});
