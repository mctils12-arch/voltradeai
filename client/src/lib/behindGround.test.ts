import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { BEHIND_ALPHA, VT_BEHIND_GLSL, behindShare, bindBehind } from "./behindGround.ts";

const near = 25, far = 40_000;
/** what MapLibre's depth picture holds for ground at view depth w */
const z = (w: number) => (far + near) / (far - near) - (2 * far * near) / ((far - near) * w);

test("in front of the ground and on it a line keeps its strength, behind a ridge it is faint", () => {
  for (const w of [300, 1500, 6000, 20_000]) {
    assert.equal(behindShare(w * 0.8, z(w), near, far), 1, `in front, ${w}`);
    assert.equal(behindShare(w * 1.01, z(w), near, far), 1, `on the ground, ${w}`);
    assert.ok(Math.abs(behindShare(w * 1.2, z(w), near, far) - BEHIND_ALPHA) < 1e-9, `behind, ${w}`);
  }
  assert.equal(behindShare(9000, null, near, far), 1, "before the sky");
});

test("the four stored bytes come back exactly enough: 1 part in 200 of the distance out to 20,000 pixels", () => {
  const fract = (x: number) => x - Math.floor(x);
  for (let w = 200; w <= 20_000; w *= 1.07) {
    const v = z(w), sh = [2 ** 24, 2 ** 16, 256, 1], c = sh.map((s) => fract(v * s)); // MapLibre's pack()
    const packed = [c[0], c[1] - c[0] / 256, c[2] - c[1] / 256, c[3] - c[2] / 256].map((q) => Math.round(q * 255) / 255);
    const s = packed.map((t) => { const k = Math.floor(t * 255 + 0.5); return (k + (k >= 127.5 ? 1 : 0)) / 256; });
    const back = s.reduce((a, q, i) => a + q / sh[i], 0), got = (2 * near * far) / (far + near - back * (far - near));
    assert.ok(Math.abs(got / w - 1) < 0.005, `${w.toFixed()} read as ${got.toFixed()}`);
  }
});

test("off on the globe, without 3D ground and without the depth picture; the sampler keeps a unit of its own", () => {
  const calls: unknown[][] = [];
  const gl = new Proxy({ TEXTURE0: 100, TEXTURE_2D: 1, drawingBufferWidth: 800, drawingBufferHeight: 400 } as Record<string, unknown>, { get: (t, k: string) => t[k] ?? ((...a: unknown[]) => { calls.push([k, ...a]); }) }) as unknown as WebGL2RenderingContext;
  const u = { tex: "tex", at: "at" } as unknown as Parameters<typeof bindBehind>[1], map = { terrain: { _fboDepthTexture: { texture: "T" } } };
  const last = (m: unknown, globe: number) => { calls.length = 0; bindBehind(gl, u, m, globe, near, far); return calls; };
  assert.deepEqual(last(map, 0), [["uniform1i", "tex", 9], ["activeTexture", 109], ["bindTexture", 1, "T"], ["activeTexture", 100], ["uniform4f", "at", near, far, 1 / 800, 1 / 400]]);
  for (const [m, g] of [[map, 0.4], [{}, 0], [{ terrain: {} }, 0], [null, 0]] as const) assert.deepEqual(last(m, g), [["uniform1i", "tex", 9], ["uniform4f", "at", 0, 0, 0, 0]]);
});

test("MapLibre still keeps the picture this reads, and draws it before the layers", () => {
  const src = (f: string) => readFileSync(new URL(`../../../node_modules/maplibre-gl/src/${f}`, import.meta.url), "utf8");
  assert.match(src("render/terrain.ts"), /_fboDepthTexture: Texture;/);
  assert.match(src("shaders/glsl/terrain_depth.fragment.glsl"), /fract\(value \* bitSh\)[\s\S]*fragColor = pack\(v_depth\)/);
  assert.match(src("shaders/glsl/terrain_depth.vertex.glsl"), /v_depth = gl_Position\.z \/ gl_Position\.w/);
  const p = src("render/painter.ts"); assert.ok(p.indexOf("this.maybeDrawDepth(false)") < p.indexOf("this.renderPass = 'translucent'"));
  for (const f of ["flightTrackLayer", "planCurtainLayer"]) {
    const s = readFileSync(new URL(`./air/${f}.ts`, import.meta.url), "utf8");
    assert.match(s, /\* vtBehind\(\);/); assert.match(s, /bindBehind\(gl, this\.uBehind/);
  }
  assert.match(VT_BEHIND_GLSL, /return 1\.0; \/\/ the sky/);
});
