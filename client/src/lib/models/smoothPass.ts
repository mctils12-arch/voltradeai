// Smooth edges for the ONE craft being looked at (the tapped plane, ship or
// satellite). The map itself is drawn without multisampling, and turning it on
// for everything costs memory and time on every frame. So only the box around
// that craft is drawn into a small multisampled buffer, and the finished
// picture is laid over the map. While its little program builds, or on a
// machine that is already behind, the craft is drawn straight to the map.

import type { FrameProjection } from "../glElev.js";
import { projectFrameClip } from "../glElev.js";
import { isOverloaded, type TierReading } from "../deviceTier.js";
import { sharedProgram } from "./programCache.js";

const VERT = `#version 300 es
uniform vec4 u_box; // left, bottom, width, height in clip space
uniform vec2 u_used; // the part of the texture that was drawn
out vec2 v_uv;
void main() { vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1); v_uv = q * u_used; gl_Position = vec4(u_box.xy + q * u_box.zw, 0.0, 1.0); }`;
const FRAG = `#version 300 es
precision mediump float;
uniform sampler2D u_tex; uniform float u_solid; in vec2 v_uv; out vec4 o;
void main() { o = texture(u_tex, v_uv); if (o.a <= u_solid) discard; }`;

/** 4 samples up to this many pixels, 2 above it */
const FULL_SAMPLES_PX = 1_200_000;
const STEP = 64;

export interface PixelBox { x: number; y: number; w: number; h: number }

/** Pure: the whole-pixel box (origin bottom left) around a point, kept inside the view; null = off screen. */
export function smoothBox(cx: number, cy: number, half: number, viewW: number, viewH: number): PixelBox | null {
  const x = Math.max(0, Math.floor(cx - half)), y = Math.max(0, Math.floor(cy - half));
  const w = Math.min(viewW, Math.ceil(cx + half)) - x, h = Math.min(viewH, Math.ceil(cy + half)) - y;
  return w > 0 && h > 0 ? { x, y, w, h } : null;
}

/** Pure: the whole-pixel box around projected points (x, y, x, y ...), with a little room for rounding; null = off screen. */
export function boundsBox(p: readonly number[], viewW: number, viewH: number): PixelBox | null {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < p.length; i += 2) { x0 = Math.min(x0, p[i]); x1 = Math.max(x1, p[i]); y0 = Math.min(y0, p[i + 1]); y1 = Math.max(y1, p[i + 1]); }
  const pad = 4 + 0.02 * Math.max(x1 - x0, y1 - y0);
  const x = Math.max(0, Math.floor(x0 - pad)), y = Math.max(0, Math.floor(y0 - pad)), w = Math.min(viewW, Math.ceil(x1 + pad)) - x, h = Math.min(viewH, Math.ceil(y1 + pad)) - y;
  return w > 0 && h > 0 ? { x, y, w, h } : null;
}

const _c = new Float64Array(3);

export class SmoothPass {
  private fb: WebGLFramebuffer | null = null;
  private out: WebGLFramebuffer | null = null;
  private tex: WebGLTexture | null = null;
  private color: WebGLRenderbuffer | null = null;
  private depth: WebGLRenderbuffer | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private w = 0; private h = 0; private samples = 0;

  /** Paint a craft standing at a map point. `box` = the pixels it can touch ("off" = none); without one,
   *  `half` device px around it. `depth` = where it sits in the map's depth range. */
  at(gl: WebGL2RenderingContext, frame: FrameProjection, p: { mercX: number; mercY: number; altZ: number }, half: number, depth: number, wake: () => void, paint: () => void, tight: PixelBox | "off" | null = null): void {
    if (tight) { this.draw(gl, tight === "off" ? null : tight, depth, wake, paint); return; }
    const W = gl.drawingBufferWidth || 1, H = gl.drawingBufferHeight || 1, c = projectFrameClip(frame, p.mercX, p.mercY, p.altZ, _c);
    const box = c[2] > 0 ? smoothBox((c[0] / c[2] * 0.5 + 0.5) * W, (c[1] / c[2] * 0.5 + 0.5) * H, half, W, H) : null;
    this.draw(gl, box, depth, wake, paint);
  }

  draw(gl: WebGL2RenderingContext, box: PixelBox | null, depth: number, wake: () => void, paint: () => void): void {
    const weak = (globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier?.tier === "minimal" || isOverloaded();
    const p = box && !weak ? sharedProgram(gl, "craft-smooth", () => ({ vert: VERT, frag: FRAG }), wake) : null;
    if (!box || !p) { paint(); return; }
    const was = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
    if (!this.ensure(gl, box)) { gl.bindFramebuffer(gl.FRAMEBUFFER, was); paint(); return; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true); gl.depthMask(true);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.DEPTH, 0, [1]);
    // the same view, slid so that the box starts at this buffer's corner
    gl.viewport(vp[0] - box.x, vp[1] - box.y, vp[2], vp[3]);
    paint();
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.out);
    gl.blitFramebuffer(0, 0, box.w, box.h, 0, 0, box.w, box.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fb);
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.DEPTH_ATTACHMENT]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, was); gl.viewport(vp[0], vp[1], vp[2], vp[3]);

    const u = (n: string) => gl.getUniformLocation(p, n);
    gl.useProgram(p); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(u("u_tex"), 0);
    gl.uniform4f(u("u_box"), box.x / vp[2] * 2 - 1, box.y / vp[3] * 2 - 1, box.w / vp[2] * 2, box.h / vp[3] * 2);
    gl.uniform2f(u("u_used"), box.w / this.w, box.h / this.h);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST); gl.uniform1f(u("u_solid"), 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    // its solid part goes into the depth buffer, so what is drawn later stays behind it
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.ALWAYS); gl.depthMask(true); gl.depthRange(depth, depth);
    gl.colorMask(false, false, false, false); gl.uniform1f(u("u_solid"), 0.5);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.colorMask(true, true, true, true); gl.depthRange(0, 1); gl.depthFunc(gl.LEQUAL); gl.depthMask(false);
    gl.disable(gl.DEPTH_TEST); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); // as CraftField leaves them
    gl.bindTexture(gl.TEXTURE_2D, null); gl.bindVertexArray(null);
  }

  /** buffers big enough for the box, kept while it only changes a little */
  private ensure(gl: WebGL2RenderingContext, box: PixelBox): boolean {
    let w = Math.ceil(box.w / STEP) * STEP, h = Math.ceil(box.h / STEP) * STEP; const need = w * h, samples = need > FULL_SAMPLES_PX ? 2 : 4;
    if (this.fb && samples === this.samples && w <= this.w && h <= this.h && need * 3 > this.w * this.h) return true;
    // a turning craft trades width for height: keep the longer sides seen so far, within reason, rather than start over each time
    if (this.fb && Math.max(w, this.w) * Math.max(h, this.h) < need * 1.8) { w = Math.max(w, this.w); h = Math.max(h, this.h); }
    this.dropGl(gl);
    this.vao = gl.createVertexArray(); this.fb = gl.createFramebuffer(); this.out = gl.createFramebuffer();
    this.color = gl.createRenderbuffer(); this.depth = gl.createRenderbuffer(); this.tex = gl.createTexture();
    this.w = w; this.h = h; this.samples = samples;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.color); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.RGBA8, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, this.color);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.out);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tex, 0);
    if (!ok) this.dropGl(gl);
    return ok;
  }

  dropGl(gl: WebGL2RenderingContext | WebGLRenderingContext | null): void {
    const g = gl as WebGL2RenderingContext | null;
    if (g) {
      for (const f of [this.fb, this.out]) if (f) g.deleteFramebuffer(f);
      for (const r of [this.color, this.depth]) if (r) g.deleteRenderbuffer(r);
      if (this.tex) g.deleteTexture(this.tex);
      if (this.vao) g.deleteVertexArray?.(this.vao);
    }
    this.fb = this.out = this.tex = this.color = this.depth = this.vao = null; this.w = this.h = this.samples = 0;
  }
}
