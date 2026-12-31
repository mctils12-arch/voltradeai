// auroraGlowRenderer - the graphics half of the northern and southern lights:
// the forecast laid out once as a chart, the glow worked out small whenever the
// camera has moved, and joined to the map's own picture (beltRenderer.ts says
// why there and not on a canvas of its own).
//
// Its programs are built in the background and only asked for once they are
// done (KHR_parallel_shader_compile), so switching the layer on never holds the
// map. It leaves the context's state as it likes; MapLibre resets its own after
// every custom layer.

import { CHART_FRAG, CURTAIN_FRAG, GLOW_FRAG, GLOW_JOIN, GLOW_SMOOTH, GLOW_VERT } from "./auroraGlowShader.ts";
import { CHART_PX, EARTH_KM, GLOW_PIXELS, cellPicture, chartSpan, magMatrix, type AuroraCell, type Box, type GlowPose } from "./auroraShellModel.ts";

type Gl = WebGL2RenderingContext;
const UNIFORMS = ["at", "height", "fwd", "right", "up", "scale", "span", "mag", "cells", "curtains", "wide", "chart", "steps", "pixel", "part", "alpha", "frontIn", "backIn"] as const;
type Uniform = (typeof UNIFORMS)[number];
interface Pass { program: WebGLProgram; at: Record<Uniform, WebGLUniformLocation | null> }
interface Building { program: WebGLProgram; shaders: WebGLShader[]; pass: Pass | null }
const SOURCES = {
  curtains: () => CURTAIN_FRAG, chart: () => CHART_FRAG, smooth: () => GLOW_SMOOTH,
  globeWalk: () => GLOW_FRAG(false), globeJoin: () => GLOW_JOIN(false), flatWalk: () => GLOW_FRAG(true), flatJoin: () => GLOW_JOIN(true),
} as const;
type Name = keyof typeof SOURCES;
const ALWAYS: readonly Name[] = ["curtains", "chart", "smooth"];

/** steps for a look straight down through the shell: 10 km apart at rest */
const STEPS = { rest: 20, moving: 9 } as const;
/** the curtains' mean is taken over about this many km */
const MEAN_KM = 260;

export class AuroraGlowRenderer {
  error: string | null = null;
  /** times the glow was worked out, joined, and the chart laid out */
  walks = 0;
  draws = 0;
  charts = 0;
  private readonly gl: Gl;
  private readonly parallel: number | null;
  private readonly passes = new Map<Name, Building>();
  private vao: WebGLVertexArrayObject | null;
  private chart: WebGLTexture | null = null;
  private span = 1;
  private small: { w: number; h: number; pictures: WebGLTexture[]; targets: WebGLFramebuffer[] } | null = null;
  /** the share of the small pictures the last walk used, and where on it there is light */
  private made: { pw: number; ph: number; box: Box; flat: boolean } | null = null;

  constructor(gl: Gl) {
    this.gl = gl;
    this.parallel = (gl.getExtension("KHR_parallel_shader_compile") as { COMPLETION_STATUS_KHR: number } | null)?.COMPLETION_STATUS_KHR ?? null;
    this.vao = gl.createVertexArray();
  }

  /** Are the programs for this kind of map there? Asks for them the first time; never waits. */
  ready(flat: boolean): boolean {
    if (this.error) return false;
    const names: Name[] = [...ALWAYS, ...(flat ? (["flatWalk", "flatJoin"] as const) : (["globeWalk", "globeJoin"] as const))];
    try {
      for (const n of names) if (!this.passes.has(n)) this.submit(n);
      let all = true;
      for (const n of names) all = this.done(n) && all;
      return all;
    } catch (e) { this.error = String(e); this.dispose(); return false; }
  }

  private submit(name: Name): void {
    const gl = this.gl, program = gl.createProgram()!;
    const shaders = ([[gl.VERTEX_SHADER, GLOW_VERT], [gl.FRAGMENT_SHADER, SOURCES[name]()]] as const).map(([type, src]) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(program, s);
      return s;
    });
    gl.linkProgram(program);
    this.passes.set(name, { program, shaders, pass: null });
  }
  private done(name: Name): boolean {
    const gl = this.gl, b = this.passes.get(name)!;
    if (b.pass) return true;
    if (this.parallel !== null && !gl.getProgramParameter(b.program, this.parallel)) return false;
    if (!gl.getProgramParameter(b.program, gl.LINK_STATUS)) {
      const why = [gl.getProgramInfoLog(b.program), ...b.shaders.map((s) => gl.getShaderInfoLog(s))].filter(Boolean).join(" ");
      if (gl.isContextLost()) return false; // not a fault of ours: the layer starts over when the context is back
      throw new Error(`aurora ${name}: ${why}`);
    }
    for (const s of b.shaders.splice(0)) gl.deleteShader(s);
    b.pass = { program: b.program, at: Object.fromEntries(UNIFORMS.map((n) => [n, gl.getUniformLocation(b.program, `u_${n}`)])) as Pass["at"] };
    return true;
  }
  private pass(name: Name): Pass { const p = this.passes.get(name)!.pass!; this.gl.useProgram(p.program); return p; }

  private begin(blend: boolean): void {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    for (const c of [gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE, gl.SCISSOR_TEST]) gl.disable(c);
    gl.colorMask(true, true, true, true);
    if (blend) { gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
  }
  private use(unit: number, t: WebGLTexture | null): void { this.gl.activeTexture(this.gl.TEXTURE0 + unit); this.gl.bindTexture(this.gl.TEXTURE_2D, t); }
  private picture(w: number, h: number, format: number, layout: number, dots: Uint8Array | null, filter: number, small: number): WebGLTexture {
    const gl = this.gl, t = gl.createTexture()!;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    this.use(0, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, format, w, h, 0, layout, gl.UNSIGNED_BYTE, dots);
    return t;
  }

  /** Lays a new forecast out as the chart. Once per forecast; the graphics chip does the smoothing. */
  setCells(cells: readonly AuroraCell[], narrow: boolean): void {
    const gl = this.gl;
    if (this.chart) { gl.deleteTexture(this.chart); this.chart = null; }
    this.made = null;
    if (cells.length === 0) return;
    const n = CHART_PX[narrow ? "narrow" : "wide"], pic = cellPicture(cells);
    this.span = chartSpan(cells);
    const target = gl.createFramebuffer();
    const dots = this.picture(pic.w, pic.h, gl.R8, gl.RED, pic.dots, gl.NEAREST, gl.NEAREST);
    const curtains = this.picture(n, n, gl.RGBA8, gl.RGBA, null, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    const chart = this.picture(n, n, gl.RGBA8, gl.RGBA, null, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    this.begin(false);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.viewport(0, 0, n, n);
    const lay = (name: Name, into: WebGLTexture): void => {
      const { at } = this.pass(name);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, into, 0);
      gl.uniform1f(at.span, this.span);
      if (name === "curtains") gl.uniformMatrix3fv(at.mag, false, magMatrix());
      else {
        gl.uniform1i(at.cells, 0); gl.uniform1i(at.curtains, 1);
        gl.uniform1f(at.wide, Math.max(0, Math.log2((MEAN_KM * n) / (4 * this.span * EARTH_KM))));
        this.use(1, curtains); this.use(0, dots);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.use(1, null); this.use(0, into);
      gl.generateMipmap(gl.TEXTURE_2D);
      this.use(0, null);
    };
    lay("curtains", curtains);
    lay("chart", chart);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(target); gl.deleteTexture(dots); gl.deleteTexture(curtains);
    this.chart = chart;
    this.charts++;
  }

  private size(w: number, h: number): NonNullable<AuroraGlowRenderer["small"]> {
    const gl = this.gl;
    if (this.small && this.small.w === w && this.small.h === h) return this.small;
    this.dropSmall();
    const pictures = [0, 1, 2, 3].map(() => this.picture(w, h, gl.RGBA8, gl.RGBA, null, gl.LINEAR, gl.LINEAR));
    const targets = [0, 1].map((i) => {
      const t = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, t);
      for (const j of [0, 1]) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + j, gl.TEXTURE_2D, pictures[i * 2 + j], 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      return t;
    });
    return (this.small = { w, h, pictures, targets });
  }
  private camera(p: Pass, pose: GlowPose): void {
    const gl = this.gl;
    gl.uniform3f(p.at.at, pose.at[0], pose.at[1], pose.at[2]); gl.uniform1f(p.at.height, pose.heightKm); gl.uniform1f(p.at.scale, pose.scale);
    for (const n of ["fwd", "right", "up"] as const) gl.uniform3f(p.at[n], pose[n][0], pose[n][1], pose[n][2]);
  }
  /** only the part of the picture that can hold light is touched */
  private cut(b: Box, w: number, h: number, pad: number): void {
    const gl = this.gl, x0 = Math.max(0, Math.floor((b.x0 * 0.5 + 0.5) * w) - pad), y0 = Math.max(0, Math.floor((b.y0 * 0.5 + 0.5) * h) - pad);
    const x1 = Math.min(w, Math.ceil((b.x1 * 0.5 + 0.5) * w) + pad), y1 = Math.min(h, Math.ceil((b.y1 * 0.5 + 0.5) * h) + pad);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0));
  }

  /** Works the glow out for this camera. w, h: the window, page pixels. Leaves its own framebuffer bound. */
  walk(pose: GlowPose, w: number, h: number, box: Box, rest: boolean): void {
    const gl = this.gl;
    if (!this.chart) return;
    const most = GLOW_PIXELS[Math.min(w, h) < 600 && Math.max(w, h) < 1100 ? "narrow" : "wide"], k = Math.min(1, Math.sqrt(most.rest / Math.max(1, w * h)));
    const fw = Math.max(8, Math.round(w * k)), fh = Math.max(8, Math.round(h * k)), side = rest ? 1 : Math.sqrt(most.moving / most.rest);
    const s = this.size(fw, fh), pw = Math.max(8, Math.round(fw * side)), ph = Math.max(8, Math.round(fh * side));
    this.begin(false);
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.targets[0]);
    gl.viewport(0, 0, pw, ph);
    this.cut(box, pw, ph, 3);
    const walk = this.pass(pose.flat ? "flatWalk" : "globeWalk");
    this.camera(walk, pose);
    gl.uniform1i(walk.at.chart, 0); gl.uniform1f(walk.at.span, this.span);
    gl.uniform1f(walk.at.steps, rest ? STEPS.rest : STEPS.moving);
    gl.uniform1f(walk.at.pixel, (2 * Math.hypot(pose.up[0], pose.up[1], pose.up[2])) / ph / Math.hypot(pose.fwd[0], pose.fwd[1], pose.fwd[2]));
    this.use(0, this.chart);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.targets[1]);
    const smooth = this.pass("smooth");
    gl.uniform2f(smooth.at.part, pw / fw, ph / fh);
    gl.uniform1i(smooth.at.frontIn, 0); gl.uniform1i(smooth.at.backIn, 1);
    this.use(1, s.pictures[1]); this.use(0, s.pictures[0]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(1, null); this.use(0, null);
    this.made = { pw, ph, box, flat: pose.flat };
    this.walks++;
  }

  /** Lays the glow over what the bound framebuffer holds. vw, vh: its size in dots. */
  join(pose: GlowPose, vw: number, vh: number, alpha: number): void {
    const gl = this.gl, m = this.made, s = this.small;
    if (!m || !s || m.flat !== pose.flat) return;
    this.begin(true);
    gl.viewport(0, 0, vw, vh);
    this.cut(m.box, vw, vh, 2);
    const join = this.pass(pose.flat ? "flatJoin" : "globeJoin");
    this.camera(join, pose);
    gl.uniform2f(join.at.part, m.pw / s.w, m.ph / s.h); gl.uniform1f(join.at.alpha, alpha);
    gl.uniform1i(join.at.frontIn, 0); gl.uniform1i(join.at.backIn, 1);
    this.use(1, s.pictures[3]); this.use(0, s.pictures[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(1, null); this.use(0, null);
    gl.disable(gl.SCISSOR_TEST);
    this.draws++;
  }

  private dropSmall(): void {
    for (const t of this.small?.pictures ?? []) this.gl.deleteTexture(t);
    for (const t of this.small?.targets ?? []) this.gl.deleteFramebuffer(t);
    this.small = null; this.made = null;
  }
  /** gives everything back; the context itself is the map's */
  dispose(): void {
    const gl = this.gl;
    this.dropSmall();
    if (this.chart) gl.deleteTexture(this.chart);
    this.chart = null;
    for (const b of this.passes.values()) { for (const s of b.shaders) gl.deleteShader(s); gl.deleteProgram(b.program); }
    this.passes.clear();
    if (this.vao) gl.deleteVertexArray(this.vao);
    this.vao = null;
  }
}
