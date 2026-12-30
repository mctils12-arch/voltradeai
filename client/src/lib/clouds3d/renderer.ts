// renderer - the graphics half of the 3D clouds: walked small into a picture,
// smoothed, then laid over the map at full size. Built like the radiation
// cloud's (lib/beltCloud/beltRenderer.ts, which says why it draws inside the
// map's own picture), with the data in textures that fill a part a frame.
//
// It leaves the context's state as it likes; MapLibre resets its own after
// every custom layer.

import { AIR, CLOUD_FRAG, CLOUD_VERT, JOIN, SMOOTH } from "./shader.ts";
import { NOISE_SIZE } from "./noise.ts";
import { VOLUME } from "./radar.ts";
import { EARTH_KM, dirOf, type Frame, type V3 } from "./geo.ts";
import type { CloudPose } from "./camera.ts";
import { EFFORT, type Effort } from "./pace.ts";
import { PLAIN_LOOK, type RainLook } from "./rainLook.ts";

type Gl = WebGL2RenderingContext;
interface Pass { program: WebGLProgram; at: (name: string) => WebGLUniformLocation | null; checked: boolean }

export interface Budget { pixels: number; moving: number; steps: number; movingSteps: number; world: number; close: number; rain: [number, number]; rainNear: number }
/** how much is wanted of the clouds and of the rain, 0..1; `classic`: rain in the weather radar's own colours */
export interface Parts { clouds: number; rain: number; classic: boolean }
/** what a computer and a phone are given: pixels walked at rest and on the move, steps a pixel, and the pictures' sizes */
export const BUDGET: Record<"wide" | "narrow", Budget> = {
  wide: { pixels: 200_000, moving: 50_000, steps: 44, movingSteps: 30, world: 768, close: 768, rain: [512, 288], rainNear: 320 },
  narrow: { pixels: 80_000, moving: 22_000, steps: 36, movingSteps: 22, world: 384, close: 512, rain: [384, 216], rainNear: 224 },
};
/** MB on the graphics chip with everything loaded, for the layer's declared budget (Law IV) */
export const megabytes = (b: Budget): number => {
  const cube = b.world ** 2 * 6 * 4 * (4 / 3), close = b.close ** 2 * 5 * (4 / 3), rain = (b.rain[0] * b.rain[1] + b.rainNear ** 2) * VOLUME.nz;
  return (cube + close + rain + NOISE_SIZE ** 3 * 4 + b.pixels * (2 * 4 + 4 * 8)) / 2 ** 20;
};

/** the walk goes this much past the edges, so there is some to slide in */
const MARGIN = 1.07;
const DEEP = 1;

/** one picture set: the walk's own, and the smoothed one that is shown */
interface Shot { fbo: WebGLFramebuffer; color: WebGLTexture; far: WebGLTexture; pose: CloudPose | null; part: [number, number] }

export class CloudRenderer {
  error: string | null = null;
  draws = 0;
  walks = 0;
  readonly budget: Budget;
  private readonly gl: Gl;
  private walk: Pass[] = [];
  private join: Pass[] = [];
  private air: Pass[] = [];
  private smooth!: Pass;
  private vao: WebGLVertexArrayObject | null = null;
  private tex: Record<string, WebGLTexture> = {};
  private raw!: Shot;
  private shots!: [Shot, Shot];
  private now = 0;
  private small = { w: 0, h: 0 };
  private squares: Record<"close" | "rain" | "rainNear" | "radar", { frame: Frame | null; on: number }> = { close: { frame: null, on: 0 }, rain: { frame: null, on: 0 }, rainNear: { frame: null, on: 0 }, radar: { frame: null, on: 0 } };
  /** what is wanted of each part, 0..1, and whether the rain wears the weather radar's colours */
  parts: Parts = { clouds: 1, rain: 1, classic: false };
  private radarFaces = 0; private radarOn = 0; private readonly look: RainLook;
  private room = new Set<string>();
  /** what the map's own sky looks like where it meets the ground */
  horizon: V3 = [0.725, 0.831, 0.933];
  /** 0 on the globe, 1 once it has begun to turn into the flat map, where the map's own sky begins */
  low = 0;
  /** the world's picture comes rough first and fine later, each in its own half of a half: which faces of each are there, and the half that is shown */
  /** how much taller than life the map's hills are drawn, less one */
  taller = 0;
  private faces: number[] = []; private half = -1;
  private seed = 0;
  /** pictures in half floats: a mean of eight in bytes would show bands */
  private fine = false;
  private later: { COMPLETION_STATUS_KHR: number } | null = null;

  constructor(gl: Gl, budget: Budget, look: RainLook = PLAIN_LOOK) {
    this.gl = gl; this.budget = budget; this.look = look;
    try { this.setup(gl); } catch (e) { this.error = String(e); this.dispose(); }
  }

  private pass(vert: string, frag: string): Pass {
    const gl = this.gl, one = (type: number, src: string): WebGLShader => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      return s;
    };
    const both = [one(gl.VERTEX_SHADER, vert), one(gl.FRAGMENT_SHADER, frag)], p = gl.createProgram()!;
    for (const s of both) { gl.attachShader(p, s); gl.deleteShader(s); }
    gl.linkProgram(p); // asked how it went only when it is used: asking makes the page wait for it
    const known = new Map<string, WebGLUniformLocation | null>();
    return { program: p, checked: false, at: (n) => { let u = known.get(n); if (u === undefined) { u = gl.getUniformLocation(p, `u_${n}`); known.set(n, u); } return u; } };
  }

  private make(name: string, target: number, wrap: number, mips = false): void {
    const gl = this.gl, t = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, t);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
    if (target !== gl.TEXTURE_2D) gl.texParameteri(target, gl.TEXTURE_WRAP_R, wrap);
    this.tex[name] = t;
  }

  private setup(gl: Gl): void {
    // the flat map and the globe walk differently; both are made at once, beside the page's own work, so neither is waited for later
    this.smooth = this.pass(CLOUD_VERT, SMOOTH);
    this.walk = [false, true].map((f) => this.pass(CLOUD_VERT, CLOUD_FRAG(f, this.look))); this.join = [false, true].map((f) => this.pass(CLOUD_VERT, JOIN(f))); this.air = [false, true].map((f) => this.pass(CLOUD_VERT, AIR(f)));
    this.later = gl.getExtension("KHR_parallel_shader_compile");
    this.vao = gl.createVertexArray();
    this.fine = !!(gl.getExtension("EXT_color_buffer_float") ?? gl.getExtension("EXT_color_buffer_half_float"));
    this.unpack();
    const b = this.budget, c = gl.CLAMP_TO_EDGE;
    this.make("world", gl.TEXTURE_CUBE_MAP, c, true);
    gl.texStorage2D(gl.TEXTURE_CUBE_MAP, Math.floor(Math.log2(b.world)) - 1, gl.RGBA8, b.world, b.world);
    this.make("low", gl.TEXTURE_CUBE_MAP, c);
    gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA8, 64, 64);
    // the close-up and the rain get their room when there is something to put in it, and give it back
    this.make("close", gl.TEXTURE_2D, c, true); this.make("sure", gl.TEXTURE_2D, c); this.make("rain", gl.TEXTURE_3D, c); this.make("rainNear", gl.TEXTURE_3D, c);
    this.make("radarWorld", gl.TEXTURE_CUBE_MAP, c, true); this.make("radarClose", gl.TEXTURE_2D, c);
    this.make("noise", gl.TEXTURE_3D, gl.REPEAT);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA8, NOISE_SIZE, NOISE_SIZE, NOISE_SIZE);
    const shot = (n: string): Shot => { this.make(`${n}Color`, gl.TEXTURE_2D, c); this.make(`${n}Far`, gl.TEXTURE_2D, c); return { fbo: gl.createFramebuffer()!, color: this.tex[`${n}Color`], far: this.tex[`${n}Far`], pose: null, part: [1, 1] }; };
    this.raw = shot("raw"); this.shots = [shot("a"), shot("b")];
    const e = gl.getError();
    if (e === gl.OUT_OF_MEMORY) throw new Error("not enough graphics memory");
  }

  private unpack(): void {
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    for (const p of [gl.UNPACK_ROW_LENGTH, gl.UNPACK_SKIP_ROWS, gl.UNPACK_SKIP_PIXELS, gl.UNPACK_IMAGE_HEIGHT, gl.UNPACK_SKIP_IMAGES]) gl.pixelStorei(p, 0);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  }

  // ── the data, a part at a time ────────────────────────────────────────────
  setNoise(n: Uint8Array): void { const gl = this.gl; this.unpack(); this.use(0, gl.TEXTURE_3D, this.tex.noise); gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, NOISE_SIZE, NOISE_SIZE, NOISE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, n); }
  /** One face. A rougher one goes in the size it has among the picture's own halves; a set is shown once all six are there. */
  setFace(which: "world" | "low", face: number, dots: Uint8Array, n: number): void {
    const gl = this.gl, half = which === "world" ? Math.round(Math.log2(this.budget.world / n)) : 0;
    this.unpack(); this.use(0, gl.TEXTURE_CUBE_MAP, this.tex[which]);
    gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, half, 0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, dots);
    if (which !== "world" || (this.faces[half] = (this.faces[half] ?? 0) | (1 << face)) !== 63) return;
    this.faces[half] = 0; this.half = half;
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_BASE_LEVEL, half); gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
  }
  setClose(frame: Frame, dots: Uint8Array, sure: Uint8Array): void {
    const gl = this.gl, n = this.budget.close;
    this.unpack();
    if (!this.room.has("close")) { this.room.add("close"); this.use(0, gl.TEXTURE_2D, this.tex.close); gl.texStorage2D(gl.TEXTURE_2D, 6, gl.RGBA8, n, n); this.use(0, gl.TEXTURE_2D, this.tex.sure); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, n, n); }
    this.use(0, gl.TEXTURE_2D, this.tex.close);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, dots); gl.generateMipmap(gl.TEXTURE_2D);
    this.use(0, gl.TEXTURE_2D, this.tex.sure);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, n, n, gl.RED, gl.UNSIGNED_BYTE, sure);
    this.squares.close = { frame, on: 1 };
  }
  setRain(which: "rain" | "rainNear", frame: Frame, block: Uint8Array): void {
    const gl = this.gl, [w, h] = which === "rain" ? this.budget.rain : [this.budget.rainNear, this.budget.rainNear];
    this.unpack(); this.use(0, gl.TEXTURE_3D, this.tex[which]);
    if (!this.room.has(which)) { this.room.add(which); gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, w, h, VOLUME.nz); }
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, w, h, VOLUME.nz, gl.RED, gl.UNSIGNED_BYTE, block);
    this.squares[which] = { frame, on: 1 };
  }
  /** Echoes from the world's other radars: a face of n x n, strength (dBZ x 3) and how high it reaches (of 19.1 km). Shown once all six are there. */
  setRadarFace(face: number, dots: Uint8Array, n: number): void {
    const gl = this.gl;
    if (this.radarSize !== n) { this.drop("radarWorld"); this.radarSize = n; }
    this.unpack(); this.use(0, gl.TEXTURE_CUBE_MAP, this.tex.radarWorld);
    if (!this.room.has("radarWorld")) { this.room.add("radarWorld"); gl.texStorage2D(gl.TEXTURE_CUBE_MAP, Math.floor(Math.log2(n)) - 1, gl.RG8, n, n); }
    gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, 0, 0, n, n, gl.RG, gl.UNSIGNED_BYTE, dots);
    if ((this.radarFaces |= 1 << face) !== 63) return;
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP); this.radarOn = 1;
  }
  setRadarClose(frame: Frame, dots: Uint8Array, n: number): void {
    const gl = this.gl;
    if (this.radarNear !== n) { this.drop("radarClose"); this.radarNear = n; }
    this.unpack(); this.use(0, gl.TEXTURE_2D, this.tex.radarClose);
    if (!this.room.has("radarClose")) { this.room.add("radarClose"); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RG8, n, n); }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, n, n, gl.RG, gl.UNSIGNED_BYTE, dots);
    this.squares.radar = { frame, on: 1 };
  }
  private radarSize = 0; private radarNear = 0;
  drop(which: "close" | "rain" | "rainNear" | "radarWorld" | "radarClose"): void {
    if (which === "radarWorld") { this.radarFaces = this.radarOn = 0; } else this.squares[which === "radarClose" ? "radar" : which] = { frame: null, on: 0 };
    if (!this.room.delete(which)) return;
    const gl = this.gl, flat = which === "close";
    if (which === "radarWorld" || which === "radarClose") { gl.deleteTexture(this.tex[which]); this.make(which, which === "radarWorld" ? gl.TEXTURE_CUBE_MAP : gl.TEXTURE_2D, gl.CLAMP_TO_EDGE, which === "radarWorld"); return; }
    for (const n of flat ? ["close", "sure"] : [which]) { gl.deleteTexture(this.tex[n]); this.make(n, flat ? gl.TEXTURE_2D : gl.TEXTURE_3D, gl.CLAMP_TO_EDGE, n === "close"); }
  }
  get hasWorld(): boolean { return this.half >= 0; }
  get ready(): boolean { return (this.parts.clouds > 0 && this.half >= 0) || ((this.parts.clouds <= 0 || this.parts.classic) && this.parts.rain > 0 && (!!this.squares.rain.frame || !!this.squares.rainNear.frame || this.radarOn > 0)); }

  /** Are the programs for this map made? Never waits for them where the browser can tell; sets `error` when one can't be. */
  made(flat: boolean): boolean {
    const gl = this.gl, i = flat ? 1 : 0;
    for (const p of [this.smooth, this.walk[i], this.join[i], this.air[i]]) {
      if (!p) return false;
      if (p.checked) continue;
      if (this.later && !gl.getProgramParameter(p.program, this.later.COMPLETION_STATUS_KHR)) return false;
      if (!gl.getProgramParameter(p.program, gl.LINK_STATUS)) { this.error = `cloud program: ${gl.getProgramInfoLog(p.program)}`; return false; }
      p.checked = true;
    }
    return true;
  }

  // ── drawing ───────────────────────────────────────────────────────────────
  private use(unit: number, target: number, t: WebGLTexture | null): void { this.gl.activeTexture(this.gl.TEXTURE0 + unit); this.gl.bindTexture(target, t); }
  private begin(blend: boolean): void {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    for (const c of [gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE, gl.SCISSOR_TEST]) gl.disable(c);
    gl.colorMask(true, true, true, true); gl.depthMask(false);
    if (blend) { gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
  }
  private size(w: number, h: number): void {
    if (this.small.w === w && this.small.h === h) return;
    const gl = this.gl;
    this.small = { w, h }; this.unpack();
    for (const s of [this.raw, ...this.shots]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, s.fbo); s.pose = null;
      [s.color, s.far].forEach((t, i) => { this.use(0, gl.TEXTURE_2D, t); if (this.fine && s !== this.raw) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null); else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0); });
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }
  }
  private v3(p: Pass, n: string, v: V3, k = 1): void { this.gl.uniform3f(p.at(n), v[0] * k, v[1] * k, v[2] * k); }
  private square(p: Pass, n: string, s: { frame: Frame | null; on: number }): void {
    const gl = this.gl, f = s.frame;
    gl.uniform1f(p.at(`${n}.on`), f ? s.on : 0);
    if (!f) return;
    this.v3(p, `${n}.c`, f.c); this.v3(p, `${n}.e`, f.e); this.v3(p, `${n}.n`, f.n); gl.uniform2f(p.at(`${n}.per`), 1 / f.halfX, 1 / f.halfY);
  }

  /** the last walk's camera, or null */
  get shown(): CloudPose | null { return this.shots?.[this.now].pose ?? null; }

  /**
   * Walks the clouds for this camera. `sharp`: the view rests, all pixels and
   * steps. `keepOld` leaves the picture before it in place to fade from. A
   * resting view is walked `effort.passes` times, each a part of a dot and of a step
   * beside the last, and the mean is shown: `pass` 1.. adds to what is there.
   * Leaves its own framebuffer bound. w, h: page pixels.
   */
  work(pose: CloudPose, w: number, h: number, sun: V3, sharp: boolean, keepOld: boolean, pass = 0, effort: Effort = EFFORT[0]): void {
    const gl = this.gl, b = this.budget, k = Math.min(1, Math.sqrt(b.pixels / Math.max(1, w * h))), W = Math.max(8, Math.round(w * k)), H = Math.max(8, Math.round(h * k)), v = pose.flat ? 1 : 0;
    const p = this.walk[v];
    this.begin(false); this.size(W, H);
    const side = sharp ? Math.sqrt(effort.rest) : Math.min(1, Math.sqrt((b.moving * effort.moving) / (W * H))), pw = Math.max(8, Math.round(W * side)), ph = Math.max(8, Math.round(H * side));
    const wide: CloudPose = { ...pose, right: pose.right.map((x) => x * MARGIN) as unknown as V3, up: pose.up.map((x) => x * MARGIN) as unknown as V3 }, jx = sharp ? (radical(pass + 1, 2) - 0.5) * 2 / pw : 0, jy = sharp ? (radical(pass + 1, 3) - 0.5) * 2 / ph : 0;
    gl.useProgram(p.program);
    this.rays(p, { ...wide, fwd: wide.fwd.map((x, i) => x + wide.right[i] * jx + wide.up[i] * jy) as unknown as V3 });
    this.v3(p, "sun", sun); this.v3(p, "sunRay", pose.flat ? sunOnFlat(pose, sun) : sun);
    gl.uniform1i(p.at("steps"), Math.round((sharp ? b.steps : b.movingSteps) * effort.steps));
    gl.uniform1i(p.at("quick"), sharp ? 0 : 1); gl.uniform1f(p.at("taller"), this.taller); gl.uniform1f(p.at("clouds"), this.half < 0 ? 0 : this.parts.clouds); gl.uniform1f(p.at("wet"), this.parts.rain); gl.uniform1f(p.at("classic"), this.parts.classic ? 1 : 0); gl.uniform1f(p.at("radarOn"), this.radarOn ? (this.squares.radar.frame ? 2 : 1) : 0); this.square(p, "radarAt", this.squares.radar); gl.uniform1f(p.at("rough"), Math.max(0, this.half));
    gl.uniform1f(p.at("grain"), sharp ? 0.09 : 0.35);
    gl.uniform1f(p.at("pixel"), (2 * Math.hypot(wide.up[0], wide.up[1], wide.up[2])) / ph);
    gl.uniform1f(p.at("nearKm"), Math.min(5, Math.max(0.8, pose.heightKm * 0.8)));
    const over = pose.heightKm; gl.uniform1f(p.at("dense"), 1 + 3.5 * Math.min(1, Math.max(0, (40 - over) / 34))); gl.uniform1f(p.at("rim"), pose.flat ? 0 : 0.42 * Math.min(1, Math.max(0, (over - 80) / 400))); gl.uniform1f(p.at("reach"), over > 400 ? 1e6 : Math.sqrt(12742 * over) + 480);
    gl.uniform1f(p.at("seed"), sharp ? (pass * 0.618034) % 1 : (this.seed = (this.seed + 0.618034) % 1));
    this.square(p, "closeAt", this.squares.close); this.square(p, "rainAt", this.squares.rain); this.square(p, "rainNearAt", this.squares.rainNear);
    const units: Array<[string, number]> = [["world", gl.TEXTURE_CUBE_MAP], ["low", gl.TEXTURE_CUBE_MAP], ["close", gl.TEXTURE_2D], ["sure", gl.TEXTURE_2D], ["rain", gl.TEXTURE_3D], ["rainNear", gl.TEXTURE_3D], ["noise", gl.TEXTURE_3D], ["radarWorld", gl.TEXTURE_CUBE_MAP], ["radarClose", gl.TEXTURE_2D]];
    units.forEach(([n, target], i) => { this.use(i, target, this.tex[n]); gl.uniform1i(p.at(n), i); });
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.raw.fbo);
    gl.viewport(0, 0, pw, ph);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    units.forEach(([, target], i) => this.use(i, target, null));
    if (keepOld) this.now ^= 1;
    const s = this.shots[this.now];
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.fbo);
    gl.useProgram(this.smooth.program);
    gl.uniform2f(this.smooth.at("part"), pw / W, ph / H);
    gl.uniform1f(this.smooth.at("tight"), sharp ? Math.min(1, effort.rest + 0.2) : 0);
    this.two(this.smooth, this.raw);
    if (pass > 0) { gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA); gl.blendColor(0, 0, 0, 1 / (pass + 1)); }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(1, gl.TEXTURE_2D, null); this.use(0, gl.TEXTURE_2D, null);
    s.pose = wide; s.part = [pw / W, ph / H];
    this.walks++;
  }
  private two(p: Pass, s: Shot): void { const gl = this.gl; this.use(1, gl.TEXTURE_2D, s.far); this.use(0, gl.TEXTURE_2D, s.color); gl.uniform1i(p.at("colorIn"), 0); gl.uniform1i(p.at("farIn"), 1); }
  private rays(p: Pass, q: CloudPose): void {
    this.v3(p, "at", q.at); this.v3(p, "fwd", q.fwd); this.v3(p, "right", q.right); this.v3(p, "up", q.up);
    this.gl.uniform1f(p.at("height"), q.heightKm); this.gl.uniform1f(p.at("scale"), q.scale);
  }

  /** Lays the clouds over what the bound framebuffer holds. fresh: 0..1, how far the newest picture has faded in over the one before. */
  lay(pose: CloudPose, vw: number, vh: number, alpha: number, fresh: number, hills: number, sun: V3 = [1, 0, 0]): void {
    if (pose.heightKm < 240) this.behind(pose, vw, vh, alpha, sun);
    const old = this.shots[this.now ^ 1], cur = this.shots[this.now];
    if (fresh < 1 && old.pose && old.pose.flat === pose.flat) { this.one(old, pose, vw, vh, alpha * (1 - fresh), hills); this.one(cur, pose, vw, vh, alpha * fresh, hills); }
    else this.one(cur, pose, vw, vh, alpha, hills);
    this.draws++;
  }
  private behind(pose: CloudPose, vw: number, vh: number, alpha: number, sun: V3): void {
    const gl = this.gl, p = this.air[pose.flat ? 1 : 0];
    this.begin(true); gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.useProgram(p.program); this.rays(p, pose); this.v3(p, "sunRay", pose.flat ? sunOnFlat(pose, sun) : sun); gl.uniform1f(p.at("alpha"), alpha);
    this.v3(p, "horizon", this.horizon); gl.uniform1f(p.at("low"), this.low); gl.uniform1i(p.at("haze"), 0);
    gl.viewport(0, 0, vw, vh); gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (pose.flat || this.low > 0) { gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.uniform1i(p.at("haze"), 1); gl.drawArrays(gl.TRIANGLES, 0, 3); }
  }
  private one(s: Shot, pose: CloudPose, vw: number, vh: number, alpha: number, hills: number): void {
    const m = s.pose, gl = this.gl;
    if (!m || m.flat !== pose.flat || alpha < 0.004) return;
    const p = this.join[pose.flat ? 1 : 0];
    const sq = (v: V3): number => v[0] * v[0] + v[1] * v[1] + v[2] * v[2], r = m.right, u = m.up;
    const n: V3 = [r[1] * u[2] - r[2] * u[1], r[2] * u[0] - r[0] * u[2], r[0] * u[1] - r[1] * u[0]], deep = n[0] * m.fwd[0] + n[1] * m.fwd[1] + n[2] * m.fwd[2];
    this.begin(true);
    if (hills > 0) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); }
    gl.useProgram(p.program);
    this.v3(p, "fwd", pose.fwd); this.v3(p, "right", pose.right); this.v3(p, "up", pose.up);
    this.v3(p, "moved", movedKm(m, pose)); this.v3(p, "fwd0", m.fwd); this.v3(p, "right0", r, 1 / sq(r)); this.v3(p, "up0", u, 1 / sq(u)); this.v3(p, "deep0", n, DEEP / deep);
    gl.uniform2f(p.at("part"), s.part[0], s.part[1]); gl.uniform1f(p.at("alpha"), alpha); this.v3(p, "top", pose.at); gl.uniform1f(p.at("lowDown"), Math.min(1, Math.max(0, (40 - pose.heightKm) / 28))); gl.uniform1f(p.at("hills"), hills); gl.uniform2f(p.at("edge"), Math.sqrt(1 - (EARTH_KM / (EARTH_KM + pose.heightKm)) ** 2), Math.min(1, Math.max(0, (500 - pose.heightKm) / 300)));
    gl.uniform4f(p.at("z"), ...pose.z); gl.uniform4f(p.at("w"), ...pose.w);
    this.two(p, s);
    gl.viewport(0, 0, vw, vh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(1, gl.TEXTURE_2D, null); this.use(0, gl.TEXTURE_2D, null);
  }

  dispose(): void {
    const gl = this.gl;
    for (const t of Object.values(this.tex)) gl.deleteTexture(t);
    for (const s of [this.raw, ...(this.shots ?? [])]) if (s) gl.deleteFramebuffer(s.fbo);
    for (const p of [this.smooth, ...this.walk, ...this.join, ...this.air]) if (p) gl.deleteProgram(p.program);
    if (this.vao) gl.deleteVertexArray(this.vao);
    this.tex = {}; this.walk = []; this.join = []; this.air = []; this.vao = null; this.half = -1; this.faces = [];
  }
}

const radical = (i: number, b: number): number => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

/** camera now less camera then, km, in the rays' axes */
export function movedKm(then: CloudPose, now: CloudPose): V3 {
  if (now.flat) return [(now.at[0] - then.at[0]) * now.scale, (now.at[1] - then.at[1]) * now.scale, now.heightKm - then.heightKm];
  const a = EARTH_KM + now.heightKm, b = EARTH_KM + then.heightKm;
  return [now.at[0] * a - then.at[0] * b, now.at[1] * a - then.at[1] * b, now.at[2] * a - then.at[2] * b];
}
/** the sun in the flat map's axes (east, south, up) where the camera is */
export function sunOnFlat(p: CloudPose, sun: V3): V3 {
  const lon = p.at[0] * 360 - 180, lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * p.at[1]))) * 180) / Math.PI, up = dirOf(lon, lat), a = (lon * Math.PI) / 180, e: V3 = [-Math.sin(a), Math.cos(a), 0];
  const n: V3 = [up[1] * e[2] - up[2] * e[1], up[2] * e[0] - up[0] * e[2], up[0] * e[1] - up[1] * e[0]], d = (v: V3): number => v[0] * sun[0] + v[1] * sun[1] + v[2] * sun[2];
  return [d(e), -d(n), d(up)];
}
