// galaxy/glKit: the few WebGL2 pieces every part of deep space uses.

export interface Prog { p: WebGLProgram; at(name: string): WebGLUniformLocation | null }

export const FULL_VERT = `#version 300 es
out vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0.,1.); }`;

/** A program whose compiler is never waited for: `ready()` is false until the chip says it is done, and `failed()` says
 *  it never will be (logged once). On Windows a long shader takes a quarter of a second, and asking earlier stops the page. */
export interface SlowProg { ready(): Prog | null; failed(): boolean; dispose(): void }
export function program(gl: WebGL2RenderingContext, name: string, vert: string, frag: string): SlowProg {
  const par = gl.getExtension("KHR_parallel_shader_compile");
  const mk = (t: number, s: string): WebGLShader => { const x = gl.createShader(t)!; gl.shaderSource(x, s); gl.compileShader(x); return x; };
  const p = gl.createProgram()!, vs = mk(gl.VERTEX_SHADER, vert), fs = mk(gl.FRAGMENT_SHADER, frag);
  gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
  let done: Prog | null = null, bad = false;
  const where = new Map<string, WebGLUniformLocation | null>();
  return {
    ready() {
      if (done || bad) return done;
      if (par && !gl.getProgramParameter(p, par.COMPLETION_STATUS_KHR)) return null;
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        bad = true;
        if (!gl.isContextLost()) console.error(`[galaxy] ${name}: ${gl.getProgramInfoLog(p)} ${gl.getShaderInfoLog(vs)} ${gl.getShaderInfoLog(fs)}`);
        return null;
      }
      gl.deleteShader(vs); gl.deleteShader(fs);
      return (done = { p, at: (n) => { let l = where.get(n); if (l === undefined) where.set(n, (l = gl.getUniformLocation(p, n))); return l; } });
    },
    failed: () => bad,
    dispose() { gl.deleteProgram(p); },
  };
}

/** A picture to draw into: half-float where the chip can, plain bytes where not. */
export interface Target { fb: WebGLFramebuffer; tex: WebGLTexture; w: number; h: number; dispose(): void }
export function canHalfFloat(gl: WebGL2RenderingContext): boolean {
  return !!gl.getExtension("EXT_color_buffer_float") || !!gl.getExtension("EXT_color_buffer_half_float");
}
export function target(gl: WebGL2RenderingContext, w: number, h: number, half: boolean): Target {
  const tex = gl.createTexture()!, fb = gl.createFramebuffer()!;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
  if (half) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.LINEAR);
  for (const s of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, s, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  return { fb, tex, w, h, dispose() { gl.deleteFramebuffer(fb); gl.deleteTexture(tex); } };
}

export function bindTex(gl: WebGL2RenderingContext, unit: number, tex: WebGLTexture | null, kind: number = gl.TEXTURE_2D): void {
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(kind, tex);
}

/** Smooth 3D noise, tileable, `n` cells a side, one byte each in `ch` channels: value noise in the first, finer in each next. */
export function noiseCube(n: number, seed: number): Uint8Array {
  const out = new Uint8Array(n * n * n * 4);
  let s = seed >>> 0;
  const rnd = (): number => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (let c = 0; c < 4; c++) {
    const cells = [4, 8, 16, 32][c] * (n / 64) | 0 || 2;
    const g = new Float32Array(cells ** 3 * 3);
    for (let i = 0; i < g.length; i += 3) { const z = rnd() * 2 - 1, a = rnd() * Math.PI * 2, r = Math.sqrt(1 - z * z); g[i] = r * Math.cos(a); g[i + 1] = r * Math.sin(a); g[i + 2] = z; }
    const at = (x: number, y: number, z: number): number => ((z % cells) * cells * cells + (y % cells) * cells + (x % cells)) * 3;
    const k = cells / n, fade = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);
    for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const X = x * k, Y = y * k, Z = z * k, xi = X | 0, yi = Y | 0, zi = Z | 0, fx = X - xi, fy = Y - yi, fz = Z - zi;
      const d = (i: number, j: number, l: number): number => { const o = at(xi + i, yi + j, zi + l); return g[o] * (fx - i) + g[o + 1] * (fy - j) + g[o + 2] * (fz - l); };
      const u = fade(fx), v = fade(fy), w = fade(fz), mix = (a: number, b: number, t: number): number => a + (b - a) * t;
      const val = mix(mix(mix(d(0, 0, 0), d(1, 0, 0), u), mix(d(0, 1, 0), d(1, 1, 0), u), v), mix(mix(d(0, 0, 1), d(1, 0, 1), u), mix(d(0, 1, 1), d(1, 1, 1), u), v), w);
      out[(z * n * n + y * n + x) * 4 + c] = Math.max(0, Math.min(255, Math.round((val * 0.75 + 0.5) * 255)));
    }
  }
  return out;
}
export function noiseTexture(gl: WebGL2RenderingContext, n = 64, seed = 7): WebGLTexture {
  const t = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, n, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, noiseCube(n, seed));
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_3D);
  return t;
}
