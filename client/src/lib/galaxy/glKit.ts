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

/** Smooth 3D noise that repeats without a seam, 64 cells a side, four channels each twice as fine as the last. The chip
 *  makes it itself: worked out on the page it held it up for a tenth of a second. */
export interface NoiseCube { tex: WebGLTexture; ready(): boolean; failed(): boolean; dispose(): void }
const NOISE_N = 64;
export function noiseCube(gl: WebGL2RenderingContext, seed = 7): NoiseCube {
  const q = program(gl, "noise", FULL_VERT, `#version 300 es
precision highp float; precision highp int; in vec2 uv; out vec4 o; uniform float z; uniform int seed;
vec3 g(ivec3 c,int n){ c=((c%n)+n)%n; uint x=uint(c.x)*73856093u^uint(c.y)*19349663u^uint(c.z)*83492791u^uint(seed*7919+n); x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
 float a=float(x&65535u)/65535.*6.2831853, h=float(x>>16)/32767.5-1.; float r=sqrt(max(0.,1.-h*h)); return vec3(r*cos(a),r*sin(a),h); }
float pn(vec3 p,int n){ p*=float(n); vec3 i=floor(p), f=p-i, u=f*f*f*(f*(f*6.-15.)+10.); ivec3 c=ivec3(i); float v[8];
 for(int k=0;k<8;k++){ ivec3 e=ivec3(k&1,(k>>1)&1,k>>2); v[k]=dot(g(c+e,n),f-vec3(e)); }
 return mix(mix(mix(v[0],v[1],u.x),mix(v[2],v[3],u.x),u.y),mix(mix(v[4],v[5],u.x),mix(v[6],v[7],u.x),u.y),u.z); }
void main(){ vec3 p=vec3(uv,z); o=clamp(vec4(pn(p,4),pn(p,8),pn(p,16),pn(p,31))*.78+.5,0.,1.); }`);
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.texStorage3D(gl.TEXTURE_3D, 7, gl.RGBA8, NOISE_N, NOISE_N, NOISE_N);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  let made = false;
  return {
    tex, failed: q.failed,
    /** changes the bound framebuffer and the viewport the one time it draws */
    ready() {
      if (made) return true;
      const p = q.ready();
      if (!p) return false;
      const fb = gl.createFramebuffer(), vao = gl.createVertexArray();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, NOISE_N, NOISE_N); gl.useProgram(p.p); gl.disable(gl.BLEND); gl.bindVertexArray(vao);
      gl.uniform1i(p.at("seed"), seed);
      for (let i = 0; i < NOISE_N; i++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, i); gl.uniform1f(p.at("z"), (i + 0.5) / NOISE_N); gl.drawArrays(gl.TRIANGLES, 0, 3); }
      gl.deleteFramebuffer(fb); gl.deleteVertexArray(vao); q.dispose();
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex); gl.generateMipmap(gl.TEXTURE_3D); gl.bindTexture(gl.TEXTURE_3D, null);
      return (made = true);
    },
    dispose() { if (!made) q.dispose(); gl.deleteTexture(tex); },
  };
}
