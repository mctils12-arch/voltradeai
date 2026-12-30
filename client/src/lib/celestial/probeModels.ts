// probeModels: a spacecraft far from Earth in 3D, once the camera is near enough for it to be more than a symbol (owner,
// 2026-12-29: "you can go out and see like some of the probes that we've sent off into space. And those are what we
// wanted rendered as well"). It draws into a small picture of its own, which the space frame lays over its planets and stars.
//
// LIGHT: the Sun from where it really is, hard and without air, with the craft's own shadow on itself. The dark side keeps
// a little light, as a long exposure would, and the light its planet throws back. The Sun is far weaker out at Voyager than
// here; a camera there would simply expose longer, so every craft is shown as bright as the next.
//
// MEGABYTES: nothing until one is a few pixels wide; then its one file (13 to 240 KB). The picture, the shadow and the
// shapes go again when no craft has been near for a while. Law I: no loop and no events; draw() is called from the frame.
import { VT_LIT_GLSL } from "../models/litShader";
import { VTM2_VERTEX_BYTES, decodeVtm2, inflateVtm, type CraftMesh } from "../models/vtm2";
import { versioned } from "../fileVersions";
import { holdGl, releaseGl } from "../glContexts";

export interface V3 { x: number; y: number; z: number }
export interface ProbeShot {
  model: string;
  /** half its longest side, metres. */
  halfM: number;
  /** its middle from the eye, metres, and its own axes, all in the frame's axes. */
  rel: V3; ax: V3; ay: V3; az: V3;
  /** toward the Sun, and how much of the Sun it gets (0 in a planet's shadow). */
  sun: V3; sunlit: number;
  /** the body it circles: where it is, what it throws back, and the sine of half its width in this sky. */
  near?: { dir: V3; color: readonly [number, number, number]; sin: number; lit: number };
  /** the even light of the panel's switch. */
  even?: boolean;
}
export interface ProbeView { r: V3; u: V3; f: V3; k: number; cx: number; cy: number; w: number; h: number; dpr: number }
export interface ProbeModels {
  /** draws one craft and says where its picture is, CSS px; null while its shape is on the way. */
  draw(v: ProbeView, s: ProbeShot): { canvas: CanvasImageSource; sx: number; sy: number; sw: number; sh: number; x: number; y: number; w: number; h: number } | null;
  warm(model: string): void;
  /** called every frame: lets everything go when no craft has been near for a while. */
  rest(nowMs: number): void;
  readonly loading: boolean;
  readonly bytes: number;
  dispose(): void;
}

// ── Law IV budget ──
export const maxFeatures = 1;          // one craft at a time stands close enough
export const vramBudget = 40;          // MB: a full-screen picture with four samples, the shadow, three shapes
const KEEP = 3, RETRY_MS = 30_000, REST_MS = 20_000, SHADOW = 1024, FULL_PX = 60;

const VERT = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec2 aKind; layout(location=4) in float aMat;
uniform vec3 uMin, uSize, uCam; uniform mat3 uAxes; uniform vec4 uProj; uniform vec2 uDepth; uniform mat4 uShade;
out vec3 vP, vN; out vec4 vC; out vec3 vS; flat out int vMat;
void main(){
  vec3 p=aPos*uSize+uMin;
  vP=p; vN=aNor; vC=aCol; vMat=int(aMat+.5);
  vS=(uShade*vec4(p+aNor*.006*max(uSize.x,uSize.y),1.)).xyz*.5+.5;
  vec3 c=uCam+uAxes*p;
  if(mod(aKind.y,2.)>.5) c*=.9994;                      // toward the eye: same pixel, in front of the skin it lies on
  gl_Position=vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z);
}`;
const SHADOW_VERT = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos; layout(location=3) in vec2 aKind; uniform vec3 uMin, uSize; uniform mat4 uShade;
void main(){ gl_Position=uShade*vec4(aPos*uSize+uMin,1.); if(mod(aKind.y,2.)>.5) gl_Position.z=2.; }`;
const SHADOW_FRAG = `#version 300 es
precision mediump float; void main(){}`;

const FRAG = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow;
in vec3 vP, vN; in vec4 vC; in vec3 vS; flat in int vMat;
uniform vec3 uL, uEye, uNearD, uNearC; uniform vec4 uNear; uniform float uSun, uEven; uniform sampler2DShadow uMap;
out vec4 frag;
${VT_LIT_GLSL}
// what a craft mirrors out there: black sky with the faint band of the galaxy, a glow around the Sun, and its planet
vec3 env(vec3 r, float rough){
  float band=exp(-pow(dot(r,normalize(vec3(.35,.8,.48)))*2.6,2.));
  vec3 c=vec3(.020,.022,.028)+vec3(.05,.052,.062)*band;
  c+=vec3(1.,.95,.86)*uSun*(.16*pow(max(dot(r,uL),0.),2.)+.30*pow(max(dot(r,uL),0.),14.));
  float s=uNear.x; if(s>0.){ float d=dot(r,uNearD), e=mix(.02,.5,rough); c=mix(c,uNearC*uNear.y,smoothstep(-e,e,d-sqrt(max(0.,1.-s*s)))); }
  return c;
}
float shade(){
  if(vS.x<0.||vS.x>1.||vS.y<0.||vS.y>1.) return 1.;
  float o=1./${SHADOW}., s=0.;
  for(int i=0;i<4;i++) s+=texture(uMap,vec3(vS.xy+vec2(i&1,i>>1)*o-o*.5,vS.z-.0012));
  return s*.25;
}
void main(){
  vec3 base=pow(vC.rgb,vec3(2.2)), N=normalize(vN), V=normalize(uEye-vP), G=N; float ao=vC.a;
  if(dot(N,V)<0.){ N=-N; G=N; }
  float rough=.45, metal=0., f0=.04;
  if(vMat==1){ rough=.32; metal=.85; } else if(vMat==2){ rough=.08; f0=.10; } else if(vMat==3||vMat==15){ rough=.18; f0=.08; }
  else if(vMat==4){ N=normalize(N+.55*vtCrinkle(vP*8.)+.40*vtCrinkle(vP*23.)); rough=.30; metal=.82; } else if(vMat==6){ rough=.92; f0=.02; }
  if(vMat==15){                                           // solar cells: their lines, 4 by 7 cm, while a pixel is finer than that
    vec2 q=vP.xy/vec2(.04,.07), w=fwidth(q), l=abs(fract(q-.5)-.5)/max(w,1e-4);
    base=mix(base,base*2.6+.02,(1.-smoothstep(.0,1.4,min(l.x,l.y)))*.6*(1.-smoothstep(.12,.5,max(w.x,w.y))));
  }
  float nl=max(dot(N,uL),0.), nv=max(dot(N,V),.02);
  float sun=uSun*smoothstep(-.02,.10,dot(G,uL))*shade();
  vec3 H=normalize(uL+V); float nh=max(dot(N,H),0.), vh=max(dot(V,H),0.);
  float a2=pow(rough,4.)+1e-4, d=nh*nh*(a2-1.)+1., k=(rough+1.)*(rough+1.)*.125;
  float spec=a2/(3.14159*d*d)/(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k));
  vec3 F0=mix(vec3(f0),base,metal), F=F0+(1.-F0)*pow(1.-vh,5.), Fe=F0+(max(vec3(1.-rough),F0)-F0)*pow(1.-nv,5.), diff=base*(1.-metal);
  vec3 col=(diff*.955+min(spec,7.)*F)*nl*1.75*vec3(1.,.97,.92)*sun*mix(.55,1.,ao);
  float fill=.12+.07*dot(N,uL);                          // the long exposure: shape stays readable in its own dark
  col+=(diff+F0*.35)*fill*ao;
  col+=diff*uNearC*uNear.y*uNear.x*uNear.x*(.5+.5*dot(N,uNearD))*ao;
  col+=env(reflect(-V,N),rough)*Fe*(1.-rough*.5)*(.25+.75*ao);
  if(uEven>0.) col=(diff*.95+F0*.55)*(.62+.38*max(dot(N,V),0.))*(.4+.6*ao)+env(reflect(-V,N),rough)*Fe*.3;
  if(vMat==5) col=base*1.2;
  col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);
  frag=vec4(pow(clamp(col,0.,1.),vec3(.4545)),1.);
}`;

const dot = (a: V3, b: V3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: V3, b: V3): V3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const unit = (a: V3): V3 => { const l = Math.hypot(a.x, a.y, a.z) || 1; return { x: a.x / l, y: a.y / l, z: a.z / l }; };
export interface Loaded { vao: WebGLVertexArrayObject; vbo: WebGLBuffer; ibo: WebGLBuffer; mesh: CraftMesh; used: number }

/** Pure: the light's own look at the craft, column by column: a square around the whole of it. */
export function shadeMatrix(l: V3, mn: readonly number[], mx: readonly number[]): number[] {
  const f = unit(l), r = unit(cross(Math.abs(f.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 }, f)), u = cross(f, r);
  const c = mn.map((v, i) => (v + mx[i]) / 2), R = Math.hypot(...mn.map((v, i) => (mx[i] - v) / 2)) * 1.02, s = 1 / R;
  const mid = { x: c[0], y: c[1], z: c[2] };
  return [r.x * s, u.x * s, -f.x * s, 0, r.y * s, u.y * s, -f.y * s, 0, r.z * s, u.z * s, -f.z * s, 0, -dot(r, mid) * s, -dot(u, mid) * s, dot(f, mid) * s, 1];
}

export interface ProbeDeps { canvas(w: number, h: number): { canvas: HTMLCanvasElement; gl: WebGL2RenderingContext } | null; load(url: string, signal: AbortSignal): Promise<ArrayBuffer> }
const browser: ProbeDeps = {
  canvas(w, h) {
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true, powerPreference: "high-performance" });
    return gl ? { canvas, gl } : null;
  },
  async load(url, signal) { const r = await fetch(url, { signal }); if (!r.ok) throw new Error(`${r.status}`); return r.arrayBuffer(); },
};

const NAMES = ["uMin", "uSize", "uCam", "uAxes", "uProj", "uDepth", "uShade", "uL", "uEye", "uNearD", "uNearC", "uNear", "uSun", "uEven", "uMap"] as const;
interface Stage {
  canvas: HTMLCanvasElement; gl: WebGL2RenderingContext; prog: WebGLProgram; dark: WebGLProgram;
  u: Record<(typeof NAMES)[number], WebGLUniformLocation | null> | null; d: (WebGLUniformLocation | null)[];
  tex: WebGLTexture; fb: WebGLFramebuffer; cast: string; lost: boolean;
}

export function createProbeModels(onUpdate: () => void, deps: ProbeDeps = browser): ProbeModels {
  let st: Stage | null = null, none = false, disposed = false, tick = 0, busy = 0, lastNear = 0, broken = false, bytes = 0;
  const meshes = new Map<string, Loaded>(), raw = new Map<string, CraftMesh>(), asked = new Map<string, number>();
  let abort = new AbortController();

  function stage(w: number, h: number): Stage | null {
    if (st?.lost) letGo();
    if (st || none) return st;
    const made = deps.canvas(w, h);
    if (!made) { none = true; return null; }
    const { canvas, gl } = made;
    holdGl(gl, "spacecraft");
    const sh = (t: number, s: string): WebGLShader => { const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o); return o; };
    const link = (v: string, f: string): WebGLProgram => { const p = gl.createProgram()!; for (const o of [sh(gl.VERTEX_SHADER, v), sh(gl.FRAGMENT_SHADER, f)]) { gl.attachShader(p, o); gl.deleteShader(o); } gl.linkProgram(p); return p; };
    const prog = link(VERT, FRAG), dark = link(SHADOW_VERT, SHADOW_FRAG);
    const tex = gl.createTexture()!, fb = gl.createFramebuffer()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW, SHADOW);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const made2: Stage = { canvas, gl, prog, dark, u: null, d: [], tex, fb, cast: "", lost: false };
    canvas.addEventListener?.("webglcontextlost", (e) => { e.preventDefault(); made2.lost = true; onUpdate(); });
    return (st = made2);
  }
  /** the programs may still be on their way through the graphics driver: the symbol stands until they are done. */
  function ready(s: Stage): boolean {
    if (s.u) return true;
    if (broken) return false;
    const { gl } = s, par = gl.getExtension("KHR_parallel_shader_compile") as { COMPLETION_STATUS_KHR: number } | null;
    if (par && !(gl.getProgramParameter(s.prog, par.COMPLETION_STATUS_KHR) && gl.getProgramParameter(s.dark, par.COMPLETION_STATUS_KHR))) { setTimeout(onUpdate, 30); return false; }
    if (!gl.getProgramParameter(s.prog, gl.LINK_STATUS) || !gl.getProgramParameter(s.dark, gl.LINK_STATUS)) { broken = true; console.error("[probeModels]", gl.getProgramInfoLog(s.prog), gl.getProgramInfoLog(s.dark)); return false; }
    s.u = Object.fromEntries(NAMES.map((n) => [n, gl.getUniformLocation(s.prog, n)])) as NonNullable<Stage["u"]>;
    s.d = ["uMin", "uSize", "uShade"].map((n) => gl.getUniformLocation(s.dark, n));
    return true;
  }
  function upload(gl: WebGL2RenderingContext, mesh: CraftMesh): Loaded {
    const vao = gl.createVertexArray()!, vbo = gl.createBuffer()!, ibo = gl.createBuffer()!, S = VTM2_VERTEX_BYTES;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    const at = (l: number, n: number, t: number, norm: boolean, o: number): void => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, t, norm, S, o); };
    at(0, 3, gl.UNSIGNED_SHORT, true, 0); at(3, 2, gl.UNSIGNED_BYTE, false, 6); at(1, 3, gl.BYTE, true, 8); at(4, 1, gl.UNSIGNED_BYTE, false, 11); at(2, 4, gl.UNSIGNED_BYTE, true, 12);
    gl.bindVertexArray(null);
    return { vao, vbo, ibo, mesh, used: ++tick };
  }
  async function ask(model: string): Promise<void> {
    if (raw.has(model) || (asked.get(model) ?? 0) > performance.now()) return;
    asked.set(model, Infinity);
    busy++;
    const mine = abort;
    try {
      const file = await deps.load(versioned(`/models/${model}.vtm`), mine.signal), mesh = decodeVtm2(await inflateVtm(file));
      if (disposed || mine !== abort) return;
      bytes += file.byteLength;
      raw.set(model, mesh);
    } catch (err) {
      if (!disposed && mine === abort) { asked.set(model, performance.now() + RETRY_MS); console.warn(`[probeModels] ${model} did not load`, err); }
    } finally {
      busy--;
      if (!disposed) onUpdate();
    }
  }
  function letGo(): void {
    abort.abort(); abort = new AbortController();
    if (st) {
      const { gl } = st;
      if (!st.lost) {
        for (const m of meshes.values()) { gl.deleteVertexArray(m.vao); gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); }
        gl.deleteTexture(st.tex); gl.deleteFramebuffer(st.fb); gl.deleteProgram(st.prog); gl.deleteProgram(st.dark);
      }
      releaseGl(gl);
      st.canvas.width = st.canvas.height = 1;
    }
    st = null;
    meshes.clear(); raw.clear(); asked.clear();
  }

  return {
    draw(v, s) {
      lastNear = performance.now();
      const mesh = raw.get(s.model), W = Math.max(1, Math.round(v.w * v.dpr)), H = Math.max(1, Math.round(v.h * v.dpr));
      if (!mesh) { void ask(s.model); stage(W, H); return null; }
      const a = stage(W, H);
      if (!a || !ready(a) || !a.u) return null;
      const { gl, u, canvas } = a;
      let m = meshes.get(s.model);
      if (!m) {
        m = upload(gl, mesh);
        meshes.set(s.model, m);
        if (meshes.size > KEEP) { const [id, o] = Array.from(meshes).sort((p, q) => p[1].used - q[1].used)[0]; gl.deleteVertexArray(o.vao); gl.deleteBuffer(o.vbo); gl.deleteBuffer(o.ibo); meshes.delete(id); raw.delete(id); asked.delete(id); }
      }
      m.used = ++tick;
      if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
      const { rel, ax, ay, az } = s, mn = mesh.bboxMin, mx = mesh.bboxMax, R = Math.hypot(...mn.map((q, i) => Math.max(Math.abs(q), Math.abs(mx[i]))));
      const c = { x: dot(rel, v.r), y: dot(rel, v.u), z: dot(rel, v.f) }, dist = Math.hypot(c.x, c.y, c.z);
      if (c.z < -R) return null;
      // the box it fills on the screen: only that much is cleared, drawn and laid over the frame
      let x0 = 0, y0 = 0, x1 = v.w, y1 = v.h;
      if (dist > R * 1.6 && c.z > R * 1.05) {
        const px = v.cx + (v.k * c.x) / c.z, py = v.cy - (v.k * c.y) / c.z, half = (v.k * R) / (c.z - R) + 3;
        x0 = Math.max(0, Math.floor(px - half)); x1 = Math.min(v.w, Math.ceil(px + half)); y0 = Math.max(0, Math.floor(py - half)); y1 = Math.min(v.h, Math.ceil(py + half));
        if (x1 <= x0 || y1 <= y0) return null;
      }
      const sx = Math.round(x0 * v.dpr), sy = Math.round(y0 * v.dpr), sw = Math.min(W - sx, Math.round((x1 - x0) * v.dpr)), hh = Math.min(H - sy, Math.round((y1 - y0) * v.dpr));
      if (sw < 1 || hh < 1) return null;
      const own = (q: V3): V3 => ({ x: dot(q, ax), y: dot(q, ay), z: dot(q, az) }), l = unit(own(s.sun)), eye = own(rel), M = shadeMatrix(l, mn, mx);
      const part = ((mesh.bboxMax[0] - mn[0] + mx[1] - mn[1]) / 2 / dist) * v.k * v.dpr >= FULL_PX || dist < R * 4 ? mesh.hi : mesh.lo, size = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]] as const;
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
      gl.bindVertexArray(m.vao);
      // its shadow on itself: drawn once, and again only when it has turned a third of a degree in the light
      const cast = `${s.model}|${Math.round(l.x * 170)}|${Math.round(l.y * 170)}|${Math.round(l.z * 170)}`;
      if (!s.even && a.cast !== cast) {
        a.cast = cast;
        gl.bindFramebuffer(gl.FRAMEBUFFER, a.fb);
        gl.viewport(0, 0, SHADOW, SHADOW); gl.disable(gl.SCISSOR_TEST); gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2);
        gl.useProgram(a.dark);
        gl.uniform3f(a.d[0], mn[0], mn[1], mn[2]); gl.uniform3f(a.d[1], size[0], size[1], size[2]); gl.uniformMatrix4fv(a.d[2], false, M);
        gl.drawElements(gl.TRIANGLES, mesh.hi.count, gl.UNSIGNED_SHORT, mesh.hi.start * 2);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      }
      gl.viewport(0, 0, W, H);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(sx, H - sy - hh, sw, hh);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const near = Math.max(0.02 * R, dist - 1.3 * R), far = dist + 1.3 * R;
      gl.useProgram(a.prog);
      gl.uniform3f(u.uMin, mn[0], mn[1], mn[2]); gl.uniform3f(u.uSize, size[0], size[1], size[2]);
      gl.uniform3f(u.uCam, c.x, c.y, c.z);
      gl.uniformMatrix3fv(u.uAxes, false, [ax, ay, az].flatMap((q) => [dot(q, v.r), dot(q, v.u), dot(q, v.f)]));
      gl.uniform4f(u.uProj, (2 * v.k) / v.w, (2 * v.k) / v.h, (2 * v.cx) / v.w - 1, 1 - (2 * v.cy) / v.h);
      gl.uniform2f(u.uDepth, (far + near) / (far - near), (-2 * far * near) / (far - near));
      gl.uniformMatrix4fv(u.uShade, false, M);
      gl.uniform3f(u.uL, l.x, l.y, l.z); gl.uniform3f(u.uEye, -eye.x, -eye.y, -eye.z);
      const n = s.near, nd = n ? own(n.dir) : { x: 0, y: 0, z: 1 };
      gl.uniform3f(u.uNearD, nd.x, nd.y, nd.z); gl.uniform3f(u.uNearC, n?.color[0] ?? 0, n?.color[1] ?? 0, n?.color[2] ?? 0); gl.uniform4f(u.uNear, n?.sin ?? 0, n?.lit ?? 0, 0, 0);
      gl.uniform1f(u.uSun, s.sunlit); gl.uniform1f(u.uEven, s.even ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, a.tex); gl.uniform1i(u.uMap, 0);
      gl.drawElements(gl.TRIANGLES, part.count, gl.UNSIGNED_SHORT, part.start * 2);
      gl.disable(gl.SCISSOR_TEST);
      gl.bindVertexArray(null);
      return { canvas, sx, sy, sw, sh: hh, x: sx / v.dpr, y: sy / v.dpr, w: sw / v.dpr, h: hh / v.dpr };
    },
    warm(model) { lastNear = performance.now(); void ask(model); },
    rest(nowMs) { if ((st || raw.size) && nowMs - lastNear > REST_MS) letGo(); },
    get loading() { return busy > 0; },
    get bytes() { return bytes; },
    dispose() { disposed = true; letGo(); },
  };
}
