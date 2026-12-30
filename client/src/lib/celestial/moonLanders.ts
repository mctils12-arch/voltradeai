// moonLanders: the landers and rovers themselves, drawn into the GPU Moon's own picture (moonGlobe.ts) with its camera and
// its depth, so a hill hides them and they stand on the drawn ground. Loaded only when the camera comes near one: the
// module, then each model's file (10 to 30 KB, the Apollo lander 270). Lit by the same light as the ground around them.
//
// Law I: no events and no loop; draw() is called from the Moon's render. Law IV: budget below, dispose() frees everything.
import { VT_LIT_GLSL } from "../models/litShader";
import { VTM2_VERTEX_BYTES, decodeVtm2, inflateVtm, type CraftMesh } from "../models/vtm2";
import { versioned } from "../fileVersions";
import { MOON_CRAFT, MOON_SET, placeAxes, type CraftSet, type MoonCraftSpot } from "./moonCraft.ts";
import { MOON_RADIUS_M, type MoonView, type Vec3 } from "./moonGlobeMath.ts";

const VERT = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec2 aKind; layout(location=4) in float aMat;
uniform vec3 uMin, uSize, uCam, uL; uniform mat3 uAxes; uniform vec4 uProj; uniform vec2 uDepth; uniform float uFlat, uUnit;
out vec3 vP, vN; out vec4 vC; flat out int vMat;
void main(){
  vec3 p=aPos*uSize; p.xy+=uMin.xy;
  if(uFlat>0.) { p-=uL*(p.z/max(uL.z,.12)); p.z=0.; }
  vP=p; vN=aNor; vC=aCol; vMat=int(aMat+.5);
  vec3 c=uCam+uAxes*(p*uUnit);
  bool decal=mod(aKind.y,2.)>.5;
  c*=uFlat>0.?.997:decal?.9994:1.;                      // toward the eye: same pixel, in front of the skin it lies on
  gl_Position=vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z);
}`;

const FRAG = `#version 300 es
precision highp float; precision highp int;
in vec3 vP, vN; in vec4 vC; flat in int vMat;
uniform vec3 uL, uEye, uSkyC, uGroundC; uniform vec4 uDust; uniform vec3 uShade; uniform float uFlat, uSun;
out vec4 frag;
${VT_LIT_GLSL}
// what a craft mirrors: the ground it stands on and the sky over it
vec3 mlEnv(vec3 r){ return mix(uGroundC*max(.12,uSun), uSkyC, smoothstep(-.12,.10,r.z)); }
void main(){
  if(uFlat>0.){ frag=vec4(uShade,1.); return; }
  vec3 base=pow(vC.rgb,vec3(2.2)), N=normalize(vN), V=normalize(uEye-vP); float ao=vC.a;
  if(dot(N,V)<0.) N=-N;
  float rough=.42, metal=0., f0=.04;
  if(vMat==1){ rough=.34; metal=.85; } else if(vMat==2){ rough=.08; f0=.10; } else if(vMat==3||vMat==15){ rough=.16; f0=.09; }
  else if(vMat==4){ N=normalize(N+.75*vtCrinkle(vP*7.)+.45*vtCrinkle(vP*19.)); rough=.28; metal=.80; } else if(vMat==6){ rough=.9; f0=.02; }
  if(vMat==15){                                           // solar cells: their lines, 4 by 7 cm, while a pixel is finer than that
    vec2 q=vP.xy/vec2(.04,.07), w=fwidth(q), l=abs(fract(q-.5)-.5)/max(w,1e-4);
    base=mix(base,base*2.6+.02,(1.-smoothstep(.0,1.4,min(l.x,l.y)))*.6*(1.-smoothstep(.12,.5,max(w.x,w.y))));
  }
  if(uDust.a>0.){ float d=uDust.a*smoothstep(.35,.95,N.z)*(.75+.5*vtCrinkle(vP*3.).x); base=mix(base,uDust.rgb,clamp(d,0.,1.)); rough=mix(rough,.9,clamp(d,0.,1.)); metal*=1.-clamp(d,0.,1.); }   // what has settled on it
  float nl=max(dot(N,uL),0.), nv=max(dot(N,V),.02);
  vec3 H=normalize(uL+V); float nh=max(dot(N,H),0.), vh=max(dot(V,H),0.);
  float a2=pow(rough,4.)+1e-4, d=nh*nh*(a2-1.)+1., k=(rough+1.)*(rough+1.)*.125;
  float spec=a2/(3.14159*d*d)/(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k));
  vec3 F0=mix(vec3(f0),base,metal), F=F0+(1.-F0)*pow(1.-vh,5.), diff=base*(1.-metal);
  vec3 col=(diff*.955+min(spec,6.)*F)*nl*2.1*uSun*mix(.35,1.,ao);
  col+=diff*(mlEnv(N)*.9+.09)*ao+mlEnv(reflect(-V,N))*F0*(1.-rough*.55)*(.2+.8*ao);
  col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);
  frag=vec4(pow(clamp(col,0.,1.),vec3(.4545)),1.);
}`;

/** Where they stand and in what light: the ground and the sky a craft mirrors, the colour of its shadow, and the dust on it. */
export interface LanderLook { set: CraftSet; ground: readonly number[]; sky: readonly number[]; shade: readonly number[]; dust: readonly number[] }
const MOON_LOOK: LanderLook = { set: MOON_SET, ground: [0.3, 0.295, 0.285], sky: [0.012, 0.013, 0.016], shade: [0.055, 0.056, 0.06], dust: [0, 0, 0, 0] };

/** a craft smaller than this on the screen, device px, is left to its symbol. */
export const DRAW_PX = 3;
/** from this size up the full shape is drawn. */
export const FULL_PX = 70;
const LOAD_PX = 1.2, KEEP = 6, RETRY_MS = 60_000;

interface Loaded { vao: WebGLVertexArrayObject; vbo: WebGLBuffer; ibo: WebGLBuffer; mesh: CraftMesh; used: number }
export interface LanderFrame {
  v: MoonView; near: number; far: number;
  /** light: toward the Sun in the Moon's axes; `map` 0..1 = the even map light instead (from the west, 40 degrees up). */
  map: number; realistic: boolean; sunlit: number;
  heightM: (lon: number, lat: number) => number;
}
export interface MoonLanders {
  /** the biggest craft in this view, device px (0 = none near), worked out before anything is drawn. */
  reach(f: LanderFrame): number;
  draw(f: LanderFrame): void;
  /** the craft of the last reach() and the plane each stands on: height at its middle, metres, and its slopes east and north. */
  feet(): { c: MoonCraftSpot; h: number; ge: number; gn: number }[];
  /** height on the screen of the craft a site is known by, CSS px, when its model stands in the last picture; else 0. */
  standing(c: MoonCraftSpot): number;
  /** ask for a model before the camera is near. */
  warm(model: string): void;
  readonly loading: boolean;
  dispose(): void;
}

const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const lin = (a: Vec3, s: number, b: Vec3, t: number, c: Vec3, u: number): Vec3 => ({ x: a.x * s + b.x * t + c.x * u, y: a.y * s + b.y * t + c.y * u, z: a.z * s + b.z * t + c.z * u });
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(a.x, a.y, a.z) || 1; return { x: a.x / l, y: a.y / l, z: a.z / l }; };

/** Pure: a craft's place against the eye (radii) and its axes, stood on the slope under it. */
export function standOn(c: MoonCraftSpot, eye: Vec3, heightM: (lon: number, lat: number) => number, radiusM = MOON_RADIUS_M): { rel: Vec3; right: Vec3; fwd: Vec3; up: Vec3; distM: number; h: number; ge: number; gn: number } {
  const { e, n, up } = placeAxes(c.lon, c.lat), h = heightM(c.lon, c.lat), step = 8, d = (step / radiusM) * (180 / Math.PI), dl = d / Math.max(0.02, Math.cos((c.lat * Math.PI) / 180));
  const ge = (heightM(c.lon + dl, c.lat) - heightM(c.lon - dl, c.lat)) / (2 * step), gn = (heightM(c.lon, c.lat + d) - heightM(c.lon, c.lat - d)) / (2 * step);
  const nrm = unit(lin(up, 1, e, -ge, n, -gn)), a = (c.face * Math.PI) / 180;
  const f0 = lin(n, Math.cos(a), e, Math.sin(a), up, 0), fwd = unit(lin(f0, 1, nrm, -dot(f0, nrm), up, 0));
  const right = { x: fwd.y * nrm.z - fwd.z * nrm.y, y: fwd.z * nrm.x - fwd.x * nrm.z, z: fwd.x * nrm.y - fwd.y * nrm.x };
  const r = 1 + h / radiusM, rel = { x: up.x * r - eye.x, y: up.y * r - eye.y, z: up.z * r - eye.z };
  return { rel, right, fwd, up: nrm, distM: Math.hypot(rel.x, rel.y, rel.z) * radiusM, h, ge, gn };
}

export function createMoonLanders(gl: WebGL2RenderingContext, onUpdate: () => void, load?: (url: string, signal: AbortSignal) => Promise<ArrayBuffer>, look: LanderLook = MOON_LOOK): MoonLanders {
  const { spots, sizes, radiusM } = look.set;
  const get = load ?? (async (url, signal) => { const r = await fetch(url, { signal }); if (!r.ok) throw new Error(`${r.status}`); return r.arrayBuffer(); });
  const abort = new AbortController();
  const sh = (t: number, s: string): WebGLShader => { const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o); return o; };
  const prog = gl.createProgram()!, vs = sh(gl.VERTEX_SHADER, VERT), fs = sh(gl.FRAGMENT_SHADER, FRAG);
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  const names = ["uMin", "uSize", "uCam", "uL", "uAxes", "uProj", "uDepth", "uFlat", "uUnit", "uEye", "uSun", "uSkyC", "uGroundC", "uDust", "uShade"] as const;
  let u: Record<(typeof names)[number], WebGLUniformLocation | null> | null = null, broken = false, disposed = false;
  const ready = (): boolean => {
    if (u || broken) return !!u;
    if (parallel && !gl.getProgramParameter(prog, parallel.COMPLETION_STATUS_KHR)) return false;
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { broken = true; console.error("[moonLanders]", gl.getProgramInfoLog(prog), gl.getShaderInfoLog(vs), gl.getShaderInfoLog(fs)); return false; }
    gl.deleteShader(vs); gl.deleteShader(fs);
    u = Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(prog, n)])) as NonNullable<typeof u>;
    return true;
  };
  const meshes = new Map<string, Loaded>(), asked = new Map<string, number>();
  let busy = 0, tick = 0, stood = new Map<MoonCraftSpot, number>();
  let seen: { c: MoonCraftSpot; at: ReturnType<typeof standOn>; px: number }[] = [];

  function release(m: Loaded): void { gl.deleteVertexArray(m.vao); gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); }
  async function ask(model: string): Promise<void> {
    if ((asked.get(model) ?? 0) > performance.now()) return;
    asked.set(model, Infinity);
    busy++;
    try {
      const mesh = decodeVtm2(await inflateVtm(await get(versioned(`/models/${model}.vtm`), abort.signal)));
      if (disposed) return;
      const vao = gl.createVertexArray()!, vbo = gl.createBuffer()!, ibo = gl.createBuffer()!, S = VTM2_VERTEX_BYTES;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
      const at = (l: number, n: number, t: number, norm: boolean, o: number): void => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, t, norm, S, o); };
      at(0, 3, gl.UNSIGNED_SHORT, true, 0); at(3, 2, gl.UNSIGNED_BYTE, false, 6); at(1, 3, gl.BYTE, true, 8); at(4, 1, gl.UNSIGNED_BYTE, false, 11); at(2, 4, gl.UNSIGNED_BYTE, true, 12);
      gl.bindVertexArray(null);
      meshes.set(model, { vao, vbo, ibo, mesh, used: ++tick });
      if (meshes.size > KEEP) { const old = Array.from(meshes).sort((a, b) => a[1].used - b[1].used)[0]; release(old[1]); meshes.delete(old[0]); asked.delete(old[0]); }
    } catch (err) {
      if (!disposed) { asked.set(model, performance.now() + RETRY_MS); console.warn(`[moonLanders] ${model} did not load`, err); }
    } finally {
      busy--;
      if (!disposed) onUpdate();
    }
  }

  return {
    reach(f): number {
      seen = [];
      const { v } = f, far = 25_000 / radiusM;
      let big = 0;
      for (const c of spots) {
        const up = placeAxes(c.lon, c.lat).up;                       // a quick look first: most are on another part of the Moon
        if (Math.hypot(up.x - v.eye.x, up.y - v.eye.y, up.z - v.eye.z) > far) continue;
        const at = standOn(c, v.eye, f.heightM, radiusM), px = (sizes[c.model][0] / Math.max(1, at.distM)) * v.k * v.dpr;
        if (px < LOAD_PX || dot(at.rel, v.f) * radiusM < -sizes[c.model][0]) continue;
        seen.push({ c, at, px });
        big = Math.max(big, px);
      }
      return big;
    },
    draw(f): void {
      stood = new Map();
      if (!ready() || !u) { if (seen.length && !broken) setTimeout(onUpdate, 40); return; }
      const { v } = f, W = v.w, H = v.h;
      const parts: { m: Loaded; s: (typeof seen)[number]; range: { start: number; count: number } }[] = [];
      for (const s of seen) {
        const m = meshes.get(s.c.model);
        if (!m) { void ask(s.c.model); continue; }
        m.used = ++tick;
        if (s.px >= DRAW_PX) parts.push({ m, s, range: s.px >= FULL_PX ? m.mesh.hi : m.mesh.lo });
      }
      if (!parts.length) return;
      gl.useProgram(prog);
      gl.uniform4f(u.uProj, (2 * v.k) / W, (2 * v.k) / H, (2 * v.cx) / W - 1, 1 - (2 * v.cy) / H);
      gl.uniform2f(u.uDepth, (f.far + f.near) / (f.far - f.near), (-2 * f.far * f.near) / (f.far - f.near));
      gl.uniform1f(u.uUnit, 1 / radiusM);
      gl.uniform3f(u.uGroundC, look.ground[0], look.ground[1], look.ground[2]); gl.uniform3f(u.uSkyC, look.sky[0], look.sky[1], look.sky[2]);
      gl.uniform3f(u.uShade, look.shade[0], look.shade[1], look.shade[2]); gl.uniform4f(u.uDust, look.dust[0], look.dust[1], look.dust[2], look.dust[3]);
      for (const p of parts) {
        const { rel, right, fwd, up } = p.s.at, mn = p.m.mesh.bboxMin, mx = p.m.mesh.bboxMax;
        const { e, n, up: zen } = placeAxes(p.s.c.lon, p.s.c.lat), west = lin(e, -0.77, zen, 0.64, n, 0);
        const map = f.realistic ? f.map : 1, L = unit(lin(west, map, v.sun, 1 - map, n, 0));
        const l = { x: dot(L, right), y: dot(L, fwd), z: dot(L, up) }, day = map + (1 - map) * f.sunlit * Math.max(0, Math.min(1, dot(v.sun, zen) * 12 + 0.3));
        const eye = [dot(rel, right), dot(rel, fwd), dot(rel, up)].map((q) => -q * radiusM);
        gl.uniform3f(u.uMin, mn[0], mn[1], mn[2]);
        gl.uniform3f(u.uSize, mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
        gl.uniform3f(u.uCam, dot(rel, v.r), dot(rel, v.u), dot(rel, v.f));
        gl.uniformMatrix3fv(u.uAxes, false, [right, fwd, up].flatMap((a) => [dot(a, v.r), dot(a, v.u), dot(a, v.f)]));
        gl.uniform3f(u.uL, l.x, l.y, l.z);
        gl.uniform3f(u.uEye, eye[0], eye[1], eye[2]);
        gl.uniform1f(u.uSun, day);
        gl.bindVertexArray(p.m.vao);
        const at = p.range.start * 2;
        if (l.z > 0.05 && day > 0.2) {                              // its shadow: laid flat, the darker of it and the ground, so parts never add up
          gl.enable(gl.BLEND); gl.blendEquation(gl.MIN); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false);
          gl.uniform1f(u.uFlat, 1);
          gl.drawElements(gl.TRIANGLES, p.range.count, gl.UNSIGNED_SHORT, at);
          gl.depthMask(true); gl.blendEquation(gl.FUNC_ADD); gl.disable(gl.BLEND);
        }
        gl.uniform1f(u.uFlat, 0);
        gl.drawElements(gl.TRIANGLES, p.range.count, gl.UNSIGNED_SHORT, at);
        if (!stood.has(p.s.c)) {                                  // to the highest corner of its box: seen from above, the far side of a wide one is over its middle
          const y = (px: number, py: number, pz: number): number => { const q = lin(right, px / radiusM, fwd, py / radiusM, up, pz / radiusM), a = { x: rel.x + q.x, y: rel.y + q.y, z: rel.z + q.z }; return (dot(a, v.u) / Math.max(1e-9, dot(a, v.f))) * v.k; };
          const foot = y(0, 0, 0), plain = (p.s.px / v.dpr) * (sizes[p.s.c.model][1] / sizes[p.s.c.model][0]);
          stood.set(p.s.c, Math.max(plain, Math.min(plain * 1.6, Math.max(...[mn[0], mx[0]].flatMap((px) => [mn[1], mx[1]].map((py) => y(px * 0.7, py * 0.7, mx[2]) - foot))))));
        }
      }
      gl.bindVertexArray(null);
    },
    feet: () => seen.map(({ c, at: { h, ge, gn } }) => ({ c, h, ge, gn })),
    standing: (c) => stood.get(c) ?? 0,
    warm(model) { if (!meshes.has(model)) void ask(model); },
    get loading() { return busy > 0; },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      abort.abort();
      meshes.forEach(release);
      meshes.clear();
      gl.deleteProgram(prog);
    },
  };
}

// ── Law IV budget: the six models last used, the Apollo lander's 1.3 MB the largest; two or three are ever in view. ──
export const maxFeatures = MOON_CRAFT.length;
export const vramBudget = 4; // MB
