// moonTrackLines: the walked and driven routes (moonTracks.ts), drawn into the GPU Moon's own picture (moonGlobe.ts) on its
// ground and with its depth. A line keeps its width on the screen; where a hill hides it, it shows through faintly, so a
// route never seems to end behind one. Two calls a frame: the hidden stretches before the landers, the line after them.
//
// Law I: no events and no loop; drawn from the Moon's render. Law IV: budget below, dispose() frees everything.
import { fillIn, moonDistM, trackColor, trackSpan, type MoonTrack } from "./moonTracks.ts";
import { MOON_RADIUS_M, type MoonView, type Vec3 } from "./moonGlobeMath.ts";

const VERT = `#version 300 es
precision highp float;
layout(location=0) in vec3 aA; layout(location=1) in vec3 aB; layout(location=2) in vec2 aC;   // both ends of a stretch, metres; which end, which side
uniform vec3 uCam; uniform mat3 uAxes; uniform vec4 uProj; uniform vec2 uDepth, uView; uniform vec3 uWide;  // half width px, how far it runs on, nearest distance
out float vS;
vec4 clip(vec3 c){ return vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z); }
void main(){
  vec3 a=(uCam+uAxes*(aA/${MOON_RADIUS_M}.))*.996, b=(uCam+uAxes*(aB/${MOON_RADIUS_M}.))*.996;    // toward the eye: same pixel, in front of the ground it lies on
  float n=uWide.z; vS=aC.y*uWide.x;
  if(a.z<n&&b.z<n){ gl_Position=vec4(2.,2.,2.,1.); return; }
  if(a.z<n) a=mix(a,b,(n-a.z)/(b.z-a.z)); else if(b.z<n) b=mix(b,a,(n-b.z)/(a.z-b.z));
  vec4 p=clip(a), q=clip(b); vec2 d=(q.xy/q.w-p.xy/p.w)*uView; float l=length(d); d=l>1e-4?d/l:vec2(1.,0.);
  vec4 c=aC.x<.5?p:q;
  c.xy+=(vec2(-d.y,d.x)*aC.y*uWide.x+d*(aC.x*2.-1.)*uWide.y)/uView*c.w;
  gl_Position=c;
}`;
const FRAG = `#version 300 es
precision highp float;
in float vS; uniform vec4 uColor; uniform vec3 uWide; out vec4 frag;
void main(){ float a=uColor.a*clamp(uWide.x-abs(vS),0.,1.); frag=vec4(uColor.rgb*a,a); }`;

/** a point at least this often along a line, metres. */
const STEP_M = 15;
/** from this many metres a pixel, the line keeps only points FAR_STEP_M apart: stretches shorter than it is wide would make a rough edge. */
const FAR_M_PX = 10, FAR_STEP_M = 110;
/** over the ground, metres: the prints lie on it, and the chip's own rounding must not swallow the line. */
const LIFT_M = 0.25;
/** a whole route smaller than this on the screen is left out, px. */
export const TRACK_MIN_PX = 10;

export interface TrackFrame { v: MoonView; near: number; far: number; heightM: (lon: number, lat: number) => number; /** changes whenever the ground does. */ groundKey: string; selected: string | null }
export interface MoonTrackLines { draw(f: TrackFrame, hidden: boolean): void; dispose(): void }

const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const at = (lon: number, lat: number, h: number): Vec3 => { const a = (lon * Math.PI) / 180, b = (lat * Math.PI) / 180, r = MOON_RADIUS_M + h; return { x: r * Math.cos(b) * Math.cos(a), y: r * Math.cos(b) * Math.sin(a), z: r * Math.sin(b) }; };
const rgb = (hex: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as [number, number, number];

/** Pure: a line with points at least `step` metres apart, its ends kept. */
export function thinOut(l: readonly number[], step: number): number[] {
  const out = [l[0], l[1]], n = l.length;
  for (let i = 2; i < n - 2; i += 2) if (moonDistM(out[out.length - 2], out[out.length - 1], l[i], l[i + 1]) >= step) out.push(l[i], l[i + 1]);
  if (n > 2) out.push(l[n - 2], l[n - 1]);
  return out;
}

/** Pure: a track's stretches as quads against its own middle, metres (6 + 2 numbers a corner). */
export function trackQuads(lines: number[][], mid: Vec3, heightM: (lon: number, lat: number) => number): Float32Array {
  const n = lines.reduce((s, l) => s + Math.max(0, l.length / 2 - 1), 0), out = new Float32Array(n * 32);
  let o = 0;
  for (const l of lines) {
    let p: Vec3 | null = null;
    for (let i = 0; i < l.length; i += 2) {
      const w = at(l[i], l[i + 1], heightM(l[i], l[i + 1]) + LIFT_M), q = { x: w.x - mid.x, y: w.y - mid.y, z: w.z - mid.z };
      if (p) for (const [e, s] of [[0, -1], [0, 1], [1, -1], [1, 1]]) { out.set([p.x, p.y, p.z, q.x, q.y, q.z, e, s], o); o += 8; }
      p = q;
    }
  }
  return out;
}

export function createMoonTrackLines(gl: WebGL2RenderingContext, tracks: readonly MoonTrack[]): MoonTrackLines {
  const sh = (t: number, s: string): WebGLShader => { const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o); return o; };
  const prog = gl.createProgram()!, vs = sh(gl.VERTEX_SHADER, VERT), fs = sh(gl.FRAGMENT_SHADER, FRAG);
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  let ok = !!gl.getProgramParameter(prog, gl.LINK_STATUS), disposed = false;
  if (!ok) console.error("[moonTrackLines]", gl.getProgramInfoLog(prog), gl.getShaderInfoLog(vs), gl.getShaderInfoLog(fs));
  gl.deleteShader(vs); gl.deleteShader(fs);
  const loc = (n: string): WebGLUniformLocation | null => gl.getUniformLocation(prog, n);
  const u = { cam: loc("uCam"), axes: loc("uAxes"), proj: loc("uProj"), depth: loc("uDepth"), view: loc("uView"), wide: loc("uWide"), color: loc("uColor") };
  const strip = (mid: Vec3, lines: number[][]) => {
    const n = lines.reduce((k, l) => k + l.length / 2 - 1, 0);
    const vao = gl.createVertexArray()!, vbo = gl.createBuffer()!, ibo = gl.createBuffer()!, idx = new Uint16Array(n * 6);
    for (let i = 0; i < n; i++) idx.set([0, 1, 2, 2, 1, 3].map((k) => i * 4 + k), i * 6);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    [[0, 3, 0], [1, 3, 12], [2, 2, 24]].forEach(([l, k, o]) => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, k, gl.FLOAT, false, 32, o); });
    gl.bindVertexArray(null);
    return { mid, lines, count: n * 6, vao, vbo, ibo, key: "" };
  };
  const all = !ok ? [] : tracks.map((t) => {
    const s = trackSpan(t), mid = at(s.lon, s.lat, 0), near = t.parts.map((p) => fillIn(p, STEP_M));
    return { t, reach: s.reachM, mid, near: strip(mid, near), far: strip(mid, near.map((l) => thinOut(l, FAR_STEP_M))), rgb: rgb(trackColor(t)) };
  });
  return {
    draw(f, hidden): void {
      if (!ok || disposed) return;
      const { v } = f;
      let bound = false;
      for (const o of all) {
        const rel = { x: o.mid.x / MOON_RADIUS_M - v.eye.x, y: o.mid.y / MOON_RADIUS_M - v.eye.y, z: o.mid.z / MOON_RADIUS_M - v.eye.z }, dist = Math.hypot(rel.x, rel.y, rel.z), reach = o.reach / MOON_RADIUS_M;
        if ((2 * reach * v.k) / Math.max(dist, reach) < TRACK_MIN_PX || dot(o.mid, v.eye) / MOON_RADIUS_M < 1 - reach * 2) continue;     // too small, or round the Moon's edge
        if (hidden && dist > reach + 60_000 / MOON_RADIUS_M) continue;
        if (!bound) {
          bound = true;
          gl.useProgram(prog);
          gl.uniform4f(u.proj, (2 * v.k) / v.w, (2 * v.k) / v.h, (2 * v.cx) / v.w - 1, 1 - (2 * v.cy) / v.h);
          gl.uniform2f(u.depth, (f.far + f.near) / (f.far - f.near), (-2 * f.far * f.near) / (f.far - f.near));
          gl.uniform2f(u.view, (v.w * v.dpr) / 2, (v.h * v.dpr) / 2);
          gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.depthFunc(hidden ? gl.GREATER : gl.LEQUAL);
        }
        const g = (Math.max(0, dist - reach) * MOON_RADIUS_M) / v.k > FAR_M_PX ? o.far : o.near;
        gl.bindVertexArray(g.vao);
        if (g.key !== f.groundKey) {                          // the ground rose, or a finer patch of it came: lie on that
          g.key = f.groundKey;
          gl.bindBuffer(gl.ARRAY_BUFFER, g.vbo);
          gl.bufferData(gl.ARRAY_BUFFER, trackQuads(g.lines, g.mid, f.heightM), gl.STATIC_DRAW);
        }
        gl.uniform3f(u.cam, dot(rel, v.r), dot(rel, v.u), dot(rel, v.f));
        gl.uniformMatrix3fv(u.axes, false, [v.r.x, v.u.x, v.f.x, v.r.y, v.u.y, v.f.y, v.r.z, v.u.z, v.f.z]);
        const picked = o.t.id === f.selected, half = (picked ? 2.6 : 1.6) * v.dpr + 0.5, pass = (w: number, on: number, c: readonly number[], a: number): void => {
          gl.uniform3f(u.wide, w, on, f.near * 1.2); gl.uniform4f(u.color, c[0], c[1], c[2], a);
          gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_SHORT, 0);
        };
        if (hidden) { pass(half, 0, o.rgb, 0.38); continue; }
        pass(half + (picked ? 1.6 : 1.1) * v.dpr, picked ? half * 0.6 : 0, picked ? [1, 1, 1] : [0.02, 0.03, 0.06], picked ? 0.9 : 0.55);
        pass(half, half * 0.5, o.rgb, 1);
      }
      if (!bound) return;
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND); gl.depthMask(true); gl.depthFunc(gl.LESS);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      for (const o of all.flatMap((a) => [a.near, a.far])) { gl.deleteVertexArray(o.vao); gl.deleteBuffer(o.vbo); gl.deleteBuffer(o.ibo); }
      gl.deleteProgram(prog);
    },
  };
}

export const maxFeatures = 16;
export const vramBudget = 2; // MB: about 8,000 stretches at 140 bytes
