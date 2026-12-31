// worldGlobe: EVERY PLANET AND MOON BUT THE EARTH, THE MOON AND MARS, DRAWN BY THE GRAPHICS CHIP. Each is a ball the light
// is worked out on pixel by pixel (no mesh: its edge is round at any size), flattened as it really is, with its air, its
// rings and the shadows between them. What a body looks like is its own file (world.ts says how).
//
// ONE drawing surface for all of them: a phone allows about eight for the whole page. A picture covers only the part of the
// window the body is in, so four moons beside Jupiter cost four small pictures, not four windows.
//
// Law I: no events and no loop of its own; render() is called from the frame's one rAF. Law II: a small map first, the
// large one faded in over it. Law IV: budgets at the bottom; a body's maps go when it is left, the surface with the last one.
import { versioned } from "../../fileVersions";
import { globeProgram, mountGlobe, textureKit, type GlobeDeps, type GlobeLight, type GlobeProgram, type OnCanvas, type TextureKit } from "../globeKit";
import type { MoonView } from "../moonGlobeMath.ts";
import { KIT_GLSL, SPOT_GLSL, type World } from "./world.ts";
import { ballFrame, ballBox, surfaceRadius, type BallBox } from "./ballMath.ts";

export const WORLD_BASE = "/space/worlds/";
/** the large map is worth its bytes from this many pixels of disc on. */
const LARGE_FROM_PX = 420;
/** and the heights from this many. */
const HIGH_FROM_PX = 120;
/** the clouds are drawn moving from this many pixels of disc on. */
const MOVES_FROM_PX = 90;
const FADE_MS = 280;
const NOISE_PX = 512;

export interface WorldStats { ready: boolean; frameMs: number; bytes: number; large: boolean; plain: boolean; failures: number }
export interface WorldGlobe {
  render(v: MoonView, light: GlobeLight, scale?: number, still?: boolean): boolean;
  readonly ready: boolean;
  /** the part of the window the last picture is in, css px; null = all of it. */
  readonly box: BallBox | null;
  /** its clouds are moving in the last picture: keep drawing, but there is no hurry. */
  readonly alive: boolean;
  heightM(lonDeg: number, latDeg: number): number;
  credits(): { text: string; short?: string }[];
  stats(): WorldStats;
  dispose(): void;
}

const VERT = `#version 300 es
void main(){ gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.); }`;

const HEAD = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D uMapS, uMapL, uNoise, uStrip, uHigh, uPits;
uniform float uHighK;                  // what a full step of the height map is, radii
uniform float uLarge;                  // how far the large map has faded in
uniform vec4 uCen;                     // the body's middle on the picture (px), pixels a radian, close-up camera (1) or far (0)
uniform vec3 uC, uA, uB, uW;           // far: toward the middle, one pixel sideways and up there (radii), and their share of the way in
uniform vec3 uEye, uR, uU, uF;         // close: the eye and its axes
uniform vec3 uSun; uniform vec4 uLit;  // toward the Sun; real light?, map light, sunlight left by another body's shadow, how big it is (px)
uniform float uTime, uDist; uniform vec3 uSquash;   // seconds; eye to middle (radii); 1 over its three half-lengths
uniform vec4 uAir; uniform float uAirBright;
uniform vec2 uRing;
out vec4 frag;
`;

const MAIN = `
const vec3 LUM=vec3(.2126,.7152,.0722);
float tau(float a){ return -log(1.-min(a,.985)); }
vec4 strip(float r,float foot){
  float u=(r-uRing.x)/(uRing.y-uRing.x);
  if(u<=0.||u>=1.) return vec4(0.);
  return textureLod(uStrip,vec2(u,.5),max(0.,log2(foot*2048./(uRing.y-uRing.x))));
}
void main(){
  vec2 d=gl_FragCoord.xy-uCen.xy;
  vec3 ro,rd; float back;              // where along the ray the eye is
  if(uCen.w>.5){ ro=uEye; rd=normalize(uF*uCen.z+uR*d.x+uU*d.y); back=0.; }
  else { float w=uW.x+dot(d,uW.yz); ro=(uA*d.x+uB*d.y)/w; rd=normalize(uC+ro/uDist); back=-uDist; }
  vec3 q=uSquash, o=ro*q, v=rd*q; float vl=length(v); v/=vl;
  float b=dot(o,v); vec3 near=o-v*b; float miss=length(near), h2=1.-miss*miss;
  float tMid=-b/vl, pix=(tMid-back)/uCen.z;                  // one pixel, in radii, at the body
  float cover=sat((1.-miss)/pix+.5);
  if(tMid<back&&dot(o,o)>1.) cover=0.;                       // it is behind the eye
  float t=(-b-sqrt(max(h2,0.)))/vl;
  vec3 L=uSun; bool real=uLit.x>.5;
  vec3 col=vec3(0.); float a=0.;
  if(cover>0.){
    Spot s; vec3 e=o+v*(t*vl);                                // on the unit ball
    s.p=e/q; s.n=normalize(e*q); s.lon=atan(e.y,e.x); s.lat=asin(clamp(e.z,-1.,1.));
    s.mu=max(dot(s.n,-rd),0.); s.foot=max(t-back,1e-5)/uCen.z/max(s.mu,.12);
    s.color=vec3(.5); s.glow=vec3(0.); s.limb=1.;
    vec3 up=s.n;
    surface(s);
    float m0=dot(s.n,L), day=smoothstep(-.02,.06,dot(up,L));
    float lit=pow(max(m0,0.),s.limb)*pow(max(s.mu,.04),s.limb-1.+.12)*day;
    lit=min(lit,1.15)*uLit.z;
    float map=.42+.58*pow(s.mu,.55);
#ifdef RINGS
    if(real&&L.z*s.p.z<0.){                                   // the rings' shadow lies on the half away from the Sun
      vec3 g=s.p-L*(s.p.z/L.z);
      lit*=exp(-tau(strip(length(g.xy),s.foot/max(abs(L.z),.05)+.004).a)/max(abs(L.z),.04));
    }
#ifdef FINE
    lit+=.010*(1.-day)*sat(L.z*s.p.z*8.);                     // and sunlit rings shine a little on the night
#endif
#endif
    float E=real?mix(lit+.0022,map,uLit.y):map;
    col=s.color*E+s.glow*(real?mix(1.,.0,uLit.y):0.);
#ifdef AIR
    // toward the edge the light has crossed more of the air above the clouds
    float veil=pow(1.-s.mu,3.)*.55;
    col=mix(col,uAir.rgb*(real?mix(sat(dot(up,L)*1.6+.12)*uLit.z,.6,uLit.y):.6),veil*min(uAirBright,1.));
#endif
    a=cover; col*=cover;
  }
#ifdef AIR
  if(cover<1.&&tMid>back){
    float gone=(miss-1.)/uAir.w, g=exp(-max(gone,0.))*smoothstep(9.,5.,gone);
    float ahead=sat(dot(rd,L)); ahead*=ahead; ahead*=ahead*ahead;     // and against the Sun the whole rim lights up
    float sun=real?mix((smoothstep(-.18,.35,dot(normalize(near/q),L))+ahead*1.6*smoothstep(3.,.3,gone))*uLit.z,.7,uLit.y):.7;
    vec3 air=uAir.rgb*uAirBright*g*sun; float aa=min(dot(air,LUM)*1.2,1.);
    col+=(1.-a)*air; a+=(1.-a)*aa;
  }
#endif
#ifdef RINGS
  float tr=-ro.z/rd.z;
  if(tr>back){
    vec3 g=ro+rd*tr; float r=length(g.xy), way=tr-back, mv=max(abs(rd.z),1e-4);
    vec2 away=g.xy/max(r,1e-5), along=normalize(rd.xy+vec2(1e-7));
    float foot=way/uCen.z*mix(1.,min(1./mv,60.),abs(dot(away,along)));
    vec4 R=strip(r,foot);
    if(R.a>.002){
#ifdef FINE
      // ringlets finer than the strip holds, then clumps of ice: only as close as they can be seen
      float f=0., amp=1., k=90.;
      for(int i=0;i<4;i++){ float w=smoothstep(.4,.08,foot*k); if(w<=0.) break; f+=w*amp*(noiseAt(vec2(r*k,.13+float(i)*.21),foot*k).r-.5); k*=4.3; amp*=.7; }
      float grain=smoothstep(.0012,.0002,foot);
      if(grain>0.){ float an=atan(g.y,g.x); f+=grain*.7*(noiseAt(vec2(r*260.,an*38.+r*90.),foot*260.).g-.5); }
      R.a=sat(R.a*(1.+f*1.1*(1.-R.a*.6))); R.rgb*=1.+f*.55;
#endif
      float T=tau(R.a), seen=1.-exp(-T/max(mv,.06));
      bool sunny=rd.z*L.z<0.;                                 // looking at the side the Sun shines on
      float lit;
      if(real){
        float m0=max(abs(L.z),.03);
        // straight back from the ice on the lit side; what trickles through on the other, where the thick B ring goes dark
        float refl=mix(1.,1.7*m0/(m0+mv),.35), pass=1.9*exp(-T*1.15)*(1.-exp(-T*2.6))+.035;
        lit=sunny?refl:pass;
        lit*=1.+1.6*pow(sat(dot(rd,L)),10.)*(1.-R.a);         // dust lights up against the Sun
        vec3 Q=g*q, D=normalize(L*q); float bb=dot(Q,D);
        if(bb<0.) lit*=mix(.012,1.,smoothstep(-.006,.010,length(Q-D*bb)-1.));   // the planet's shadow
        lit=mix(lit,.9,uLit.y*.0);
      } else lit=.95;
      vec3 rc=lin(R.rgb)*lit; float ra=seen;
      if(tr<(cover>0.?t:tMid)) { col=rc*ra+col*(1.-ra); a=ra+a*(1.-ra); }
      else { col+=(1.-a)*rc*ra; a+=(1.-a)*ra; }
    }
  }
#endif
  if(a<=0.) discard;
  vec3 c=col/max(a,1e-4);
  c=pow(max(c,0.),vec3(1./2.2));
  c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)/255.;     // smooth colours without steps
  frag=vec4(clamp(c,0.,1.)*a,a);
}`;

const NOISE_FRAG = `#version 300 es
precision highp float; out vec4 frag;
float h(vec2 p,float s){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)+s); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn(vec2 p,float n,float s){ vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.); vec2 j=mod(i+1.,n); i=mod(i,n);
  return mix(mix(h(i,s),h(vec2(j.x,i.y),s),u.x),mix(h(vec2(i.x,j.y),s),h(j,s),u.x),u.y); }
float fbm(vec2 p,float n,float s){ float a=.5,v=0.; for(int i=0;i<6;i++){ v+=a*vn(p*n,n,s+float(i)*.37); n*=2.; a*=.53; } return v; }
void main(){
  vec2 p=gl_FragCoord.xy/${NOISE_PX}.; const float E=1./${NOISE_PX}.;
  float r=fbm(p,4.,.11), g=fbm(p,6.,.67);
  float x=fbm(p+vec2(E,0.),3.,.29)-fbm(p-vec2(E,0.),3.,.29), y=fbm(p+vec2(0.,E),3.,.29)-fbm(p-vec2(0.,E),3.,.29);
  frag=vec4(clamp((r-.5)*1.5+.5,0.,1.),clamp((g-.5)*1.5+.5,0.,1.),clamp(.5+y*14.,0.,1.),clamp(.5-x*14.,0.,1.));
}`;

/** A tile of craters, all sizes: slope in r and g, how fresh the ground is in b, height in a. */
const PITS_FRAG = `#version 300 es
precision highp float; out vec4 frag;
vec3 h3(vec2 p,float s){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)+s); q+=dot(q,q.yzx+33.33); return fract((q.xxy+q.yzz)*q.zyx); }
vec2 field(vec2 p){                                        // height, freshness
  float H=0., B=0., n=3., amp=1.;
  for(int o=0;o<5;o++){
    vec2 c=floor(p*n);
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
      vec2 i=c+vec2(x,y); vec3 r=h3(mod(i,n),float(o)*.713+.2); vec3 r2=h3(mod(i,n)+7.,float(o)*.31+.5);
      if(r2.x>.72) continue;
      float R=mix(.12,.46,r.z*r.z*r.z)/n, d=length(p-(i+.2+.6*r.xy)/n)/R;
      if(d>2.6) continue;
      float worn=mix(.35,1.,r2.y), bowl=d<1.?(d*d-1.)*.62+max(0.,.16-d*d*2.)*step(.6,r2.z):0., rim=.26*exp(-pow((d-1.)/(d<1.?.16:.42),2.));
      H+=worn*R*(bowl+rim)*1.25; B+=worn*(d<1.?-.05:.16*exp(-(d-1.)*2.2))*(r2.y>.8?2.2:.7);
    }
    n*=2.; amp*=.8;
  }
  return vec2(H,B);
}
void main(){
  vec2 p=gl_FragCoord.xy/512.; const float E=1./512.;
  vec2 a=field(p); float x=field(p+vec2(E,0.)).x-a.x, y=field(p+vec2(0.,E)).x-a.x;
  frag=vec4(clamp(.5+vec2(x,y)/E*.25,0.,1.),clamp(.5+a.y,0.,1.),clamp(.5+a.x*4.,0.,1.));
}`;

const UNIFORMS = ["uMapS", "uMapL", "uNoise", "uStrip", "uHigh", "uPits", "uHighK", "uLarge", "uCen", "uC", "uA", "uB", "uW", "uEye", "uR", "uU", "uF", "uSun", "uLit", "uTime", "uDist", "uSquash", "uAir", "uAirBright", "uRing"] as const;
type Uni = Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null>;

/** The program of one body: everything it doesn't have is left out before the compiler sees it. */
export function worldShader(w: World): string {
  return [HEAD, w.map.large ? "#define LARGE" : "", w.air ? "#define AIR" : "", w.rings ? "#define RINGS" : "", w.rings?.fine ? "#define FINE" : "", w.high ? "#define HIGH" : "", SPOT_GLSL, KIT_GLSL, w.glsl, MAIN].join("\n");
}

/** What all of them share: the drawing surface, the noise, the clock. Made with the first body, gone with the last. */
interface Shared { gl: WebGL2RenderingContext; kit: TextureKit; deps: GlobeDeps; noise: WebGLTexture; pits(): WebGLTexture; black: WebGLTexture; /** a tile is drawn, not just asked for. */ made(t: WebGLTexture): boolean; dispose(): void }
export function createShared(deps: GlobeDeps, signal: AbortSignal, onFail: () => void): Shared {
  const { gl } = deps, kit = textureKit(gl, { name: "worldGlobe", now: deps.now, lowPower: !!deps.lowPower, signal, onFail });
  const vao = gl.createVertexArray(), progs: { dispose(): void }[] = [];
  /** a tile the chip draws for itself, once: nothing to fetch. */
  const tile = (name: string, frag: string): WebGLTexture => {
    const t = kit.make(gl.REPEAT, () => gl.texStorage2D(gl.TEXTURE_2D, 10, gl.RGBA8, NOISE_PX, NOISE_PX), false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    let drawn = false;
    const prog = globeProgram(gl, {
      name, vert: VERT, frag, uniforms: [], units: {}, onFail,
      onReady: () => {
        if (drawn) return;
        drawn = true;
        const fb = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
        gl.viewport(0, 0, NOISE_PX, NOISE_PX);
        gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND);
        gl.useProgram(prog.prog);
        gl.bindVertexArray(vao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindVertexArray(null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteFramebuffer(fb);
        gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t); gl.generateMipmap(gl.TEXTURE_2D);
        made.add(t);
        deps.onUpdate();
      },
    });
    progs.push(prog);
    return t;
  };
  const made = new Set<WebGLTexture>(), noise = tile("worldNoise", NOISE_FRAG);
  let pits: WebGLTexture | null = null;
  return {
    gl, kit, deps, noise, black: kit.flat([0, 0, 0, 0]), pits: () => (pits ??= tile("worldPits", PITS_FRAG)), made: (t) => made.has(t),
    dispose() { for (const p of progs) p.dispose(); gl.deleteVertexArray(vao); kit.dispose(); },
  };
}

export function createWorld(w: World, radiusM: number, sh: Shared, onUpdate: () => void, base = WORLD_BASE): WorldGlobe {
  const { gl, kit, deps } = sh, abort = new AbortController();
  let disposed = false, failures = 0, frameMs = 0, alive = false, box: BallBox | null = null, bytes = 0;
  const vao = gl.createVertexArray();
  const prog: GlobeProgram<Uni> = globeProgram(gl, {
    name: `world ${w.id}`, vert: VERT, frag: worldShader(w), uniforms: UNIFORMS, units: { uMapS: 0, uMapL: 1, uNoise: 2, uStrip: 3, uHigh: 4, uPits: 5 },
    onReady: () => { if (!disposed) onUpdate(); }, onFail: () => { failures++; },
  });
  let small: WebGLTexture | null = null, large: WebGLTexture | null = null, strip: WebGLTexture | null = null, high: WebGLTexture | null = null, largeAt = 0, asked = false;
  const get = (file: string, wrap: number, put: (t: WebGLTexture) => void): Promise<void> => kit.attempt(`${w.id} ${file}`, async () => {
    if (disposed) return;
    const m = await deps.loadMap(versioned(base + file), "rgba", abort.signal);
    if (disposed) return;
    const t = await kit.map(m, wrap);
    if (!t) return;
    if (disposed) { kit.drop(t); return; }
    bytes += m.data.length * 1.34;
    put(t);
    onUpdate();
  });
  void get(w.map.small, gl.REPEAT, (t) => { small = t; });
  if (w.rings) void get(w.rings.strip, gl.CLAMP_TO_EDGE, (t) => { strip = t; });
  const wantHigh = (): void => { if (w.high && !askedHigh) { askedHigh = true; void get(w.high.file, gl.REPEAT, (t) => { high = t; }); } };
  let askedHigh = false;
  const pits = w.pits ? sh.pits() : null;
  const ax = w.axes ?? [1, 1, 1 - (w.flat ?? 0)], big = Math.max(...ax), reach = Math.max(big + (w.air ? w.air.h * 9 : 0), w.rings?.outer ?? 0);
  const t0 = deps.now();
  const bind = (unit: number, t: WebGLTexture | null): void => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t ?? sh.black); };

  return {
    // (without its rings Saturn would show, then grow them: it waits for the strip too)
    get ready() { return !disposed && !!small && (!w.rings || !!strip) && sh.made(sh.noise) && (!pits || sh.made(pits)) && prog.get() !== null; },
    get box() { return box; },
    get alive() { return alive; },
    render(v, light, _scale, _still) {
      const u = prog.get();
      alive = false;
      if (disposed || !small || !u) return false;
      const start = deps.now(), f = ballFrame(v), px = (2 * v.k) / Math.max(1, f.dist), W = Math.round(v.w * v.dpr), H = Math.round(v.h * v.dpr);
      box = ballBox(v, f, reach);
      if (px > LARGE_FROM_PX / Math.max(1, v.dpr) && w.map.large && !asked) {
        asked = true;
        void get(w.map.large, gl.REPEAT, (t) => { large = t; largeAt = deps.now(); });
      }
      if (px > HIGH_FROM_PX / Math.max(1, v.dpr)) wantHigh();
      const inPx = box ? { x: Math.floor(box.x * v.dpr), y: Math.floor((v.h - box.y - box.h) * v.dpr), w: Math.ceil(box.w * v.dpr) + 1, h: Math.ceil(box.h * v.dpr) + 1 } : { x: 0, y: 0, w: W, h: H };
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H);
      gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(inPx.x, inPx.y, inPx.w, inPx.h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (box && (box.w <= 0 || box.h <= 0)) { gl.disable(gl.SCISSOR_TEST); return false; }
      gl.useProgram(prog.prog);
      const up = large ? Math.min(1, (start - largeAt) / FADE_MS) : 0;
      bind(0, small); bind(1, large); bind(2, sh.noise); bind(3, strip); bind(4, high); bind(5, pits);
      const K = v.k * v.dpr, three = (l: WebGLUniformLocation | null, a: { x: number; y: number; z: number }, by = 1): void => gl.uniform3f(l, a.x * by, a.y * by, a.z * by);
      gl.uniform1f(u.uLarge, up);
      if (f.near) {
        gl.uniform4f(u.uCen, v.cx * v.dpr, H - v.cy * v.dpr, K, 1);
        three(u.uEye, v.eye); three(u.uR, v.r); three(u.uU, v.u); three(u.uF, v.f);
      } else {
        gl.uniform4f(u.uCen, (v.cx + f.x * v.k) * v.dpr, H - (v.cy - f.y * v.k) * v.dpr, K / f.into, 0);
        three(u.uC, f.c); three(u.uA, f.a, f.dist / K); three(u.uB, f.b, f.dist / K);
        gl.uniform3f(u.uW, 1 / f.into, f.rc / K, f.uc / K);
      }
      three(u.uSun, v.sun);
      gl.uniform4f(u.uLit, light.realistic ? 1 : 0, light.mapLight, light.sunlit, px);
      gl.uniform1f(u.uTime, ((start - t0) / 1000) % 100_000);
      gl.uniform1f(u.uDist, f.dist);
      gl.uniform3f(u.uSquash, 1 / ax[0], 1 / ax[1], 1 / ax[2]);
      gl.uniform1f(u.uHighK, w.high && high ? w.high.m / radiusM : 0);
      if (w.air) { gl.uniform4f(u.uAir, ...w.air.color, w.air.h); gl.uniform1f(u.uAirBright, w.air.bright); }
      if (w.rings) gl.uniform2f(u.uRing, w.rings.inner, w.rings.outer);
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.disable(gl.SCISSOR_TEST);
      alive = !!w.moves && px >= MOVES_FROM_PX;
      frameMs = deps.now() - start;
      return !!large && up < 1;
    },
    heightM: (lonDeg, latDeg) => radiusM * (surfaceRadius(lonDeg, latDeg, ax) - 1),
    credits: () => w.credits.slice(),
    stats: () => ({ ready: !!small, frameMs, bytes, large: !!large, plain: false, failures }),
    dispose() {
      if (disposed) return;
      disposed = true;
      abort.abort();
      prog.dispose();
      gl.deleteVertexArray(vao);
      for (const t of [small, large, strip, high]) kit.drop(t);
      small = large = strip = high = null;
    },
  };
}

// ── the browser side ────────────────────────────────────────────────────────

type Host = { sh: Shared; dispose(): void } & OnCanvas;
let host: Host | null = null;
let guests = 0;
const wake = new Set<() => void>();

/** One body's globe on the surface they share; null where WebGL2 is missing (the frame then keeps its old picture of it). */
export function mountWorld(w: World, radiusM: number, onUpdate: () => void): (WorldGlobe & OnCanvas) | null {
  host ??= mountGlobe("worldGlobe", "worlds", () => wake.forEach((f) => f()), (deps) => {
    const abort = new AbortController(), sh = createShared(deps, abort.signal, () => undefined);
    return { sh, dispose() { abort.abort(); sh.dispose(); } };
  });
  if (!host) return null;
  const h = host, g = createWorld(w, radiusM, h.sh, onUpdate), end = g.dispose;
  guests++;
  wake.add(onUpdate);
  let gone = false;
  return Object.create(g, Object.getOwnPropertyDescriptors({
    canvas: h.canvas,
    resize: h.resize,
    dispose(): void {
      if (gone) return;
      gone = true;
      end();
      wake.delete(onUpdate);
      if (--guests === 0) { h.dispose(); if (host === h) host = null; }
    },
  })) as WorldGlobe & OnCanvas;
}

/** Law IV: a handful of bodies at once, one triangle each; two large maps (4096 x 2048 with its smaller levels, 44 MB) and
 *  a few small ones. */
export const maxFeatures = 16;
export const vramBudget = 140; // MB
