// moonGlobe — THE MOON, DRAWN BY THE GRAPHICS CHIP. Real LOLA relief, one tone over every imagery source, the ground
// re-drawn from the live camera on every frame. moonGlobeMath.ts holds the reasons and the pure maths.
//
// The space frame stays a 2D canvas (labels, planets, sky); this module owns one offscreen WebGL2 canvas and the frame
// composites it at the Moon's place in the painter's order, so nothing about occlusion or labels had to change.
//
// Law I: no events and no loop of its own; render() is called from the frame's one rAF. Law II: tiles go through
// render/tileCore (ready-gate, crossfade, epochs, abort, eviction) over a pinned global base, so no region is ever
// blank. Law IV: budgets below, dispose() frees everything. Imagery still streams from NASA's Trek service, as it did
// before this module (Law II.8's own-CDN bake is the standing exception); the URL lives in one place, moonTileUrl().

import {
  FIRST_TILE_LEVEL, HEIGHT, MOON_RADIUS_M, PATCH_SEGS, SPLIT_TEXEL_PX,
  moonTileUrl, sampleHeightM, selectTiles, sourceForTile, type MoonView,
} from "./moonGlobeMath.ts";
import {
  NodeState, TileStreamer, isLowPowerDevice, parentOf, tileKey, uvSubsetIn,
  type DecodeLike, type FetchLike, type TileId, type TileNode, type UVSubset,
} from "../../render/tileCore.ts";

import { surfacePixelRatio } from "../deviceTier";
import {
  RELIEF, inReliefPatch, reliefFromPixels, samplePatchM, tileInRelief, wantedRelief,
  type ReliefData, type ReliefPatch, type ReliefSpec,
} from "./moonRelief";

export const MOON_BASE = "/space/moon/";

export interface MoonLight {
  /** false = the even-lit inspection mode (the panel's lighting switch). */
  realistic: boolean;
  /** 0 = real Sun, 1 = map light (relief lit from the west everywhere, no night side). */
  mapLight: number;
  /** 0..1 direct sunlight left by Earth's shadow. */
  sunlit: number;
}

export interface MoonGlobeStats {
  ready: boolean; relief: boolean; tilesDrawn: number; tilesResident: number; tilesLoading: number;
  finestLevel: number; frameMs: number; failures: number; fineRelief: number;
}

export interface Bitmapish { readonly width: number; readonly height: number; close(): void }

export interface MoonGlobeDeps {
  gl: WebGL2RenderingContext;
  base?: string;
  /** decode an image off the main thread; `crop` = [x, y, w, h]. */
  loadImage: (url: string, signal: AbortSignal, crop?: [number, number, number, number]) => Promise<Bitmapish>;
  /** fetch and prepare one elevation picture, off the page's thread where that is possible. */
  loadRelief: (url: string, spec: ReliefSpec, signal: AbortSignal) => Promise<ReliefData>;
  fetchTile: FetchLike;
  decodeTile: DecodeLike;
  now: () => number;
  lowPower?: boolean;
  /** something became drawable: the frame should paint again. */
  onUpdate: () => void;
}

export interface MoonGlobe {
  /** Draw into the context's canvas; `scale` < 1 draws fewer pixels into its lower-left corner (v.dpr already counts
   *  it). Returns true while a tile is loading or fading. */
  render(v: MoonView, light: MoonLight, scale?: number): boolean;
  readonly ready: boolean;
  heightM(lonDeg: number, latDeg: number): number;
  /** credit line for the sources on screen. */
  credit(): string;
  stats(): MoonGlobeStats;
  dispose(): void;
}

/** A map position in a fine patch's own 0..1. The Moon goes round: a patch that starts at 174 degrees east runs past the
 *  180 degree line, where the map position starts again at 0. */
const FINE_UV = `uniform vec4 uHM;
vec2 fineUv(vec2 q){ vec2 p=q*uHM.xy+uHM.zw; p.x=mod(p.x+8.,uHM.x)-8.; return p; }`;

const VERT = `#version 300 es
precision highp float; precision highp sampler2D;
layout(location=0) in vec3 aPos;            // x,y in -1..1 over the patch; z = 1 on the skirt
uniform vec3 uCam;                          // patch centre minus eye, in view axes (right, up, forward)
uniform mat3 uAxes;                         // patch (east, north, up) to view axes
uniform vec4 uPatch;                        // lon0, lat0, half angle, skirt depth
uniform vec4 uProj;                         // 2k/w, 2k/h, centre offsets
uniform vec2 uDepth; uniform float uRelief, uHLod;
uniform sampler2D uHeight, uHeightG, uWac;  // the elevation of this patch, the global one
${FINE_UV}
uniform float uHLodG, uFine;   // map position to uHeight's own; how far a fine patch has risen (0..1)
uniform vec2 uUnder;                        // the ground under the eye, lon/lat
out vec2 vD; out vec3 vN; out vec3 vPos; out float vDist; out float vExp; out float vLoc;
void main(){
  float dlon=aPos.x*uPatch.z, dlat=aPos.y*uPatch.z, lat=uPatch.y+dlat;
  float sh=sin(dlon*.5), sv=sin(dlat*.5), omc=2.*sh*sh;
  vec3 o=vec3(cos(lat)*sin(dlon), sin(dlat)+cos(lat)*sin(uPatch.y)*omc, -2.*sv*sv-cos(lat)*cos(uPatch.y)*omc);
  vec3 up=vec3(o.xy, o.z+1.);
  vec2 g=vec2((uPatch.x+dlon)*.15915494309+.5, .5-lat*.31830988618);
  float hgt=textureLod(uHeightG,g,uHLodG).r;
  if(uFine>0.) hgt=mix(hgt,textureLod(uHeight,fineUv(g),uHLod).r,uFine);
  hgt=hgt*uRelief - aPos.z*uPatch.w;
  vec3 p=o+up*hgt;
  vec3 c=uCam+uAxes*p;
  gl_Position=vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z);
  vD=vec2(dlon,dlat); vN=up; vPos=p; vDist=length(c);
  // the eye adapts: partly to the ground under it (one value for the frame), mostly to the surroundings of each point,
  // so a dark sea is not a black hole and the bright massifs beside it are not white paper
  float here=textureLod(uWac,vec2(uUnder.x*.15915494309+.5,.5-uUnder.y*.31830988618),7.).r;
  vLoc=max(textureLod(uWac,g,3.5).r,.03);
  vExp=clamp(.08/max(pow(here,.7)*pow(vLoc,1.7),.008),.22,1.7);
}`;

const FRAG = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 vD; in vec3 vN; in vec3 vPos; in float vDist; in float vExp; in float vLoc;
uniform vec4 uPatch; uniform vec3 uSun, uEye, uEarth;   // directions in patch axes
uniform sampler2D uHeight, uSlope, uHeightG, uSlopeG, uWac, uColor, uTone, uA, uB;
${FINE_UV}
uniform float uFine;
uniform vec4 uUvA, uUvB; uniform vec2 uGain, uHas;      // per layer: gain (0 = match), weight
uniform float uRelief, uMap, uReal, uSunlit, uPxRad;
uniform vec2 uNearFar;   // this patch reaches into the near look / the far look (0 or 1)
out vec4 frag;
const float RKM=1737.4;
vec2 guv(float lon,float lat){ return vec2(lon*.15915494309+.5, .5-lat*.31830988618); }
float dec(float v){ float s=(v-.5)*2.; return s*abs(s); }
// elevation at a map position: the fine patch where it reaches, the global grid beyond it
float hAt(vec2 q){
  vec2 p=fineUv(q);
  return uFine>=1. && p.x>0. && p.y>0. && p.x<1. && p.y<1. ? textureLod(uHeight,p,0.).r : textureLod(uHeightG,q,0.).r;
}
void layer(inout float g, sampler2D t, vec4 uvm, float gain, float w){
  vec2 uv=vec2(vD.x,-vD.y)/(2.*uPatch.z)+.5; uv=uvm.xy+uv*uvm.z;
  vec4 s=texture(t,uv);
  float k=gain>0.?gain:clamp(g/max(textureLod(t,uv,5.).r,.06),.3,3.);
  g=mix(g,s.r*k,s.a*w);
}
void main(){
  float lon=uPatch.x+vD.x, lat=uPatch.y+vD.y; vec2 q=guv(lon,lat);
  vec3 N=normalize(vN), axis=vec3(0.,cos(uPatch.y),sin(uPatch.y));
  vec3 E=normalize(cross(axis,N)+vec3(1e-7,0.,0.)), Nn=cross(N,E);
  vec2 sl=vec2(.5);
  if(uFine<1.) sl=texture(uSlopeG,q).rg;
  if(uFine>0.) sl=mix(sl,texture(uSlope,fineUv(q)).rg,uFine);
  float dE=dec(sl.r)*uRelief, dS=dec(sl.g)*uRelief;
  vec3 n=normalize(N-E*dE+Nn*dS);

  // ONE TONE. Near: any imagery source times the tone map. Far: the colour map, which carries the least baked shadow
  // and so takes the real relief lighting best. Both share the same broad brightness by construction.
  // Every branch is on a per-patch uniform: a settled patch reads one image and the tone map, not seven textures.
  float nearW=uNearFar.x>0.?1.-smoothstep(.8,3.2,vDist*uPxRad*RKM):0.;
  vec3 alb=vec3(0.);
  if(uNearFar.x>0.){
    float g=.5; bool whole=uHas.x>=1.&&uGain.x>0.;      // the top image is opaque and carries its own tone
    if(!whole){ g=texture(uWac,q).r; if(uHas.y>0.) layer(g,uB,uUvB,uGain.y,uHas.y); }
    if(uHas.x>0.) layer(g,uA,uUvA,uGain.x,uHas.x);
    // the mosaics are close to linear light: a sunlit massif reads 200 beside ground at 55. Shown as they are, every
    // peak is white paper, so what stands above its surroundings is eased down and keeps its own texture
    g=vLoc*pow(max(g,.004)/vLoc, g>vLoc?.48:.85);
    alb=g*texture(uTone,q).rgb*6.;
  }
  if(uNearFar.y>0.) alb=mix(texture(uColor,q).rgb,alb,nearW);
  alb=pow(clamp(alb,0.,1.3),vec3(2.2));
  alb=mix(vec3(dot(alb,vec3(.2126,.7152,.0722))),alb,.45);   // the colour map is stretched; the eye sees a greyer Moon

  vec3 V=normalize(uEye-vPos);
  // map light: from the west at 40 degrees, the side the WAC mosaic itself was mostly lit from, flat ground = 1
  vec3 Lm=normalize(-E*.77+N*.64);
  float mapL=mix(1.,clamp(dot(n,Lm)/.64,.3,1.5),mix(.5,.22,nearW));   // close up the pictures carry their own sunlight: lighting them twice bleached the peaks
  float light=mapL; vec3 amb=vec3(0.);
  if(uReal>0. && uMap<1.){
    // the Moon's own reflection law (lunar-Lambert): a full Moon is a flat bright disc, not a shaded ball
    float m0=dot(n,uSun), m1=max(dot(n,V),.02), flat0=dot(N,uSun);
    float c0=max(m0,0.);
    float refl=mix(c0, 2.*c0/(c0+m1), .55);
    refl*=smoothstep(-.02,.06,m0);
    // cast shadows from the elevation grid where the Sun is low: march toward it, dropping with the ground's curve
    if(flat0<.42 && flat0>-.12 && uRelief>.5){
      vec3 H=uSun-N*flat0; float hl=length(H); H/=max(hl,1e-4);
      float tanS=flat0/max(hl,1e-4), h0=hAt(q)*RKM+(uFine>=1.?.03:.25), lit=1.;
      vec2 st=vec2(dot(H,E)/max(cos(lat),.05), dot(H,Nn));
      float d=uFine>=1.?.7:3.;       // finer ground throws shorter shadows: start closer
      for(int i=0;i<9;i++){
        float a=d/RKM; float h=hAt(guv(lon+st.x*a,lat+st.y*a))*RKM;
        float ray=h0+d*tanS+d*d/(2.*RKM);
        lit=min(lit,(ray-h)/(d*.014)+.5); d*=1.66;
      }
      refl*=clamp(lit,0.,1.);
    }
    // night side: sunlight reflected by the Earth (near side only); in Earth's shadow, the red ring of its sunsets
    float es=.25+.75*smoothstep(-.1,.5,dot(N,uEarth));
    amb=vec3(.0092,.0102,.0122)*es*(.6+.4*max(dot(n,V),0.))+(1.-uSunlit)*vec3(.075,.017,.006);
    light=mix(refl*uSunlit*1.12, mapL, uMap); amb*=1.-uMap;
  }
  vec3 c=alb*light+amb*(.35+alb);
  c*=mix(1.,vExp,nearW*uMap);
  c=mix(c,.86-.5*exp(-(c-.36)/.5),step(.36,c));      // roll bright ray craters off instead of clipping them
  // the limb is feathered here: 4x multisampling doubled the frame time on a laptop chip to soften this one edge
  float rim=dot(N,V), a=uNearFar.y>0.?clamp(rim/max(fwidth(rim),1e-6)+.15,0.,1.):1.;
  frag=vec4(pow(max(c,0.),vec3(1./2.2))*a,a);
}`;

interface Tex { t: WebGLTexture }

export function createMoonGlobe(deps: MoonGlobeDeps): MoonGlobe {
  const { gl } = deps;
  const base = deps.base ?? MOON_BASE;
  const lowPower = deps.lowPower ?? false;
  const abort = new AbortController();
  let disposed = false;

  const shader = (type: number, src: string): WebGLShader => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  };
  const compiled = (p: WebGLProgram, ...shaders: WebGLShader[]): void => {
    if (gl.getProgramParameter(p, gl.LINK_STATUS)) return;
    throw new Error(`moon program: ${gl.getProgramInfoLog(p)} ${shaders.map((s) => gl.getShaderInfoLog(s)).join(" ")}`);
  };
  const prog = gl.createProgram()!;
  const vs = shader(gl.VERTEX_SHADER, VERT);
  const fs = shader(gl.FRAGMENT_SHADER, FRAG);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  // Asking anything of a program waits for its compiler, and on Windows this shader takes it a quarter of a second: the
  // whole page stood still for it. The browser says when it is done, and until then nothing is asked.
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  const U = (n: string): WebGLUniformLocation | null => gl.getUniformLocation(prog, n);
  const locate = () => ({
    cam: U("uCam"), axes: U("uAxes"), patch: U("uPatch"), proj: U("uProj"), depth: U("uDepth"), relief: U("uRelief"), hlod: U("uHLod"),
    sun: U("uSun"), eye: U("uEye"), earth: U("uEarth"), uvA: U("uUvA"), uvB: U("uUvB"), gain: U("uGain"), has: U("uHas"),
    map: U("uMap"), real: U("uReal"), sunlit: U("uSunlit"), pxRad: U("uPxRad"), under: U("uUnder"), nearFar: U("uNearFar"),
    hm: U("uHM"), hlodG: U("uHLodG"), fine: U("uFine"),
  });
  let u: ReturnType<typeof locate> | null = null;
  let broken = false;
  /** the program's uniforms once the compiler is done; null until then. */
  function program(): ReturnType<typeof locate> | null {
    if (u || broken) return u;
    if (parallel && !gl.getProgramParameter(prog, parallel.COMPLETION_STATUS_KHR)) return null;
    try {
      compiled(prog, vs, fs);
    } catch (err) {
      broken = true;
      failures++;
      console.error("[moonGlobe]", err);
      return null;
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    gl.useProgram(prog);
    // unit 7 is the one uploads bind to
    const units: Record<string, number> = { uHeight: 0, uSlope: 1, uWac: 2, uColor: 3, uTone: 4, uA: 5, uB: 6, uHeightG: 8, uSlopeG: 9 };
    for (const n of Object.keys(units)) gl.uniform1i(U(n), units[n]);
    return (u = locate());
  }
  function awaitProgram(): void {
    if (disposed || broken) return;
    if (program()) { deps.onUpdate(); return; }
    setTimeout(awaitProgram, 30);
  }

  // the patch grid: (SEGS+1)^2 ground vertices, then a skirt ring that hides the seam between two levels of detail
  const N = PATCH_SEGS + 1;
  const verts: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) verts.push((i / PATCH_SEGS) * 2 - 1, 1 - (j / PATCH_SEGS) * 2, 0);
  for (let j = 0; j < PATCH_SEGS; j++) for (let i = 0; i < PATCH_SEGS; i++) {
    const a = j * N + i;
    idx.push(a, a + N, a + 1, a + 1, a + N, a + N + 1);
  }
  const rim: number[] = [];
  for (let i = 0; i < PATCH_SEGS; i++) rim.push(i);
  for (let j = 0; j < PATCH_SEGS; j++) rim.push(j * N + PATCH_SEGS);
  for (let i = PATCH_SEGS; i > 0; i--) rim.push(PATCH_SEGS * N + i);
  for (let j = PATCH_SEGS; j > 0; j--) rim.push(j * N);
  const s0 = verts.length / 3;
  for (const r of rim) verts.push(verts[r * 3], verts[r * 3 + 1], 1);
  for (let i = 0; i < rim.length; i++) {
    const a = rim[i], b = rim[(i + 1) % rim.length], sa = s0 + i, sb = s0 + ((i + 1) % rim.length);
    idx.push(a, b, sa, b, sb, sa);
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
  const anisoMax = aniso ? Math.min(lowPower ? 2 : 4, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number) : 0;
  const textures = new Set<WebGLTexture>();
  function makeTex(wrapS: number, upload: () => void, mips = true): WebGLTexture {
    const t = gl.createTexture()!;
    textures.add(t);
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    upload();
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (mips) finishMips(t);
    return t;
  }
  function finishMips(t: WebGLTexture): void {
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
    if (aniso && anisoMax > 1) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, anisoMax);
  }
  const flat = (v: number[]): WebGLTexture =>
    makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(v)), false);
  // stand-ins until the real maps land: level ground, flat slope, mid grey
  const none = flat([128, 128, 128, 255]);
  const tex: Record<"height" | "slope" | "wac" | "color" | "tone", WebGLTexture> = {
    height: makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, 1, 1, 0, gl.RED, gl.FLOAT, new Float32Array([0])), false),
    slope: none, wac: none, color: none, tone: none,
  };
  let grid: Int16Array | null = null;
  let colorReady = false;
  let reliefAt = 0;      // when both relief maps were in place (the ground then rises over RELIEF_MS)
  const RELIEF_MS = 500;
  let failures = 0;

  type Img = TexImageSource;
  const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0));
  /** A 4096-wide map in one texImage2D held the page for up to 220 ms (measured): send it in bands, one per task. */
  async function uploadBands(img: Bitmapish, internal: number, format: number, wrapS: number, mips: boolean): Promise<WebGLTexture> {
    const { width: W, height: H } = img;
    const t = makeTex(wrapS, () => gl.texStorage2D(gl.TEXTURE_2D, mips ? Math.floor(Math.log2(Math.max(W, H))) + 1 : 1, internal, W, H), false);
    const rows = 256;
    for (let y = 0; y < H && !disposed; y += rows) {
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, y);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y, W, Math.min(rows, H - y), format, gl.UNSIGNED_BYTE, img as unknown as Img);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
      await tick();
    }
    img.close();
    if (!disposed && mips) finishMips(t);
    return t;
  }
  const upload = async (key: keyof typeof tex, img: Bitmapish, rgb: boolean): Promise<void> => {
    const t = await uploadBands(img, rgb ? gl.RGBA8 : gl.R8, rgb ? gl.RGBA : gl.RED, gl.REPEAT, true);
    if (!disposed) tex[key] = t;
  };
  const load = async (file: string, use: (img: Bitmapish) => void | Promise<void>, crop?: [number, number, number, number]): Promise<void> => {
    for (let attempt = 0; ; attempt++) {
      try {
        const img = await deps.loadImage(base + file, abort.signal, crop);
        if (disposed) { img.close(); return; }
        await use(img);
        deps.onUpdate();
        return;
      } catch (err) {
        if (disposed || abort.signal.aborted) return;
        if (attempt >= 2) {
          failures++;
          console.error(`[moonGlobe] ${file} did not load`, err);
          return;
        }
        await new Promise((r) => setTimeout(r, 500 * (attempt + 1)));
      }
    }
  };
  /** The file holds the east slopes above the south slopes (one grey picture compresses best); the shader wants both in
   *  one read, so the GPU folds the halves into the two channels of a 4096 x 2048 texture. */
  async function packSlope(img: Bitmapish): Promise<void> {
    const W = img.width, H = img.height >> 1;
    const src = await uploadBands(img, gl.R8, gl.RED, gl.CLAMP_TO_EDGE, false);
    if (disposed) return;
    const fold = gl.createProgram()!;
    const v = shader(gl.VERTEX_SHADER, "#version 300 es\nvoid main(){ gl_Position=vec4(float(gl_VertexID&1)*4.-1.,float(gl_VertexID>>1)*4.-1.,0.,1.); }");
    const f = shader(gl.FRAGMENT_SHADER, "#version 300 es\nprecision highp float; precision highp sampler2D; uniform sampler2D uSrc; uniform int uH; out vec4 c;\n"
      + "void main(){ ivec2 p=ivec2(gl_FragCoord.xy); c=vec4(texelFetch(uSrc,p,0).r,texelFetch(uSrc,p+ivec2(0,uH),0).r,0.,1.); }");
    gl.attachShader(fold, v);
    gl.attachShader(fold, f);
    gl.linkProgram(fold);
    while (parallel && !disposed && !gl.getProgramParameter(fold, parallel.COMPLETION_STATUS_KHR)) await new Promise((r) => setTimeout(r, 15));
    if (disposed) return;
    compiled(fold, v, f);
    gl.deleteShader(v);
    gl.deleteShader(f);
    const fb = gl.createFramebuffer();
    tex.slope = makeTex(gl.REPEAT, () => {
      const out = gl.getParameter(gl.TEXTURE_BINDING_2D) as WebGLTexture;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, W, H, 0, gl.RG, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, out, 0);
      gl.viewport(0, 0, W, H);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(fold);
      gl.uniform1i(gl.getUniformLocation(fold, "uSrc"), 0);
      gl.uniform1i(gl.getUniformLocation(fold, "uH"), H);
      bind(0, src);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.activeTexture(gl.TEXTURE7);
    });
    gl.deleteFramebuffer(fb);
    gl.deleteProgram(fold);
    gl.deleteTexture(src);
    textures.delete(src);
  }
  async function uploadHeight(r: ReliefData, wrapS: number): Promise<WebGLTexture | null> {
    const { levels } = r;
    const t = makeTex(wrapS, () => gl.texStorage2D(gl.TEXTURE_2D, levels.length, gl.R16F, levels[0].w, levels[0].h), false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    for (let i = 0; i < levels.length; i++) {
      const l = levels[i];
      for (let y = 0; y < l.h; y += 256) {
        const n = Math.min(256, l.h - y);
        gl.activeTexture(gl.TEXTURE7);
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texSubImage2D(gl.TEXTURE_2D, i, 0, y, l.w, n, gl.RED, gl.HALF_FLOAT, l.d.subarray(y * l.w, (y + n) * l.w));
        if (l.w >= 512) await tick();
        if (disposed) return null;
      }
    }
    return t;
  }
  async function loadGlobalHeight(): Promise<void> {
    const { W, H, STEP_M, BASE_M } = HEIGHT;
    for (let attempt = 0; ; attempt++) {
      try {
        const r = await deps.loadRelief(`${base}height_2k.webp`, { w: W, h: H, stepM: STEP_M, baseM: BASE_M, radiusM: MOON_RADIUS_M }, abort.signal);
        if (disposed) return;
        const t = await uploadHeight(r, gl.REPEAT);
        if (!t) return;
        grid = r.grid;
        tex.height = t;
        return;
      } catch (err) {
        if (disposed || abort.signal.aborted) return;
        if (attempt >= 2) { failures++; console.error("[moonGlobe] the elevation map did not load", err); return; }
        await new Promise((r) => setTimeout(r, 500 * (attempt + 1)));
      }
    }
  }

  // ── fine relief around the places people fly to ───────────────────────────
  interface Fine { p: ReliefPatch; grid: Int16Array | null; height: WebGLTexture | null; slope: WebGLTexture | null; at: number; used: number; retryAt: number }
  const fine = new Map<string, Fine>();
  const FINE_MAX = lowPower ? 2 : 4;
  let fineLoading = false;
  const drop = (t: WebGLTexture | null): void => { if (t) { gl.deleteTexture(t); textures.delete(t); } };
  async function loadFine(f: Fine): Promise<void> {
    fineLoading = true;
    try {
      const { PX, STEP_M, BASE_M, SPAN_DEG } = RELIEF;
      const r = await deps.loadRelief(`${base}relief/${f.p.id}.webp`,
        { w: PX, h: PX, stepM: STEP_M, baseM: BASE_M, radiusM: MOON_RADIUS_M, slopeFrom: { latTop: f.p.latMax, spanDeg: SPAN_DEG } }, abort.signal);
      if (disposed || !r.slope) return;
      const height = await uploadHeight(r, gl.CLAMP_TO_EDGE);
      if (!height) return;
      const slope = makeTex(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, PX, PX, 0, gl.RG, gl.UNSIGNED_BYTE, r.slope));
      Object.assign(f, { height, slope, grid: r.grid, at: deps.now() });
    } catch (err) {
      if (!disposed) { f.retryAt = deps.now() + 60_000; console.warn(`[moonGlobe] fine relief ${f.p.id} did not load`, err); }
    } finally {
      fineLoading = false;
      if (!disposed) deps.onUpdate();
    }
  }
  /** Ask for the patches this view can use, one at a time, nearest first; let go of the ones least recently used. */
  function updateFine(v: MoonView, t0: number): Fine[] {
    if (!reliefAt) return [];
    const l = Math.hypot(v.eye.x, v.eye.y, v.eye.z) || 1;
    const lon = (Math.atan2(v.eye.y, v.eye.x) * 180) / Math.PI, lat = (Math.asin(v.eye.z / l) * 180) / Math.PI;
    const wanted = wantedRelief(lon, lat, ((l - 1) * MOON_RADIUS_M) / 1000, FINE_MAX);
    const out: Fine[] = [];
    for (const p of wanted) {
      let f = fine.get(p.id);
      if (!f) fine.set(p.id, (f = { p, grid: null, height: null, slope: null, at: 0, used: t0, retryAt: 0 }));
      f.used = t0;
      if (f.height) out.push(f);
      else if (!fineLoading && t0 >= f.retryAt) void loadFine(f);
    }
    if (fine.size > FINE_MAX + 2) {
      const old = Array.from(fine.values()).filter((f) => f.used !== t0 && (f.height || f.retryAt)).sort((a, b) => a.used - b.used)[0];
      if (old) { drop(old.height); drop(old.slope); fine.delete(old.p.id); }
    }
    return out;
  }
  const risen = (f: Fine, t: number): number => Math.min(1, (t - f.at) / RELIEF_MS);
  /** ground height, metres, from the finest elevation in place. */
  function heightAt(lon: number, lat: number, t: number): number {
    if (!reliefAt) return 0;
    let m = sampleHeightM(grid, lon, lat);
    for (const f of Array.from(fine.values())) {
      if (!f.grid) continue;
      const at = inReliefPatch(f.p, lon, lat);
      if (!at) continue;
      const w = risen(f, t);
      m = m * (1 - w) + samplePatchM(f.grid, at.x, at.y) * w;
      break;
    }
    return m * Math.min(1, (t - reliefAt) / RELIEF_MS);
  }

  awaitProgram();
  void Promise.all([
    load("tone_1k.webp", (i) => upload("tone", i, true)),
    load("wac_4k.webp", (i) => upload("wac", i, false)),
    load("color_4k.webp", (i) => upload("color", i, true)),
  ]).then(() => {
    if (disposed || failures) return;
    colorReady = true;
    deps.onUpdate();
    void Promise.all([
      load("slope_4k.webp", packSlope),
      loadGlobalHeight(),
    ]).then(() => {
      if (disposed || failures) return;
      reliefAt = deps.now();
      deps.onUpdate();
    });
  });

  // ── imagery tiles ─────────────────────────────────────────────────────────
  const dead = new Map<string, number>();   // tiles the source refused: asked again after a minute, never every frame
  const streamer = new TileStreamer({
    source: { id: "moon", url: moonTileUrl, maxLevel: 15, bodyRadius: MOON_RADIUS_M, bytesPerTile: () => Math.round(256 * 256 * 2 * 1.34) },
    sink: {
      upload: (_node, bmp): Tex => ({
        t: makeTex(gl.CLAMP_TO_EDGE, () =>
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE_ALPHA, gl.LUMINANCE_ALPHA, gl.UNSIGNED_BYTE, bmp as unknown as Img)),
      }),
      release: (node) => {
        const p = node.payload as Tex | null;
        if (p) { gl.deleteTexture(p.t); textures.delete(p.t); }
      },
    },
    fetchImpl: deps.fetchTile,
    decodeImpl: async (blob, signal) => {
      const img = await deps.decodeTile(blob, signal);
      setTimeout(deps.onUpdate, 0);    // decoded: paint a frame so it uploads
      return img;
    },
    now: deps.now,
    lowPower,
    onFailure: (id) => { failures++; dead.set(tileKey(id), deps.now() + 60_000); },
  });

  let drawn = 0;
  let finest = 0;
  let frameMs = 0;
  const onScreen = new Set<string>();

  function bind(unit: number, t: WebGLTexture): void {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
  }

  function render(v: MoonView, light: MoonLight, scale = 1): boolean {
    if (disposed || !colorReady || gl.isContextLost()) return false;
    const u = program();
    if (!u) return false;
    const t0 = deps.now();
    const patches = updateFine(v, t0);
    const tiles = selectTiles(v, { splitPx: lowPower ? 1.7 : SPLIT_TEXEL_PX, maxTiles: lowPower ? 150 : 260 });

    // ask for what is on screen, and for the tile two levels up first: it covers sixteen of them while they load
    const want = new Map<string, { id: TileId; screenDistance: number; cameraDistance: number }>();
    const ask = (id: TileId, screen: number, dist: number): void => {
      const key = tileKey(id);
      const until = dead.get(key);
      if (until !== undefined) { if (until > t0) return; dead.delete(key); }
      const had = want.get(key);
      if (!had) want.set(key, { id, screenDistance: screen, cameraDistance: dist });
      else if (screen < had.screenDistance) had.screenDistance = screen;
    };
    for (const t of tiles) {
      let id: TileId | null = t.id;
      while (id && id.level >= FIRST_TILE_LEVEL && !sourceForTile(id)) id = parentOf(id);
      if (!id || id.level < FIRST_TILE_LEVEL) continue;
      ask(id, t.screen, t.dist);
      const up: TileId = { level: id.level - 2, x: id.x >> 2, y: id.y >> 2 };
      if (up.level >= FIRST_TILE_LEVEL) ask(up, t.screen * 0.35, t.dist);
    }
    streamer.select({ wanted: Array.from(want.values()) });
    streamer.pumpUploads();

    const W = Math.max(1, Math.round(gl.drawingBufferWidth * scale)), H = Math.max(1, Math.round(gl.drawingBufferHeight * scale));
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    bind(0, tex.height); bind(1, tex.slope); bind(8, tex.height); bind(9, tex.slope); bind(2, tex.wac); bind(3, tex.color); bind(4, tex.tone);
    const relief = reliefAt ? Math.min(1, (t0 - reliefAt) / RELIEF_MS) : 0;
    const eyeLen = Math.hypot(v.eye.x, v.eye.y, v.eye.z);
    const alt = Math.max(1e-7, eyeLen - 1 - groundRadii(v, t0));
    const near = Math.max(1e-7, alt * 0.1);
    const far = Math.sqrt(Math.max(0, eyeLen * eyeLen - 1)) + 0.12;
    gl.uniform4f(u.proj, (2 * v.k) / v.w, (2 * v.k) / v.h, (2 * v.cx) / v.w - 1, 1 - (2 * v.cy) / v.h);
    gl.uniform2f(u.depth, (far + near) / (far - near), (-2 * far * near) / (far - near));
    gl.uniform1f(u.relief, relief);
    gl.uniform1f(u.map, light.realistic ? light.mapLight : 1);
    gl.uniform1f(u.real, light.realistic ? 1 : 0);
    gl.uniform1f(u.sunlit, light.sunlit);
    gl.uniform1f(u.pxRad, 1 / (v.k * v.dpr));
    gl.uniform2f(u.under, Math.atan2(v.eye.y, v.eye.x), Math.asin(Math.max(-1, Math.min(1, v.eye.z / eyeLen))));

    const kmPx = MOON_RADIUS_M / 1000 / (v.k * v.dpr);   // km of ground per pixel, per radius of distance
    drawn = 0;
    finest = 0;
    onScreen.clear();
    let fading = relief > 0 && relief < 1;
    const ax = new Float32Array(9);
    const D = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number => a.x * b.x + a.y * b.y + a.z * b.z;
    const setLayer = (hit: { node: TileNode; uv: UVSubset } | null, unit: number, uvLoc: WebGLUniformLocation | null): [number, number] => {
      if (!hit) { bind(unit, none); return [1, 0]; }
      bind(unit, (hit.node.payload as Tex).t);
      gl.uniform4f(uvLoc, hit.uv.offsetU, hit.uv.offsetV, hit.uv.scale, 0);
      hit.node.lastUsedMs = t0;
      const src = sourceForTile(hit.node.id);
      if (src) onScreen.add(src.id);
      if (hit.node.id.level > finest) finest = hit.node.id.level;
      const f = hit.node.fade(t0);
      if (hit.node.state === NodeState.FADING) fading = true;
      return [src ? src.gain : 1, f];
    };
    let bound: Fine | undefined;
    // near to far: the depth test then rejects most hidden ground before its shader runs
    tiles.sort((a, b) => a.dist - b.dist);
    for (const t of tiles) {
      const f = t.frame;
      const rel = { x: f.c.x - v.eye.x, y: f.c.y - v.eye.y, z: f.c.z - v.eye.z };
      gl.uniform3f(u.cam, D(rel, v.r), D(rel, v.u), D(rel, v.f));
      ax[0] = D(f.e, v.r); ax[1] = D(f.e, v.u); ax[2] = D(f.e, v.f);
      ax[3] = D(f.n, v.r); ax[4] = D(f.n, v.u); ax[5] = D(f.n, v.f);
      ax[6] = D(f.c, v.r); ax[7] = D(f.c, v.u); ax[8] = D(f.c, v.f);
      gl.uniformMatrix3fv(u.axes, false, ax);
      gl.uniform4f(u.patch, f.lon0, f.lat0, f.half, f.half * 0.04);
      const lod = (around: number): number => Math.max(0, Math.log2((f.half * 2 * around) / (PATCH_SEGS * 2 * Math.PI)));
      gl.uniform1f(u.hlodG, lod(HEIGHT.W));
      const r = patches.find((q) => tileInRelief(q.p, t.id));
      if (r !== bound) {
        bind(0, r ? r.height! : tex.height);
        bind(1, r ? r.slope! : tex.slope);
        if (r) gl.uniform4f(u.hm, r.p.sx, r.p.sy, r.p.ox, r.p.oy);
        bound = r;
      }
      const up = r ? risen(r, t0) : 0;
      if (r) gl.uniform1f(u.hlod, lod((RELIEF.PX * 360) / RELIEF.SPAN_DEG));
      if (r && up < 1) fading = true;
      gl.uniform1f(u.fine, up);
      gl.uniform3f(u.sun, D(f.e, v.sun), D(f.n, v.sun), D(f.c, v.sun));
      gl.uniform3f(u.eye, -D(rel, f.e), -D(rel, f.n), -D(rel, f.c));
      gl.uniform3f(u.earth, f.e.x, f.n.x, f.c.x);     // the Earth hangs over longitude 0
      // which of the two looks this patch can show: t.dist is its nearest ground, its far corner a diagonal beyond
      gl.uniform2f(u.nearFar, t.dist * kmPx < 3.2 ? 1 : 0, (t.dist + f.half * 3) * kmPx > 0.8 ? 1 : 0);
      const a = streamer.drawableFor(t.id);
      const pa = a ? parentOf(a.node.id) : null;
      const under = pa ? streamer.drawableFor(pa) : null;
      // the layer under it, re-expressed in this patch's own frame
      const uvB = under ? uvSubsetIn(under.node.id, t.id) : null;
      const b = under && uvB ? { node: under.node, uv: uvB } : null;
      const [gA, wA] = setLayer(a, 5, u.uvA);
      const [gB, wB] = setLayer(b, 6, u.uvB);
      gl.uniform2f(u.gain, gA, gB);
      gl.uniform2f(u.has, wA, wB);
      gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_SHORT, 0);
      drawn++;
    }
    gl.bindVertexArray(null);
    frameMs = deps.now() - t0;
    return fading || fineLoading || streamer.inflightCount > 0;
  }

  /** ground height under the eye, in radii. */
  function groundRadii(v: MoonView, t: number): number {
    const l = Math.hypot(v.eye.x, v.eye.y, v.eye.z) || 1;
    return heightAt((Math.atan2(v.eye.y, v.eye.x) * 180) / Math.PI, (Math.asin(v.eye.z / l) * 180) / Math.PI, t) / MOON_RADIUS_M;
  }

  return {
    render,
    get ready() { return colorReady && u !== null && !disposed && !gl.isContextLost(); },
    // rises with the drawn ground, so the camera and the labels never jump when it arrives
    heightM: (lon, lat) => heightAt(lon, lat, deps.now()),
    credit(): string {
      return `Moon: NASA LRO${onScreen.has("kaguya") ? ", JAXA Kaguya" : ""} · NASA Moon Trek, USGS`;
    },
    stats(): MoonGlobeStats {
      let resident = 0;
      streamer.nodes.forEach((n) => { if (n.drawable) resident++; });
      return { ready: colorReady, relief: reliefAt > 0, tilesDrawn: drawn, tilesResident: resident, tilesLoading: streamer.inflightCount, finestLevel: finest, frameMs, failures, fineRelief: Array.from(fine.values()).filter((f) => f.height).length };
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      abort.abort();
      streamer.dispose();
      textures.forEach((t) => gl.deleteTexture(t));
      textures.clear();
      fine.clear();
      gl.deleteBuffer(vbo);
      gl.deleteBuffer(ibo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
      grid = null;
      dead.clear();
    },
  };
}

/** Elevation pictures through one worker; on the page itself where the worker cannot start. */
function reliefLoader(opts: ImageBitmapOptions): { load: MoonGlobeDeps["loadRelief"]; close(): void } {
  let worker: Worker | null = null;
  let seq = 0;
  const open = new Map<number, { url: string; spec: ReliefSpec; ok: (d: ReliefData) => void; no: (e: Error) => void }>();
  const onPage = async (url: string, spec: ReliefSpec): Promise<ReliefData> => {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const img = await createImageBitmap(await res.blob(), opts);
    const c = document.createElement("canvas");
    c.width = spec.w;
    c.height = spec.h;
    const x = c.getContext("2d", { willReadFrequently: true })!;
    x.drawImage(img, 0, 0);
    img.close();
    return reliefFromPixels(x.getImageData(0, 0, spec.w, spec.h).data, spec);
  };
  const giveUp = (): void => {      // the worker is gone: what it held is done here instead
    worker?.terminate();
    worker = null;
    for (const [id, j] of Array.from(open)) { open.delete(id); onPage(j.url, j.spec).then(j.ok, j.no); }
  };
  try {
    worker = new Worker(new URL("./moonReliefWorker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev: MessageEvent<{ id: number; data?: ReliefData; error?: string }>) => {
      const j = open.get(ev.data.id);
      if (!j) return;
      open.delete(ev.data.id);
      if (ev.data.data) j.ok(ev.data.data);
      else j.no(new Error(ev.data.error ?? "no answer"));
    };
    worker.onerror = giveUp;
  } catch (err) {
    console.debug("[moonGlobe] no worker, elevation is prepared on the page", err);
  }
  return {
    load: (url, spec, signal) => new Promise((ok, no) => {
      if (signal.aborted) { no(new Error("aborted")); return; }
      if (!worker) { onPage(url, spec).then(ok, no); return; }
      const id = ++seq;
      open.set(id, { url, spec, ok, no });
      worker.postMessage({ id, url: new URL(url, location.href).href, spec });
    }),
    close(): void { worker?.terminate(); worker = null; open.clear(); },
  };
}

/** The browser wiring: an offscreen canvas, off-thread decoding, capability tier. Null where WebGL2 is missing: the
 *  caller then keeps the old CPU path. */
export function mountMoonGlobe(onUpdate: () => void): (MoonGlobe & { canvas: HTMLCanvasElement; resize(w: number, h: number, dpr: number): void }) | null {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) return null;
  const opts: ImageBitmapOptions = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
  const nav = navigator as Navigator & { deviceMemory?: number };
  const relief = reliefLoader(opts);
  let globe: MoonGlobe;
  try {
    globe = createMoonGlobe({
      gl,
      lowPower: isLowPowerDevice({
        deviceMemoryGB: nav.deviceMemory, hardwareConcurrency: nav.hardwareConcurrency,
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) as number, devicePixelRatio: surfacePixelRatio(),
      }),
      loadImage: async (url, signal, crop) => {
        const res = await fetch(url, { signal });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        return crop ? createImageBitmap(blob, crop[0], crop[1], crop[2], crop[3], opts) : createImageBitmap(blob, opts);
      },
      loadRelief: relief.load,
      fetchTile: (url, init) => fetch(url, { signal: init.signal, mode: "cors" }),
      decodeTile: (blob) => createImageBitmap(blob as Blob, opts),
      now: () => performance.now(),
      onUpdate,
    });
  } catch (err) {
    relief.close();
    console.error("[moonGlobe] falling back to the CPU Moon", err);
    return null;
  }
  const dispose = globe.dispose.bind(globe);
  return Object.assign(globe, {
    canvas,
    dispose(): void { relief.close(); dispose(); },
    resize(w: number, h: number, dpr: number): void {
      const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== W) canvas.width = W;
      if (canvas.height !== H) canvas.height = H;
    },
  });
}

// ── Law IV budget declaration ───────────────────────────────────────────────
// Pinned maps: colour 4096x2048 RGBA + mips 44.7 MB, WAC 4096x2048 8-bit + mips 11.2, the slope map 22.4, height
// 2048x1024 half-float + mips 5.6, tone 2.7 = 86.6 MB. Fine relief: at most 6 patches at 5.6 MB = 34 MB. Tiles: tileCore evicts at its own device budget; a view holds
// at most ~260 tiles at 176 KB plus their ancestors, ~60 MB. Drawing buffer (no multisampling) at 1440x900 x2: ~42 MB.
export const maxFeatures = 260;
export const vramBudget = 224; // MB
