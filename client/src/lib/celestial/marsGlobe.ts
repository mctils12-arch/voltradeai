// marsGlobe: MARS, DRAWN BY THE GRAPHICS CHIP, the way the Moon is (moonGlobe.ts), from the best free maps there are
// (marsTiles.ts lists them): real ground at 18 m, pictures at 5 m a pixel for the whole planet, evened out so that no
// strip shows, the Viking map's colour over all of it, and the thin dusty air on top.
//
// Law I: no events and no loop of its own; render() is called from the frame's one rAF. Law II: pictures and heights go
// through render/tileCore (ready gate, crossfade, epochs, abort, eviction) over a pinned planet-wide base, so no place is
// ever blank. Law II.8 (own CDN) has the standing exception the space view already has for NASA Trek, and the same one for
// the MESA files on AWS Open Data: 6.6 TB that is made to be read a block at a time. Law IV: budgets below.
import { NodeState, TileStreamer, parentOf, tileKey, uvSubsetIn, type FetchLike, type ImageBitmapLike, type TileId, type TileNode, type UVSubset } from "../../render/tileCore.ts";
import { versioned } from "../fileVersions";
import { NOISE_GLSL, globeProgram, mountGlobe, patchMesh, softTarget, textureKit, type GlobeDeps, type GlobeLight, type OnCanvas } from "./globeKit";
import { MARS_TREK, tileUrl } from "./lroc.ts";
import { FIRST_TILE_LEVEL, PATCH_SEGS, SPLIT_TEXEL_PX, sampleHeightM, selectTiles, type MoonView } from "./moonGlobeMath.ts";
import { halfToNumber, rangeOf, toHalf, type MapForm, type ReliefRange } from "./moonRelief";
import type { MarsMaps } from "./marsTileWorker";
import { MARS_SET } from "./marsCraft";
import { craftSizeM, footing, groundOffsetM, meshStepM, nearestCraft, type MoonCraftSpot } from "./moonCraft.ts";
import type { LanderLook, MoonLanders } from "./moonLanders";
import { CLOSE_HALF, CLOSE_HEIGHT_LEVEL, CLOSE_TO, closeMiddle, coarserHeights, heightLevelOf, marsCanSplit, patchOf, pictureLevelOf } from "./marsClose";
import {
  COLOUR_MAX_LEVEL, CTX_MAX_LEVEL, HEIGHT_PAD, HEIGHT_PX, MARS_RADIUS_M, TILE_PX, finishHeights, inTile, sampleTileM, tileAt,
  type HeightTile,
} from "./marsTiles";

export const MARS_BASE = "/space/mars/";
/** height_2k.webp: metres = (R*256 + G) * STEP_M + BASE_M (scripts/mars_bake.py). */
export const MARS_HEIGHT = { W: 2048, H: 1024, STEP_M: 2, BASE_M: -8800, MAX_M: 21_300 } as const;
/** what a 10 km grid can miss of a cliff or a summit, on top of rangeOf's own margin. */
const RANGE_MORE_M = 1200;

export interface MarsGlobeStats {
  ready: boolean; relief: boolean; tilesDrawn: number; tilesResident: number; tilesLoading: number; finestLevel: number;
  heightsResident: number; heightsLoading: number; frameMs: number; failures: number; plain: boolean;
}
export type MarsTileMaker = {
  (kind: "picture", t: TileId, signal: AbortSignal): Promise<Uint8Array>;
  (kind: "height", t: TileId, signal: AbortSignal): Promise<HeightTile | null>;
};
export interface MarsGlobeDeps extends GlobeDeps {
  base?: string;
  /** a picture or height tile made off the page's thread (marsTileWorker.ts). */
  make: MarsTileMaker;
  loadLanders?: () => Promise<Pick<typeof import("./moonLanders"), "createMoonLanders">>;
}
export interface MarsGlobe {
  /** as moonGlobe.ts's. */
  render(v: MoonView, light: GlobeLight, scale?: number, still?: boolean): boolean;
  readonly ready: boolean;
  heightM(lonDeg: number, latDeg: number): number;
  /** how tall one of its rovers or landers stands in the last picture, css px; 0 when none is drawn. */
  standing(c: MoonCraftSpot): number;
  credits(): { text: string; short?: string }[];
  stats(): MarsGlobeStats;
  dispose(): void;
}

/** The air: how fast it thins (metres), and how much of the light a look straight up or down meets. Over the ground it is a
 *  clear day's, so the pictures keep their contrast; the sky from the ground is a normal, dustier one. */
const AIR = { H_M: 11_100, GROUND: 0.1, SKY: 0.42 } as const;

const AIR_GLSL = `
uniform vec4 uAir;                          // the eye's height, the scale height (radii); optical depth over the ground, of the sky
const float LONG=21.9;                      // how much more air a level look meets than one straight up
float airmass(float mu){ return 1./(mu+exp(-11.*mu)/LONG); }
const vec3 DUST=vec3(.79,.605,.425);`;

const VERT = `#version 300 es
precision highp float; precision highp sampler2D;
layout(location=0) in vec3 aPos;            // x,y in -1..1 over the patch; z = 1 on the skirt
uniform vec3 uCam;                          // patch centre minus eye, in view axes (right, up, forward)
uniform mat3 uAxes;                         // patch (east, north, up) to view axes
uniform vec4 uPatch;                        // lon0, lat0, half angle, skirt depth
uniform vec4 uProj;                         // 2k/w, 2k/h, centre offsets
uniform vec2 uDepth; uniform float uRelief, uHLodG;
uniform sampler2D uHeightG, uHA, uHB;       // the planet-wide elevation, this patch's own, the coarser one under it
uniform vec4 uAtA, uAtB; uniform vec4 uHgt; // where the patch lies in each (offset, scale, how far it has risen); their base heights and levels of detail
uniform vec4 uFootA, uFootB;                // the ground under a craft: middle (metres from the patch's), how far it is held, where it lets go; height, its slopes, metres a radian of longitude (0 = none)
out vec2 vD; out vec3 vN; out vec3 vPos; out float vDist; out float vH;
const float PX=${TILE_PX}., PAD=${HEIGHT_PAD}., ALL=${HEIGHT_PX}.;
// A phone's chip may round what it blends out of these half floats to half floats again, steps of 0.2 to 0.8 m: a rover set
// on the exact height would stand that deep in the ground. Close up (level of detail 0) the four are blended here instead,
// in full numbers, as sampleTileM does for the rover.
float high(sampler2D t, vec2 uv, float lod){
  if(lod>0.) return textureLod(t,uv,lod).r;
  vec2 p=clamp(uv*ALL-.5,0.,ALL-1.001), f=fract(p); ivec2 i=ivec2(p);
  return mix(mix(texelFetch(t,i,0).r,texelFetch(t,i+ivec2(1,0),0).r,f.x),mix(texelFetch(t,i+ivec2(0,1),0).r,texelFetch(t,i+ivec2(1,1),0).r,f.x),f.y);
}
void main(){
  float dlon=aPos.x*uPatch.z, dlat=aPos.y*uPatch.z, lat=uPatch.y+dlat;
  float sh=sin(dlon*.5), sv=sin(dlat*.5), omc=2.*sh*sh;
  vec3 o=vec3(cos(lat)*sin(dlon), sin(dlat)+cos(lat)*sin(uPatch.y)*omc, -2.*sv*sv-cos(lat)*cos(uPatch.y)*omc);
  vec3 up=vec3(o.xy, o.z+1.);
  vec2 g=vec2((uPatch.x+dlon)*.15915494309+.5, .5-lat*.31830988618), f=vec2(aPos.x,-aPos.y)*.5+.5;
  float hgt=uAtB.w<1.&&uAtA.w<1.?textureLod(uHeightG,g,uHLodG).r:0.;
  if(uAtB.w>0.) hgt=mix(hgt,uHgt.y+high(uHB,((uAtB.xy+f*uAtB.z)*PX+PAD)/ALL,uHgt.w),uAtB.w);
  if(uAtA.w>0.) hgt=mix(hgt,uHgt.x+high(uHA,((uAtA.xy+f*uAtA.z)*PX+PAD)/ALL,uHgt.z),uAtA.w);
  hgt*=uRelief;
  // under a craft the ground is the very plane it was set on: a rover's wheels and shadow would dip into every 2 m bump
  if(uFootB.w>0.){ vec2 d=vec2(dlon*uFootB.w,dlat*${MARS_RADIUS_M}.)-uFootA.xy; hgt=mix(uFootB.x+dot(d,uFootB.yz),hgt,smoothstep(uFootA.z,uFootA.w,length(d))); }
  vH=hgt; hgt-=aPos.z*uPatch.w;
  vec3 p=o+up*hgt, c=uCam+uAxes*p;
  gl_Position=vec4(c.x*uProj.x+c.z*uProj.z, c.y*uProj.y+c.z*uProj.w, c.z*uDepth.x+uDepth.y, c.z);
  vD=vec2(dlon,dlat); vN=up; vPos=p; vDist=length(c);
}`;

const FRAG = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 vD; in vec3 vN; in vec3 vPos; in float vDist; in float vH;
uniform vec4 uPatch; uniform vec3 uSun, uEye;           // directions in patch axes
uniform sampler2D uHeightG, uSlopeG, uColor, uTone, uHA, uSA, uSB, uA, uB;
uniform vec4 uAtA, uAtB, uHgt, uUvA, uUvB;
uniform vec4 uPic;                                      // each picture's weight, and whether it is an evened-out grey one (1) or Viking's colour (0)
uniform float uRelief, uMap, uReal, uSunlit, uPxRad;
uniform vec4 uGrain;                                    // beside a craft: metres from it to the patch's middle (east, north), metres a radian of longitude, how much
uniform vec4 uSharp;                                    // a close-up's middle from this patch's (radians), half its width, how far it has come in: its picture has the big stones and ripples already
uniform vec2 uNearFar;                                  // this patch reaches into the near look / the far look (0 or 1)
out vec4 frag;
const float RKM=${MARS_RADIUS_M / 1000}, PX=${TILE_PX}., PAD=${HEIGHT_PAD}., ALL=${HEIGHT_PX}.;
${AIR_GLSL}
vec2 guv(float lon,float lat){ return vec2(lon*.15915494309+.5, .5-lat*.31830988618); }
float dec(float v){ float s=(v-.5)*2.; return s*abs(s); }
vec2 patchUv(vec4 m){ return m.xy+(vec2(vD.x,-vD.y)/(2.*uPatch.z)+.5)*m.z; }
// Viking saw red and violet and stretched both: its map is pink and violet where the ground is rust and grey-brown. The
// same sums as grade() in scripts/mars_bake.py, so a tile and the map under it are one colour
vec3 grade(vec3 c,float lat){
  float l=max(dot(c,vec3(.30,.59,.11)),.016); vec3 ch=c/l;
  float ice=clamp((abs(lat)-1.0123)/.1396,0.,1.)*clamp((l-.412)/.235,0.,1.); ice=ice*ice*(3.-2.*ice);
  return l*mix(vec3(1.43,.90,.555)+(ch-vec3(1.43,.90,.555))*vec3(.38,.40,.26), 1.+(ch-1.)*.25, ice);
}
// THE GROUND'S FINE GRAIN. The best picture here has a pixel every 5 m, one flat smear beside a rover. So, only there, sand
// ripples and stones are drawn over it. They are made up and the card says so; the picture's own light and dark stays under.
${NOISE_GLSL}
vec3 stones(vec2 m, float cell, float px, vec2 sun, float reach){       // slope east, slope north, light and dark
  float w=1.-smoothstep(.02,.09,px/cell); if(w<=0.) return vec3(0.);
  vec2 q=m/cell, i=floor(q+sun*.35-.5); vec3 s=vec3(0.);   // four cells: the one it is in and those toward the Sun, whose shadows reach here
  for(int y=0;y<=1;y++) for(int x=0;x<=1;x++){
    vec2 g=i+vec2(x,y); float k=h1(g+3.3); if(k<.55) continue;
    vec2 d=q-g-.2-.6*vec2(h1(g+1.7),h1(g+4.1)); float R=.03+.13*pow(h1(g+9.2),5.), l=length(d), far=min(R*(1.+reach),.8); if(l>max(far,R*1.4)) continue;
    vec2 c=d/max(l,1e-4), t=vec2(fract(k*41.),fract(k*97.))-.5;                       // uneven outline: two and three bumps round it, at angles of its own
    float r=R*(1.+dot(vec2(c.x*c.y*2.,c.x*c.x-c.y*c.y),t)*.7+c.x*(4.*c.x*c.x-3.)*(k-.77)*.8), along=-dot(d,sun), side=abs(d.x*sun.y-d.y*sun.x);
    if(l<r) s+=vec3(-c*(.25+1.5*l*l/(r*r)), (k-.75)*.5-.10);
    else if(along>0.&&side<R*.9&&along<far) s.z-=.34*(1.-smoothstep(.55,1.,side/(R*.9)))*(1.-smoothstep(.6,1.,along/far));
  }
  return s*w;
}
vec3 grain(vec2 m, float px, vec2 sun, float reach, float sharp){
  vec3 s=stones(m+77.,.33,px,sun,reach); float wl=7.;
  if(sharp<1.) s+=(stones(m,3.1,px,sun,reach)+stones(m+31.,1.05,px,sun,reach))*(1.-sharp);
  float sand=smoothstep(.5,.78,nd(m/19.).x*.7+nd(m/6.3+41.).x*.3);                 // ripples lie in patches, and no two are quite as long or straight
  for(int i=0;i<2;i++) if(sand>0.){
    float L=i==0?1.5:.27, w=(1.-smoothstep(.08,.3,px/L))*sand*(i==0?1.-sharp:1.); if(w<=0.) continue;
    float bend=nd(m/(L*5.5)+9.).x*9.+nd(m/(L*1.9)+3.).x*2.6, p=(m.x*.86+m.y*.5)/L*6.2832+bend, crest=nd(vec2(m.x*.5-m.y*.86,m.x*.86+m.y*.5)/vec2(L*4.,L*1.3)).x;
    s.xy+=vec2(.86,.5)*(cos(p)+.35*cos(2.*p+.6))*.13*w*smoothstep(.15,.75,crest); s.z+=sin(p)*.03*w*crest;
  }
  mat2 turn=mat2(.8,.6,-.6,.8), back=mat2(1.); vec2 q=m;
  for(int i=0;i<8;i++){
    float w=1.-smoothstep(.12,.45,px/wl); if(w<=0.) break; w*=1.-sharp*smoothstep(.5,1.2,wl);
    vec3 n=nd(q/wl); s.xy+=back*n.yz*.045*w; s.z+=(n.x-.5)*w*.06;
    wl*=.47; q=turn*q; back=back*transpose(turn);
  }
  return s;
}
float hAt(vec2 q){
  vec2 m=vec2((q.x-.5)*6.28318530718-uPatch.x,(.5-q.y)*3.14159265359-uPatch.y), p=uAtA.xy+(vec2(m.x,-m.y)/(2.*uPatch.z)+.5)*uAtA.z;
  return uAtA.w>=1.&&p.x>0.&&p.y>0.&&p.x<1.&&p.y<1. ? uHgt.x+textureLod(uHA,(p*PX+PAD)/ALL,0.).r : textureLod(uHeightG,q,0.).r;
}
void main(){
  float lon=uPatch.x+vD.x, lat=uPatch.y+vD.y; vec2 q=guv(lon,lat);
  vec3 N=normalize(vN), axis=vec3(0.,cos(uPatch.y),sin(uPatch.y));
  vec3 E=normalize(cross(axis,N)+vec3(1e-7,0.,0.)), Nn=cross(N,E);
  vec2 sl=vec2(.5);
  if(uAtA.w<1.&&uAtB.w<1.) sl=texture(uSlopeG,q).rg;
  if(uAtB.w>0.&&uAtA.w<1.) sl=mix(sl,texture(uSB,(patchUv(uAtB)*PX+PAD)/ALL).rg,uAtB.w);
  if(uAtA.w>0.) sl=mix(sl,texture(uSA,(patchUv(uAtA)*PX+PAD)/ALL).rg,uAtA.w);
  vec3 n=normalize(N-E*dec(sl.r)*uRelief+Nn*dec(sl.g)*uRelief);

  // ONE TONE. Far: the colour map with the sunlight of its pictures taken out, lit by the real relief. Near: the pictures,
  // greys evened out to the same map and coloured by it. Every branch is on a per-patch uniform.
  float nearW=uNearFar.x>0.?1.-smoothstep(.9,3.4,vDist*uPxRad*RKM):0.;
  vec3 alb=vec3(0.); float pics=0.;
  if(uNearFar.y>0.||uPic.x<1.||uPic.z>.5) alb=texture(uColor,q).rgb;
  if(uNearFar.x>0.){
    vec3 tone=uPic.z+uPic.w>0.?texture(uTone,q).rgb*2.55:vec3(1.), near=alb;
    if(uPic.y>0.){ vec4 s=texture(uB,patchUv(uUvB)); if(uPic.w>.5){ float w=uPic.y*smoothstep(.55,.98,s.g); near=mix(near,s.r/max(s.g,.02)*tone,w); pics=w; } else { near=mix(near,grade(s.rgb,lat),uPic.y); pics=uPic.y; } }
    if(uPic.x>0.){ vec4 s=texture(uA,patchUv(uUvA)); if(uPic.z>.5){ float w=uPic.x*smoothstep(.55,.98,s.g); near=mix(near,s.r/max(s.g,.02)*tone,w); pics=mix(pics,1.,w); } else { near=mix(near,grade(s.rgb,lat),uPic.x); pics=mix(pics,1.,uPic.x); } }
    alb=mix(alb,near,nearW); pics*=nearW;
  }
  alb=pow(clamp(alb,0.,1.4),vec3(2.2));

  vec3 V=normalize(uEye-vPos), Lm=normalize(-E*.77+N*.64);
  // map light: from the west at 40 degrees, the afternoon side the pictures were taken from, flat ground = 1
  float light=mix(1.,clamp(dot(n,Lm)/.64,.25,1.6),mix(.85,uPic.z>.5?.55:.24,pics)), day=1.; vec3 amb=vec3(0.);
  if(uReal>0.&&uMap<1.){
    float flat0=dot(N,uSun), c0=max(dot(n,uSun),0.), refl=pow(c0,.86)*pow(max(dot(n,V),.1),-.12)*smoothstep(-.02,.06,dot(n,uSun));
    // cast shadows from the elevation where the Sun is low: march toward it, dropping with the ground's curve
    if(flat0<.42&&flat0>-.12&&uRelief>.5){
      vec3 H=uSun-N*flat0; float hl=length(H); H/=max(hl,1e-4);
      float tanS=flat0/max(hl,1e-4), h0=hAt(q)*RKM+(uAtA.w>=1.?.02:.3), lit=1.;
      vec2 st=vec2(dot(H,E)/max(cos(lat),.05), dot(H,Nn)); float d=uAtA.w>=1.?.12:5.;
      for(int i=0;i<11;i++){
        float a=d/RKM, h=hAt(guv(lon+st.x*a,lat+st.y*a))*RKM;
        lit=min(lit,(h0+d*tanS+d*d/(2.*RKM)-h)/(d*.02)+.5); d*=1.72;
      }
      refl*=clamp(lit,0.,1.);
    }
    // the dust in the air lights what the Sun does not reach, and goes dark a little after it sets
    day=mix(smoothstep(-.14,.12,flat0),1.,uMap);
    amb=mix(vec3(.0035,.0038,.0045),vec3(.15,.118,.09),smoothstep(-.14,.35,flat0))*(.7+.3*dot(n,N))*(1.-uMap);
    light=mix(refl*uSunlit*1.16,light,uMap);
  }
  if(uGrain.w>0.){
    vec3 Lg=normalize(mix(uSun,Lm,uReal>0.?uMap:1.)); float up=max(dot(Lg,N),.12); vec2 s2=vec2(dot(Lg,E),dot(Lg,Nn)); float hl=length(s2);
    vec2 mid=abs(vD-uSharp.xy)/uSharp.z;
    vec3 gr=grain(uGrain.xy+vec2(vD.x*uGrain.z,vD.y*RKM*1000.), vDist*uPxRad*RKM*1000., s2/max(hl,1e-4), min(hl/up*.8,5.), uSharp.w*(1.-smoothstep(.86,.97,max(mid.x,mid.y))));
    float lit=dot(normalize(N-E*gr.x-Nn*gr.y),Lg)/up;
    light*=mix(1.,clamp(lit,.25,1.6)*max(.3,1.+gr.z*1.5),uGrain.w);
  }
  vec3 c=alb*(light+amb)*1.42;
  c=mix(c,.92-.5*exp(-(c-.42)/.5),step(.42,c));
  c=pow(max(c,0.),vec3(1./2.2));
  // the air between the eye and this ground
  float x=(uAir.x-vH)/uAir.y, thin=exp(-max(vH,-.003)/uAir.y), fall=abs(x)<.01?1.:(1.-exp(-x))/x, mu=max(dot(N,V),0.);
  float air=uAir.z*thin*min(vDist/uAir.y*fall, (1.-exp(-max(x,0.)))*airmass(mu)+max(0.,1.-x)*vDist/uAir.y);
  c=mix(c,DUST*(.35+.65*day)*day,1.-exp(-air));
  float rim=dot(N,V), a=uNearFar.y>0.?clamp(rim/max(fwidth(rim),1e-6)+.15,0.,1.):1.;
  frag=vec4(c*a,a);
}`;

/** The sky: the same air looked through beside the planet, a butterscotch dome from the ground and a thin bright line from
 *  far out. Drawn first, at the far end of the depth; the ground goes over it. */
const SKY_VERT = `#version 300 es
precision highp float; layout(location=0) in vec3 aPos; out vec2 vP;
void main(){ vP=aPos.xy; gl_Position=vec4(aPos.xy,.99999,1.); }`;
const SKY_FRAG = `#version 300 es
precision highp float; in vec2 vP; out vec4 frag;
uniform vec3 uR, uU, uF, uEyeB, uSunB; uniform vec4 uProj; uniform float uDay;     // body axes; 1 = lit whatever the Sun does
${AIR_GLSL}
void main(){
  vec3 d=normalize(uF+uR*(vP.x-uProj.z)/uProj.x+uU*(vP.y-uProj.w)/uProj.y);
  float e=length(uEyeB), b=dot(uEyeB,d), mu=b/e, low=length(cross(uEyeB,d))-1.;
  float air; vec3 at=uEyeB/e;
  if(mu>=0.) air=exp(-uAir.x/uAir.y)*airmass(mu);
  else { if(low>uAir.y*9.) discard; at=normalize(uEyeB-d*b); air=2.*LONG*exp(-max(low,-.001)/uAir.y)-exp(-uAir.x/uAir.y)*airmass(-mu); }
  float t=uAir.w*max(air,0.), sun=dot(at,uSunB), day=max(uDay,smoothstep(-.14,.12,sun)), near=max(dot(d,uSunB),0.)*(1.-uDay);
  float a=(1.-exp(-t*1.5))*day;
  if(a<.004) discard;
  vec3 c=mix(vec3(.50,.365,.25),DUST,1.-exp(-t*1.1));
  c=mix(c,vec3(.80,.86,.92),pow(near,24.)*.75); c+=vec3(.9,.93,1.)*smoothstep(.99988,.99995,near)*step(0.,mu);   // the sky round a Martian Sun is blue
  c*=.35+.65*day;
  frag=vec4(min(c,1.)*a,a);
}`;

type Pic = { t: WebGLTexture; grey: number };
type Ground = { h: WebGLTexture; s: WebGLTexture; tile: HeightTile };
/** what the tile streamer passes between fetching and sending: a picture, or bytes made in the worker. */
type Made = ImageBitmapLike & { bytes?: Uint8Array; ground?: HeightTile };
const asHalfM = (m: number): number => halfToNumber(toHalf(m / MARS_RADIUS_M)) * MARS_RADIUS_M;
const BODY = { radiusM: MARS_RADIUS_M, maxM: MARS_HEIGHT.MAX_M, canSplit: marsCanSplit };

/** below this height beside a craft the ground gets its fine grain and its finer pieces, metres. */
const GRAIN_ALT_M = 900;
/** rust ground, a butterscotch sky, and a film of dust on whatever faces up. */
const MARS_LOOK: LanderLook = { set: MARS_SET, ground: [0.3, 0.17, 0.095], sky: [0.3, 0.22, 0.15], shade: [0.15, 0.088, 0.055], dust: [0.42, 0.25, 0.15, 0.3] };

export function createMarsGlobe(deps: MarsGlobeDeps): MarsGlobe {
  const { gl } = deps, base = deps.base ?? MARS_BASE, lowPower = deps.lowPower ?? false, abort = new AbortController();
  let disposed = false, failures = 0;
  const failed = (): void => { failures++; };
  const shader = globeProgram(gl, {
    name: "marsGlobe", vert: VERT, frag: FRAG,
    uniforms: ["uCam", "uAxes", "uPatch", "uProj", "uDepth", "uRelief", "uHLodG", "uAtA", "uAtB", "uHgt", "uSun", "uEye", "uUvA", "uUvB", "uPic", "uMap", "uReal", "uSunlit", "uPxRad", "uNearFar", "uAir", "uGrain", "uSharp", "uFootA", "uFootB"],
    units: { uHA: 0, uSA: 1, uHB: 2, uSB: 3, uTone: 4, uA: 5, uB: 6, uHeightG: 8, uSlopeG: 9, uColor: 10 },
    onReady: deps.onUpdate, onFail: failed,
  });
  const sky = globeProgram(gl, { name: "marsSky", vert: SKY_VERT, frag: SKY_FRAG, uniforms: ["uR", "uU", "uF", "uEyeB", "uSunB", "uProj", "uDay", "uAir"], units: {}, onReady: deps.onUpdate, onFail: () => {} });
  const mesh = patchMesh(gl), kit = textureKit(gl, { name: "marsGlobe", now: deps.now, lowPower, signal: abort.signal, onFail: failed });
  const skyVao = gl.createVertexArray(), skyVbo = gl.createBuffer();
  gl.bindVertexArray(skyVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, skyVbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  // ── the planet-wide maps ──────────────────────────────────────────────────
  const none = kit.flat([128, 128, 128, 255]);
  const noHeight = kit.make(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, 1, 1, 0, gl.RED, gl.FLOAT, new Float32Array([0])), false);
  const tex = { height: noHeight, slope: none, color: none, tone: none };
  let grid: Int16Array | null = null, ranges: ReliefRange[] = [], colorReady = false, reliefAt = 0;
  const RELIEF_MS = 500;
  const load = (key: "slope" | "color" | "tone", file: string, form: MapForm): Promise<void> => kit.attempt(file, async () => {
    const t = await kit.map(await deps.loadMap(versioned(base + file), form, abort.signal), gl.REPEAT);
    if (t) tex[key] = t;
  });
  void Promise.all([load("color", "color_4k.webp", "rgba"), load("tone", "tone_4k.webp", "rgba")]).then(() => {
    if (disposed || failures) return;
    colorReady = true;
    deps.onUpdate();
    void Promise.all([
      load("slope", "slope_4k.webp", "rg-stacked"),
      kit.attempt("height_2k.webp", async () => {
        const { W, H, STEP_M, BASE_M } = MARS_HEIGHT;
        const r = await deps.loadRelief(versioned(`${base}height_2k.webp`), { ranges: true, w: W, h: H, stepM: STEP_M, baseM: BASE_M, radiusM: MARS_RADIUS_M }, abort.signal);
        const t = await kit.height(r, gl.REPEAT);
        if (t) { ranges = r.ranges ?? []; grid = r.grid; tex.height = t; }
      }),
    ]).then(() => {
      if (disposed || failures) return;
      reliefAt = deps.now();
      deps.onUpdate();
    });
  });

  // ── tiles: the pictures, and the ground under them ────────────────────────
  const dead = new Map<string, number>();   // what a source refused: asked again after a minute, never every frame
  const via = (what: string, get: (t: TileId, signal: AbortSignal) => Promise<Made>): { fetchImpl: FetchLike; decodeImpl: (b: unknown) => Promise<Made> } => ({
    fetchImpl: async (url, init) => {
      const [level, x, y] = url.split("/").map(Number), made = await get({ level, x, y }, init.signal);
      return { ok: true, status: 200, blob: async () => made };
    },
    decodeImpl: async (b) => { setTimeout(deps.onUpdate, 0); return b as Made; },    // ready: paint a frame so it is sent
  });
  const plainMade = (o: Partial<Made>): Made => ({ width: TILE_PX, height: TILE_PX, close() {}, ...o });
  const pictures = new TileStreamer({
    source: { id: "mars", url: tileKey, maxLevel: CLOSE_TO, bodyRadius: MARS_RADIUS_M, bytesPerTile: () => Math.round(TILE_PX * TILE_PX * 3 * 1.34) },
    sink: {
      upload: (_n, b): Pic => {
        const m = b as Made;
        return m.bytes
          ? { grey: 1, t: kit.make(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, TILE_PX, TILE_PX, 0, gl.RG, gl.UNSIGNED_BYTE, m.bytes!)) }
          : { grey: 0, t: kit.make(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, b as unknown as TexImageSource)) };
      },
      release: (n) => kit.drop((n.payload as Pic | null)?.t ?? null),
    },
    ...via("picture", async (t, signal) => {
      if (t.level > COLOUR_MAX_LEVEL) return plainMade({ bytes: await deps.make("picture", t, signal) });
      const r = await deps.fetchTile(tileUrl({ z: t.level, x: t.x, y: t.y }, MARS_TREK), { signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return deps.decodeTile(await r.blob(), signal);
    }),
    now: deps.now, lowPower, maxInflight: 10,
    onFailure: (id) => { failures++; dead.set(`p${tileKey(id)}`, deps.now() + 60_000); },
  });
  const grounds = new TileStreamer({
    source: { id: "marsHeights", url: tileKey, maxLevel: CLOSE_HEIGHT_LEVEL, bodyRadius: MARS_RADIUS_M, bytesPerTile: () => Math.round(HEIGHT_PX * HEIGHT_PX * 4 * 1.34) },
    sink: {
      upload: (_n, b): Ground => {
        const tile = (b as Made).ground!;
        const h = kit.make(gl.CLAMP_TO_EDGE, () => { tile.levels.forEach((l, i) => gl.texImage2D(gl.TEXTURE_2D, i, gl.R16F, l.w, l.w, 0, gl.RED, gl.HALF_FLOAT, l.d)); }, false);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        const s = kit.make(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, HEIGHT_PX, HEIGHT_PX, 0, gl.RG, gl.UNSIGNED_BYTE, tile.slope));
        tile.levels = [];                                   // sent: only the metres stay on this side
        tile.slope = new Uint8Array(0);
        return { h, s, tile };
      },
      release: (n) => { const p = n.payload as Ground | null; if (p) { kit.drop(p.h); kit.drop(p.s); } },
    },
    ...via("height", async (t, signal) => plainMade({ ground: (await deps.make("height", t, signal)) ?? fromGrid(t) })),
    now: deps.now, lowPower, maxInflight: 5,
    onFailure: (id) => { failures++; dead.set(`h${tileKey(id)}`, deps.now() + 60_000); },
  });
  /** the middle of a pole has no fine heights: the planet-wide ones, cut to the same shape. */
  function fromGrid(t: TileId): HeightTile {
    const M = HEIGHT_PX + 2, h = new Float32Array(M * M), step = 180 / 2 ** t.level / TILE_PX;
    for (let j = 0, k = 0; j < M; j++) for (let i = 0; i < M; i++, k++) {
      h[k] = sampleHeightM(grid, -180 + (t.x * TILE_PX + i - HEIGHT_PAD - 0.5) * step, 90 - (t.y * TILE_PX + j - HEIGHT_PAD - 0.5) * step, MARS_HEIGHT.W, MARS_HEIGHT.H);
    }
    return finishHeights(h, t);
  }
  /** a request nobody has looked at for a moment (the camera flew on) makes way for the ones on screen. Counted to the frame
   *  before this one: where a frame takes longer than that moment, every request would be dropped and asked for again. */
  let frameBefore = 0;
  function dropStale(s: TileStreamer): void {
    s.nodes.forEach((n) => { if ((n.state === NodeState.REQUESTED || n.state === NodeState.DECODING) && frameBefore - n.lastUsedMs > 600) s.evict(n.key); });
  }

  /** ground height, metres, from the finest elevation in place, as far as it has risen; `drawn` = as the chip holds it. */
  function heightAt(lon: number, lat: number, t: number, drawn = false): number {
    if (!reliefAt) return 0;
    const as = drawn ? asHalfM : undefined;
    let m = sampleHeightM(grid, lon, lat, MARS_HEIGHT.W, MARS_HEIGHT.H, as);
    const hit = grounds.drawableFor(tileAt(CLOSE_HEIGHT_LEVEL, lon, lat));
    if (hit) {
      const up = parentOf(hit.node.id), under = up ? grounds.drawableFor(up) : null;
      for (const n of [under?.node, hit.node]) {
        const at = n && inTile(n.id, lon, lat);
        if (at) { const w = n.fade(t); m = m * (1 - w) + sampleTileM((n.payload as Ground).tile, at.x, at.y, as) * w; }
      }
    }
    return m * Math.min(1, (t - reliefAt) / RELIEF_MS);
  }

  let drawn = 0, finest = 0, frameMs = 0, sawClose = false, sawClosest = false;
  const bind = (unit: number, t: WebGLTexture): void => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };
  type V3 = { x: number; y: number; z: number };
  const D = (a: V3, b: V3): number => a.x * b.x + a.y * b.y + a.z * b.z;

  // ── the rovers and landers: the Moon's own drawing (moonLanders.ts), in Mars's light ──
  let landers: MoonLanders | null = null, landersAsked = false, plain = false;
  const soft = softTarget(gl);
  function askLanders(): void {
    if (landersAsked) return;
    landersAsked = true;
    (deps.loadLanders ?? (() => import("./moonLanders")))().then((m) => {
      if (disposed) return;
      landers = m.createMoonLanders(gl, deps.onUpdate, undefined, MARS_LOOK);
      deps.onUpdate();
    }).catch((err) => { console.warn("[marsGlobe] the 3D rovers did not load", err); setTimeout(() => { landersAsked = false; }, 60_000); });
  }

  function render(v: MoonView, light: GlobeLight, scale = 1, still = false): boolean {
    if (disposed || !colorReady || gl.isContextLost()) return false;
    const u = shader.get();
    if (!u) return false;
    const t0 = deps.now(), eyeLen = Math.hypot(v.eye.x, v.eye.y, v.eye.z);
    const eyeLon = Math.atan2(v.eye.y, v.eye.x), eyeLat = Math.asin(Math.max(-1, Math.min(1, v.eye.z / eyeLen)));
    const groundM = heightAt((eyeLon * 180) / Math.PI, (eyeLat * 180) / Math.PI, t0), alt = Math.max(1e-7, eyeLen - 1 - groundM / MARS_RADIUS_M);
    const near = Math.max(1e-7, alt * 0.1), far = Math.sqrt(Math.max(0, eyeLen * eyeLen - 1)) + 0.14;
    const altM = alt * MARS_RADIUS_M;
    const beside = altM < 30_000 ? nearestCraft((eyeLon * 180) / Math.PI, (eyeLat * 180) / Math.PI, 25_000, MARS_SET) : null;
    if (beside) askLanders();
    const tiles = selectTiles(v, {
      groundTo: beside && altM < GRAIN_ALT_M ? 17 : 0, groundCut: 2,
      splitPx: lowPower ? 1.7 : SPLIT_TEXEL_PX, maxTiles: (lowPower ? 150 : 260) + (beside && altM < GRAIN_ALT_M ? 60 : 0), groundM, body: BODY,
      range: reliefAt && ranges.length ? (t) => { const [lo, hi] = rangeOf(ranges, t); return [lo - RANGE_MORE_M, hi + RANGE_MORE_M]; } : undefined,
    });

    // ask for what is on screen, and for a coarser one first: it covers many of them while they load
    type Want = Map<string, { id: TileId; screenDistance: number; cameraDistance: number }>;
    const want: Want = new Map(), wantH: Want = new Map();
    const ask = (to: Want, kind: string, id: TileId, screen: number, dist: number): void => {
      const key = tileKey(id), until = dead.get(kind + key);
      if (until !== undefined) { if (until > t0) return; dead.delete(kind + key); }
      const had = to.get(key);
      if (!had) to.set(key, { id, screenDistance: screen, cameraDistance: dist });
      else if (screen < had.screenDistance) had.screenDistance = screen;
    };
    const ancestor = (id: TileId, level: number): TileId => ({ level, x: id.x >> (id.level - level), y: id.y >> (id.level - level) });
    for (const t of tiles) {
      const z = pictureLevelOf(t.id);        // finer pieces beside a craft follow the ground; the picture is the finest one's part
      if (z < FIRST_TILE_LEVEL) continue;
      ask(want, "p", z < t.id.level ? ancestor(t.id, z) : t.id, t.screen, t.dist);
      if (z - 2 >= FIRST_TILE_LEVEL) ask(want, "p", ancestor(t.id, z - 2), t.screen * 0.35, t.dist);
      const hz = reliefAt ? heightLevelOf(t.id) : 0, under = coarserHeights(hz);
      if (hz) {
        ask(wantH, "h", ancestor(t.id, hz), t.screen, t.dist);
        if (under) ask(wantH, "h", ancestor(t.id, under), t.screen * 0.35, t.dist);
      }
    }
    dropStale(pictures); dropStale(grounds);
    frameBefore = t0;
    pictures.select({ wanted: Array.from(want.values()) });
    grounds.select({ wanted: Array.from(wantH.values()) });
    grounds.pumpUploads();
    pictures.pumpUploads();

    const W = Math.max(1, Math.round(gl.drawingBufferWidth * scale)), H = Math.max(1, Math.round(gl.drawingBufferHeight * scale));
    const crew = beside && landers ? { v, near, far, map: light.mapLight, realistic: light.realistic, sunlit: light.sunlit, heightM: (lon: number, lat: number) => heightAt(lon, lat, t0, true) } : null;
    const craftPx = crew ? landers!.reach(crew) : 0;
    if (scale < 1) plain = true;                    // frames come late here: do without the smooth edges for this visit
    const smooth = craftPx > 24 && (still || !plain) && !lowPower && v.dpr < 1.75 && soft.use(W, H);
    if (!craftPx) plain = false;
    if (!craftPx || (plain && !still)) soft.drop();
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    const proj = [(2 * v.k) / v.w, (2 * v.k) / v.h, (2 * v.cx) / v.w - 1, 1 - (2 * v.cy) / v.h] as const;
    // the dome over a low camera is dusty; from far out only a line of it is left, and that is thinner
    const high = Math.max(0, Math.min(1, (altM - 20_000) / 280_000));
    const air = [eyeLen - 1, AIR.H_M / MARS_RADIUS_M, AIR.GROUND, AIR.SKY * (1 - high) + 0.05 * high] as const;
    const map = light.realistic ? light.mapLight : 1;
    const sk = sky.get();
    if (sk && seesSky(v, proj)) {
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(sky.prog);
      gl.bindVertexArray(skyVao);
      gl.uniform3f(sk.uR, v.r.x, v.r.y, v.r.z); gl.uniform3f(sk.uU, v.u.x, v.u.y, v.u.z); gl.uniform3f(sk.uF, v.f.x, v.f.y, v.f.z);
      gl.uniform3f(sk.uEyeB, v.eye.x, v.eye.y, v.eye.z); gl.uniform3f(sk.uSunB, v.sun.x, v.sun.y, v.sun.z);
      gl.uniform4f(sk.uProj, ...proj); gl.uniform1f(sk.uDay, map); gl.uniform4f(sk.uAir, ...air);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);                    // the feathered limb goes over the line of air behind it
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(shader.prog);
    gl.bindVertexArray(mesh.vao);
    bind(8, tex.height); bind(9, tex.slope); bind(10, tex.color); bind(4, tex.tone);
    const relief = reliefAt ? Math.min(1, (t0 - reliefAt) / RELIEF_MS) : 0;
    gl.uniform4f(u.uProj, ...proj);
    gl.uniform2f(u.uDepth, (far + near) / (far - near), (-2 * far * near) / (far - near));
    gl.uniform1f(u.uRelief, relief);
    gl.uniform1f(u.uMap, map);
    gl.uniform1f(u.uReal, light.realistic ? 1 : 0);
    gl.uniform1f(u.uSunlit, light.sunlit);
    gl.uniform1f(u.uPxRad, 1 / (v.k * v.dpr));
    gl.uniform4f(u.uAir, ...air);

    const kmPx = MARS_RADIUS_M / 1000 / (v.k * v.dpr);   // km of ground per pixel, per radius of distance
    drawn = 0;
    finest = 0;
    let fading = relief > 0 && relief < 1;
    const ax = new Float32Array(9);
    type Hit = { node: TileNode; uv: UVSubset } | null;
    /** the best tile in place for `id`, and the best under it, both as parts of the drawn patch `t`. */
    const layers = (s: TileStreamer, id: TileId, t: TileId): [Hit, Hit] => {
      const at = (h: Hit): Hit => { const uv = h && uvSubsetIn(h.node.id, t); return h && uv ? { node: h.node, uv } : null; };
      const a = s.drawableFor(id), up = a && a.node.fade(t0) < 1 ? parentOf(a.node.id) : null;
      if (a?.node.state === NodeState.FADING) fading = true;
      if (a) a.node.lastUsedMs = t0;
      return [at(a), at(up ? s.drawableFor(up) : null)];
    };
    const foot = crew && beside ? landers!.feet().find((q) => q.c === beside.c) : undefined, held = foot ? footing(craftSizeM(foot.c, MARS_SET), meshStepM(tiles, foot.c, MARS_SET)) : null;
    const grainW = beside ? Math.max(0, Math.min(1, (GRAIN_ALT_M - altM) / (GRAIN_ALT_M * 0.6))) : 0;
    const lod = (texels: number): number => Math.max(0, Math.log2(texels / PATCH_SEGS));
    tiles.sort((a, b) => a.dist - b.dist);    // near to far: the depth test then rejects most hidden ground before its shader runs
    for (const t of tiles) {
      const f = t.frame, rel = { x: f.c.x - v.eye.x, y: f.c.y - v.eye.y, z: f.c.z - v.eye.z };
      gl.uniform3f(u.uCam, D(rel, v.r), D(rel, v.u), D(rel, v.f));
      ax[0] = D(f.e, v.r); ax[1] = D(f.e, v.u); ax[2] = D(f.e, v.f);
      ax[3] = D(f.n, v.r); ax[4] = D(f.n, v.u); ax[5] = D(f.n, v.f);
      ax[6] = D(f.c, v.r); ax[7] = D(f.c, v.u); ax[8] = D(f.c, v.f);
      gl.uniformMatrix3fv(u.uAxes, false, ax);
      gl.uniform4f(u.uPatch, f.lon0, f.lat0, f.half, f.half * 0.05);
      gl.uniform1f(u.uHLodG, lod((f.half * MARS_HEIGHT.W) / Math.PI));
      gl.uniform3f(u.uSun, D(f.e, v.sun), D(f.n, v.sun), D(f.c, v.sun));
      gl.uniform3f(u.uEye, -D(rel, f.e), -D(rel, f.n), -D(rel, f.c));
      gl.uniform2f(u.uNearFar, t.dist * kmPx < 3.4 ? 1 : 0, (t.dist + f.half * 3) * kmPx > 0.9 ? 1 : 0);
      const g = grainW > 0 && t.dist * MARS_RADIUS_M < 1500 ? groundOffsetM(beside!.c.lon, beside!.c.lat, (f.lon0 * 180) / Math.PI, (f.lat0 * 180) / Math.PI, MARS_RADIUS_M) : null;
      // (its own stretch of the pattern for each site, or every craft would stand among the same stones)
      gl.uniform4f(u.uGrain, g ? g.e + Math.round((beside!.c.lon * 97) % 400) : 0, g ? g.n + Math.round((beside!.c.lat * 97) % 400) : 0, g ? Math.cos((beside!.c.lat * Math.PI) / 180) * MARS_RADIUS_M : 0, g ? grainW : 0);
      // the plane under the craft's feet
      const o = foot && t.dist * MARS_RADIUS_M < 3000 ? groundOffsetM((f.lon0 * 180) / Math.PI, (f.lat0 * 180) / Math.PI, foot.c.lon, foot.c.lat, MARS_RADIUS_M) : null, rim = o ? f.half * MARS_RADIUS_M + held![1] : 0;
      if (o && Math.abs(o.e) < rim && Math.abs(o.n) < rim) {
        const c = Math.cos((foot!.c.lat * Math.PI) / 180);
        gl.uniform4f(u.uFootA, (o.e * c) / Math.max(1e-6, Math.cos(f.lat0)), o.n, held![0], held![1]);
        gl.uniform4f(u.uFootB, foot!.h / MARS_RADIUS_M, foot!.ge / MARS_RADIUS_M, foot!.gn / MARS_RADIUS_M, c * MARS_RADIUS_M);
      } else gl.uniform4f(u.uFootB, 0, 0, 0, 0);
      // the ground
      const hz = heightLevelOf(t.id), [ga, gb] = hz ? layers(grounds, ancestor(t.id, hz), t.id) : [null, null];
      const pa = ga?.node.payload as Ground | undefined, pb = gb?.node.payload as Ground | undefined;
      bind(0, pa ? pa.h : noHeight); bind(1, pa ? pa.s : none); bind(2, pb ? pb.h : noHeight); bind(3, pb ? pb.s : none);
      gl.uniform4f(u.uAtA, ga?.uv.offsetU ?? 0, ga?.uv.offsetV ?? 0, ga?.uv.scale ?? 1, ga ? ga.node.fade(t0) : 0);
      gl.uniform4f(u.uAtB, gb?.uv.offsetU ?? 0, gb?.uv.offsetV ?? 0, gb?.uv.scale ?? 1, gb ? gb.node.fade(t0) : 0);
      gl.uniform4f(u.uHgt, (pa?.tile.baseM ?? 0) / MARS_RADIUS_M, (pb?.tile.baseM ?? 0) / MARS_RADIUS_M, lod(TILE_PX * (ga?.uv.scale ?? 1)), lod(TILE_PX * (gb?.uv.scale ?? 1)));
      // the pictures. One with gaps (no orbiter picture there) shows what lies under it
      const [a, b0] = layers(pictures, t.id, t.id), ca = a?.node.payload as Pic | undefined;
      let b = b0;
      if (a && !b && ca!.grey) { const c = pictures.drawableFor(ancestor(a.node.id, COLOUR_MAX_LEVEL)), uv = c && uvSubsetIn(c.node.id, t.id); if (c && uv) { b = { node: c.node, uv }; c.node.lastUsedMs = t0; } }
      const cb = b?.node.payload as Pic | undefined;
      bind(5, ca ? ca.t : none); bind(6, cb ? cb.t : none);
      gl.uniform4f(u.uUvA, a?.uv.offsetU ?? 0, a?.uv.offsetV ?? 0, a?.uv.scale ?? 1, 0);
      gl.uniform4f(u.uUvB, b?.uv.offsetU ?? 0, b?.uv.offsetV ?? 0, b?.uv.scale ?? 1, 0);
      gl.uniform4f(u.uPic, a ? a.node.fade(t0) : 0, b ? b.node.fade(t0) : 0, ca?.grey ?? 0, cb?.grey ?? 0);
      const sharp = (h: Hit): number => (h && h.node.id.level > 15 ? h.node.fade(t0) : 0);
      const close = g ? patchOf(t.id) : null, mid = close ? closeMiddle(close) : null;
      gl.uniform4f(u.uSharp, mid ? mid.lon - f.lon0 : 0, mid ? mid.lat - f.lat0 : 0, CLOSE_HALF, mid ? Math.max(sharp(a), sharp(b)) : 0);
      if (a && a.node.id.level > finest) finest = a.node.id.level;
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
      drawn++;
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    if (crew) landers!.draw(crew);
    if (smooth) soft.show(W, H);
    sawClose = finest > COLOUR_MAX_LEVEL;
    sawClosest = finest > CTX_MAX_LEVEL;
    frameMs = deps.now() - t0;
    return fading || pictures.inflightCount > 0 || grounds.inflightCount > 0 || !!landers?.loading;
  }

  /** does any corner or edge of the picture look past the ground? */
  function seesSky(v: MoonView, p: readonly [number, number, number, number]): boolean {
    for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 1], [0, -1], [-1, 0], [1, 0]]) {
      const a = (x - p[2]) / p[0], b = (y - p[3]) / p[1], d = { x: v.f.x + v.r.x * a + v.u.x * b, y: v.f.y + v.r.y * a + v.u.y * b, z: v.f.z + v.r.z * a + v.u.z * b };
      const l = Math.hypot(d.x, d.y, d.z), along = -D(v.eye, d) / l, off = D(v.eye, v.eye) - along * along;
      if (along <= 0 || off > 0.9955) return true;           // past the lowest ground on the planet
    }
    return false;
  }

  return {
    render,
    get ready() { return colorReady && shader.built && !disposed && !gl.isContextLost(); },
    heightM: (lon, lat) => heightAt(lon, lat, deps.now(), true),
    standing: (c) => landers?.standing(c) ?? 0,
    credits() {
      return [
        ...(sawClosest ? [{ text: "The ground round this craft: HiRISE, NASA/JPL-Caltech/University of Arizona, put on the map by USGS (astrogeo-ard on AWS Open Data). Laid in place and evened out by us" }] : []),
        ...(sawClose ? [{ text: "Mars close up: Context Camera, NASA/JPL-Caltech/MSSS, joined in the MESA Mars mosaic (Mitchell et al. 2026, CC BY 4.0). Evened out by us" }] : []),
        { text: "Mars color: Viking Orbiter, NASA/JPL/USGS (MDIM 2.1). Tinted by us toward what an eye would see" },
        { text: "Mars heights: MESA Mars elevation model (CC BY 4.0). A computer's estimate from the pictures, set to NASA's laser heights (MOLA)" },
        { text: "MESA was accessed at registry.opendata.aws/mesa-mars-dem, Viking tiles at NASA Mars Trek" },
      ];
    },
    stats(): MarsGlobeStats {
      const count = (s: TileStreamer): number => { let n = 0; s.nodes.forEach((q) => { if (q.drawable) n++; }); return n; };
      return { ready: colorReady, relief: reliefAt > 0, tilesDrawn: drawn, tilesResident: count(pictures), tilesLoading: pictures.inflightCount, finestLevel: finest, heightsResident: count(grounds), heightsLoading: grounds.inflightCount, frameMs, failures, plain: false };
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      abort.abort();
      landers?.dispose();
      soft.drop();
      pictures.dispose();
      grounds.dispose();
      kit.dispose();
      mesh.dispose();
      shader.dispose();
      sky.dispose();
      gl.deleteBuffer(skyVbo);
      gl.deleteVertexArray(skyVao);
      grid = null;
      dead.clear();
    },
  };
}

/** The worker that makes the tiles. */
export function tileMaker(base = MARS_BASE): { make: MarsTileMaker; close(): void } {
  const worker = new Worker(new URL("./marsTileWorker.ts", import.meta.url), { type: "module" });
  const open = new Map<number, { ok: (d: never) => void; no: (e: Error) => void }>();
  let seq = 0;
  const full = (path: string): string => new URL(path, location.href).href, one = `${base}levels/0_0.bin`;
  worker.postMessage({ levels: full(versioned(`${base}levels.bin`)), base: full(base), tail: versioned(one).slice(one.length) } satisfies MarsMaps);
  worker.onmessage = (ev: MessageEvent<{ id: number; data?: unknown; empty?: true; error?: string }>) => {
    const j = open.get(ev.data.id);
    if (!j) return;
    open.delete(ev.data.id);
    if (ev.data.error) j.no(new Error(ev.data.error)); else j.ok((ev.data.empty ? null : ev.data.data) as never);
  };
  worker.onerror = (e) => { for (const j of Array.from(open.values())) j.no(new Error(e.message || "the tile worker stopped")); open.clear(); };
  const make = (kind: "picture" | "height", t: TileId, signal: AbortSignal): Promise<never> => new Promise((ok, no) => {
    if (signal.aborted) { no(new Error("aborted")); return; }
    const id = ++seq;
    open.set(id, { ok, no });
    signal.addEventListener("abort", () => { if (open.delete(id)) { worker.postMessage({ id, cancel: true }); no(new Error("aborted")); } }, { once: true });
    worker.postMessage({ id, kind, t });
  });
  return { make: make as MarsTileMaker, close() { worker.terminate(); open.clear(); } };
}

/** The browser wiring. Null where WebGL2 is missing: the caller then keeps the old CPU path. */
export function mountMarsGlobe(onUpdate: () => void): (MarsGlobe & OnCanvas) | null {
  return mountGlobe("marsGlobe", "Mars", onUpdate, (deps) => {
    const maker = tileMaker();
    try {
      const globe = createMarsGlobe({ ...deps, make: maker.make }), dispose = globe.dispose.bind(globe);
      return Object.assign(globe, { dispose() { dispose(); maker.close(); } });
    } catch (err) {
      maker.close();
      throw err;
    }
  });
}

// ── Law IV budget declaration ───────────────────────────────────────────────
// Pinned maps: colour and tone 4096x2048 RGBA + mips 44.7 MB each, slopes 22.4, height 5.6 = 117 MB. Pictures: up to ~260 on
// screen and their ancestors at 0.26 MB, heights ~60 at 0.36: about 90 MB, tileCore evicts at its own device budget. Drawing
// buffer (no multisampling) at 1440x900 x2: ~42 MB. In the worker: at most 64 picture and 20 height blocks, 36 MB.
export const maxFeatures = 260;
export const vramBudget = 250; // MB
