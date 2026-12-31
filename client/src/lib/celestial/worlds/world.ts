// world: what a planet or moon hands to worldGlobe.ts to be drawn. ONE FILE A BODY: its maps, its look (a GLSL function),
// its air, its rings, where everything came from. To add a body: put it in the body registry (spaceFrame.ts), write
// worlds/<id>.ts, list it in worlds/index.ts. Nothing else in the space view has to know it.

export interface WorldMap {
  /** 1024 wide, fetched as soon as the body is worth a globe. */
  small: string;
  /** up to 4096 wide, fetched once it fills a good part of the window. */
  large?: string;
}
export interface WorldRings {
  /** one row of pixels: colour, and in alpha how much light it stops when looked at straight on. */
  strip: string;
  /** where the strip starts and ends, in the planet's equatorial radii. */
  inner: number;
  outer: number;
  /** ringlets finer than the strip are drawn close up (made up; the credits say so). */
  fine?: boolean;
}
export interface World {
  id: string;
  /** how much shorter the axis is than the equator: Saturn 0.098. */
  flat?: number;
  /** or, for a body that isn't round at all: its three half-lengths, in the radius the registry gives (longitude 0, 90 east, pole). */
  axes?: readonly [number, number, number];
  map: WorldMap;
  /** a grey map of heights without the planet-wide shape, 128 = level, 0 and 255 = `m` metres down and up. Needs ROCK_GLSL. */
  high?: { file: string; m: number };
  /** draws the made-up small craters of ROCK_GLSL. */
  pits?: boolean;
  /** GLSL. Must define `void surface(inout Spot s)`. See SPOT_GLSL for what it is given and what it sets. */
  glsl: string;
  /** the glow past the edge: colour (0..1), how fast it thins (radii), how bright. */
  air?: { color: readonly [number, number, number]; h: number; bright: number };
  rings?: WorldRings;
  /** how a flight arrives: at least this far off the plane of its rings, with room for this many radii in the window. */
  view?: { offPlaneDeg: number; reach: number };
  /** lowest camera height, radii: below it there is nothing more to see. */
  lowest: number;
  /** its clouds move: the view keeps drawing while it is big enough to see that. */
  moves?: boolean;
  credits: readonly { text: string; short?: string }[];
}

/** What `surface` is given and what it sets. Lengths are in the body's equatorial radii, angles in radians. */
export const SPOT_GLSL = `
struct Spot {
  vec3 p;        // the place, body axes: x at longitude 0, z the north pole
  vec3 n;        // outward direction; a rough body may bend it
  float lon, lat;
  float foot;    // how wide one screen pixel is there
  float mu;      // 1 looking straight down on it, 0 at the edge of the disc
  vec3 color;    // OUT: its colour in plain white light, linear
  vec3 glow;     // OUT: light of its own, linear
  float limb;    // OUT: how the light falls off toward the edge: 1 = a dusty ball, 0.5 = bright to the edge
};`;

/** Shared helpers: colours, the map, tiling noise. */
export const KIT_GLSL = `
const float PI=3.14159265;
vec3 lin(vec3 c){ return pow(c,vec3(2.2)); }
float sat(float v){ return clamp(v,0.,1.); }
// the planet-wide map at a longitude and latitude, softened to the pixel's own size (stretched toward the poles and the edge)
vec3 mapAt(float lon,float lat,float foot,float mu){
  vec2 uv=vec2(lon/(2.*PI)+.5,.5-lat/PI);
  float c=max(cos(lat),.015);
  vec2 du=vec2(foot/(2.*PI*c),0.), dv=vec2(0.,foot/(PI*max(sqrt(mu),.2)));
  vec3 k=textureGrad(uMapS,uv,du,dv).rgb;
#ifdef LARGE
  if(uLarge>0.) k=mix(k,textureGrad(uMapL,uv,du,dv).rgb,uLarge);
#endif
  return lin(k);
}
// tiling noise, 0..1: r and g two unrelated cloudy patterns, b and a a swirling push (0.5 = none)
// only the large swirls of the push: the small ones would tear the edge of a cloud to threads
vec2 pushAt(vec2 q,float foot){ return (textureLod(uNoise,q,max(3.6,log2(foot*512.))).ba-.5)*1.7; }
vec4 noiseAt(vec2 q,float foot){ return textureLod(uNoise,q,max(0.,log2(foot*${512}.))); }
`;

/** Gas planets: bands that slide past each other and curl. Needs `float wind(float latDeg)`, metres a second, east positive;
 *  FAST, how many radians a second on screen one metre a second is; CURL, how much the edges of the bands roll up. */
export const GAS_GLSL = `
// Two copies of the map, each carried along by the wind and swapped for a fresh one while the other shows: the clouds
// stream for ever, and nothing is ever stretched for more than one turn of the clock.
vec3 clouds(inout Spot s,float curl,out float edge){
  const float T=14.;
  float la=degrees(s.lat), w=wind(la)*FAST/max(cos(s.lat),.12);
  float shear=(wind(la+1.2)-wind(la-1.2))*FAST;
  edge=sat(abs(shear)*60.);
  float a=fract(uTime/T), b=fract(a+.5), k=abs(1.-2.*a);
  vec3 c=vec3(0.);
  for(int i=0;i<2;i++){
    float ph=(i==0?a:b)-.5, W=i==0?1.-k:k;
    if(W<.004) continue;
    float lon=s.lon-w*T*ph;
    // the push of the eddies, bigger where one band rubs on the next
    vec2 q=vec2(lon*3.5,s.lat*7.)*.5;
    vec2 v=pushAt(q,s.foot*3.5)+.42*pushAt(q*3.1+.37,s.foot*11.)+.16*pushAt(q*9.3+.71,s.foot*33.);
    v*=curl*(.35+edge)*smoothstep(1.5,1.15,abs(s.lat));
    c+=W*mapAt(lon+v.x*(.6+ph),s.lat+v.y*.5*(.6+ph),s.foot,s.mu);
  }
  return c;
}
// finer streaks than the map holds, pulled out along the wind; only as close as they can be seen
float streaks(Spot s,float scale){
  float w=wind(degrees(s.lat))*FAST/max(cos(s.lat),.12), n=0., amp=.5, f=scale;
  const float T=14.; float a=fract(uTime/T), b=fract(a+.5), k=abs(1.-2.*a);
  float cap=smoothstep(1.05,1.25,abs(s.lat));
  for(int o=0;o<3;o++){
    float show=smoothstep(.35,.06,s.foot*f);
    if(show<=0.) break;
    for(int i=0;i<2;i++){
      float ph=(i==0?a:b)-.5, W=i==0?1.-k:k;
      vec2 q=mix(vec2((s.lon-w*T*ph)*f*.3,s.lat*f),s.p.xy*f*.6,cap);
      vec2 z=pushAt(q*.21,s.foot*f*.21);
      n+=W*show*amp*(noiseAt(q+z*(1.1+ph),s.foot*f).r-.5);
    }
    f*=3.7; amp*=.72;
  }
  return n;
}`;


/** Solid ground: `ground` bends the light by the measured heights (World.high), `pits` adds craters finer than any map holds
 *  (made up; the credits say so). `rock` is both, the usual way. */
export const ROCK_GLSL = `
vec3 bend(vec3 n,vec3 slope){ return normalize(n-(slope-n*dot(slope,n))); }
#ifdef HIGH
float highAt(float lon,float lat,float lod){ return textureLod(uHigh,vec2(lon/(2.*PI)+.5,.5-lat/PI),lod).r; }
vec3 ground(Spot s,float k){
  float c=max(cos(s.lat),.05), e=max(.0031,s.foot), lod=max(0.,log2(s.foot/.0031));
  float x=highAt(s.lon+e/c,s.lat,lod)-highAt(s.lon-e/c,s.lat,lod), y=highAt(s.lon,min(s.lat+e,1.569),lod)-highAt(s.lon,max(s.lat-e,-1.569),lod);
  float g=k*uHighK/e;                              // (tex*2-1)*metres/radius over a step of 2e
  vec3 E=vec3(-sin(s.lon),cos(s.lon),0.), N=cross(s.p/length(s.p),E);
  return E*(x*g)+N*(y*g);
}
#else
vec3 ground(Spot s,float k){ return vec3(0.); }
#endif
// craters on three planes, blended: rg = slope, b = brightness of the ground thrown out, from big (f) to small
vec3 pits(Spot s,float f,float depth,out float fresh){
  vec3 w=pow(abs(s.p)/length(s.p),vec3(6.)); w/=w.x+w.y+w.z;
  vec3 g=vec3(0.); fresh=0.; float amp=1.;
  for(int i=0;i<4;i++){
    float show=smoothstep(.10,.02,s.foot*f); if(show<=0.) break;
    float l=max(0.,log2(s.foot*f*512.)-.5);
    vec3 q=s.p*f+float(i)*.37;
    if(w.x>.02){ vec3 a=textureLod(uPits,q.yz,l).rgb; vec2 d=(a.rg-.5)*4.; g+=w.x*show*amp*vec3(0.,d); fresh+=w.x*show*amp*(a.b-.5); }
    if(w.y>.02){ vec3 a=textureLod(uPits,q.xz+.5,l).rgb; vec2 d=(a.rg-.5)*4.; g+=w.y*show*amp*vec3(d.x,0.,d.y); fresh+=w.y*show*amp*(a.b-.5); }
    if(w.z>.02){ vec3 a=textureLod(uPits,q.xy+.25,l).rgb; vec2 d=(a.rg-.5)*4.; g+=w.z*show*amp*vec3(d,0.); fresh+=w.z*show*amp*(a.b-.5); }
    f*=4.7; amp*=.82;
  }
  return g*depth;
}
// c: the ground's colour. high: how strong the measured heights show, f: where the made-up craters start (tiles a radius)
void rock(inout Spot s,vec3 c,float high,float f,float depth){
  float fresh; vec3 g=ground(s,high)+pits(s,f,depth,fresh);
  float z=noiseAt(s.p.xy*f*.31+s.p.z*f*.17,s.foot*f*.35).r-.5;
  s.n=bend(s.n,g); s.color=c*(1.+fresh*.5+z*.22); s.limb=.58;
}`;
