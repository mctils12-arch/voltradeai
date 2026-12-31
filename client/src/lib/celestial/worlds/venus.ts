// Venus: the cream-white clouds the eye sees, racing round it in four days; they clear as you come down, to the ground
// Magellan mapped by radar. Clouds after the ultraviolet pictures of Mariner 10 and Akatsuki, drawn.
import { ROCK_GLSL, type World } from "./world.ts";

export const VENUS_FAST = 2500;
export const VENUS: World = {
  id: "venus",
  map: { small: "venus_s.webp", large: "venus_l.webp" },
  high: { file: "venus_h.webp", m: 3894 },
  pits: true,
  glsl: `${ROCK_GLSL}
void surface(inout Spot s){
  float clear=smoothstep(1.7,.6,uDist-1.);
  vec3 up=s.n, g=vec3(0.);
  if(clear>0.){
    g=mapAt(s.lon,s.lat,s.foot,s.mu)*1.2;
    rock(s,g,3.,46.,.1); g=s.color;
  }
  // clouds: swept back from the equator into a sideways Y, streaked along the wind, a hood at each pole
  float a=abs(s.lat), turn=uTime*${((100 / 6_051_800) * VENUS_FAST).toExponential(4)};
  float lon=s.lon+turn+a*a*1.5;                       // they blow west
  vec2 q=vec2(lon*.32,s.lat*1.5); q+=pushAt(q*.6,s.foot*1.6)*.28;
  float n=noiseAt(q,s.foot*1.6).r*.55+noiseAt(q*vec2(2.,5.)+.4,s.foot*8.).g*.30+noiseAt(q*vec2(5.,16.)+.7,s.foot*24.).r*.15;
  float dark=smoothstep(.36,.66,n)*smoothstep(1.35,.8,a);
  vec3 c=mix(vec3(.93,.83,.62),vec3(.74,.57,.34),dark*.62);
  c=mix(c,vec3(.97,.92,.78),smoothstep(.95,1.25,a)*.7);
  float see=clear*mix(.35,1.,s.mu);
  s.color=mix(c*1.05,g,see); s.n=normalize(mix(up,s.n,see)); s.limb=mix(.82,.62,see);
}`,
  air: { color: [0.98, 0.90, 0.70], h: 0.006, bright: 0.8 },
  lowest: 0.05,
  moves: true,
  credits: [{ text: `Venus: its clouds drawn after ultraviolet pictures and moving at the measured wind, ${VENUS_FAST.toLocaleString("en-US")} times faster than real. Close up they clear, to the ground NASA's Magellan mapped by radar, 1990 to 1994 (USGS, public domain); its orange is the usual one, not what the eye would see`, short: "NASA, USGS" }],
};
