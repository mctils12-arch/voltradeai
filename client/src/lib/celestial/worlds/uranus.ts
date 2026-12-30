// Uranus: a nearly blank pale ball lying on its side, with the hood over the pole that faces the Sun now, a few white
// clouds, and its narrow dark rings (radii and widths: French et al. 1991; drawn brighter than they are, or nobody would see
// them). Winds after Sromovsky 2015, rounded.
import { GAS_GLSL, type World } from "./world.ts";

export const URANUS_FAST = 4000;
const R_KM = 25_559;
export const URANUS: World = {
  id: "uranus",
  flat: 0.0229,
  map: { small: "uranus_s.webp" },
  glsl: `
const float FAST=${(URANUS_FAST / 25_559_000).toExponential(4)};
float wind(float la){ float a=abs(la); return -55.*exp(-pow(a/22.,2.))+235.*exp(-pow((a-60.)/20.,2.)); }
${GAS_GLSL}
void surface(inout Spot s){
  float edge; vec3 c=mapAt(s.lon,s.lat,s.foot,s.mu);
  float n=streaks(s,7.);
  c*=1.+n*.09+(noiseAt(vec2(.4,s.lat*1.6),s.foot*1.6).r-.5)*.07;
  // a handful of bright clouds near 30 to 45 north, as Hubble and Webb keep finding them
  // wisps: thin where they start, white where they pile up, combed out along the wind
  float w=wind(degrees(s.lat))*FAST/max(cos(s.lat),.2), lon=s.lon-w*mod(uTime,600.);
  vec2 q=vec2(lon*.6,s.lat*4.); q+=pushAt(q*.7,s.foot*3.)*.3;
  float v=(noiseAt(q,s.foot*4.).g*.75+noiseAt(q*vec2(2.,6.)+.3,s.foot*24.).r*.25)*exp(-pow((degrees(s.lat)-36.)/9.,2.));
  c=mix(c,vec3(.93,.98,1.),pow(smoothstep(.52,.82,v),1.5)*.7);
  s.color=c*1.12; s.limb=.86;
}`,
  air: { color: [0.62, 0.88, 0.92], h: 0.0042, bright: 0.6 },
  rings: { strip: "uranus_rings.webp", inner: 41_000 / R_KM, outer: 52_000 / R_KM },
  view: { offPlaneDeg: 14, reach: 1.25 },
  lowest: 0.09,
  moves: true,
  credits: [{ text: `Uranus: drawn after Voyager 2, Hubble and Webb pictures; there is no full map of it. Its rings stand where they were measured but are drawn brighter than real. The clouds move ${URANUS_FAST.toLocaleString("en-US")} times faster than real`, short: "Uranus drawn after NASA pictures" }],
};
