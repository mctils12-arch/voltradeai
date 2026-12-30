// Neptune: the map made from Voyager 2's pictures of 1989, in the paler blue the 2024 reprocessing found (Irwin et al.),
// white methane clouds, dark spots, and winds that blow against its turning, the fastest measured anywhere (Sromovsky 1993).
import { GAS_GLSL, type World } from "./world.ts";

export const NEPTUNE_FAST = 2500;
const R_KM = 24_764;
export const NEPTUNE: World = {
  id: "neptune",
  flat: 0.0171,
  map: { small: "neptune_s.webp", large: "neptune_l.webp" },
  glsl: `
const float FAST=${(NEPTUNE_FAST / 24_764_000).toExponential(4)};
float wind(float la){ float a=abs(la); return -390.*exp(-pow(a/32.,2.))+240.*exp(-pow((a-72.)/13.,2.)); }
${GAS_GLSL}
void surface(inout Spot s){
  float edge; vec3 c=clouds(s,.05,edge);
  float n=streaks(s,9.);
  c*=1.+n*.22;
  // thin white methane clouds, pulled out along the wind
  // wisps: thin where they start, white where they pile up, combed out along the wind
  float w=wind(degrees(s.lat))*FAST/max(cos(s.lat),.2), lon=s.lon-w*mod(uTime,600.);
  vec2 q=vec2(lon*.55,s.lat*5.); q+=pushAt(q*.7,s.foot*3.5)*.35;
  float v=noiseAt(q,s.foot*5.).g*.72+noiseAt(q*vec2(2.,7.)+.3,s.foot*35.).r*.28, belt=exp(-pow((degrees(s.lat)+34.)/12.,2.))+.7*exp(-pow((degrees(s.lat)-28.)/10.,2.));
  c=mix(c,vec3(.92,.96,1.),pow(smoothstep(.54,.86,v*(.62+.44*belt)),1.6)*.95);
  s.color=c*1.15; s.limb=.86;
}`,
  air: { color: [0.42, 0.70, 0.98], h: 0.0044, bright: 0.65 },
  rings: { strip: "neptune_rings.webp", inner: 40_500 / R_KM, outer: 63_700 / R_KM },
  view: { offPlaneDeg: 14, reach: 1.25 },
  lowest: 0.09,
  moves: true,
  credits: [{ text: `Neptune: map by solarsystemscope.com (CC BY 4.0) from NASA's Voyager 2 pictures of 1989, in the paler blue found in 2024. Its dust rings stand where they were measured but are drawn brighter than real. The clouds move ${NEPTUNE_FAST.toLocaleString("en-US")} times faster than real`, short: "solarsystemscope.com CC BY 4.0, NASA" }],
};
