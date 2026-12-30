// Saturn: banded haze with the hexagon at its north pole, and the rings: a strip of 2,048 steps lined up on the published
// edges, lit from the side the Sun is on, dark in the planet's shadow, throwing theirs on the clouds.
// Winds after Garcia-Melendo 2011 and Sanchez-Lavega 2000, rounded. Hexagon: Cassini, 78 degrees north, sides about 9,000 miles.
import { GAS_GLSL, type World } from "./world.ts";

export const SATURN_FAST = 3000;
const R_KM = 60_268;
export const SATURN: World = {
  id: "saturn",
  flat: 0.09796,
  map: { small: "saturn_s.webp", large: "saturn_l.webp" },
  glsl: `
const float FAST=${(SATURN_FAST / 60_268_000).toExponential(4)};
float jet(float la,float at,float w,float v){ float d=(la-at)/w; return v*exp(-d*d); }
float wind(float la){
  return jet(la,0.,17.,400.)+jet(la,8.,5.,30.)+jet(la,-8.,5.,30.)+jet(la,47.,3.,100.)+jet(la,60.5,3.,95.)+jet(la,77.5,2.,105.)+jet(la,-42.,3.,85.)+jet(la,-59.,3.,95.)+jet(la,-74.,3.,80.)
    -jet(la,35.,4.,18.)-jet(la,-35.,4.,18.)-jet(la,54.,3.,10.);
}
${GAS_GLSL}
void surface(inout Spot s){
  float edge; vec3 c=clouds(s,.05,edge);
  float la=degrees(s.lat), l=dot(c,vec3(.3,.59,.11));
  // thin bands the map is too soft to hold, each at its own latitude
  float bands=(noiseAt(vec2(.31,s.lat*1.9),s.foot*1.9).r-.5)*.30+(noiseAt(vec2(.77,s.lat*6.1),s.foot*6.1).r-.5)*.20;
  float n=streaks(s,17.);
  c*=1.+bands*1.25+n*.5;
  c=mix(c,c*vec3(1.05,.95,.78),sat(-bands*2.6));
  if(la>66.){
    // the hexagon: a jet stream with six bends that stands still in Saturn's own time
    float co=90.-la, th=mod(s.lon+.35,PI/3.)-PI/6., side=11.4*cos(PI/6.)/cos(th), h=mix(12.,side,.72), e=co-h;
    float line=exp(-pow(e/.55,2.)), inner=smoothstep(.5,-.8,e);
    float sw=textureLod(uNoise,s.p.xy*1.6+vec2(uTime*.0012,0.),max(2.6,log2(s.foot*1.6*512.))).g-.5;
    c*=1.-.22*line; c*=1.+.20*exp(-pow((e-1.3)/.7,2.));
    c=mix(c,c*vec3(1.02,.90,.66)*(1.+sw*.5),inner*.8);
    c*=1.-.62*smoothstep(1.7,.6,co)+.35*exp(-pow((co-2.1)/.5,2.));        // the storm's eye right at the pole
  }
  s.color=c*1.04; s.limb=.94;
}`,
  air: { color: [0.92, 0.80, 0.56], h: 0.0036, bright: 0.5 },
  rings: { strip: "saturn_rings.webp", inner: 66_900 / R_KM, outer: 140_500 / R_KM, fine: true },
  view: { offPlaneDeg: 17, reach: 1.55 },
  lowest: 0.07,
  moves: true,
  credits: [{ text: `Saturn and its rings: maps by solarsystemscope.com (CC BY 4.0) from NASA's Cassini pictures, rings lined up on their measured edges. The clouds move at the measured winds, ${SATURN_FAST.toLocaleString("en-US")} times faster than real; thin bands, the polar hexagon's inside and the finest ringlets are drawn`, short: "solarsystemscope.com CC BY 4.0, NASA" }],
};
