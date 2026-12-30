// Jupiter: Cassini's map, its bands carried along by the real winds (sped up), the Great Red Spot turning, finer streaks
// close up. Winds: the jets' places and speeds after Hubble and Cassini cloud tracking (Porco 2003, Tollefson 2017), rounded.
import { GAS_GLSL, type World } from "./world.ts";

/** How much faster than real the clouds move on screen. */
export const JUPITER_FAST = 9000;
export const JUPITER: World = {
  id: "jupiter",
  flat: 0.0649,
  map: { small: "jupiter_s.webp", large: "jupiter_l.webp" },
  glsl: `
const float FAST=${(JUPITER_FAST / 71_492_000).toExponential(4)};
float jet(float la,float at,float w,float v){ float d=(la-at)/w; return v*exp(-d*d); }
float wind(float la){                       // metres a second, east positive
  return jet(la,7.,4.5,105.)+jet(la,-7.,4.5,125.)+jet(la,0.,4.,55.)+jet(la,24.,2.2,140.)+jet(la,17.5,2.4,-28.)+jet(la,31.,2.6,-22.)+jet(la,35.5,2.,28.)
    +jet(la,42.5,2.2,22.)+jet(la,48.,2.2,28.)+jet(la,57.,2.4,20.)+jet(la,66.,2.6,22.)+jet(la,-19.5,2.6,-58.)+jet(la,-27.,2.4,42.)+jet(la,-32.,2.,-20.)
    +jet(la,-36.5,2.2,36.)+jet(la,-43.5,2.2,38.)+jet(la,-53.,2.4,34.)+jet(la,-61.,2.4,26.);
}
${GAS_GLSL}
const vec2 GRS=vec2(-.853,-.391);           // where the Great Red Spot is in the map
void surface(inout Spot s){
  Spot k=s;
  // the Spot: a storm one and a half Earths wide that turns anticlockwise once in about four days
  vec2 d=vec2(mod(s.lon-GRS.x+PI,2.*PI)-PI,s.lat-GRS.y)*vec2(cos(GRS.y),1.)/vec2(.155,.088);
  float r=length(d), in1=smoothstep(1.35,.75,r);
  float edge; vec3 c=in1<1.?clouds(k,.075,edge):vec3(0.);
  if(in1>0.){
    const float T=16.; float a=fract(uTime/T), b=fract(a+.5), w=abs(1.-2.*a); vec3 g=vec3(0.);
    for(int i=0;i<2;i++){
      float ph=(i==0?a:b)-.5, an=-1.5*ph*(1.-.45*r)*smoothstep(1.5,.6,r), cs=cos(an), sn=sin(an);
      vec2 e=mat2(cs,sn,-sn,cs)*d*vec2(.155,.088)/vec2(cos(GRS.y),1.);
      g+=(i==0?1.-w:w)*mapAt(GRS.x+e.x,GRS.y+e.y,s.foot,s.mu);
    }
    c=mix(c,g,in1);
  }
  float n=streaks(k,26.)*(1.-.6*in1), l=dot(c,vec3(.3,.59,.11));
  // light streaks go to cream, dark ones to rust, stronger where a band is busy
  c*=1.+n*(.55+.5*l);
  c=mix(c,c*vec3(1.10,.96,.80),sat(-n*1.4)); 
  s.color=c*1.2; s.limb=.94;
}`,
  air: { color: [0.86, 0.72, 0.58], h: 0.0022, bright: 0.55 },
  lowest: 0.06,
  moves: true,
  credits: [{ text: `Jupiter: map by solarsystemscope.com (CC BY 4.0) from NASA's Cassini pictures of December 2000. The clouds move at the measured winds, ${JUPITER_FAST.toLocaleString("en-US")} times faster than real; streaks finer than about 70 miles are drawn, and so are the poles`, short: "solarsystemscope.com CC BY 4.0, NASA" }],
};
