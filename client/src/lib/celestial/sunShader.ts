// sunShader: how the Sun looks (GLSL ES 3.00), kept as plain strings so a script can draw it without the page.
//
// Three passes over one another: the ball with its churning surface, spots and corona (one look per pixel, no walking
// through a volume); the prominences, thin curtains of cooler gas; the loops and eruptions, thousands of glowing strands.
// Everything lives in the turning Sun's own frame, in solar radii, so it holds still under the camera from every side.
//
// THE COLOURS are the false ones of NASA's ultraviolet pictures. To the eye the Sun is white and almost blank.
import { MAX_REGIONS, MAX_SPOTS } from "./sunModel.ts";

export const NOISE_SIZE = 128;
/** One slice of the noise the whole Sun is made of. It repeats every 1 in all three directions. r, a: soft clouds;
 *  g: cells with dark lanes between them, the look of boiling; b: thin bright sheets. */
export const NOISE_FRAG = `#version 300 es
precision highp float; precision highp int;
uniform float uZ; out vec4 o;
uvec3 mixed(uvec3 v){ v=v*1664525u+1013904223u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; v^=v>>16u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; return v; }
vec3 rnd(vec3 c, float n, float seed){ return vec3(mixed(uvec3(mod(c,n))+uvec3(seed*37.,seed*91.,seed*11.)))*(1./4294967295.); }
float grad(vec3 p, float n, float seed){
  vec3 i=floor(p), f=p-i, u=f*f*f*(f*(f*6.-15.)+10.); float s=0.;
  for(int k=0;k<8;k++){ vec3 c=vec3(k&1,(k>>1)&1,k>>2), w=mix(1.-u,u,c); s+=w.x*w.y*w.z*dot(normalize(rnd(i+c,n,seed)-.5),f-c); }
  return s;
}
float soft(vec3 p, float n, float seed){ float s=0., a=1.; for(int k=0;k<4;k++){ s+=a*grad(p*n,n,seed+float(k)); a*=.52; n*=2.; } return s; }
float cells(vec3 p, float n){
  p*=n; vec3 i=floor(p); float a=9., b=9.;
  for(int x=-1;x<=1;x++) for(int y=-1;y<=1;y++) for(int z=-1;z<=1;z++){
    vec3 c=i+vec3(x,y,z); float d=length(c+rnd(c,n,5.)-p); if(d<a){ b=a; a=d; } else b=min(b,d);
  }
  return b-a;
}
void main(){
  vec3 p=vec3(gl_FragCoord.xy/${NOISE_SIZE}.,uZ);
  float s=0., a=1., m=4.; for(int k=0;k<3;k++){ s+=a*(1.-abs(grad(p*m,m,20.+float(k)))*2.6); a*=.5; m*=2.; }
  o=clamp(vec4(soft(p,4.,1.)*.62+.5, cells(p,8.)*1.15, s/1.75, soft(p,5.,9.)*.62+.5),0.,1.);
}`;

export const FULL_VERT = `#version 300 es
void main(){ gl_Position=vec4(gl_VertexID==1?3.:-1., gl_VertexID==2?3.:-1., 0., 1.); }`;

const SHARED = `precision highp float; precision highp sampler3D;
uniform sampler3D uNoise;
uniform vec3 uEye;                              // solar radii, the turning Sun's frame
uniform float uTime, uPx;                       // seconds of the show; radians a pixel
// gas by temperature, 0 dark red to 1 white: the false colours of NASA's 304 and 171 angstrom pictures
vec3 heat(float x){ x=max(x,0.); return vec3(1.62*pow(x,.70), .84*pow(x,1.55), .27*pow(x,3.4)); }
float lodOf(float size, float s){ return log2(max(size*s*${NOISE_SIZE}.,1.)); }`;

export const SUN_FRAG = `#version 300 es
${SHARED}
uniform vec3 uR, uU, uF; uniform vec4 uProj;    // view axes; k (px), middle x, y from the bottom left (px)
uniform int uRegions;
uniform vec4 uReg[${MAX_REGIONS}];              // where, half length
uniform vec4 uAlong[${MAX_REGIONS}];            // along the group, how busy
uniform vec4 uAct[${MAX_REGIONS}];              // flare light, how far through (-1 none), its size, number of spots
uniform sampler2D uSpots;                       // x along, y across, radius: one row a group
uniform vec4 uFlash;                            // where the flare is on screen (px), its light, its reach (px)
out vec4 frag;

const mat3 T1=mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6), T2=mat3(.6,0.,.8, .64,.6,-.48, -.48,.8,.36);
// BOILING. The ball cuts through the noise at a slowly growing depth, so cells swell, split and die where they stand;
// two such looks half a turn apart fade into each other, so it goes on for ever and nothing drifts.
vec4 boil(vec3 q, vec3 up, float lod, float rate, float deep){
  float t=uTime*rate, a=fract(t), b=fract(t+.5), w=1.-abs(2.*a-1.), v=1.-w;
  vec4 x=textureLod(uNoise,q+up*(a-.5)*deep+floor(t)*.37,lod), y=textureLod(uNoise,q+up*(b-.5)*deep+floor(t+.5)*.37+.19,lod);
  return .5+((x-.5)*w+(y-.5)*v)/sqrt(w*w+v*v);
}
vec3 surface(vec3 p, float mu, float size){
  // near a group its field combs the surface, and slows and brightens it
  float plage=0., dark=0., pen=0., ribbon=0., fire=0., comb=0.; vec3 pull=vec3(0.);
  for(int i=0;i<uRegions;i++){
    float c=dot(p,uReg[i].xyz), half_=uReg[i].w; if(c<1.-5.*half_*half_) continue;
    vec3 along=uAlong[i].xyz, d=(p-uReg[i].xyz)/half_; vec2 l=vec2(dot(d,along),dot(d,cross(uReg[i].xyz,along)));
    float r2=dot(l,l), busy=uAlong[i].w; if(r2>9.) continue;
    float edge=1.-smoothstep(3.,9.,r2);
    plage+=busy*exp(-r2*.9)*edge; comb=max(comb,busy*exp(-r2*.42)*edge);
    int count=int(uAct[i].w);
    for(int k=0;k<count;k++){
      vec3 s=texelFetch(uSpots,ivec2(k,i),0).xyz; vec2 e=l-s.xy; float r=length(e)*half_/s.z; if(r>3.4) continue;
      vec2 u=e/max(length(e),1e-4);
      float rag=textureLod(uNoise,vec3(u*.42,s.x*3.+float(k)),0.).r-.5; r*=1.+rag*.5;
      float rays=textureLod(uNoise,vec3(u*1.9,r*.11+s.y+uTime*.012),0.).b;                    // the threads round a spot run outward
      dark=max(dark,1.-smoothstep(.40,.56,r+rays*.1)); pen=max(pen,(1.-smoothstep(.85,1.12,r))*(.62+.5*(.75-rays)));
      pull+=(along*u.x+cross(uReg[i].xyz,along)*u.y)*exp(-r*.9)*(1.-smoothstep(1.,3.4,r));
    }
    if(uAct[i].y>=0.){
      // a flare's own mark: two bright ribbons that part, one on each side of the line where the field turns over
      float at=uAct[i].y, sz=uAct[i].z, sep=(.10+.30*smoothstep(0.,.6,at))*(.7+.6*sz), wob=(textureLod(uNoise,vec3(l.y*.5,at*.3,2.1),0.).r-.5)*.55;
      float len=.35+.55*sz, x=abs(l.x+wob+l.y*.2)-sep, body=1.-smoothstep(len*.6,len*1.15,abs(l.y));
      float knots=.55+.9*textureLod(uNoise,vec3(l*1.6,uTime*.12),0.).b;
      ribbon+=uAct[i].x*body*knots*(exp(-x*x*420.)*1.7+exp(-x*x*46.)*.35); fire+=uAct[i].x*sz*exp(-r2*1.6)*.55;
    }
  }
  // the churn, from continents of brightness down to single grains; what is finer than a pixel is left out
  vec4 big=boil(T1*p*.9,T1*p,lodOf(size,.9),.018,.16);
  vec3 q=p+(vec3(big.r,big.a,textureLod(uNoise,p.zxy*1.1+.3,lodOf(size,1.1)).r)-.5)*.13+pull*.02;
  vec4 mid=boil(T2*q*2.6,T2*p,lodOf(size,2.6),.045,.13);
  q+=(vec3(mid.a,mid.r,mid.b)-.5)*.035*(1.-.6*comb);
  vec4 cel=boil(T1*q*6.5+.4,T1*p,lodOf(size,6.5),.085,.10);
  vec4 fin=boil(T2*q*17.,T2*p,lodOf(size,17.),.13,.09);
  float v=.40+(big.r-.5)*.52+(mid.r-.5)*.40+(mid.b-.5)*.36+(cel.g-.42)*.24+(cel.b-.5)*.30+(fin.b-.5)*.26+(fin.g-.42)*.12;
  if(size*46.<.10){ vec4 g=boil(T1*q*46.,T1*p,lodOf(size,46.),.17,.08); v+=((g.g-.4)*.42+(g.b-.5)*.14)*(1.-smoothstep(.05,.10,size*46.)); }
  if(size*125.<.10){ vec4 g=boil(T2*q*125.+.7,T2*p,lodOf(size,125.),.2,.08); v+=((g.g-.4)*.34+(g.r-.5)*.1)*(1.-smoothstep(.05,.10,size*125.)); }
  // the bright network thickens round a group
  v+=plage*(.34+.75*smoothstep(.42,.9,mid.b*.4+cel.b*.35+fin.b*.35));
  v=mix(v,v*.30+.03,clamp(pen,0.,1.)*.62); v=mix(v,.035+.05*fin.b,clamp(dark,0.,1.));
  v=log(1.+exp(v*16.))/16.;                                                             // no flat black: the darkest parts keep their grain
  // the edge: a longer look through the thin glowing layer on top
  float rim=pow(1.-mu,3.2);
  v=v*(.80+.28*mu)+rim*.52*(.72+.55*mid.b);
  vec3 col=heat(v*1.02)*1.12;
  col+=vec3(1.5,1.18,.72)*ribbon+vec3(1.,.52,.16)*fire;
  return col;
}
void main(){
  vec2 s=(gl_FragCoord.xy-uProj.yz)/uProj.x;
  vec3 d=normalize(uF+uR*s.x+uU*s.y);
  float tca=-dot(uEye,d); vec3 near=uEye+d*max(tca,0.); float b=length(near);   // looking away from it, the nearest is here
  float px=max(tca,.02)*uPx, cover=tca>0.?clamp((1.-b)/px+.5,0.,1.):0.;
  vec3 col=vec3(0.); float a=0.;
  if(cover>0.){
    float c=sqrt(max(1.-b*b,0.)), hit=tca-c; vec3 p=normalize(uEye+d*hit); float mu=max(c,.02);
    col=surface(p,mu,max(hit,1e-3)*uPx/pow(mu,.8))*cover; a=cover;
  }
  if(cover<1.){
    // THE CORONA, by how close this look passes to the ball: a hot skin, a soft halo, streamers above the groups
    float h=max(b-1.,0.); vec3 n=near/b;
    vec4 w=textureLod(uNoise,n*1.15+vec3(0.,0.,uTime*.004),1.5); vec3 bend=n*2.1+(w.rga-.5)*.16+uTime*.003; float ray=.6*textureLod(uNoise,bend,1.).r+.4*textureLod(uNoise,bend*2.3,1.).a;
    float fur=textureLod(uNoise,n*11.+vec3(0.,h*3.,0.)-uTime*.03,lodOf(px,11.)).b, tuft=textureLod(uNoise,n*34.+h*2.-uTime*.05,lodOf(px,34.)).b;
    float up=0.; for(int i=0;i<uRegions;i++) up+=uAlong[i].w*exp((dot(n,uReg[i].xyz)-1.)*14.);
    up=min(up,1.6);
    float skin=exp(-h*mix(95.,48.,fur))*(.35+.9*fur)+exp(-h*190.)*(.3+1.1*tuft);
    float halo=(.30+.55*up)*exp(-h*9.)+(.10+.10*up)*exp(-h*2.6)+.030/(1.+h*h*9.)*exp(-h*.9);
    halo*=mix(1.,.30+1.5*smoothstep(.30,.74,ray),clamp(h*6.,0.,.8)*smoothstep(1.2,3.6,length(uEye)));
    halo*=mix(.30,1.,smoothstep(1.12,2.3,length(uEye)));                                    // close in the sky stays dark behind the loops
    vec3 g=heat(.62)*skin*.85+vec3(1.,.46,.13)*halo;
    col+=g*(1.-cover); a=max(a,(1.-cover)*clamp(max(g.r,max(g.g,g.b)),0.,1.));
  }
  if(uFlash.z>0.){
    float r=length(gl_FragCoord.xy-uFlash.xy)/uFlash.w; vec3 g=vec3(1.,.74,.42)*uFlash.z*(.62*exp(-r*r*26.)+.16*exp(-r*4.2));
    col+=g; a=max(a,clamp(max(g.r,g.g),0.,1.));
  }
  // bright parts roll off toward white and never clip
  col=1.-exp(-col*1.28); col=mix(col,vec3(1.),pow(max(max(col.r,col.g),col.b),9.)*.10*a);
  frag=vec4(min(col,vec3(1.)),clamp(max(a,max(col.r,max(col.g,col.b))),0.,1.));
}`;

/** Is the point behind the ball? Soft over two pixels, so a loop sinks behind the edge and does not snap. */
const HIDDEN = `
float seen(vec3 p){
  vec3 d=p-uEye; float L=length(d); d/=L; float tca=-dot(uEye,d); if(tca<=0.||tca>=L) return 1.;
  float b=length(uEye+d*tca), px=tca*uPx; return smoothstep(-1.,1.,(b-1.)/px);
}
float onDisc(vec3 p){ vec3 d=normalize(p-uEye); float tca=-dot(uEye,d); return tca>0.?1.-smoothstep(-1.,1.,(length(uEye+d*tca)-1.)/(tca*uPx)):0.; }`;

export const STRAND_SEGS = 36;
/** One strand: a ribbon along its curve, turned to the camera, never thinner than a pixel and a half (then fainter). */
export const STRAND_VERT = `#version 300 es
${SHARED}
layout(location=0) in vec4 aA; layout(location=1) in vec4 aB; layout(location=2) in vec4 aC;   // foot, group; foot, height; seed, lean, width, kind
uniform vec3 uR, uU, uF; uniform vec4 uProj; uniform vec2 uSize; uniform vec4 uAct[${MAX_REGIONS}]; uniform float uAlong[${MAX_REGIONS}];
out vec3 vP; out vec2 vS; flat out vec4 vI; flat out vec3 vL;                                  // place; along 0..1, across -1..1; seed, light, kind, faint; length, heat, how far
float at; vec4 act;
vec3 curve(float s){
  float c=cos(3.14159265*s), up=sin(3.14159265*s), high=aB.w, lean=aC.y, seed=aC.x;
  vec3 m=normalize(aA.xyz+aB.xyz), base=aA.xyz*(.5+.5*c)+aB.xyz*(.5-.5*c), side=normalize(cross(aB.xyz-aA.xyz,m));
  if(aC.w>.5&&aC.w<1.5){                                                                        // it tears loose: rises, swells, twists
    float sz=act.z, go=smoothstep(.02,.95,at*(.82+.36*seed)); high*=mix(.02,.10+.52*sz*sz+.16*sz,go*(2.-go));
    lean*=(.05+.55*go)*(.05+.35*sz); float tw=go*(.95+1.1*(seed-.5));
    side=side*cos(tw)+normalize(aB.xyz-aA.xyz)*sin(tw);
    vec3 w=textureLod(uNoise,vec3(s*.55,seed*7.,at*.5),1.).rga-.5; vec3 ax=(aB.xyz-aA.xyz)*.5, off=base-m; float len=length(ax), along=dot(off,ax)/(len*len), stray=.75+.5*seed;
    vec3 e=ax/len*cos(tw)+normalize(cross(ax,m))*sin(tw);                                       // it opens like an omega: two legs, a wide crown
    base=m+(off-ax*along)*(1.+go)+e*along*(len*(1.+go)+.85*high*stray*sqrt(up))+(side*w.x+m*w.y)*high*.5*up;
  } else {
    high*=1.+.05*sin(uTime*(.25+seed*.3)+seed*40.); lean+=.05*high*sin(uTime*(.3+seed*.4)+seed*17.);
    if(aC.w>1.5) high*=.35+.75*smoothstep(.12,.9,at);
  }
  return normalize(base+side*lean*up)*(1.0004+high*pow(up,.92));
}
void main(){
  int seg=gl_VertexID>>1; float s=float(seg)/${STRAND_SEGS}., v=float(gl_VertexID&1)*2.-1.; int g=int(aA.w); act=uAct[g]; at=act.y; float kind=aC.w;
  float light=kind<.5?.55+.45*uAlong[g]+act.x*1.5:kind<1.5?smoothstep(.02,.10,at)*(1.-smoothstep(.45,.98,at))*(.35+.8*act.z):smoothstep(.10,.3,at)*(1.-smoothstep(.72,1.,at))*(.6+.9*act.z);
  if(kind>.5&&at<0.) light=0.;
  if(light<=.003){ gl_Position=vec4(2.,2.,2.,1.); return; }
  vec3 p=curve(s), t=curve(min(s+.012,1.))-curve(max(s-.012,0.)), to=p-uEye; float depth=dot(to,uF);
  if(depth<.0005){ gl_Position=vec4(2.,2.,2.,1.); return; }
  float want=aC.z*(kind>.5&&kind<1.5?1.+11.*at*act.z:1.), w=max(want,1.5*depth*uPx);
  vec3 q=p+normalize(cross(t,to))*v*w, c=q-uEye; float z=dot(c,uF);
  vec2 px=vec2(dot(c,uR),dot(c,uU))/max(z,1e-5)*uProj.x+uProj.yz;
  gl_Position=vec4(px/uSize*2.-1.,0.,1.);
  vP=p; vS=vec2(s,v); vI=vec4(aC.x,light,kind,max(want/w,.16));
  vL=vec3(length(aA.xyz-aB.xyz)+2.*aB.w,kind<.5?act.x:1.,at);
}`;
export const STRAND_FRAG = `#version 300 es
${SHARED}${HIDDEN}
in vec3 vP; in vec2 vS; flat in vec4 vI; flat in vec3 vL; out vec4 frag;
void main(){
  float across=exp(-vS.y*vS.y*4.2)-.015; if(across<=0.) discard;
  float kind=vI.z, seed=vI.x, feet=1.-abs(2.*vS.x-1.), run=(kind>.5&&kind<1.5)?.3:1.;
  // gas runs along the field: beads that travel, fast ones in a flare
  vec4 n=textureLod(uNoise,vec3(vS.x*(.9+vL.x*2.2)*run-uTime*(.05+.07*seed)*(seed>.5?1.:-1.),seed*13.,uTime*.02+seed*5.),1.);
  float flow=.35+1.1*smoothstep(.35,.85,n.r)+.4*n.b, l=vI.y*vI.w*across*flow;
  float x;
  if(kind<.5){ l*=mix(1.15,.62,smoothstep(0.,.8,feet))*.44; x=.60+.16*n.r+vL.y*.35; }
  else if(kind<1.5){ vec4 m=textureLod(uNoise,vP*9.+vec3(0.,seed*.15,uTime*.03),1.); l*=.17*smoothstep(.30,.74,n.r*.5+m.b*.5+.16*(1.-vL.z)); x=.90-.46*smoothstep(.1,.8,vL.z)+.22*(m.b-.4); }
  else { l*=.62; x=1.02-.40*vL.z; }
  l*=seen(vP)*smoothstep(0.,.03,feet);
  vec3 c=heat(x)*l*1.15; float m=max(c.r,max(c.g,c.b)); c/=1.+m*.35;
  frag=vec4(c,clamp(max(c.r,max(c.g,c.b))*.5,0.,1.));
}`;

export const CURTAIN_COLS = 40, CURTAIN_ROWS = 10;
/** A prominence: a wall of cooler gas held up by the field, over a line on the surface. Bright against the sky, dark
 *  against the disc, where the same thing is called a filament. */
export const CURTAIN_VERT = `#version 300 es
${SHARED}
layout(location=0) in vec4 aA; layout(location=1) in vec4 aB; layout(location=2) in vec4 aC;   // end, height; end, bend; seed
uniform vec3 uR, uU, uF; uniform vec4 uProj; uniform vec2 uSize;
out vec3 vP; out vec3 vS; flat out vec2 vI;
void main(){
  int row=gl_InstanceID%${CURTAIN_ROWS}, seg=gl_VertexID>>1; float u=float(seg)/${CURTAIN_COLS}., v=float(row+(gl_VertexID&1))/${CURTAIN_ROWS}.;
  vec3 m=normalize(aA.xyz+aB.xyz), side=normalize(cross(aB.xyz-aA.xyz,m)); float seed=aC.x;
  float wave=textureLod(uNoise,vec3(u*.35,seed,.5),1.).r-.5, sway=textureLod(uNoise,vec3(u*.5+uTime*.004,seed+.3,v*.25),1.).a-.5;
  vec3 g=normalize(mix(aA.xyz,aB.xyz,u)+side*(aB.w*sin(3.14159*u)+wave*.12+sway*.07*v));
  vec3 p=g*(1.+aA.w*v), c=p-uEye; float z=dot(c,uF);
  if(z<.0005){ gl_Position=vec4(2.,2.,2.,1.); return; }
  gl_Position=vec4((vec2(dot(c,uR),dot(c,uU))/z*uProj.x+uProj.yz)/uSize*2.-1.,0.,1.);
  vP=p; vS=vec3(u,v,length(aA.xyz-aB.xyz)); vI=vec2(seed,aA.w);
}`;
export const CURTAIN_FRAG = `#version 300 es
${SHARED}${HIDDEN}
in vec3 vP; in vec3 vS; flat in vec2 vI; out vec4 frag;
void main(){
  float u=vS.x, v=vS.y, len=vS.z/vI.y, seed=vI.x;
  vec3 w=textureLod(uNoise,vec3(u*len*.20,v*.22-uTime*.006,seed),0.).rga-.5;
  float top=.30+.75*textureLod(uNoise,vec3(u*len*.16+seed,seed*3.,uTime*.004),1.).a+w.x*.35, ends=smoothstep(0.,.12,u)*smoothstep(0.,.12,1.-u);
  // threads hang down and arch over between the places where it touches the ground
  float thread=textureLod(uNoise,vec3(u*len*.55+w.y*.30,v*.16+uTime*.010+w.z*.12,seed+.4),0.).b, fine=textureLod(uNoise,vec3(u*len*1.5+w.x*.4,v*.38+uTime*.016,seed+.8),0.).b;
  float gap=smoothstep(.36,.60,textureLod(uNoise,vec3(u*len*.24,v*.5,seed+.15),0.).r+v*.25-.02);
  float d=ends*(1.-smoothstep(top*.55,top,v))*smoothstep(.40,.92,thread*.62+fine*.42)*mix(.25,1.,gap);
  float disc=onDisc(vP); d*=mix(1.,1.-smoothstep(.45,.80,dot(normalize(uEye-vP),normalize(vP))),disc)*seen(vP)*(1.-smoothstep(.12,.45,fwidth(v)))*(1.-smoothstep(.02,.09,fwidth(u)));   // seen along its edge a wall is a row of dots: it fades
  vec3 c=heat(.42+.34*thread*(1.-v*.5))*d*1.25*(1.-disc);
  float a=mix(clamp(max(c.r,c.g),0.,1.)*.85, d*.62, disc); c+=vec3(.16,.035,.01)*d*disc;
  frag=vec4(c/(1.+max(c.r,c.g)*.3),a);
}`;
