// galaxy/galaxyShaders: the Milky Way's gas and stars, in GLSL.
//
// 1. MAP_FRAG works the disc out once, seen from above, into a picture 40 kpc wide: old stars, young blue stars, dust,
//    and the pink of hydrogen lit by them. Nothing of it is downloaded.
// 2. GAS_FRAG walks each line of sight through that disc, given its thickness, its bulge and bar, and torn up by 3D
//    noise: light added, dust taking away blue before red. Inside the galaxy or outside it, it is the same walk.
// 3. The points: STAR_* the real stars, SPARK_* the sparkle of the disc's countless others.
import { ARMS, ARM_NODES, BAR_ANGLE_DEG, NEAR, NEBULAE, R_SUN_KPC, Z_SUN_KPC } from "./galaxyModel";

const f = (n: number): string => { const s = n.toFixed(5); return s.includes(".") ? s : `${s}.`; };
export const MAP_KPC = 40;
const T = Math.PI / 180;

const armTable = (): string => {
  const rows = ARMS.flatMap((a) => Array.from({ length: ARM_NODES }, (_, i) => { const [b, r] = a.nodes[Math.min(i, a.nodes.length - 1)]; return `vec2(${f(b * T)},${f(Math.log(r))})`; }));
  return `const int ARMS=${ARMS.length}, NODES=${ARM_NODES};
const vec2 N[${rows.length}]=vec2[${rows.length}](${rows.join(",")});
const vec2 AW[${ARMS.length}]=vec2[${ARMS.length}](${ARMS.map((a) => `vec2(${f(a.width)},${f(a.light)})`).join(",")});`;
};

const HASH = `float h1(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*f*(f*(f*6.-15.)+10.); return mix(mix(h1(i),h1(i+vec2(1,0)),f.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p,int n){ float a=.5,s=0.,w=0.; for(int i=0;i<n;i++){ s+=a*vn(p); w+=a; a*=.52; p=mat2(1.62,1.18,-1.18,1.62)*p+7.3; } return s/w; }
float ridge(vec2 p,int n){ float a=.5,s=0.,w=0.; for(int i=0;i<n;i++){ float v=1.-abs(vn(p)*2.-1.); s+=a*v*v; w+=a; a*=.55; p=mat2(1.62,1.18,-1.18,1.62)*p+3.1; } return s/w; }`;

export const MAP_FRAG = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
${armTable()}
${HASH}
// how far (kpc, + = outside it) the nearest turn of one arm is, and how far along its length (0..1)
vec2 armAt(int a, float b, float lr, float R){
  vec2 best=vec2(99.,0.);
  for(int w=-2;w<=1;w++){ float x=b+float(w)*6.2831853;
    for(int i=0;i<NODES-1;i++){ vec2 p=N[a*NODES+i], q=N[a*NODES+i+1]; if(q.x<=p.x+1e-4||x<p.x||x>q.x) continue;
      float t=(x-p.x)/(q.x-p.x), d=(lr-mix(p.y,q.y,t))*R*.98; if(abs(d)<abs(best.x)) best=vec2(d,(x-N[a*NODES].x)/(N[a*NODES+NODES-1].x-N[a*NODES].x)); } }
  return best; }
void main(){
  vec2 p=(uv-.5)*${f(MAP_KPC)}; float R=length(p)+1e-4, lr=log(R), b=atan(p.y,-p.x);
  // two co-ordinates that run along and across a spiral: noise in them is combed the way the disc has sheared it
  float c1=cos(b), s1=sin(b); vec2 spin=vec2(c1,s1);
  float ph=b+lr/.19; vec2 comb=vec2(cos(ph),sin(ph))*2.2;                       // constant along an arm
  vec2 along=vec2(cos(b-lr*1.3),sin(b-lr*1.3))*R;
  float big=fbm(p*.42+11.,4), mid=fbm(p*1.15+along*.35+3.,6), fine=fbm(p*3.4+comb*1.5,6);
  // the arms wander: no real one is a drawn line
  float wob=(fbm(p*.33+4.,4)-.5)*1.25+(mid-.5)*.7, young=0., dust=0., armOld=0., near=9.;
  for(int a=0;a<ARMS;a++){ vec2 h=armAt(a,b,lr,R); float d=h.x+wob*(.55+.03*R), w=AW[a].x*(.85+.045*R), l=AW[a].y;
    float ends=smoothstep(0.,.1,h.y)*smoothstep(1.,.93,h.y); l*=mix(.12,1.,ends)*(.55+.9*fbm(vec2(h.y*9.+float(a)*7.,float(a)),3));
    young+=l*(exp(-d*d/(w*w*1.6))+.32*exp(-abs(d)/(w*2.2)));
    armOld+=l*exp(-d*d/(w*w*7.));
    float e=d+w*.9; dust+=l*(exp(-e*e/(w*w*.30))*1.9+.35*exp(-abs(e)/(w*1.4)));      // the lane lies along the inner edge
    near=min(near,abs(d)); }
  float disc=exp(-R/2.65), rise=smoothstep(2.6,4.6,R), edge=smoothstep(16.5,10.5,R+(big-.5)*5.);
  // spurs and feathers: short dark and bright strokes that leave an arm at a steeper angle
  float sp=ridge(vec2(b*R*.75-lr*7.,lr*9.+b*2.)*.8+wob,5), web=ridge(p*1.7+comb+wob*1.2,6);
  float clump=pow(smoothstep(.34,.78,mid*.55+fine*.55),1.6);
  young=young*rise*edge*exp(-(R-5.)*.13)*(.18+1.9*clump)+.05*rise*edge*(.4+sp)*exp(-(R-5.)*.16);
  float knots=smoothstep(.56,.74,fbm(p*4.1+comb*2.+19.,5));
  float pink=knots*smoothstep(.12,.6,young)*2.4;
  young*=1.+2.2*smoothstep(.6,.82,fbm(p*6.5+31.,4));
  float fil=pow(web,2.2)*2.1; dust=(dust*(.22+1.5*fil)+.42*pow(sp,2.2)*smoothstep(3.,5.,R)*(.3+fil)+.20*fil)*rise*edge*exp(-(R-5.)*.085)*(.45+1.1*fine);
  // the bar: a lane of dust along each leading side, and the ring of gas where the arms leave it
  float ba=${f(BAR_ANGLE_DEG * T)}; vec2 q=vec2(-(p.x*cos(ba)-p.y*sin(ba)), p.x*sin(ba)+p.y*cos(ba));
  float lane=q.y+sign(q.x)*(.42-.075*abs(q.x))+(mid-.5)*.35;
  dust+=1.05*exp(-lane*lane/.016)*smoothstep(4.4,3.2,abs(q.x))*smoothstep(.12,.5,abs(q.x))*(.4+web);
  dust+=1.3*exp(-pow((R-.14)/.09,2.))*(.4+web);
  float ring=exp(-pow((R-4.4+wob*.8)/.75,2.)); young+=.3*ring*clump; dust+=.42*ring*web;
  float old=disc*(.8+.55*armOld+.3*(mid-.5))*8.*smoothstep(17.,12.,R)*mix(.45,1.,smoothstep(1.5,4.8,R));
  o=vec4(old,young,dust,pink); }`;


const NEB = NEBULAE.map((n) => `vec4(${f(n.l * T)},${f(n.b * T)},${f(n.deg * T)},${f(n.k)})`);
/** The sky from the Sun's neighbourhood, by direction. From in here everything in the band is too far to shift, so its light
 *  is laid out by galactic longitude and latitude instead of walked: finer, and a fraction of the work. The band's width and
 *  brightness, its golden middle, the dark clouds and the glowing ones stand where they do in the real sky; the fine threads
 *  are drawn. */
const SKY = `const vec4 NB[${NEB.length}]=vec4[${NEB.length}](${NEB.join(",")});
vec4 ns(vec3 p,float k){ return textureLod(noise,p*k,max(0.,log2(px*k*64.))); }
float hump(float l,float c,float w){ float x=l-c; x-=360.*floor(x/360.+.5); return exp(-x*x/(w*w)); }
vec3 sky(vec3 d, out float thin){
  float lr=atan(d.y,d.x), br=asin(clamp(d.z,-1.,1.)), l=lr*57.29578, b=br*57.29578;
  vec3 e=d*vec3(1.,1.,1.7);
  vec4 a0=ns(e+.37,.55), a1=ns(e+a0.xyz*.10,1.7), a2=ns(e+a1.xyz*.05,5.1), a3=ns(e+a2.xyz*.016,14.3);
  float wob=(a0.r-.5)*9.+(a1.r-.5)*4., B=b+1.0+wob*.55;
  float mid=hump(l,0.,48.), lit=.17+.95*mid+.34*hump(l,78.,13.)+.42*hump(l,288.,14.)+.22*hump(l,310.,12.)+.2*hump(l,28.,9.)+.12*hump(l,135.,18.);
  float w=4.4+5.*hump(l,0.,26.)+1.6*hump(l,78.,20.);
  float puff=a1.r*.34+a1.g*.22+a2.r*.2+a2.g*.12+a3.r*.12;
  float cl=smoothstep(.36,.66,puff);
  float band=(exp(-abs(B)/w)*.50+exp(-B*B/(w*w*.5))*.75)*lit*(.30+1.35*cl);
  float bl=l-0., bb=b+1.6; float bul=exp(-sqrt(bl*bl/120.+bb*bb/34.)*1.45)*1.9*(.72+.55*cl);
  vec3 col=mix(vec3(.66,.77,1.),vec3(1.,.76,.50),clamp(mid*.95+.12,0.,1.));
  vec3 L=col*band+vec3(1.,.70,.40)*bul;
  L*=.86+.5*a3.g*a3.b*2.;                                               // the grain of stars too faint to part
  // dark threads: sharp creases of the noise, bent by the coarser noise, thick where the dust is
  vec4 r1=ns(d*vec3(1.,1.,1.25)+a1.zxy*.09+2.1,2.3), r2=ns(d+r1.xyz*.045+4.7,6.7), r3=ns(d+r2.xyz*.017+1.3,19.);
  vec3 cr=1.-abs(vec3(r1.r,r2.r,r3.r)*2.-1.)*vec3(2.1,2.3,2.4); cr=max(cr,0.); 
  float web=cr.x*cr.x*.55+cr.y*cr.y*(.25+.5*cr.x)+cr.z*cr.z*(.10+.3*cr.y);
  float lum=smoothstep(.40,.62,r1.g*.42+r2.g*.34+r3.g*.24);
  // the Great Rift: one lane down the middle, splitting off upward from the centre to Cygnus
  float up1=2.9*hump(l,30.,34.), lane=b+.4+wob*.42-up1, lw=1.9+2.6*hump(l,24.,36.);
  float rift=exp(-lane*lane/(lw*lw))*(.35+1.1*hump(l,18.,50.)+.7*hump(l,330.,34.)+.25*hump(l,75.,14.)+.4*hump(l,302.,6.));
  float wide=exp(-abs(b+wob*.4)/7.5)*(.25+.75*hump(l,0.,60.));
  float real=0.; for(int i=0;i<6;i++) real+=textureLod(near,vec3(lr*.15915494,br*${f(180 / Math.PI / (2 * NEAR.bMax))}+.5,(float(i)+.5)/6.)+vec3(a2.rg*.03-.015,0.)*vec3(.5,1.6,0.),0.).r;
  real=1.-exp(-real*1.7);
  float tau=rift*(1.1*web+2.6*lum*(.35+web))+wide*web*1.25+real*(.35+2.2*lum+1.1*web)*1.15;
  thin=exp(-tau);
  L*=exp(-tau*vec3(.70,1.,1.42));
  L+=vec3(.55,.30,.17)*(1.-exp(-tau*.8))*band*.16;                          // dust is not black: it is lit by the band
  // glowing clouds
  for(int i=0;i<${NEB.length};i++){ vec4 q=NB[i]; float dl=lr-q.x; dl-=6.2831853*floor(dl/6.2831853+.5); vec2 h=vec2(dl*cos(br),br-q.y)/q.z; float r=dot(h,h); if(r>9.) continue;
    float g=exp(-r*1.1)*(.55+1.1*smoothstep(.36,.70,a2.b*.5+r2.b*.3+r3.b*.2)); L+=vec3(1.,.24,.30)*g*q.w*.36*mix(1.,thin,.5); }
  L+=vec3(1.,.24,.26)*band*smoothstep(.60,.78,a2.b*.6+a3.a*.4)*.35*(1.-mid*.6);
  float lu=max(L.r,max(L.g,L.b)); return max(L,0.)*1.12*(lu/(lu+.055)); }          // the eye's own black: the faintest light sinks`;

export const GAS_FRAG = `#version 300 es
precision highp float; precision highp sampler3D; in vec2 uv; out vec4 o;
uniform vec3 cam, right, up, fwd; uniform vec4 lens;   // lens: half width and height of the view at distance 1, its middle
uniform sampler2D map; uniform sampler3D noise, near; uniform float steps, seed, px, glow, inside;
const float RS=${f(R_SUN_KPC)}, ZS=${f(Z_SUN_KPC)};
${SKY}
float ign(vec2 p){ return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715)))); }
void main(){
  vec2 s=(uv*2.-1.)*lens.xy+lens.zw; vec3 d=normalize(fwd+right*s.x+up*s.y);
  vec3 S=vec3(0.); float thin=1.; if(inside>0.) S=sky(d,thin);
  if(inside>.999){ o=vec4(S,thin); return; }
  // the stretch of the line that is inside the galaxy: a flat round box, thicker toward its middle
  float far=60.; vec3 inv=1./(d+vec3(1e-9)); 
  float zt=2.6; float t0=(-zt-cam.z)*inv.z, t1=(zt-cam.z)*inv.z; if(t0>t1){ float x=t0; t0=t1; t1=x; }
  float B=dot(cam.xy,d.xy), A=dot(d.xy,d.xy)+1e-9, C=dot(cam.xy,cam.xy)-17.*17., D=B*B-A*C;
  if(D<0.){ o=vec4(S*inside,1.); return; }
  D=sqrt(D); t0=max(t0,(-B-D)/A); t1=min(t1,(-B+D)/A); t0=max(t0,0.);
  if(t1<=t0){ o=vec4(S*inside,1.); return; }
  float ba=${f(BAR_ANGLE_DEG * T)}, cb=cos(ba), sb=sin(ba);
  vec3 L=vec3(0.), Tr=vec3(1.); float t=t0, jit=ign(gl_FragCoord.xy+seed*5.588238);
  bool first=true; float k=150./steps, flat1=1.-.92*smoothstep(.10,.38,abs(d.z));   // steep lines cross the thin disc quickly: take it in fine steps
  for(int i=0;i<170;i++){
    vec3 p=cam+d*t; float az=abs(p.z), from=t-t0*0.; 
    float dt=k*clamp(.012+.17*max(0.,az-.05)+.030*from*flat1,.012,mix(.24,.6,smoothstep(.35,1.4,az)));
    if(first){ t+=dt*jit; p=cam+d*t; az=abs(p.z); first=false; }
    if(t>t1) break;
    float R=length(p.xy);
    vec3 e=vec3(0.); float ab=0.;
    float lod=log2(max(px*t,dt*.18)*${f(1024 / MAP_KPC)});
    if(az<1.3){
      vec4 m=textureLod(map,p.xy/${f(MAP_KPC)}+.5,lod);
      // the disc bends at its rim: up on one side, down on the other
      float b=atan(p.y,-p.x), bend=smoothstep(9.,16.,R); bend*=bend*1.1*sin(b-1.2);
      float nl=max(0.,log2(max(px*t,dt*.25)*42.));
      vec4 n=textureLod(noise,p*vec3(.62,.62,.9),nl), n2=textureLod(noise,p*vec3(2.7,2.7,3.4)+n.xyz*.22,nl+2.1);
      float puff=n.r*.42+n.g*.26+n2.r*.2+n2.g*.12, torn=n2.r*.45+n2.g*.33+n2.b*.22;
      float z=p.z-bend+(n.g-.5)*.16, za=abs(z);
      float hy=.085+.05*n.r, hd=.045+.07*n.b;
      // close by, the same clouds again at a finer grain. The grain stands upright through the disc's thin layer, or looking
      // down through it would average it away to fog
      float close=smoothstep(14.,6.,t), web=0., part=1.; if(close>0.){
        vec4 c1=textureLod(noise,vec3(p.xy*1.55+n.xy*.35,p.z*.5+.3),max(0.,nl+1.2)), c2=textureLod(noise,vec3(p.xy*4.9+c1.xy*.40,p.z*1.3),nl+2.9), c3=textureLod(noise,vec3(p.xy*14.+c2.xy*.45,p.z*3.),nl+4.4);
        vec3 cr=max(1.-abs(vec3(c1.r,c2.r,c3.r)*2.-1.)*2.3,0.); web=cr.x*cr.x*.6+cr.y*cr.y*(.2+.6*cr.x)+cr.z*cr.z*(.08+.4*cr.y);
        float fi=c1.g*.40+c2.g*.34+c3.g*.26; part=mix(1.,.12+2.3*smoothstep(.41,.66,fi),close); web*=close; torn=mix(torn,torn*.35+fi*.65,close); }
      float gas=smoothstep(.36,.66,puff+.12*torn);
      float yo=m.g*exp(-za/hy)*(.12+1.6*gas)*part, old=m.r*exp(-za/.21)*.42*smoothstep(1.3,.7,az);
      yo*=smoothstep(.25,1.5,length(p-vec3(-RS,0.,ZS)));             // no blue columns beside the Sun
      e+=vec3(1.,.76,.50)*old*.42;
      e+=vec3(.36,.58,1.)*yo*1.55+vec3(.10,.36,.60)*yo*gas*.45;
      e+=vec3(1.,.13,.26)*m.a*exp(-za/.07)*(.12+1.8*smoothstep(.46,.68,torn))*3.4;
      float du=exp(-za/hd)*(m.b*smoothstep(.40,.64,torn*.55+puff*.5)+web*(.55*m.b+.45*min(m.g,1.)+.10*smoothstep(15.,8.,R)));
      // near the Sun the dust is where it has been measured, not where the noise would have it
      vec3 q=p-vec3(-RS,0.,ZS); float ql=length(q)+1e-5;
      if(ql<2.){ float in1=smoothstep(2.,1.1,ql), sb1=q.z/ql;
        float lump=textureLod(near,vec3(atan(q.y,q.x)*.15915494,asin(clamp(sb1,-1.,1.))*${f(90 / (Math.PI / 2) / (2 * NEAR.bMax))}+.5,log(ql*1000./${f(NEAR.d0)})/${f(Math.log(NEAR.d1 / NEAR.d0))}),0.).r;
        vec4 n3=textureLod(noise,p*vec3(9.,9.,11.)+n2.xyz*.35,max(0.,nl+3.9)), n4=textureLod(noise,p*vec3(37.,37.,41.)+n3.xyz*.5,max(0.,nl+5.9));
        float shred=n3.r*.34+n3.g*.26+n4.r*.22+n4.g*.18;
        float real=lump*5.5*smoothstep(.40,.62,shred+lump*.16);
        du=mix(du,du*.3*smoothstep(.12,.4,ql)+real,in1); }
      ab=du*8.; e+=vec3(.8,.46,.28)*du*(old*.3+yo*.3);          // dust lit by what stands round it
    }
    if(R<6.){
      // the bar and its bulge, thick in the middle, boxy from the side
      vec3 q=vec3(-(p.x*cb-p.y*sb), p.x*sb+p.y*cb, p.z);
      float bx=pow(pow(abs(q.x)/1.55,2.4)+pow(abs(q.y)/.62,2.4),1./2.4), by=abs(q.z)/(.40+.13*exp(-pow((abs(q.x)-1.4)/.8,2.)));
      float r=pow(pow(bx,3.)+pow(by,3.),1./3.); float bul=exp(-r*1.75)*1.7;
      float lb=exp(-pow(abs(q.x)/4.1,5.)-pow(q.y/.55,2.)-abs(q.z)/.18)*.30;
      float core=.012/(dot(p,p)+.0035);
      e+=vec3(1.,.66,.34)*(bul+lb)*1.35+vec3(1.,.82,.58)*core*1.5;
    }
    e+=vec3(.9,.78,.66)*.006*exp(-length(p*vec3(1.,1.,1.7))/2.2)*smoothstep(2.6,1.5,az)*smoothstep(17.,12.,R);
    vec3 a=vec3(.62,1.,1.55)*ab*dt, tr=exp(-a);
    L+=Tr*e*dt*(1.-a*.4)*glow; Tr*=tr;
    if(max(Tr.r,Tr.b)<.012) break;
    t+=dt; }
  float lu=max(L.r,max(L.g,L.b)); L*=1.12*lu/(lu+.10);              // faint haze sinks to black, as in the sky above
  o=vec4(mix(max(L,0.),S,inside),mix(dot(Tr,vec3(.34,.4,.26)),thin,inside)); }`;

/** Lays the gas over the picture; takes the grain of the walk out with a small, edge-keeping blur. */
export const LAY_FRAG = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D a; uniform vec2 part, px; uniform float k, soft;
void main(){ vec2 c=uv*part; vec4 m=texture(a,c); vec3 s=m.rgb; float w=1., lm=dot(m.rgb,vec3(.33))+.03;
  if(soft>0.) for(int i=0;i<8;i++){ float an=float(i)*.7853982+.3; vec2 q=c+vec2(cos(an),sin(an))*px*(i%2==0?1.:1.9)*soft; q=min(q,part-px*.5); vec3 v=texture(a,q).rgb; float d=(dot(v,vec3(.33))+.03)/lm; float g=exp(-pow(log(d)*2.2,2.))*(i%2==0?.8:.45); s+=v*g; w+=g; }
  o=vec4(s/w*k,0.); }`;

/** Real stars. Position in parsecs from the camera, so a flight past one moves it as it would. */
export const STAR_VERT = `#version 300 es
layout(location=0) in vec3 at; layout(location=1) in vec4 look;   // absolute magnitude, linear r g b
uniform vec3 cam, right, up, fwd; uniform vec4 view; uniform float dpr, gain, skip; out vec4 c; out float sz;
void main(){ vec3 q=at-cam; float d=length(q), z=dot(q,fwd); c=vec4(0.); gl_PointSize=1.; gl_Position=vec4(2.,2.,2.,1.);
  if(z<=0.||d<skip) return;
  float m=look.x+5.*log(max(d,1e-7)/10.)/2.302585; float f=pow(10.,-.4*(m-3.2))*gain;     // 1 = a clear star of the third magnitude
  if(f<.0035) return;
  float s=(1.15+1.05*pow(min(f,400.),.3))*dpr; s=min(s,15.*dpr); sz=s;
  gl_Position=vec4((view.xy*vec2(dot(q,right),dot(q,up))/z+view.zw),0.,1.); gl_PointSize=s*2.;
  float i=min(pow(f,.72)*2.6,26.); c=vec4(look.yzw*i,1.); }`;
export const STAR_FRAG = `#version 300 es
precision highp float; in vec4 c; in float sz; out vec4 o;
void main(){ vec2 q=gl_PointCoord*2.-1.; float r=dot(q,q); if(r>1.) discard; float g=exp(-r*7.)*1.25+.05*(1.-r)*(1.-r); o=vec4(c.rgb*g,0.); }`;

/** The disc's own sparkle: no list, each point's place comes from its number, its light from the map under it. They stand
 *  for the billions no catalogue holds, so they are drawn only from far outside the Sun's surroundings. */
export const SPARK_VERT = `#version 300 es
precision highp float; uniform vec3 cam, right, up, fwd; uniform vec4 view; uniform float dpr, gain, total; uniform sampler2D map; out vec3 c;
uint hh(uint x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x; }
float rn(uint i,uint k){ return float(hh(i*747796405u+k*2891336453u)>>8)/16777216.; }
void main(){ uint i=uint(gl_VertexID); float u=rn(i,1u), a=rn(i,2u)*6.2831853, w=rn(i,3u), h=rn(i,4u), l=rn(i,5u);
  bool bulge=w<.13; float R=bulge?2.1*pow(u,1.3):sqrt(u)*8.+u*7.5; vec3 p=vec3(R*cos(a),R*sin(a),0.);
  vec4 m=textureLod(map,p.xy/${f(MAP_KPC)}+.5,0.); float y=bulge?0.:clamp(m.g*1.5,0.,2.2);
  float hz=bulge?.30*(1.-exp(-R*3.))*exp(-R*.35)+.02:mix(.2,.05,min(y,1.)); p.z=-log(max(h<.5?h*2.:2.-h*2.,1e-4))*hz*(h<.5?-1.:1.);
  gl_Position=vec4(2.,2.,2.,1.); gl_PointSize=1.; c=vec3(0.);
  vec3 q=p-cam; float z=dot(q,fwd), d=length(q); if(z<=0.) return;
  float lum=pow(l,14.)*16.+pow(l,3.)*.5+.05, amount=bulge?exp(-R*1.1)*1.7:(m.r*.16+y*y*.9)*(1.-.75*min(m.b*.8,1.));
  float f=lum*amount*gain*min(420./(d*d+3.),1.5)*smoothstep(.35,2.2,d);
  if(f<.006) return;
  float s=(.62+.7*pow(min(f,12.),.33))*dpr; gl_PointSize=max(1.,s*2.);
  gl_Position=vec4(view.xy*vec2(dot(q,right),dot(q,up))/z+view.zw,0.,1.);
  vec3 col=mix(mix(vec3(1.,.62,.34),vec3(1.,.86,.68),rn(i,6u)),mix(vec3(.55,.72,1.),vec3(.8,.9,1.),rn(i,7u)),clamp(y*1.3*rn(i,8u)*1.6,0.,1.));
  c=col*min(f,5.)*min(1.,s*s*4.); }`;
export const SPARK_FRAG = `#version 300 es
precision highp float; in vec3 c; out vec4 o; void main(){ vec2 q=gl_PointCoord*2.-1.; float r=dot(q,q); if(r>1.) discard; o=vec4(c*exp(-r*3.2),0.); }`;
