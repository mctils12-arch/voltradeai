// systems/systemGl: the graphics-chip half of a star system: stars, planets, orbit lines, the temperate band and the
// faint points of host stars. Balls are worked out per pixel (a ray against a true sphere), so an edge is round at any
// distance and there is no mesh, no texture to fetch and nothing to load: a planet's ground comes from one small noise
// cube made here once (1 MB), and its colours from looks.ts.
//
// PRECISION. Only camera-relative numbers come in. A distant ball's edge is taken from the small angle between the
// pixel and the ball's own direction, never from the difference of two large squares.
import { bindTex, program, type Prog, type SlowProg } from "../glKit";
import { cross, dot, len, mul, type DeepView, type Vec3 } from "../types";
import { chance } from "./orbits";
import type { Look, Rgb } from "./looks";

const HEAD = `#version 300 es
precision highp float; precision highp sampler3D;
uniform vec3 C, R, U, F; uniform vec4 V; uniform vec2 V2; uniform float px, far;`;   // V: cx cy w h, V2: k, picture dots per px

// a square round the ball, or the whole screen when the ball is most of it
const BALL_VERT = `${HEAD}
uniform vec3 Q; out vec3 dl; out vec3 rd; out vec2 o2;
void main(){ vec2 c=vec2(gl_VertexID&1, gl_VertexID>>1)*2.-1.; vec2 s;
 if(far>.5){ s=Q.xy+c*Q.z; vec2 o=c*Q.z/V2.x; dl=R*o.x-U*o.y; } else { s=(c*.5+.5)*V.zw; dl=vec3(0.); }
 vec2 t=(s-V.xy)/V2.x; rd=F+R*t.x-U*t.y; o2=c;
 gl_Position=vec4(s.x/V.z*2.-1., 1.-s.y/V.w*2., 0., 1.); }`;
/** `hit`: perp = how far the ray passes the middle (1 = the edge), n = the ground's direction there, cov = how much of the pixel the ball fills. C is in ball radii. */
const BALL = `
in vec3 dl; in vec3 rd; in vec2 o2; out vec4 o;
float perp, cov, foot; vec3 n, dn;
bool hit(){ float l=length(rd); dn=rd/l; vec3 cr=far>.5?cross(C,dl)/l:cross(C,dn); perp=length(cr); float D=length(C);
 float edge=sqrt(max(D*D-1.,.02))/(V2.x*V2.y); cov=clamp((1.-perp)/edge+.5,0.,1.); vec3 q=-cross(dn,cr);
 float z=sqrt(max(0.,1.-min(perp*perp,1.))); n=normalize(q-z*dn); float ahead=dot(C,dn); foot=max(1e-6,(max(ahead-z,.001))/(V2.x*V2.y)); return ahead>0.; }`;
const NOISE = `
uniform sampler3D cube;
vec4 nz(vec3 p, float w){ float l=max(0.,log2(max(w*64.,1e-6))); vec4 t=textureLod(cube,p,l); return vec4((t.rgb-.5)*10.,(t.a-.5)*2.); }
// hills on hills: .w the height, .xyz its slope; what is finer than a pixel is left out
const mat3 T3=mat3(.36,.48,-.8,-.8,.6,0.,.48,.64,.6);
vec4 fbm(vec3 p, int n, float w){ vec4 s=vec4(0.); float a=.5, f=.125; mat3 m=T3; for(int i=0;i<n;i++){ float k=1.-smoothstep(.25,.9,w*f*8.); if(k<=0.) break; vec4 t=nz(m*p*f+float(i)*vec3(.31,.17,.53),w*f); s+=vec4((t.xyz*m)*f,t.w)*a*k; f*=2.07; a*=.53; m=m*T3; } return s; }
vec3 h3(vec3 p){ p=fract(p*vec3(.1031,.1030,.0973)); p+=dot(p,p.yxz+33.33); return fract((p.xxy+p.yxx)*p.zyx); }`;

const SOLID = `${HEAD}${BALL}${NOISE}
uniform vec3 X, Y, Z, A, B, Cc, Air, L0, L1, W0, W1; uniform vec4 S0, S1; // S0: craters cracks glow sea  S1: ice clouds relief haze
uniform float s0, s1, seed, lock, warm, alpha, fill;
// one size of crater: a bowl, a raised rim, a blanket of what was thrown out
vec4 pits(vec3 p, float w, float rag){ vec4 s=vec4(0.); if(w>.35) return s; vec3 b=floor(p-.5); for(int i=0;i<8;i++){ vec3 g=b+vec3(i&1,(i>>1)&1,i>>2), h=h3(g+seed); float r=.13+.3*h.x*h.x*h.x; vec3 d=p-(g+.15+.7*h3(g*1.7+seed+9.)); float l=length(d), x=l/r*(1.+rag); if(x>1.8||h.y<.12) continue;
  float hh, dh; if(x<1.){ hh=x*x*1.15-.85; dh=2.3*x; float fl=smoothstep(.62,.3,x); dh*=smoothstep(1.,.93,x); hh=mix(hh,-.55,fl); dh*=1.-fl; } else { float e=exp(-(x-1.)*4.); hh=.3*e; dh=-1.2*e*smoothstep(1.,1.08,x); }
  float k=r*(1.-smoothstep(.12,.35,w/r))*.75; s+=vec4(d/(max(l,1e-4)*r)*dh,hh)*k; } return s; }
float lit(float d, float s){ return d>s?d:d>-s?(d+s)*(d+s)/(4.*s):0.; }
void main(){
 bool on=hit(); float H=.012+.02*S1.w; vec3 col=vec3(0.); float a=0.;
 vec3 p=vec3(dot(n,X),dot(n,Y),dot(n,Z));
 if(on&&cov>0.){
  float w=foot/max(.12,-dot(n,dn)); vec3 q=p+seed; float up=-dot(n,dn);
  vec4 h=fbm(q*2.2,8,w*2.2); vec3 g=h.xyz*2.2; float ht=h.w;
  vec4 cont=fbm(q*.9+7.,4,w*.9); ht+=cont.w*.9; g+=cont.xyz*.8;
  if(S0.x>.02){ float rg=.34*fbm(q*5.+61.,4,w*5.).w; vec4 c=pits(q*2.6,w*2.6,rg); vec4 c2=pits(q*6.3+3.,w*6.3,rg); vec4 c3=pits(q*15.+5.,w*15.,rg*.7); vec4 c4=pits(q*38.+1.,w*38.,rg*.5); float k=S0.x*(1.-S0.w*.6);
   g+=(c.xyz*2.6*.42+c2.xyz*6.3*.26+c3.xyz*15.*.14+c4.xyz*38.*.06)*k*1.6; ht+=(c.w*.9+c2.w*.7+c3.w*.4)*k; }
  float tone=fbm(q*1.3+21.,5,w*1.3).w; float sun=p.x; // 1 right under the star where one side always faces it
  vec4 det=fbm(q*11.+cont.xyz*.3+3.,6,w*11.); g+=det.xyz*11.*.05; vec3 alb=mix(A,B,smoothstep(-.4,.45,ht*.9+tone*.6+det.w*.25)); alb=mix(alb,Cc,smoothstep(.12,.5,tone+ht*.3+det.w*.2)*.5); alb*=.88+.45*det.w; float gloss=0., rough=S1.z; vec3 emit=vec3(0.);
  if(S0.y>.01){ // cracks: where two folded fields cross zero
   vec4 k1=fbm(q*1.7+vec3(cont.w*.6)+31.,5,w*1.7), k2=fbm(q*4.6+11.,4,w*4.6); float wd=.012+w*1.5; float l1=1.-smoothstep(wd,wd*3.2,abs(k1.w)), l2=1.-smoothstep(wd*.8,wd*3.,abs(k2.w)); float ln=max(l1,l2*.6*smoothstep(-.15,.2,k1.w))*S0.y*smoothstep(-.35,.15,tone+cont.w*.4);
   if(S0.z>.01){ float pool=.75*smoothstep(0.,-.36,ht)*smoothstep(-.35,.75,lock>.5?sun:.5); float hot=clamp(max(ln*(.35+.65*smoothstep(-.6,.5,sun)),pool),0.,1.); emit=mix(vec3(1.4,.13,.01),vec3(3.4,1.25,.2),hot*hot)*hot*S0.z; alb*=1.-.6*hot; }
   else alb=mix(alb,S1.x>.5||S0.w<.01?Cc:A,ln*.6); }
  float cold=lock>.5?-sun:abs(p.z)*1.1-.35; // where ice begins
  if(S0.w>.01){ float lvl=mix(-.25,.18,S0.w); float sea=smoothstep(.02,-.02,ht-lvl); float edge=(lock>.5?mix(-.72,-.15,warm):mix(.5,1.2,warm)); float ice=S1.x*smoothstep(edge-.09,edge+.09,cold+(tone*.22+cont.w*.18)); 
   float deep=smoothstep(0.,.5,lvl-ht); vec3 water=mix(A*2.6+vec3(.0,.02,.02),A,deep); vec3 land=mix(B,Cc*vec3(.75,.66,.55),smoothstep(0.,.5,ht-lvl)); alb=mix(land,water,sea); g*=1.-sea*.985; gloss=sea*(1.-ice);
   vec3 sheet=mix(vec3(.62,.72,.8),vec3(.86,.9,.93),smoothstep(-.3,.4,tone+ht*.4)); vec4 f1=fbm(q*2.3+cont.xyz*.25+41.,7,w*2.3), f2=fbm(q*7.7+f1.xyz*.2+17.,5,w*7.7); float near_=1.-smoothstep(edge,edge+.75,cold); float brk=smoothstep(-.12,.22,fbm(q*1.9+77.,4,w*1.9).w); float lead=brk*max(1.-smoothstep(.004+w,.018+w*2.5,abs(f1.w+.06*f2.w)),(1.-smoothstep(.006+w*2.,.03+w*5.,abs(f2.w)))*.5); sheet*=.86+.35*f2.w+.25*f1.w; sheet=mix(sheet,vec3(.16,.34,.47),lead*mix(.14,.6,near_)); g+=(f1.xyz*2.3*.5+f2.xyz*7.7*.16)*ice; alb=mix(alb,sheet,ice); g*=1.-ice*.2; }
  float cl=0., cls=0.; if(S1.y>.01){ vec3 cp=q*vec3(1.1,1.1,1.7); vec4 w1=fbm(cp*1.1+51.,4,w*1.1); vec4 c1=fbm(cp*1.6+w1.xyz*.32+61.,7,w*1.8); float gather=lock>.5?smoothstep(.1,.95,sun)*.42-.1:.08*cos(p.z*9.); float cov2=mix(.42,-.18,S1.y)-gather; cl=smoothstep(cov2,cov2+.42,c1.w+.12*w1.w); cls=c1.w; }
  vec3 gw=X*g.x+Y*g.y+Z*g.z; vec3 nn=normalize(n-(gw-n*dot(gw,n))*.2*rough);
  float l0=lit(dot(nn,L0),s0)*smoothstep(-s0-.02,s0+.05,dot(n,L0)), l1=lit(dot(nn,L1),s1)*smoothstep(-s1-.02,s1+.05,dot(n,L1));
  vec3 day=W0*l0+W1*l1; col=alb*(day+fill*(.4+.6*up));
  if(gloss>0.){ vec3 hv=normalize(L0-dn); float sp=pow(max(dot(normalize(n-gw*.012),hv),0.),900.)+.16*pow(max(dot(n,hv),0.),70.); float fr=.03+.97*pow(1.-up,5.); col+=gloss*W0*(sp*1.5*smoothstep(0.,.1,dot(n,L0)))+gloss*Air*fr*.25*l0; }
  if(cl>0.){ float c0=lit(dot(n,L0)+.0,s0+.03), c1=lit(dot(n,L1),s1+.03); vec3 cc=(W0*c0+W1*c1)*mix(.5,.86,clamp(.5+cls*1.2,0.,1.)); col=mix(col*(1.-.25*cl),cc,cl*.93); emit*=1.-cl*.8; }
  if(S1.w>.01){ float path=1./max(up,.09); float th=1.-exp(-S1.w*.075*path); float d0=lit(dot(n,L0),s0+.12); vec3 sky=Air*(W0*d0+W1*lit(dot(n,L1),s1+.12)); col=mix(col,sky*.85,th); emit*=1.-th*.5; }
  col+=emit+alb*vec3(.0016,.002,.003); a=cov; col*=cov; }
 // the air past the edge, lit on the star's side and burning thin when the star is behind it
 if(S1.w>.01&&on&&perp>.985){ float t=max(perp-1.,0.); vec3 e=normalize(n); float d=smoothstep(-.35,.35,dot(e,L0)); float fw=pow(max(dot(dn,L0),0.),6.); float g=exp(-t/(H*.55))*(1.-cov)*min(1.,S1.w*1.1); vec3 s=Air*W0*g*(d*.55+fw*1.3)*(far>.5?smoothstep(1.,.86,max(abs(o2.x),abs(o2.y))):1.); col+=s; a+=g*.25*d*(1.-a); }
 o=vec4(col,a)*alpha; }`;

const GAS = `${HEAD}${BALL}${NOISE}
uniform vec3 X, Y, Z, A, B, Cc, Air, L0, L1, W0, W1; uniform vec4 S0, S1; // S0: bands how-many storm glow  S1: - - - haze
uniform float s0, s1, seed, lock, warm, alpha, fill;
float lit(float d, float s){ return d>s?d:d>-s?(d+s)*(d+s)/(4.*s):0.; }
void main(){
 bool on=hit(); float H=.01+.012*S1.w; vec3 col=vec3(0.); float a=0.; vec3 p=vec3(dot(n,X),dot(n,Y),dot(n,Z));
 if(on&&cov>0.){
  float w=foot/max(.12,-dot(n,dn)), up=-dot(n,dn); float lat=asin(clamp(p.z,-1.,1.)); vec3 q=p*vec3(1.,1.,2.4)+seed;
  vec4 big=fbm(q*1.3,4,w*1.3), mid=fbm(q*vec3(3.,3.,5.)+big.xyz*.35*S0.z+9.,6,w*4.); 
  float jet=sin(lat*S0.y+seed)*.5+sin(lat*S0.y*2.3+seed*1.7)*.3; // winds turn with latitude, so the eddies lean
  vec4 fine=fbm(q*vec3(9.,9.,22.)+vec3(mid.xy*.9,mid.z*.4)*(.4+S0.z)+jet*2.+23.,6,w*16.);
  float y=lat+(big.w*.07+mid.w*.05*(.4+S0.z))*(1.+S0.z*.5); 
  float b=sin(y*S0.y+seed)*.55+sin(y*S0.y*1.9+seed*2.3)*.3+sin(y*S0.y*3.7+seed*.7)*.2+fine.w*.55*(.3+S0.z);
  float b2=sin(y*S0.y*.8+seed*3.1)*.6+mid.w*.6; vec3 alb=mix(A,B,smoothstep(-.55,.55,b)); alb=mix(alb,Cc,smoothstep(.1,.8,b2)*.55); alb=mix(mix(A,B,.62),alb,clamp(S0.x+.25*S0.z*S0.x,0.,1.)); alb*=1.+fine.w*.22*S0.x;
  // a few long-lived storms, ovals drifting in their own band
  for(int i=0;i<4;i++){ vec3 h=h3(vec3(float(i)*3.7+1.,seed,5.)); if(h.z>S0.z*.9) continue; float la=(h.x-.5)*1.5, lo=h.y*6.2832; vec3 c=vec3(cos(la)*cos(lo),cos(la)*sin(lo),sin(la)); vec3 d=p-c; vec3 e=normalize(vec3(-c.y,c.x,0.)); float dx=dot(d,e), dy=d.z/max(.35,cos(la)); float sz=.05+.11*h.x*h.y; float r=length(vec2(dx,dy*1.9))/sz; if(r<2.4&&dot(p,c)>0.){ float an=atan(dy*1.9,dx)+r*2.6; float sw=.5+.5*sin(an*2.+r*5.+mid.w*7.+fine.w*6.); vec3 sc=mix(Cc,B,.25+sw*.35); alb=mix(alb,sc,smoothstep(1.3,.5,r)*.55); alb*=1.-.14*exp(-pow((r-1.25)*3.2,2.)); } }
  float l0=lit(dot(n,L0),s0+.03), l1=lit(dot(n,L1),s1+.03); vec3 day=W0*l0+W1*l1; col=alb*(day*mix(1.,.72+.28*up,.8)+fill*(.4+.6*up));
  if(S0.w>.01){ // so hot that it shines by itself: brightest a little east of the point under the star, darkest at night
   float sp=dot(p,normalize(vec3(1.,.42,0.))); float heat=S0.w*(lock>.5?mix(.16,1.,smoothstep(-.7,.95,sp)):.6)*(1.-.35*smoothstep(-.2,.7,b)); col+=mix(vec3(.55,.035,.0),vec3(1.7,.62,.2),heat)*heat*heat*(.45+.55*up)*1.5; }
  float path=1./max(up,.08), th=1.-exp(-S1.w*.06*path); vec3 sky=Air*(W0*lit(dot(n,L0),s0+.1)+W1*lit(dot(n,L1),s1+.1)); col=mix(col,sky*.8,th*.85);
  col+=alb*vec3(.0012,.0015,.002); a=cov; col*=cov; }
 if(on&&perp>.985){ float t=max(perp-1.,0.); float d=smoothstep(-.3,.35,dot(n,L0)), fw=pow(max(dot(dn,L0),0.),6.); float g=exp(-t/(H*.6))*(1.-cov)*min(1.,S1.w); col+=Air*W0*g*(d*.4+fw)*(far>.5?smoothstep(1.,.86,max(abs(o2.x),abs(o2.y))):1.); a+=g*.2*d*(1.-a); }
 o=vec4(col,a)*alpha; }`;

const STAR = `${HEAD}${BALL}${NOISE}
uniform vec3 Z, X, Y, G, Gc; uniform float seed, spots, cells, power, halo, alpha, reach;   // G the star's colour, Gc a cooler one for its edge and spots
void main(){ bool on=hit(); vec3 col=vec3(0.); float a=0.; vec3 p=vec3(dot(n,X),dot(n,Y),dot(n,Z));
 if(on&&cov>0.){ float mu=max(-dot(n,dn),0.), w=foot/max(.12,mu); vec3 q=p+seed; vec4 wp=fbm(q*2.,3,w*2.); vec4 g1=fbm(q*cells+wp.xyz*.4,5,w*cells); vec4 g2=fbm(q*cells*4.3+g1.xyz*.5+5.,4,w*cells*4.3);
  float net=1.-abs(g1.w)*1.6; float gran=.5+g2.w*.9+g1.w*.5; float limb=1.-.62*(1.-mu)-.12*(1.-mu)*(1.-mu); float br=limb*(.86+.3*gran+.1*net);
  float la=abs(p.z); vec4 sp=fbm(q*4.1+71.,6,w*4.1); float um=smoothstep(.3,.42,sp.w)*spots*smoothstep(.95,.7,la); float pen=smoothstep(.22,.32,sp.w)*spots*smoothstep(.95,.7,la); br*=1.-.32*pen-.42*um; 
  float fac=smoothstep(.12,.2,sp.w)*(1.-pen)*spots*(1.-mu*.7); br+=fac*.2; vec3 c=mix(Gc,G,clamp(limb*1.15-.45*um-.2*pen+(gran-.5)*.35,0.,1.)); col=c*br*power; a=cov; col*=cov; }
 // light round it: a thin bright skin, long faint streamers, and the glow an eye sees
 float t=max(perp,1.)-1., edge=smoothstep(1.,.5,t/(reach-1.)); if(on&&edge>0.&&cov<1.){ float near_=smoothstep(1.6,.9,t), ray=.8, skn=1.;
  if(near_>0.){ vec3 e=vec3(dot(n,X),dot(n,Y),dot(n,Z)); vec4 s1=fbm(e*2.4+seed+91.,4,.004), s2=fbm(e*5.5+seed+13.,3,.004); ray=mix(.8,.55+.9*smoothstep(-.3,.5,s1.w+.5*s2.w),near_); skn=.7+.6*s2.w; }
  float skin=exp(-t/.018)*1.3*skn, cor=exp(-t/(.16*ray+.05))*.42*ray, gl=.13/(1.+t*t*9.)+.02/(1.+t*1.4); col+=(1.-cov)*(mix(Gc,G,.4)*skin+G*cor+mix(G,vec3(1.),.12)*gl*halo)*edge*min(power,2.4)*.4; }
 o=vec4(col,a)*alpha; }`;

// one orbit, 6 corners for each piece, counted from the planet outward so the line is finest where you are
const LINE_VERT = `${HEAD}
uniform vec3 O, Qa, Qb; uniform vec2 E0; uniform float wide, pieces; out float s; out float side; out float dep;
vec3 at(float u){ float d=3.14159265*sign(u)*pow(abs(u),2.2); s=d; float h=sin(d*.5), m=E0.x+d*.5; return O+Qa*(-2.*sin(m)*h)+Qb*(2.*cos(m)*h); }
void main(){ int i=gl_InstanceID, c=gl_VertexID; float u0=float(i)*2./pieces-1., u1=float(i+1)*2./pieces-1.; vec3 a=at(u0); float sa=s; vec3 b=at(u1); float sb=s; float e=E0.y;
 float da=dot(a,F), db=dot(b,F); if(da<e&&db<e){ gl_Position=vec4(2.,2.,2.,1.); return; } if(da<e){ float t=(e-da)/(db-da); a=mix(a,b,t); sa=mix(sa,sb,t); da=e; } if(db<e){ float t=(e-db)/(da-db); b=mix(b,a,t); sb=mix(sb,sa,t); db=e; }
 vec2 p=vec2(dot(a,R),-dot(a,U))/da*V2.x, q=vec2(dot(b,R),-dot(b,U))/db*V2.x; vec2 d=q-p; float l=length(d); d=l>1e-4?d/l:vec2(1.,0.); vec2 nn=vec2(-d.y,d.x);
 bool end=(c==1||c==2||c==4); float sd=(c==0||c==1||c==3)?1.:-1.; float hw=wide*.5+.75; vec2 z=(end?q:p)+nn*sd*hw+V.xy; s=end?sb:sa; side=sd*hw; dep=end?db:da;
 gl_Position=vec4(z.x/V.z*2.-1.,1.-z.y/V.w*2.,0.,1.); }`;
const LINE = `${HEAD}
in float s; in float side; in float dep; out vec4 o; uniform vec3 col; uniform float wide, alpha; uniform vec4 sun0, sun1;   // a star's middle on screen, its edge, how deep it is: what runs behind it is hidden
void main(){ vec2 at=vec2(gl_FragCoord.x,V.w*V2.y-gl_FragCoord.y)/V2.y; if((dep>sun0.w&&distance(at,sun0.xy)<sun0.z)||(dep>sun1.w&&distance(at,sun1.xy)<sun1.z)) discard; float k=clamp(wide*.5+.5-abs(side),0.,1.); float t=s<0.?.2+.8*exp(s*1.25):.2+.8*exp(-s*22.); o=vec4(col*k*t*alpha,k*t*alpha*.35); }`;

const BAND_VERT = `${HEAD}
uniform vec3 Bx, By; uniform vec2 rr; out float t;
void main(){ float u=float(gl_VertexID>>1)/128.*6.2831853; t=float(gl_VertexID&1); float r=mix(rr.x,rr.y,t); vec3 p=C+(Bx*cos(u)+By*sin(u))*r; float d=dot(p,F); vec2 s=vec2(dot(p,R),dot(p,U))*V2.x/(V.zw*.5); vec2 c=(V.xy/V.zw*2.-1.)*vec2(1.,-1.); gl_Position=vec4(s+c*d,0.,d); }`;
const BAND = `${HEAD}
in float t; out vec4 o; uniform float alpha; void main(){ float k=smoothstep(0.,.03,t)*smoothstep(1.,.97,t); float rim=(exp(-t*22.)+exp(-(1.-t)*22.))*k; vec3 c=vec3(.10,.42,.30); o=vec4(c*(k*.016+rim*.02),k*.006)*alpha; }`;

const DOT_VERT = `${HEAD}
layout(location=0) in vec4 p; layout(location=1) in vec3 c; uniform vec3 from; uniform float skip; out vec3 cc;
void main(){ vec3 q=p.xyz-from; float d=dot(q,F); if(d<=0.||float(gl_VertexID)==skip){ gl_Position=vec4(2.,2.,2.,1.); gl_PointSize=1.; return; } float m=-2.5*log(max(p.w,1e-9)/dot(q,q)*100.)/2.302585+4.74; float b=clamp(pow(10.,(5.5-m)*.16),.12,3.); 
 vec2 s=vec2(dot(q,R),dot(q,U))*V2.x/(V.zw*.5)/d; vec2 o=(V.xy/V.zw*2.-1.)*vec2(1.,-1.); gl_Position=vec4(s+o,0.,1.); gl_PointSize=clamp(1.6+b*.9,1.6,5.)*V2.y; cc=c*b*.7; }`;
const DOT = `#version 300 es
precision highp float; in vec3 cc; out vec4 o; uniform float alpha; void main(){ vec2 q=gl_PointCoord*2.-1.; float k=exp(-dot(q,q)*3.2); o=vec4(cc*k*alpha,0.); }`;

export interface Lamp { dir: Vec3; rgb: Rgb; /** half its width in the planet's sky, radians. */ half: number }
export interface Ball {
  /** its middle from the camera, metres, and the radius it is drawn at. */
  rel: Vec3; radiusM: number;
  /** its own axes: X toward its star (or a steady guess), Z the way it turns round. */
  X: Vec3; Y: Vec3; Z: Vec3;
  alpha: number;
}
export interface SystemGl {
  /** every program is ready; until then nothing is drawn. */
  ready(): boolean;
  failed(): boolean;
  begin(v: DeepView): void;
  planet(b: Ball, l: Look, lamps: readonly Lamp[], faces: boolean, warm: number, fill: number): void;
  star(b: Ball, o: { rgb: Rgb; cool: Rgb; spots: number; cells: number; power: number; halo: number; seed: number; reach: number }): void;
  orbit(o: { rel: Vec3; A: Vec3; B: Vec3; E: number; rgb: Rgb; wide: number; alpha: number; /** x, y, radius (px) and depth (m) of the stars. */ suns: readonly (readonly [number, number, number, number])[] }): void;
  band(rel: Vec3, x: Vec3, y: Vec3, inner: number, outer: number, alpha: number): void;
  dots(from: Vec3, skip: number, alpha: number): void;
  setDots(p: Float32Array, c: Float32Array): void;
  dispose(): void;
}

/** Smooth noise that repeats every 8 cells, 64 dots a side: slope in RGB, height in A. Made a slice at a time. */
export function* noiseSlices(n = 64, cells = 8): Generator<number, Uint8Array> {
  const g = new Float32Array(cells ** 3 * 3), h = new Float32Array(n ** 3), out = new Uint8Array(n ** 3 * 4);
  for (let i = 0; i < g.length; i += 3) { const z = chance("z", i) * 2 - 1, a = chance("a", i) * 2 * Math.PI, r = Math.sqrt(1 - z * z); g[i] = r * Math.cos(a); g[i + 1] = r * Math.sin(a); g[i + 2] = z; }
  const k = cells / n, S = new Float32Array(n), fr = new Float32Array(n), ci = new Int32Array(n), cj = new Int32Array(n);
  for (let i = 0; i < n; i++) { const x = (i + 0.5) * k, c = Math.floor(x), f = x - c; fr[i] = f; ci[i] = c; cj[i] = (c + 1) % cells; S[i] = f * f * f * (f * (f * 6 - 15) + 10); }
  for (let z = 0; z < n; z++) {
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const d = (X: number, Y: number, Z: number, i: number, j: number, l: number): number => { const o = ((Z * cells + Y) * cells + X) * 3; return g[o] * (fr[x] - i) + g[o + 1] * (fr[y] - j) + g[o + 2] * (fr[z] - l); };
      const u = S[x], v = S[y], w = S[z], x0 = ci[x], x1 = cj[x], y0 = ci[y], y1 = cj[y], z0 = ci[z], z1 = cj[z];
      const a = d(x0, y0, z0, 0, 0, 0), b = d(x1, y0, z0, 1, 0, 0), c = d(x0, y1, z0, 0, 1, 0), e = d(x1, y1, z0, 1, 1, 0), f = d(x0, y0, z1, 0, 0, 1), p = d(x1, y0, z1, 1, 0, 1), q = d(x0, y1, z1, 0, 1, 1), r = d(x1, y1, z1, 1, 1, 1);
      const m = a + (b - a) * u, o = c + (e - c) * u, s = f + (p - f) * u, t = q + (r - q) * u, A = m + (o - m) * v;
      h[(z * n + y) * n + x] = (A + (s + (t - s) * v - A) * w) * 1.5;
    }
    if (z % 8 === 7) yield z / n;
  }
  const at = (x: number, y: number, z: number): number => h[(((z + n) % n) * n + ((y + n) % n)) * n + ((x + n) % n)], put = (v: number): number => Math.max(0, Math.min(255, Math.round(v * 255)));
  for (let z = 0; z < n; z++) {
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const o = ((z * n + y) * n + x) * 4, s = 1 / (2 * k) / 10;      // slope per cell, a tenth of it per unit of byte range
      out[o] = put((at(x + 1, y, z) - at(x - 1, y, z)) * s + 0.5); out[o + 1] = put((at(x, y + 1, z) - at(x, y - 1, z)) * s + 0.5); out[o + 2] = put((at(x, y, z + 1) - at(x, y, z - 1)) * s + 0.5);
      out[o + 3] = put(at(x, y, z) / 2 + 0.5);
    }
    if (z % 16 === 15) yield 1;
  }
  return out;
}

export function systemGl(gl: WebGL2RenderingContext, onUpdate: () => void, signal: AbortSignal): SystemGl {
  const P: Record<string, SlowProg> = {
    solid: program(gl, "solid planet", BALL_VERT, SOLID), gas: program(gl, "gas planet", BALL_VERT, GAS), star: program(gl, "star", BALL_VERT, STAR),
    line: program(gl, "orbit", LINE_VERT, LINE), band: program(gl, "band", BAND_VERT, BAND), dot: program(gl, "hosts", DOT_VERT, DOT),
  };
  const all = Object.values(P), vao = gl.createVertexArray(), dotVao = gl.createVertexArray(), bufs: (WebGLBuffer | null)[] = [];
  let cube: WebGLTexture | null = null, dotN = 0, view!: DeepView;
  const gen = noiseSlices();
  const work = (): void => {
    if (signal.aborted) return;
    const s = gen.next();
    if (!s.done) { setTimeout(work, 0); return; }
    cube = gl.createTexture();
    bindTex(gl, 0, cube, gl.TEXTURE_3D);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, 64, 64, 64, 0, gl.RGBA, gl.UNSIGNED_BYTE, s.value);
    gl.generateMipmap(gl.TEXTURE_3D);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    bindTex(gl, 0, null, gl.TEXTURE_3D);
    onUpdate();
  };
  setTimeout(work, 0);

  const v3 = (q: Prog, n: string, a: Vec3): void => gl.uniform3f(q.at(n), a.x, a.y, a.z), rgb = (q: Prog, n: string, a: Rgb, s = 1): void => gl.uniform3f(q.at(n), a[0] * s, a[1] * s, a[2] * s);
  function use(name: string): Prog | null {
    const q = P[name].ready();
    if (!q) return null;
    const { basis: b } = view;
    gl.useProgram(q.p); gl.bindVertexArray(vao);
    v3(q, "R", b.r); v3(q, "U", b.u); v3(q, "F", b.f);
    gl.uniform4f(q.at("V"), view.cx, view.cy, view.w, view.h); gl.uniform2f(q.at("V2"), view.k, view.dpr);
    return q;
  }
  /** the square to draw a ball in, `reach` radii out; false when none of it is on screen. */
  function frame(q: Prog, b: Ball, reach: number): boolean {
    const f = view.basis.f, c = mul(b.rel, 1 / b.radiusM), D = len(c), depth = dot(c, f);
    v3(q, "C", c);
    v3(q, "X", b.X); v3(q, "Y", b.Y); v3(q, "Z", b.Z); gl.uniform1f(q.at("alpha"), b.alpha);
    const near = depth < D * 0.35 || reach / D > 0.55;
    gl.uniform1f(q.at("far"), near ? 0 : 1);
    if (!near) {
      const x = view.cx + (view.k * dot(c, view.basis.r)) / depth, y = view.cy - (view.k * dot(c, view.basis.u)) / depth, cos = depth / D;
      // seen off to one side, a ball's picture stretches away from the middle
      const half = (view.k * reach) / Math.sqrt(D * D - Math.min(reach * reach, D * D * 0.4)) / (cos * cos) + 2;
      if (x + half < 0 || y + half < 0 || x - half > view.w || y - half > view.h) return false;
      gl.uniform3f(q.at("Q"), x, y, half);
    } else if (dot(c, f) < -reach) return false;
    bindTex(gl, 0, cube, gl.TEXTURE_3D); gl.uniform1i(q.at("cube"), 0);
    return true;
  }
  return {
    ready: () => all.every((p) => p.ready() !== null) && !!cube,
    failed: () => all.some((p) => p.failed()),
    begin(v) { view = v; },
    planet(b, l, lamps, faces, warm, fill) {
      const q = use(l.surface);
      if (!q || !frame(q, b, 1 + (l.haze > 0 ? 0.05 + 0.13 * Math.min(1.5, l.haze) : 0.01))) return;
      rgb(q, "A", l.a); rgb(q, "B", l.b); rgb(q, "Cc", l.c); rgb(q, "Air", l.air);
      if (l.surface === "gas") { gl.uniform4f(q.at("S0"), l.bands, l.bandN, l.storm, l.glow); gl.uniform4f(q.at("S1"), 0, 0, 0, l.haze); }
      else { gl.uniform4f(q.at("S0"), l.craters, l.cracks, l.glow, l.sea); gl.uniform4f(q.at("S1"), l.ice, l.clouds, l.relief, l.haze); }
      for (let i = 0; i < 2; i++) { const m = lamps[i]; if (m) v3(q, `L${i}`, m.dir); else gl.uniform3f(q.at(`L${i}`), 0, 0, 1); rgb(q, `W${i}`, m ? m.rgb : [0, 0, 0]); gl.uniform1f(q.at(`s${i}`), m ? Math.max(0.012, Math.sin(m.half)) : 0.02); }
      gl.uniform1f(q.at("seed"), l.seed); gl.uniform1f(q.at("lock"), faces ? 1 : 0); gl.uniform1f(q.at("warm"), warm); gl.uniform1f(q.at("fill"), fill);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
    star(b, o) {
      const q = use("star");
      if (!q || !frame(q, b, o.reach)) return;
      rgb(q, "G", o.rgb); rgb(q, "Gc", o.cool); gl.uniform1f(q.at("seed"), o.seed); gl.uniform1f(q.at("spots"), o.spots); gl.uniform1f(q.at("cells"), o.cells); gl.uniform1f(q.at("power"), o.power); gl.uniform1f(q.at("halo"), o.halo); gl.uniform1f(q.at("reach"), o.reach);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
    orbit(o) {
      const q = use("line");
      if (!q) return;
      const s = 1 / (len(o.A) || 1);         // in orbits, so no number is too big for the chip
      v3(q, "O", mul(o.rel, s)); v3(q, "Qa", mul(o.A, s)); v3(q, "Qb", mul(o.B, s)); gl.uniform2f(q.at("E0"), o.E, 1e-6);
      rgb(q, "col", o.rgb); gl.uniform1f(q.at("wide"), o.wide); gl.uniform1f(q.at("alpha"), o.alpha); for (let i = 0; i < 2; i++) { const u = o.suns[i]; gl.uniform4f(q.at(`sun${i}`), u ? u[0] : 0, u ? u[1] : 0, u ? u[2] : -1, u ? u[3] * s : 0); }
      // as many pieces as the size on screen needs: a corner is never a third of a pixel off
      const size = view.k / Math.max(0.05, len(o.rel) * s), n = 2 * Math.round(Math.min(180, Math.max(24, 5 * Math.sqrt(size))));
      gl.uniform1f(q.at("pieces"), n);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, n);
    },
    band(rel, x, y, inner, outer, alpha) {
      const q = use("band");
      if (!q) return;
      const s = 1 / outer;
      v3(q, "C", mul(rel, s)); v3(q, "Bx", x); v3(q, "By", y); gl.uniform2f(q.at("rr"), inner * s, 1); gl.uniform1f(q.at("alpha"), alpha);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 258);
    },
    setDots(p, c) {
      gl.bindVertexArray(dotVao);
      for (const [i, d, n] of [[0, p, 4], [1, c, 3]] as const) { const b = gl.createBuffer(); bufs.push(b); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 0, 0); }
      gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      dotN = p.length / 4;
    },
    dots(from, skip, alpha) {
      const q = dotN ? use("dot") : null;
      if (!q) return;
      gl.bindVertexArray(dotVao); v3(q, "from", from); gl.uniform1f(q.at("skip"), skip); gl.uniform1f(q.at("alpha"), alpha);
      gl.drawArrays(gl.POINTS, 0, dotN);
      gl.bindVertexArray(null);
    },
    dispose() { all.forEach((p) => p.dispose()); gl.deleteTexture(cube); bufs.forEach((b) => gl.deleteBuffer(b)); gl.deleteVertexArray(vao); gl.deleteVertexArray(dotVao); },
  };
}

/** Axes for a ball: Z the way it goes round, X toward its star. */
export function ballAxes(N: Vec3, toStar: Vec3): { X: Vec3; Y: Vec3; Z: Vec3 } {
  const Y = cross(N, toStar), l = len(Y) || 1, y = mul(Y, 1 / l);
  return { X: cross(y, N), Y: y, Z: N };
}
