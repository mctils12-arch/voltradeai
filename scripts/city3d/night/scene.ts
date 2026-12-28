// THE NIGHT CITY behind the sign-in page. Draws the 3D map's own Charlotte tiles (measured outlines, heights and
// trees) after dark, from the south-southwest. Which windows are lit is made up. Run: render.mjs, then finish.py.
import * as THREE from "three";
import { buildMesh } from "../../../client/src/lib/city3d/meshTile";
import { WEB_MERCATOR_CIRCUMFERENCE_M } from "../../../client/src/lib/lod";
import type { GridIndex } from "../../../client/src/lib/city3d/worldGrid";
import { parseTrees } from "../../../client/src/lib/city3d/treeTile";
interface Tower { x: number; y: number; z: number }
interface View { az: number; dist: number; z: number; tz: number; fov: number; w: number; h: number; ax?: number; ay?: number; haze?: number; sx?: number; sy?: number; glow?: number; near?: number; B?: number }
const W15 = 2 ** 15;
let seed = 7; // the same trees every time
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return (seed >>> 8) / 2 ** 24; };
const VERT = `
attribute float aGround; attribute vec4 aNormal; attribute vec4 aWall; attribute vec4 aGlass;
varying vec3 vN, vPos; varying vec2 vUv; varying vec4 vWall, vGlass; flat varying float vSeed; varying float vH; flat varying int vStyle;
void main(){ vN=aNormal.xyz; vUv=uv; vWall=aWall; vGlass=aGlass; vSeed=aNormal.w; vH=position.z; vStyle=int(aGlass.a*255.0+.5);
 vec4 w=modelMatrix*vec4(position.xy,position.z+aGround,1.0); vPos=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`;
const COMMON = `
uniform float uB; uniform vec3 uCam; uniform vec3 uHazeLo, uHazeHi; uniform float uHaze;
float h1(vec2 p){ p=fract(p*vec2(.1031,.1030)); p+=dot(p,p.yx+33.33); return fract((p.x+p.y)*p.x*7.13); }
vec3 haze(vec3 c, vec3 pos){ float d=length(pos-uCam); float f=1.0-exp(-pow(d/uHaze,1.6)); f*=mix(1.0,.55,clamp(pos.z/420.0,0.,1.)); return mix(c,mix(uHazeLo,uHazeHi,clamp((pos.z-180.0)/260.0,0.,1.)),clamp(f,0.,1.)); }`;
const FRAG = `precision highp float;
varying vec3 vN, vPos; varying vec2 vUv; varying vec4 vWall, vGlass; flat varying float vSeed; varying float vH; flat varying int vStyle;
${COMMON}
float band(float x,float a,float b,float w){ return smoothstep(a-w,a+w,x)-smoothstep(b-w,b+w,x); }
void main(){
 vec3 n=normalize(vN), view=normalize(vPos-uCam); int era=vStyle&3; vec3 c;
 float seed=vSeed*127.0; vec2 bid=vec2(seed*3.7, dot(floor(vWall.rgb*255.0),vec3(1.,7.,13.)));
 float west=max(dot(n,normalize(vec3(-.8,-.45,.25))),0.0);
 vec3 night=vec3(.005,.010,.022)+west*vec3(.016,.022,.040);
 if((vStyle&128)!=0){ c=vec3(.014,.022,.040)*(.7+.6*vWall.r); }
 else {
  vec3 refl=reflect(view,n); float sky=clamp(refl.z*1.4+.25+vH/260.0,0.,1.);
  float fres=pow(1.0-abs(dot(view,n)),3.0);
  vec3 wall=vWall.rgb*night*mix(1.0,2.0,smoothstep(15.,70.,vH));
  vec3 pane=mix(vec3(.010,.018,.036),vec3(.040,.075,.140),sky)*(.65+1.5*fres)*(.8+.5*west*2.);
  c=wall;
  if(vUv.x>=0.0){
   vec2 f=fract(vUv), cell=floor(vUv), fw=max(fwidth(vUv),vec2(1e-4)), w=min(fw*.7,vec2(.5));
   vec4 box= era==0?vec4(.27,.73,.28,.82): era==1?vec4(.14,.86,.32,.86): (vWall.a>.6?vec4(.05,.95,.14,.94):vec4(.14,.86,.24,.90));
   float win=band(f.x,box.x,box.y,w.x)*band(f.y,box.z,box.w,w.y); float fade=clamp(1.5-2.0*max(fw.x,fw.y),0.,1.);
   win=mix((box.y-box.x)*(box.w-box.z),win,fade)*step(0.,vH);
   vec2 face=vec2(floor(n.x*9.0),floor(n.y*9.0));
   float fl=h1(vec2(cell.y,seed)+bid), tower=smoothstep(35.,90.,vH);
   // an office floor is mostly on or mostly off; flats and houses are scattered
   float office=max(float(era==2),tower); float p= mix(.20,(fl<.34?.10: fl<.62?.34: fl<.85?.62:.90),office);
   float run=h1(vec2(floor(cell.x/4.0),cell.y)+face*3.1+bid); p*=mix(.35,1.5,run);
   float r=h1(cell+face*17.0+bid*1.7), on=step(r,p), lvl=.45+.75*h1(cell.yx+bid+5.0);
   float avg=p*.8; on=mix(avg,on*lvl,fade); if(uB>.5&&h1(cell*1.3+face*5.+bid+9.)>.965) on=0.;
   float t=h1(vec2(fl*91.,seed)); vec3 warm=mix(vec3(1.0,.66,.34),vec3(1.0,.83,.60),h1(cell+3.)), cool=vec3(.70,.86,1.0);
   vec3 lamp= mix(warm,cool,step(.74,t)*office);
   float inner=.72+.28*smoothstep(box.z,box.w,f.y);
   c=mix(wall,pane,win)+win*on*lamp*inner*mix(.42,.80,tower);

  }
  c+=vec3(.55,.33,.15)*.035*exp(-max(vH,0.)/7.0); // street light on the lower floors
 }
 c+=vec3(.62,.80,1.)*.30*smoothstep(196.,262.,vH)*(.35+.65*abs(n.y))*float((vStyle&128)==0); // the two tallest crowns are floodlit
 c=haze(c,vPos);
 gl_FragColor=vec4(pow(c,vec3(1./2.2)),1.0);
}`;
const TVERT = `attribute vec3 iP; attribute vec2 iS; varying vec3 vPos; varying vec3 vL; varying float vR; ${""}
void main(){ vL=position; vR=iS.y; vec3 p=vec3(position.xy*iS.x,position.z*iS.x*(position.z>0.?1.0:3.2))+iP; vPos=(modelMatrix*vec4(p,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*modelMatrix*vec4(p,1.); }`;
const TFRAG = `precision highp float; varying vec3 vPos, vL; varying float vR; ${COMMON}
void main(){ vec3 c=vec3(.0014,.0028,.0052)*(.8+.4*vR); gl_FragColor=vec4(pow(haze(c,vPos),vec3(1./2.2)),1.); }`;
const GVERT = `varying vec3 vPos; void main(){ vec4 w=modelMatrix*vec4(position,1.); vPos=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`;
const GFRAG = `precision highp float; varying vec3 vPos; ${COMMON} void main(){ vec3 c=vec3(.003,.005,.010); gl_FragColor=vec4(pow(haze(c,vPos),vec3(1./2.2)),1.); }`;
const SFRAG = `precision highp float; varying vec2 vUv; uniform vec3 uTop,uMid,uLow; uniform float uHor, uGlow; void main(){ float y=(vUv.y-uHor)/(1.0-uHor); vec3 c= y<0.? mix(vec3(.0017,.0031,.0065),uLow,smoothstep(-.03,0.,y)): mix(uLow, mix(uMid,uTop,smoothstep(.18,1.,y)), smoothstep(0.,.34,y)); float g=exp(-pow((vUv.x-uGlow)*2.1,2.))*exp(-max(y,0.)*5.5); c+=vec3(.040,.046,.062)*g; float n=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453); gl_FragColor=vec4(pow(c,vec3(1./2.2))+(n-.5)/170.,1.); }`;
const uni = { uB: { value: 0 }, uCam: { value: new THREE.Vector3() }, uHazeLo: { value: new THREE.Color().setRGB(.013, .029, .058) }, uHazeHi: { value: new THREE.Color().setRGB(.010, .021, .050) }, uHaze: { value: 5200 } };
let R: THREE.WebGLRenderer; const scene = new THREE.Scene(); const towers: Tower[] = [];
const cx = (180 - 80.8431) / 360, latR = 35.2271 * Math.PI / 180, cy = (1 - Math.log(Math.tan(latR) + 1 / Math.cos(latR)) / Math.PI) / 2;
(window as unknown as Record<string, unknown>).load = async (radius: number, trees: number) => {
  R = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true }); R.setPixelRatio(1); document.body.append(R.domElement);
  const idx = await (await fetch("/city3d/index.json")).json(); let n = 0;
  const mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: uni, side: THREE.DoubleSide });
  const ico = new THREE.IcosahedronGeometry(1, 2), tmat = new THREE.ShaderMaterial({ vertexShader: TVERT, fragmentShader: TFRAG, uniforms: uni });
  const gz = async (f: string) => { let b = await (await fetch("/city3d/" + f)).arrayBuffer(); if (new Uint8Array(b)[0] === 0x1f) b = await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); return b; };
  for (const [k, t] of Object.entries((idx as GridIndex).tiles)) {
    const [x, y] = k.split("/").map(Number), upm = 1 / (WEB_MERCATOR_CIRCUMFERENCE_M * Math.cos(latR));
    const ox = ((x + .5) / W15 - cx) / upm, oy = -((y + .5) / W15 - cy) / upm; if (Math.hypot(ox, oy) > radius) continue;
    if (t.b) { const m = buildMesh(await gz(t.b[0])), g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(m.position, 3)); g.setAttribute("aGround", new THREE.BufferAttribute(m.ground, 1)); g.setAttribute("aNormal", new THREE.BufferAttribute(m.normal, 4, true)); g.setAttribute("uv", new THREE.BufferAttribute(m.uv, 2)); g.setAttribute("aWall", new THREE.BufferAttribute(m.wall, 4, true)); g.setAttribute("aGlass", new THREE.BufferAttribute(m.glass, 4, true)); g.setIndex(new THREE.BufferAttribute(m.index, 1));
      const o = new THREE.Mesh(g, mat); o.position.set(ox, oy, 0); o.frustumCulled = false; scene.add(o); n += m.parts;
      for (let i = 0; i < m.ground.length; i += 1) { const z = m.position[i * 3 + 2]; if (z > 95) towers.push({ x: ox + m.position[i * 3], y: oy + m.position[i * 3 + 1], z: z + m.ground[i] }); } }
    if (t.t && Math.hypot(ox, oy) < trees) { const q = parseTrees(await gz(t.t[0])), side = 1 / W15 / q.unitsPerM, P: number[] = [], S: number[] = [], st = 4;
      for (let j = 0; j < q.cells; j += st) for (let i = 0; i < q.cells; i += st) { const h = q.height[j * q.cells + i] * .2; if (h < 4) continue; const a = rnd(), u = (i + a * st) / q.cells, v = (j + rnd() * st) / q.cells; const gi = Math.min(q.n - 1, Math.round(u * (q.n - 1))), gj = Math.min(q.n - 1, Math.round(v * (q.n - 1))), gr = q.ground[gj * q.n + gi] / 10, r = 2.2 + h * .16 + rnd() * 1.2; P.push((u - .5) * side, (v - .5) * side, gr + h - r); S.push(r, rnd()); }
      const g = new THREE.InstancedBufferGeometry(); g.index = ico.index; g.setAttribute("position", ico.getAttribute("position")); g.setAttribute("iP", new THREE.InstancedBufferAttribute(new Float32Array(P), 3)); g.setAttribute("iS", new THREE.InstancedBufferAttribute(new Float32Array(S), 2)); g.instanceCount = P.length / 3;
      const o = new THREE.Mesh(g, tmat); o.position.set(ox, oy, 0); o.frustumCulled = false; scene.add(o); }
  }
  const gm = new THREE.Mesh(new THREE.PlaneGeometry(60000, 60000), new THREE.ShaderMaterial({ vertexShader: GVERT, fragmentShader: GFRAG, uniforms: uni })); gm.position.z = 196; scene.add(gm);
  return { n, towers: towers.length, top: Math.max(...towers.map((t) => t.z)) };
};
(window as unknown as Record<string, unknown>).shot = (o: View) => {
  const { az, dist, z, tz, fov, w, h, ax = 0, ay = 0, haze = 5200, sx = 0, sy = 0, glow = .5, near = 20, B = 0 } = o; uni.uB.value = B; uni.uHaze.value = haze;
  const a = az * Math.PI / 180, cam = new THREE.PerspectiveCamera(fov, w / h, near, 40000); cam.up.set(0, 0, 1); cam.position.set(ax + Math.sin(a) * dist, ay + Math.cos(a) * dist, z); cam.lookAt(ax, ay, tz); cam.setViewOffset(w, h, sx * w, sy * h, w, h); cam.updateMatrixWorld(true); uni.uCam.value.copy(cam.position);
  const far = new THREE.Vector3(ax - Math.sin(a) * 30000, ay - Math.cos(a) * 30000, 200).project(cam), hor = far.y / 2 + .5;
  R.setSize(w, h, false); R.autoClear = false; R.outputColorSpace = THREE.LinearSRGBColorSpace; R.clear();
  const bg = new THREE.Scene(), q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, vertexShader: "varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}", fragmentShader: SFRAG, uniforms: { uTop: { value: new THREE.Vector3(.0016, .0032, .0070) }, uMid: { value: new THREE.Vector3(.0055, .0120, .0290) }, uLow: { value: new THREE.Vector3(.014, .036, .074) }, uHor: { value: hor }, uGlow: { value: glow } } })); q.frustumCulled = false; bg.add(q); R.render(bg, new THREE.Camera()); R.clearDepth(); R.render(scene, cam);
  const seen = new Map<string, Tower>(); for (const t of towers) { const k = `${Math.round(t.x / 60)},${Math.round(t.y / 60)}`; if (!seen.has(k) || seen.get(k)!.z < t.z) seen.set(k, t); }
  return { hor, tops: [...seen.values()].map((t) => { const v = new THREE.Vector3(t.x, t.y, t.z).project(cam); return [+(v.x / 2 + .5).toFixed(4), +(.5 - v.y / 2).toFixed(4), Math.round(t.z)]; }).sort((p, q) => q[2] - p[2]).slice(0, 12) };
};
