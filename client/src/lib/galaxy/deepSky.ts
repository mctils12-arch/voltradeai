// galaxy/deepSky: everything past the planets, on one WebGL2 canvas that the space view lays under its own drawing.
//
// The parts (types.ts, DeepPart) draw in linear light into one half-float picture, far to near: the Milky Way and the
// stars (milkyWay.ts), other galaxies, clouds and black holes (deepObjects.ts), the star system you are at
// (starSystems.ts). Then a soft glow round what is bright, and one curve from light to screen for all of it.
//
// COST. Nothing is made, fetched or drawn until the camera has left the Earth's neighbourhood (`alpha` > 0), a still
// camera draws nothing (spaceFrame's loop rests), and the last picture is kept: a frame in which only a label changed
// lays the same picture down again.
import { holdGl, releaseGl } from "../glContexts";
import { surfacePixelRatio } from "../deviceTier";
import { isLowPowerDevice } from "../../render/tileCore.ts";
import { FULL_VERT, bindTex, canHalfFloat, program, target, type Target } from "./glKit";
import type { SpaceCard } from "../celestial/spaceCards";
import type { DeepPart, DeepPartDeps, DeepSpot, DeepTarget, DeepView } from "./types";

const BRIGHT = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D a; uniform vec2 px;
void main(){ vec3 c=vec3(0.); for(int i=0;i<4;i++){ vec2 d=vec2(float(i&1)*2.-1., float(i>>1)*2.-1.); c+=min(texture(a,uv+d*px).rgb,vec3(12.)); }
 c*=.25; float l=max(c.r,max(c.g,c.b)); o=vec4(c*smoothstep(.7,2.2,l),1.); }`;
const BLUR = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D a; uniform vec2 px;
void main(){ vec3 c=texture(a,uv).rgb*.227; float w[4]=float[4](.1946,.1216,.0541,.0162); for(int i=1;i<5;i++){ vec2 d=px*float(i)*1.35; c+=(texture(a,uv+d).rgb+texture(a,uv-d).rgb)*w[i-1]; } o=vec4(c,1.); }`;
// light to screen: bright cores roll off to white without losing their colour on the way; a grain of noise under one
// step of the screen's own keeps dark gas from banding
const SHOW = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D a, b; uniform float alpha;
float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
void main(){ vec3 c=max(texture(a,uv).rgb+texture(b,uv).rgb*.55,0.); float l=max(c.r,max(c.g,c.b))+1e-5; float t=1.-exp(-l*1.25);
 vec3 s=c/l; s=mix(s,vec3(1.),smoothstep(.75,1.,t)*.55); c=pow(s*t,vec3(1./2.2));
 c+=(h(gl_FragCoord.xy)-.5)/255.; o=vec4(c*alpha,alpha); }`;

export interface DeepSky {
  canvas: HTMLCanvasElement;
  /** draws, or keeps the last picture where nothing changed; true while more frames are wanted. */
  render(v: DeepView, alpha: number): boolean;
  /** something of the sky is on the canvas: until then the caller keeps the old one. */
  readonly ready: boolean;
  spots(v: DeepView): DeepSpot[];
  target(id: string): DeepTarget | null;
  targets(): DeepTarget[];
  card(id: string, timeMs: number, camDistM: number): SpaceCard | null;
  credits(v: DeepView): { text: string; short?: string }[];
  dispose(): void;
}

export type PartMaker = (d: DeepPartDeps) => DeepPart;

/** `sky` is made at once; the others arrive when their code has. A part that fails is left out and said in the log. */
export function mountDeepSky(onUpdate: () => void, sky: PartMaker, later: readonly (() => Promise<PartMaker>)[]): DeepSky | null {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) return null;
  holdGl(gl, "deep space");
  const nav = navigator as Navigator & { deviceMemory?: number };
  const lowPower = isLowPowerDevice({ deviceMemoryGB: nav.deviceMemory, hardwareConcurrency: nav.hardwareConcurrency, maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) as number, devicePixelRatio: surfacePixelRatio() });
  const half = canHalfFloat(gl), stop = new AbortController();
  let gone = false, stale = true;
  const again = (): void => { if (gone) return; stale = true; onUpdate(); };
  const deps: DeepPartDeps = { gl, lowPower, signal: stop.signal, onUpdate: again };
  const parts: (DeepPart | null)[] = [null, ...later.map(() => null)];
  try { parts[0] = sky(deps); } catch (e) { console.error("[galaxy] sky", e); releaseGl(gl); return null; }
  let asked = false;
  const ask = (): void => {
    if (asked) return;
    asked = true;
    later.forEach((get, i) => { get().then((mk) => { if (gone) return; parts[i + 1] = mk(deps); again(); }).catch((e) => console.error("[galaxy] part", i, e)); });
  };
  const bright = program(gl, "bright", FULL_VERT, BRIGHT), blur = program(gl, "blur", FULL_VERT, BLUR), show = program(gl, "show", FULL_VERT, SHOW);
  const vao = gl.createVertexArray();
  let main: Target | null = null, copy: Target | null = null, g1: Target | null = null, g2: Target | null = null;
  let key = "", busy = true, drawn = false;
  const each = <T,>(f: (p: DeepPart) => T[]): T[] => parts.flatMap((p) => { if (!p) return []; try { return f(p); } catch (e) { console.error("[galaxy]", e); return []; } });
  const full = (): void => { gl.bindVertexArray(vao); gl.drawArrays(gl.TRIANGLES, 0, 3); };

  function size(v: DeepView): void {
    const w = Math.max(1, Math.round(v.w * v.dpr)), h = Math.max(1, Math.round(v.h * v.dpr));
    if (main && main.w === w && main.h === h) return;
    for (const t of [main, copy, g1, g2]) t?.dispose();
    copy = null;
    canvas.width = w; canvas.height = h;
    main = target(gl!, w, h, half); g1 = target(gl!, Math.max(1, w >> 2), Math.max(1, h >> 2), half); g2 = target(gl!, g1.w, g1.h, half);
    stale = true;
  }
  return {
    canvas,
    get ready() { return drawn; },
    render(v, alpha) {
      if (gone || gl.isContextLost()) return false;
      if (alpha > 0) ask();
      const b = v.basis, k = [v.cam.x, v.cam.y, v.cam.z, b.f.x, b.f.y, b.f.z, b.u.x, b.u.y, b.u.z, v.k, v.cx, v.cy, v.w, v.h, v.dpr, v.timeMs, v.moving, alpha, v.gas, v.stars].join();
      size(v);
      if (!stale && !busy && k === key) return false;
      const S = show.ready(), B = bright.ready(), U = blur.ready();
      if (!S || !B || !U) return !show.failed() && !bright.failed() && !blur.failed();
      stale = false; key = k; busy = false;
      const T = main!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.fb); gl.viewport(0, 0, T.w, T.h);
      gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true);
      gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
      parts.forEach((p, i) => {
        if (!p) return;
        try {
          let under: WebGLTexture | null = null;
          if (p.wantsUnder?.(v)) {
            copy ??= target(gl, T.w, T.h, half);
            gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.fb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, copy.fb);
            gl.blitFramebuffer(0, 0, T.w, T.h, 0, 0, T.w, T.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
            under = copy.tex;
          }
          gl.bindFramebuffer(gl.FRAMEBUFFER, T.fb); gl.viewport(0, 0, T.w, T.h);
          gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
          if (p.draw(v, alpha, under)) busy = true;
        } catch (e) { console.error("[galaxy] part", i, e); p.dispose(); parts[i] = null; }
      });
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      const pass = (q: { p: WebGLProgram; at(n: string): WebGLUniformLocation | null }, to: Target, from: WebGLTexture, x: number, y: number): void => {
        gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h); gl.useProgram(q.p); bindTex(gl, 0, from);
        gl.uniform1i(q.at("a"), 0); gl.uniform2f(q.at("px"), x, y); full();
      };
      pass(B, g1!, T.tex, 1 / T.w, 1 / T.h);
      pass(U, g2!, g1!.tex, 1 / g1!.w, 0); pass(U, g1!, g2!.tex, 0, 1 / g1!.h);
      pass(U, g2!, g1!.tex, 2.6 / g1!.w, 0); pass(U, g1!, g2!.tex, 0, 2.6 / g1!.h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, T.w, T.h); gl.useProgram(S.p);
      bindTex(gl, 1, g1!.tex); bindTex(gl, 0, T.tex);
      gl.uniform1i(S.at("a"), 0); gl.uniform1i(S.at("b"), 1); gl.uniform1f(S.at("alpha"), alpha); full();
      bindTex(gl, 1, null); bindTex(gl, 0, null);
      drawn = true;
      return busy;
    },
    spots: (v) => each((p) => p.spots(v)),
    target(id) { for (const p of parts) { const t = p?.targets().find((x) => x.id === id); if (t) return t; } return null; },
    targets: () => each((p) => p.targets() as DeepTarget[]),
    card(id, t, d) { for (const p of parts) { const c = p?.card(id, t, d); if (c) return c; } return null; },
    credits: (v) => each((p) => p.credits(v)),
    dispose() {
      if (gone) return;
      gone = true; stop.abort();
      parts.forEach((p) => p?.dispose());
      for (const t of [main, copy, g1, g2]) t?.dispose();
      for (const p of [bright, blur, show]) p.dispose();
      gl.deleteVertexArray(vao);
      releaseGl(gl);
    },
  };
}
