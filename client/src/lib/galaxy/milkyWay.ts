// galaxy/milkyWay: the Milky Way as a place, and the real stars in it. A DeepPart (types.ts).
//
// The gas is walked line by line (galaxyShaders.ts), which is heavy, so it is never done at full sharpness while the
// camera moves: a small picture then, and once the camera rests the sharp one is worked out strip by strip over the next
// frames and faded in. The stars are points and always sharp, so the view never looks soft where the eye is.
import type { SpaceCard } from "../celestial/spaceCards";
import { FULL_VERT, bindTex, noiseCube, program, target, canHalfFloat, type Target } from "./glKit";
import { GAS_FRAG, LAY_FRAG, MAP_FRAG, SPARK_FRAG, SPARK_VERT, STAR_FRAG, STAR_VERT } from "./galaxyShaders";
import { ARMS, CENTRE_M, NEAR, armPoint, dirToGalaxy, fromGalaxy, nearDust, toGalaxy } from "./galaxyModel";
import { decodeStars, starAt, type StarList, type StarNames } from "./starList";
import { centreCard, galaxyCard, starCard, starRadiusM } from "./starCards";
import { GAL } from "./frames";
import { AU_M, LY_M, PC_M, add, len, mul, toScreen, type DeepPart, type DeepPartDeps, type DeepSpot, type DeepTarget, type DeepView, type Vec3 } from "./types";

/** pixels walked while moving, and at rest, computer and phone */
export const GAS_PIXELS = { move: [170_000, 70_000], rest: [1_500_000, 900_000] } as const;
export const GAS_STEPS = { move: [105, 80], rest: [170, 140] } as const;
/** the sparkle's points, computer and phone */
export const SPARKS = [150_000, 60_000] as const;
const MAP_N = 1024, MAP_STRIPS = 16, FADE_FRAMES = 8;
const smooth = (a: number, b: number, x: number): number => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** How bright the gas is shown, by how steeply the disc is seen (the sine): edge-on you look through all of it at once, and
 *  the eye closes down, or the lane of dust along its middle would drown. */
export function gasGlow(tilt: number): number { return 0.3 + 0.7 * smooth(0, 0.42, Math.abs(tilt)); }
/** 1 round the Sun, where the sky is laid out by direction, to 0 once you are out among the arms */
export const insideShare = (sunDistM: number): number => 1 - smooth(Math.log(1_200 * LY_M), Math.log(9_000 * LY_M), Math.log(Math.max(1, sunDistM)));
/** The made-up sparkle comes in only once the Sun's own sky is behind you. */
export const sparkShare = (sunDistM: number): number => smooth(Math.log(1_500 * LY_M), Math.log(12_000 * LY_M), Math.log(Math.max(1, sunDistM)));

/** a direction over the disc: degrees round from the Sun's side, degrees up from it */
const above = (az: number, el: number): Vec3 => { const D = Math.PI / 180, c = Math.cos(el * D); return add(add(mul(GAL.X, c * Math.cos(az * D)), mul(GAL.Y, c * Math.sin(az * D))), mul(GAL.Z, Math.sin(el * D))); };

export function milkyWay({ gl, lowPower, signal, onUpdate }: DeepPartDeps): DeepPart {
  const tier = lowPower ? 1 : 0, half = canHalfFloat(gl);
  const mapP = program(gl, "map", FULL_VERT, MAP_FRAG), gasP = program(gl, "gas", FULL_VERT, GAS_FRAG), layP = program(gl, "lay", FULL_VERT, LAY_FRAG);
  const starP = program(gl, "stars", STAR_VERT, STAR_FRAG), sparkP = program(gl, "sparks", SPARK_VERT, SPARK_FRAG);
  const noise = noiseCube(gl), empty = gl.createVertexArray();
  let map: Target | null = target(gl, MAP_N, MAP_N, half), strip = 0;
  const near = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, near); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, NEAR.nl, NEAR.nb, NEAR.nd, 0, gl.RED, gl.UNSIGNED_BYTE, nearDust());
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, k, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  for (const k of [gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_3D, null);

  // ── the stars ──
  let stars: StarList | null = null, names: StarNames | null = null, starVao: WebGLVertexArrayObject | null = null, bufs: WebGLBuffer[] = [], gone = false, asked = false;
  const things: DeepTarget[] = [{ id: "place:centre", name: "The middle of the Milky Way", kind: "place", at: () => CENTRE_M, radiusM: 30 * LY_M, viewM: 9_000 * LY_M, nearM: 60 * LY_M, from: () => above(200, 28) },
    { id: "place:galaxy", name: "The Milky Way", kind: "place", at: () => CENTRE_M, radiusM: 52_000 * LY_M, viewM: 130_000 * LY_M, nearM: 2_000 * LY_M, from: () => above(195, 52) }];
  const nameOf = new Map<string, number>();
  const load = (): void => {
    if (asked) return;
    asked = true;
    const get = async <T,>(url: string, how: (r: Response) => Promise<T>): Promise<T> => { const r = await fetch(url, { signal }); if (!r.ok) throw new Error(`${url} ${r.status}`); return how(r); };
    Promise.all([get("/space/deep/stars.bin", (r) => r.arrayBuffer()), get("/space/deep/stars.json", (r) => r.json() as Promise<StarNames>)]).then(([b, n]) => {
      if (gone) return;
      const s = decodeStars(b);
      starVao = gl.createVertexArray(); gl.bindVertexArray(starVao);
      // the Sun is one of them
      const at = new Float32Array(s.count * 3 + 3), look = new Float32Array(s.count * 4 + 4); at.set(s.at); look.set(s.look); look.set([4.83, 1, 0.9, 0.76], s.count * 4);
      [[at, 3], [look, 4]].forEach(([d, k], i) => { const q = gl.createBuffer()!; bufs.push(q); gl.bindBuffer(gl.ARRAY_BUFFER, q); gl.bufferData(gl.ARRAY_BUFFER, d as Float32Array, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, k as number, gl.FLOAT, false, 0, 0); });
      gl.bindVertexArray(null);
      stars = s; names = n;
      n.names.forEach(([i, hip, name], k) => {
        const p = starAt(s, i), r = starRadiusM(s.look[i * 4], s.bv[i]), id = `star:${hip}`;
        nameOf.set(id, k);
        things.push({ id, name, kind: "star", at: () => p, radiusM: r, viewM: Math.max(120 * AU_M, r * 900), nearM: Math.max(8 * AU_M, r * 40) });
      });
      onUpdate();
    }).catch((e) => { if (!signal.aborted) { asked = false; console.error("[galaxy] stars", e); } });
  };

  // ── the gas ──
  let quick: Target | null = null, sharp: Target | null = null, sharpKey = "", row = 0, fade = 0, still = 0, tiles = 0;
  const fit = (v: DeepView, most: number): { w: number; h: number } => { const W = v.w * v.dpr, H = v.h * v.dpr, k = Math.min(1, Math.sqrt(most / (W * H))); return { w: Math.max(8, Math.round(W * k)), h: Math.max(8, Math.round(H * k)) }; };
  const remake = (t: Target | null, s: { w: number; h: number }): Target => { if (t && t.w === s.w && t.h === s.h) return t; t?.dispose(); return target(gl, s.w, s.h, half); };
  const vec = (l: WebGLUniformLocation | null, a: Vec3): void => gl.uniform3f(l, a.x, a.y, a.z);

  function bakeMap(): boolean {
    const p = mapP.ready();
    if (!p || !map) return false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, map.fb); gl.viewport(0, 0, MAP_N, MAP_N); gl.disable(gl.BLEND); gl.enable(gl.SCISSOR_TEST);
    const y = Math.round((strip * MAP_N) / MAP_STRIPS); gl.scissor(0, y, MAP_N, Math.round(((strip + 1) * MAP_N) / MAP_STRIPS) - y);
    gl.useProgram(p.p); gl.bindVertexArray(empty); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.SCISSOR_TEST);
    if (++strip < MAP_STRIPS) return false;
    bindTex(gl, 0, map.tex); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D); bindTex(gl, 0, null);
    mapP.dispose();
    return true;
  }
  /** rows y0 to y1 of the gas as this camera sees it */
  function walk(v: DeepView, to: Target, y0: number, y1: number, steps: number, glow: number): void {
    const p = gasP.ready()!, c = toGalaxy(v.cam);
    gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h); gl.disable(gl.BLEND); gl.enable(gl.SCISSOR_TEST); gl.scissor(0, y0, to.w, y1 - y0);
    gl.useProgram(p.p); gl.bindVertexArray(empty);
    vec(p.at("cam"), c); vec(p.at("right"), dirToGalaxy(v.basis.r)); vec(p.at("up"), dirToGalaxy(v.basis.u)); vec(p.at("fwd"), dirToGalaxy(v.basis.f));
    gl.uniform4f(p.at("lens"), v.w / 2 / v.k, v.h / 2 / v.k, (v.w / 2 - v.cx) / v.k, (v.cy - v.h / 2) / v.k);
    gl.uniform1f(p.at("steps"), steps); gl.uniform1f(p.at("seed"), 0); gl.uniform1f(p.at("px"), v.w / v.k / to.w); gl.uniform1f(p.at("glow"), glow); gl.uniform1f(p.at("inside"), insideShare(len(v.cam)));
    gl.uniform1i(p.at("map"), 0); gl.uniform1i(p.at("noise"), 1); gl.uniform1i(p.at("near"), 2);
    bindTex(gl, 2, near, gl.TEXTURE_3D); bindTex(gl, 1, noise.tex, gl.TEXTURE_3D); bindTex(gl, 0, map!.tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.SCISSOR_TEST);
    bindTex(gl, 2, null, gl.TEXTURE_3D); bindTex(gl, 1, null, gl.TEXTURE_3D); bindTex(gl, 0, null);
  }
  function lay(t: Target, k: number, soft: number): void {
    const p = layP.ready()!;
    gl.useProgram(p.p); gl.bindVertexArray(empty); bindTex(gl, 0, t.tex); gl.uniform1i(p.at("a"), 0); gl.uniform2f(p.at("part"), 1, 1); gl.uniform2f(p.at("px"), 1 / t.w, 1 / t.h);
    gl.uniform1f(p.at("k"), k); gl.uniform1f(p.at("soft"), soft); gl.drawArrays(gl.TRIANGLES, 0, 3); bindTex(gl, 0, null);
  }

  const mag = (i: number, cam: Vec3): number => { const p = stars!.at, d = Math.hypot(p[i * 3] - cam.x / PC_M, p[i * 3 + 1] - cam.y / PC_M, p[i * 3 + 2] - cam.z / PC_M); return stars!.look[i * 4] + 5 * Math.log10(Math.max(d, 1e-7) / 10); };

  return {
    draw(v, alpha) {
      load();
      const back = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer, W = Math.round(v.w * v.dpr), H = Math.round(v.h * v.dpr);
      const home = (): void => { gl.bindFramebuffer(gl.FRAMEBUFFER, back); gl.viewport(0, 0, W, H); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); };
      let busy = !stars && asked;
      const far = len(v.cam), at = toGalaxy(v.cam), tilt = gasGlow(at.z / Math.max(1e-6, len(at))), glow = tilt * (0.5 + 0.5 * smooth(Math.log(6_000 * LY_M), Math.log(40_000 * LY_M), Math.log(Math.max(1, far))));
      if (strip < MAP_STRIPS) { bakeMap(); busy = !mapP.failed(); }
      const okay = strip >= MAP_STRIPS && noise.ready() && gasP.ready() && layP.ready();
      if (!okay) busy = busy || !(gasP.failed() || layP.failed() || noise.failed());
      else {
        const s = fit(v, GAS_PIXELS.move[tier]), S = fit(v, GAS_PIXELS.rest[tier]);
        const key = [v.cam.x, v.cam.y, v.cam.z, v.basis.f.x, v.basis.f.y, v.basis.f.z, v.basis.u.x, v.basis.u.y, v.basis.u.z, v.k, v.cx, v.cy, S.w, S.h].join();
        if (key !== sharpKey) { sharpKey = key; row = 0; fade = 0; still = 0; quick = remake(quick, s); walk(v, quick, 0, quick.h, GAS_STEPS.move[tier], glow); }
        else still++;
        if (v.moving) busy = true;
        else if (row < S.h) {
          // the sharp one, a strip a frame, each about what a moving frame costs
          if (still > 0) { sharp = remake(sharp, S); const n = Math.max(4, Math.ceil((GAS_PIXELS.move[tier] * 0.8) / S.w)); walk(v, sharp, row, Math.min(S.h, row + n), GAS_STEPS.rest[tier], glow); row += n; tiles++; }
          busy = true;
        } else if (fade < FADE_FRAMES) { fade++; busy = fade < FADE_FRAMES; }
        home();
        const t = row >= S.h ? smooth(0, FADE_FRAMES, fade) : 0;
        const g = v.gas ?? 1;
        if (t < 1 && quick && g > 0) lay(quick, (1 - t) * g, 1);
        if (t > 0 && sharp && g > 0) lay(sharp, t * g, 1);
      }
      home();
      const view = [2 * v.k / v.w, 2 * v.k / v.h, 2 * v.cx / v.w - 1, 1 - 2 * v.cy / v.h] as const;
      const share = sparkShare(far), k = sparkP.ready();
      if (share > 0 && strip >= MAP_STRIPS && k) {
        gl.useProgram(k.p); gl.bindVertexArray(empty); vec(k.at("cam"), toGalaxy(v.cam)); vec(k.at("right"), dirToGalaxy(v.basis.r)); vec(k.at("up"), dirToGalaxy(v.basis.u)); vec(k.at("fwd"), dirToGalaxy(v.basis.f));
        gl.uniform4f(k.at("view"), ...view); gl.uniform1f(k.at("dpr"), v.dpr); gl.uniform1f(k.at("gain"), share * tilt * (v.gas ?? 1)); gl.uniform1i(k.at("map"), 0); bindTex(gl, 0, map!.tex);
        gl.drawArrays(gl.POINTS, 0, SPARKS[tier]); bindTex(gl, 0, null);
      } else if (share > 0 && !k) busy = busy || !sparkP.failed();
      const q = starP.ready();
      if (stars && starVao && q) {
        gl.useProgram(q.p); gl.bindVertexArray(starVao); gl.uniform3f(q.at("cam"), v.cam.x / PC_M, v.cam.y / PC_M, v.cam.z / PC_M);
        vec(q.at("right"), v.basis.r); vec(q.at("up"), v.basis.u); vec(q.at("fwd"), v.basis.f); gl.uniform4f(q.at("view"), ...view);
        gl.uniform1f(q.at("dpr"), v.dpr); gl.uniform1f(q.at("gain"), v.stars ?? 1); gl.uniform1f(q.at("skip"), 0);
        // inside the planets the Sun is a body of the space view's own, so its point waits till you are well away
        gl.drawArrays(gl.POINTS, 0, stars.count + (far > 3_000 * AU_M ? 1 : 0));
      } else if (stars && !q) busy = busy || !starP.failed();
      gl.bindVertexArray(null); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      return busy;
    },
    spots(v) {
      const out: DeepSpot[] = [], far = len(v.cam);
      if (stars && names && far < 3_000 * LY_M && (v.stars ?? 1) > 0.5) {
        const fade = 1 - smooth(Math.log(900 * LY_M), Math.log(3_000 * LY_M), Math.log(Math.max(1, far)));
        for (const [i, hip, name] of names.names) {
          const m = mag(i, v.cam);
          if (m > 3.2) continue;
          const p = toScreen(starAt(stars, i), v);
          if (!p || p.x < -40 || p.y < -20 || p.x > v.w + 40 || p.y > v.h + 20) continue;
          out.push({ id: `star:${hip}`, name, x: p.x, y: p.y, r: 9, rank: 10 - m, alpha: fade * smooth(3.2, 1.6, m) });
        }
      }
      if (far > 4_000 * LY_M) {
        const a = smooth(Math.log(4_000 * LY_M), Math.log(12_000 * LY_M), Math.log(far)), gone1 = 1 - smooth(Math.log(260_000 * LY_M), Math.log(420_000 * LY_M), Math.log(far));
        const mid = toScreen(CENTRE_M, v);
        if (mid && gone1 > 0) out.push({ id: "place:centre", name: "The middle", note: "26,700 light years from us", x: mid.x, y: mid.y, r: 14, rank: 40, alpha: a * gone1 });
        for (const arm of ARMS) { const s = toScreen(fromGalaxy(armPoint(arm, arm.id === "local" ? 22 : arm.id === "norma" ? -330 : arm.id === "perseus" ? 62 : arm.id === "scutum" ? -70 : -95)), v); if (s && gone1 > 0) out.push({ id: `arm:${arm.id}`, name: arm.name, x: s.x, y: s.y, r: 0, rank: 5, alpha: a * gone1 * 0.75 }); }
      }
      return out;
    },
    targets: () => things,
    card(id, _t, camDistM): SpaceCard | null {
      if (id === "place:centre") return centreCard(camDistM);
      if (id === "place:galaxy") return galaxyCard(camDistM);
      const k = nameOf.get(id);
      if (k === undefined || !stars || !names) return null;
      const [i, hip, name, bayer] = names.names[k];
      return starCard({ name, hip, bayer, pc: len(starAt(stars, i)) / PC_M, mag: stars.mag[i], abs: stars.look[i * 4], bv: stars.bv[i], flags: stars.flags[i] }, camDistM);
    },
    credits: () => [{ text: "Stars: ESA Hipparcos catalogue, through the Big Sky catalog (MIT)" }, { text: "The Milky Way: our own drawing. Its arms, bar and nearby dark clouds stand where they have been measured (Reid et al. 2019, GRAVITY 2019, Zucker et al. 2020); the rest is an artist's view" }],
    dispose() {
      gone = true;
      for (const p of [mapP, gasP, layP, starP, sparkP]) p.dispose();
      noise.dispose(); map?.dispose(); map = null; quick?.dispose(); sharp?.dispose();
      gl.deleteTexture(near); gl.deleteVertexArray(empty); if (starVao) gl.deleteVertexArray(starVao); bufs.forEach((b) => gl.deleteBuffer(b)); bufs = [];
      stars = names = null; things.length = 0;
    },
  };
}


// Law IV: the points drawn at most (sparkle and stars), and the graphics memory: the map with its smaller levels 11 MB,
// noise 1.2, near dust 0.2, the sharp gas 12, the quick one 1.4, the stars 0.9, deepSky's own pictures at 2560x1440 about 60.
export const maxFeatures = 180_000;
export const vramBudget = 90; // MB
