// sunGlobe: THE LIVING SUN, drawn by the graphics chip: a churning surface, today's real sunspot groups, loops of gas over
// them, prominences, and the real flares of the last days one after another where they happened (sunModel.ts has the
// facts, sunShader.ts the look).
//
// Law I: no events and no loop of its own; render() is called from the space frame's one rAF, and only while the Sun is
// in the picture, so its motion costs nothing when nobody looks. Law IV: 12 MB on the chip (noise 11, strands 0.2), one
// context, freed by dispose(). It fetches nothing but NOAA's lists, and those only once it is drawn.
import { holdGl, releaseGl } from "../glContexts";
import { surfacePixelRatio } from "../deviceTier";
import { isLowPowerDevice } from "../../render/tileCore.ts";
import { globeProgram, type GlobeLight, type OnCanvas } from "./globeKit";
import type { MoonView, Vec3 } from "./moonGlobeMath.ts";
import {
  FlareShow, MAX_REGIONS, MAX_SPOTS, STAND_INS, SUN_FEEDS, flareLight, flareNow, flareSize, parseFlares, parseRegions, regionLon, regionShape, seeded, standInFlares, strandsOf,
  subEarthLon, unit,
  type FlarePlay, type RegionShape, type Strand, type SunFlare, type SunRegion,
} from "./sunModel.ts";
import {
  CURTAIN_COLS, CURTAIN_FRAG, CURTAIN_ROWS, CURTAIN_VERT, FULL_VERT, NOISE_FRAG, NOISE_SIZE, STRAND_FRAG, STRAND_SEGS, STRAND_VERT, SUN_FRAG,
} from "./sunShader.ts";

/** The glow reaches this many solar radii from the middle; nothing is drawn past it. */
export const SUN_REACH = 3.4;
/** Below this the loops are finer than a pixel. */
const STRANDS_FROM_PX = 90;
/** Below this nobody can make out a group: NOAA is not asked. */
const LISTS_FROM_PX = 48;
/** Below this its motion cannot be seen, and it costs nothing. */
const MOVES_FROM_PX = 36;

export type SunState = "loading" | "real" | "made-up";
export interface SunInfo {
  state: SunState;
  /** when NOAA's list of groups was made, and when it was read. */
  listMs: number; readMs: number;
  groups: number; hidden: number; flares: number; days: number; biggest: SunFlare | null;
  play: FlarePlay | null;
}
export interface SunMark { x: number; y: number; play: FlarePlay }
export interface SunGlobe {
  /** draws into the canvas; `dtSec` of the show since the last one. */
  render(v: MoonView, dtSec: number, nowMs: number): void;
  readonly ready: boolean;
  /** the flare in the last picture and its place on screen, css px; null while there is none or it is behind the Sun. */
  mark(): SunMark | null;
  /** the group worth going down to; null until NOAA has answered, or has not. */
  aim(): { lonDeg: number; latDeg: number } | null;
  info(): SunInfo;
  dispose(): void;
}
export interface SunDeps {
  gl: WebGL2RenderingContext;
  getJson: (url: string, signal: AbortSignal) => Promise<unknown>;
  nowMs: () => number;
  lowPower?: boolean;
  onUpdate: () => void;
}

const VIEW = ["uNoise", "uEye", "uTime", "uPx", "uR", "uU", "uF", "uProj"] as const;
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;

export function createSunGlobe(d: SunDeps): SunGlobe {
  const { gl } = d, stop = new AbortController();
  let disposed = false, failed = false, time = 40;
  const onFail = (): void => { failed = true; }, share = d.lowPower ? 0.6 : 1;
  const program = <N extends string>(name: string, vert: string, frag: string, uniforms: readonly N[], units: Record<string, number>) =>
    globeProgram(gl, { name: `sun ${name}`, vert, frag, uniforms, units, onReady: d.onUpdate, onFail });
  const noiseP = program("noise", FULL_VERT, NOISE_FRAG, ["uZ"], {});
  const ballP = program("ball", FULL_VERT, SUN_FRAG, [...VIEW, "uRegions", "uReg", "uAlong", "uAct", "uFlash"], { uNoise: 0, uSpots: 1 });
  const strandP = program("strands", STRAND_VERT, STRAND_FRAG, [...VIEW, "uSize", "uAct", "uAlong"], { uNoise: 0 });
  const curtainP = program("curtains", CURTAIN_VERT, CURTAIN_FRAG, [...VIEW, "uSize"], { uNoise: 0 });
  gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  // ── the noise, a few slices a frame so no frame waits for it ──
  const noise = gl.createTexture()!, noiseFb = gl.createFramebuffer()!;
  let slices = 0;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, noise);
  gl.texStorage3D(gl.TEXTURE_3D, Math.log2(NOISE_SIZE) + 1, gl.RGBA8, NOISE_SIZE, NOISE_SIZE, NOISE_SIZE);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  const empty = gl.createVertexArray()!;
  function makeNoise(): boolean {
    if (slices >= NOISE_SIZE) return true;
    const u = noiseP.get();
    if (!u) return false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, noiseFb); gl.bindVertexArray(empty); gl.useProgram(noiseP.prog);
    gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST); gl.viewport(0, 0, NOISE_SIZE, NOISE_SIZE);
    for (const end = Math.min(NOISE_SIZE, slices + (d.lowPower ? 8 : 16)); slices < end; slices++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, noise, 0, slices);
      gl.uniform1f(u.uZ, (slices + 0.5) / NOISE_SIZE);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.enable(gl.BLEND);
    if (slices < NOISE_SIZE) return false;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, noise); gl.generateMipmap(gl.TEXTURE_3D);
    gl.deleteFramebuffer(noiseFb);
    noiseP.dispose();
    return true;
  }

  // ── meshes: one set of numbers a strand, the ribbon itself is made in the shader ──
  const mesh = (divisor: number): { vao: WebGLVertexArrayObject; count: number; fill(v: number[]): void; drop(): void } => {
    const vao = gl.createVertexArray()!, vbo = gl.createBuffer()!;
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    for (let i = 0; i < 3; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 48, i * 16); gl.vertexAttribDivisor(i, divisor); }
    gl.bindVertexArray(null);
    const m = {
      vao, count: 0,
      fill(v: number[]): void { gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW); m.count = v.length / 12; },
      drop(): void { gl.deleteBuffer(vbo); gl.deleteVertexArray(vao); },
    };
    return m;
  };
  const steady = mesh(1), curtains = mesh(CURTAIN_ROWS), lively = mesh(1);
  const spotsTex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, spotsTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

  // ── what stands on it ──
  let regions: readonly SunRegion[] = STAND_INS, shapes: RegionShape[] = [], show = new FlareShow([], [], 0), state: SunState = "loading", readMs = 0, setAt = 0;
  const reg = new Float32Array(MAX_REGIONS * 4), along = new Float32Array(MAX_REGIONS * 4), busy = new Float32Array(MAX_REGIONS), act = new Float32Array(MAX_REGIONS * 4);
  const flat = (list: readonly Strand[]): number[] => list.flatMap((s) => [s.a.x, s.a.y, s.a.z, s.region, s.b.x, s.b.y, s.b.z, s.high, s.seed, s.lean, s.width, s.kind]);
  let livelyOf: Strand[][] = [], livelyNow = -1;
  function setUp(nowMs: number): void {
    setAt = nowMs;
    shapes = regions.map((r, i) => regionShape(r, i, nowMs));
    const spots = new Float32Array(MAX_REGIONS * MAX_SPOTS * 4);
    const calm: Strand[] = [];
    livelyOf = []; livelyNow = -1;
    shapes.forEach((s, i) => {
      reg.set([s.dir.x, s.dir.y, s.dir.z, s.half], i * 4);
      along.set([s.along.x, s.along.y, s.along.z, s.busy], i * 4);
      busy[i] = s.busy;
      act.set([0, -1, 0, s.spots.length], i * 4);
      s.spots.forEach((p, k) => spots.set([p.x, p.y, p.r, 0], (i * MAX_SPOTS + k) * 4));
      const all = strandsOf(s, i, regions[i].id || i + 1, share);
      calm.push(...all.filter((x) => x.kind === 0));
      livelyOf.push(all.filter((x) => x.kind !== 0));
    });
    steady.fill(flat(calm));
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, spotsTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, MAX_SPOTS, MAX_REGIONS, 0, gl.RGBA, gl.FLOAT, spots);
  }
  {
    // the prominences are made up, the same ones on every visit: two belts in the middle latitudes, clear of the groups
    const rnd = seeded(1859), v: number[] = [];
    for (let i = 0; i < 16; i++) {
      const lon = i * 22.5 + rnd() * 14, lat = (i % 2 ? 1 : -1) * (24 + rnd() * 34), len = 7 + 15 * rnd(), lean = (rnd() - 0.5) * 16;
      const a = unit(lon - len / 2 / Math.cos((lat * Math.PI) / 180), lat - lean / 2), b = unit(lon + len / 2 / Math.cos((lat * Math.PI) / 180), lat + lean / 2);
      v.push(a.x, a.y, a.z, 0.04 + 0.12 * rnd() * rnd(), b.x, b.y, b.z, (rnd() - 0.5) * 0.09, rnd() * 9, 0, 0, 0);
    }
    curtains.fill(v);
  }

  // ── NOAA's lists: once when the Sun is first drawn, again every half hour; what flares right now every two minutes ──
  let flares: SunFlare[] = [], now: SunFlare | null = null, nextList = 0, nextNow = 0, busyList = false, tries = 0, events: unknown = null, recent: unknown = null;
  const rebuild = (nowMs: number): void => { show = new FlareShow(flares, regions, nowMs, now); };
  async function readLists(nowMs: number): Promise<void> {
    busyList = true;
    const ask = (u: string): Promise<unknown> => d.getJson(u, stop.signal).catch((err) => { if (!disposed) console.warn("[sunGlobe]", u, err); return null; });
    const [groups, ev, rec] = await Promise.all([ask(SUN_FEEDS.regions), ask(SUN_FEEDS.events), ask(SUN_FEEDS.recent)]);
    busyList = false;
    if (disposed) return;
    const list = groups ? parseRegions(groups, subEarthLon) : [];
    events = ev ?? events; recent = rec ?? recent;
    if (list.length) { regions = list; state = "real"; readMs = nowMs; tries = 0; } else if (state !== "real") state = "made-up";
    nextList = nowMs + (list.length ? 30 : Math.min(30, 1 + 2 * tries++)) * 60_000;
    flares = state === "real" ? parseFlares(events, recent) : standInFlares(nowMs);
    setUp(nowMs);
    rebuild(nowMs);
    d.onUpdate();
  }
  function readNow(nowMs: number): void {
    nextNow = nowMs + 120_000;
    d.getJson(SUN_FEEDS.latest, stop.signal).then((j) => {
      if (disposed) return;
      const was = now?.maxMs ?? 0;
      now = flareNow(j, d.nowMs());
      if ((now?.maxMs ?? 0) !== was) rebuild(d.nowMs());
    }, (err) => { if (!disposed) console.warn("[sunGlobe] now", err); });
  }

  let mark: SunMark | null = null, play: FlarePlay | null = null;
  const ready = (): boolean => !failed && slices >= NOISE_SIZE && !!ballP.get();
  setUp(d.nowMs());

  return {
    get ready() { if (!failed && !disposed) makeNoise(); return ready(); },
    render(v, dtSec, nowMs) {
      if (disposed || !ready()) return;
      const real = d.nowMs(), discPx = (2 * v.k) / Math.max(1, Math.hypot(v.eye.x, v.eye.y, v.eye.z));
      if (discPx >= LISTS_FROM_PX) {
        if (!busyList && real >= nextList) void readLists(real);
        if (real >= nextNow) readNow(real);
      }
      if (Math.abs(nowMs - setAt) > 3 * 3_600_000) setUp(nowMs);        // the clock moved: the groups drift with it
      time += Math.min(0.1, Math.max(0, dtSec));
      // in graphics-chip pixels, from the bottom left; only the square the glow reaches is drawn
      const { canvas } = gl, W = Math.min(canvas.width, Math.round(v.w * v.dpr)), H = Math.min(canvas.height, Math.round(v.h * v.dpr)), k = v.k * v.dpr;
      const cx = v.cx * v.dpr, cy = H - v.cy * v.dpr, far = Math.hypot(v.eye.x, v.eye.y, v.eye.z);
      const place = (p: Vec3): { x: number; y: number; z: number } => {
        const c = { x: p.x - v.eye.x, y: p.y - v.eye.y, z: p.z - v.eye.z }, z = dot(c, v.f);
        return { x: cx + (k * dot(c, v.r)) / z, y: cy + (k * dot(c, v.u)) / z, z };
      };
      const mid = place({ x: 0, y: 0, z: 0 }), r = far > SUN_REACH * 1.05 && mid.z > 0 ? (k * SUN_REACH) / Math.sqrt(far * far - SUN_REACH * SUN_REACH) * 1.12 : Infinity;
      const x0 = Math.max(0, Math.floor(mid.x - r) || 0), x1 = Math.min(W, Math.ceil(mid.x + r) || 0), y0 = Math.max(0, Math.floor(mid.y - r) || 0), y1 = Math.min(H, Math.ceil(mid.y + r) || 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H); gl.disable(gl.SCISSOR_TEST);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      mark = null;
      if (x1 <= x0 || y1 <= y0) return;
      gl.enable(gl.SCISSOR_TEST); gl.scissor(x0, y0, x1 - x0, y1 - y0);

      // the flare of the moment
      play = show.at(time - 40);
      for (let i = 0; i < shapes.length; i++) act.set([0, -1, 0], i * 4);
      let flash = [0, 0, 0, 1];
      if (play && shapes[play.region]) {
        const s = shapes[play.region], size = flareSize(play.flare.wm2), light = flareLight(play.at), up = 1 + s.half * 0.3, at = place({ x: s.dir.x * up, y: s.dir.y * up, z: s.dir.z * up });
        act.set([light, play.at, size], play.region * 4);
        const toEye = dot(s.dir, v.eye), sees = Math.max(0, Math.min(1, (toEye - 1 + 0.12) / 0.12));
        const lit = light * sees * (0.25 + 0.75 * size);
        flash = [at.x, at.y, at.z > 0 ? lit : 0, Math.max(1, (k * (s.half * 1.6 + 0.5 * size)) / Math.max(1e-3, at.z))];
        if (sees > 0.5 && at.z > 0) mark = { x: at.x / v.dpr, y: (H - at.y) / v.dpr, play };
        if (livelyNow !== play.region) { lively.fill(flat(livelyOf[play.region])); livelyNow = play.region; }
      }

      type U = Record<(typeof VIEW)[number], WebGLUniformLocation | null>;
      const view = (u: U): void => {
        gl.uniform3f(u.uEye, v.eye.x, v.eye.y, v.eye.z); gl.uniform3f(u.uR, v.r.x, v.r.y, v.r.z); gl.uniform3f(u.uU, v.u.x, v.u.y, v.u.z); gl.uniform3f(u.uF, v.f.x, v.f.y, v.f.z);
        gl.uniform4f(u.uProj, k, cx, cy, 0); gl.uniform1f(u.uPx, 1 / k); gl.uniform1f(u.uTime, time);
      };
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, noise);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, spotsTex);
      const b = ballP.get()!;
      gl.useProgram(ballP.prog); view(b);
      gl.uniform1i(b.uRegions, shapes.length); gl.uniform4fv(b.uReg, reg); gl.uniform4fv(b.uAlong, along); gl.uniform4fv(b.uAct, act); gl.uniform4fv(b.uFlash, flash);
      gl.bindVertexArray(empty); gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (discPx < STRANDS_FROM_PX) return;
      const c = curtainP.get();
      if (c) {
        gl.useProgram(curtainP.prog); view(c); gl.uniform2f(c.uSize, W, H);
        gl.bindVertexArray(curtains.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (CURTAIN_COLS + 1) * 2, curtains.count * CURTAIN_ROWS);
      }
      const t = strandP.get();
      if (t) {
        gl.useProgram(strandP.prog); view(t); gl.uniform2f(t.uSize, W, H); gl.uniform4fv(t.uAct, act); gl.uniform1fv(t.uAlong, busy);
        for (const m of play ? [steady, lively] : [steady]) { gl.bindVertexArray(m.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (STRAND_SEGS + 1) * 2, m.count); }
      }
      gl.bindVertexArray(null);
    },
    mark: () => mark,
    aim() {
      if (state === "loading") return null;
      const r = regions[show.busiest(regions)];
      return r ? { lonDeg: regionLon(r, setAt), latDeg: r.latDeg } : null;
    },
    info: () => ({
      state, listMs: regions[0]?.atMs ?? 0, readMs, groups: regions.filter((r) => r.facing).length, hidden: regions.filter((r) => !r.facing).length,
      flares: show.count, days: show.days, biggest: show.biggest, play,
    }),
    dispose() {
      if (disposed) return;
      disposed = true;
      stop.abort();
      [noiseP, ballP, strandP, curtainP].forEach((p) => p.dispose());
      [steady, lively, curtains].forEach((m) => m.drop());
      gl.deleteTexture(noise); gl.deleteTexture(spotsTex); gl.deleteFramebuffer(noiseFb); gl.deleteVertexArray(empty);
    },
  };
}

/** The Sun as the space frame takes its bodies (spaceFrame.ts `Solid`). */
export interface SunBody extends OnCanvas {
  readonly ready: boolean;
  /** true while it moves: the frame goes on drawing. */
  render(v: MoonView, light: GlobeLight, scale?: number, still?: boolean): boolean;
  heightM(): number;
  credits(): { text: string; short?: string }[];
  stats(): { ready: boolean; plain: boolean; info: SunInfo };
  mark: SunGlobe["mark"]; aim: SunGlobe["aim"]; info: SunGlobe["info"];
  dispose(): void;
}
/** In the browser: its own canvas. Null where there is no WebGL2: the old picture of the Sun stays. */
export function mountSunGlobe(onUpdate: () => void, clockMs: () => number): SunBody | null {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, depth: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) return null;
  holdGl(gl, "sun");
  const nav = navigator as Navigator & { deviceMemory?: number };
  let sun: SunGlobe;
  try {
    sun = createSunGlobe({
      gl, onUpdate, nowMs: () => Date.now(),
      getJson: async (url, signal) => {
        const r = await fetch(url, { signal, credentials: "omit", referrerPolicy: "no-referrer" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      },
      lowPower: isLowPowerDevice({ deviceMemoryGB: nav.deviceMemory, hardwareConcurrency: nav.hardwareConcurrency, maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) as number, devicePixelRatio: surfacePixelRatio() }),
    });
  } catch (err) {
    releaseGl(gl);
    console.error("[sunGlobe] the plain Sun stays", err);
    return null;
  }
  // someone who asked their device for less motion gets the same Sun, standing still
  const calm = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  let last = 0;
  return {
    canvas,
    get ready() { return sun.ready; },
    render(v) {
      const t = performance.now(), dt = last ? (t - last) / 1000 : 0;
      last = t;
      sun.render(v, calm ? 0 : dt, clockMs());
      return !calm && (2 * v.k) / Math.max(1, Math.hypot(v.eye.x, v.eye.y, v.eye.z)) >= MOVES_FROM_PX;
    },
    heightM: () => 0,
    credits() {
      const i = sun.info();
      return [
        i.state === "real" ? { text: "Sunspot groups and flares: NOAA Space Weather Prediction Center (public domain)" } : { text: "Sunspots and flares are made up for now: NOAA's list has not come", short: "Sunspots made up" },
        { text: "The Sun's surface, loops and flares are drawn, about 100 times faster than real, in the false colors of ultraviolet pictures" },
      ];
    },
    stats: () => ({ ready: sun.ready, plain: false, info: sun.info() }),
    mark: () => sun.mark(), aim: () => sun.aim(), info: () => sun.info(),
    dispose() { sun.dispose(); releaseGl(gl); },
    resize(w, h, dpr) {
      const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== W) canvas.width = W;
      if (canvas.height !== H) canvas.height = H;
    },
  };
}
