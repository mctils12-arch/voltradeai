// globeKit: what every GPU globe of the space view needs from the graphics chip, whichever body it is: the patch mesh, a
// program whose compiler is never waited for, textures sent a few milliseconds at a time, smooth edges for a lander, and
// the browser wiring. It was part of moonGlobe.ts; Mars (marsGlobe.ts) draws with the same pieces (2026-12-29).
//
// Law I: no events and no loop. Law IV: every object made here is freed by its owner's dispose() through the kit's own.
import { holdGl, releaseGl } from "../glContexts";
import { surfacePixelRatio } from "../deviceTier";
import { isLowPowerDevice, type DecodeLike, type FetchLike } from "../../render/tileCore.ts";
import { PATCH_SEGS } from "./moonGlobeMath.ts";
import { fetchPixels, reliefFromPixels, type MapForm, type MapPixels, type ReliefData, type ReliefSpec } from "./moonRelief";

// ── shader text the globes share ─────────────────────────────────────────
/** h1: a number for a place; nd: smooth noise and its slope. What each globe's made-up fine ground is drawn from. */
export const NOISE_GLSL = `float h1(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec3 nd(vec2 p){                                         // value noise and its slope
  vec2 i=floor(p), f=fract(p), u=f*f*f*(f*(f*6.-15.)+10.), du=30.*f*f*(f*(f-2.)+1.);
  float a=h1(i), b=h1(i+vec2(1.,0.)), c=h1(i+vec2(0.,1.)), d=h1(i+vec2(1.,1.));
  return vec3(a+(b-a)*u.x+(c-a)*u.y+(a-b-c+d)*u.x*u.y, du*(vec2(b-a,c-a)+(a-b-c+d)*u.yx));
}`;

// ── a program ───────────────────────────────────────────────────────────────

export interface GlobeProgram<U> {
  prog: WebGLProgram;
  /** the uniforms once the compiler is done; null until then. */
  get(): U | null;
  readonly built: boolean;
  dispose(): void;
}
/** `units`: which texture unit each sampler reads. `onReady` when the program can draw, `onFail` when it never will. */
export function globeProgram<N extends string>(gl: WebGL2RenderingContext, o: {
  name: string; vert: string; frag: string; uniforms: readonly N[]; units: Record<string, number>; onReady: () => void; onFail: () => void;
}): GlobeProgram<Record<N, WebGLUniformLocation | null>> {
  const shader = (type: number, src: string): WebGLShader => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  };
  const prog = gl.createProgram()!, vs = shader(gl.VERTEX_SHADER, o.vert), fs = shader(gl.FRAGMENT_SHADER, o.frag);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  // Asking anything of a program waits for its compiler, and on Windows this shader takes it a quarter of a second: the
  // whole page stood still for it. The browser says when it is done, and until then nothing is asked.
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  const U = (n: string): WebGLUniformLocation | null => gl.getUniformLocation(prog, n);
  let u: Record<N, WebGLUniformLocation | null> | null = null, broken = false, gone = false;
  function get(): typeof u {
    if (u || broken) return u;
    if (parallel && !gl.getProgramParameter(prog, parallel.COMPLETION_STATUS_KHR)) return null;
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      broken = true;
      o.onFail();
      console.error(`[${o.name}]`, new Error(`${o.name} program: ${gl.getProgramInfoLog(prog)} ${[vs, fs].map((s) => gl.getShaderInfoLog(s)).join(" ")}`));
      return null;
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    gl.useProgram(prog);
    for (const n of Object.keys(o.units)) gl.uniform1i(U(n), o.units[n]);
    return (u = Object.fromEntries(o.uniforms.map((n) => [n, U(n)])) as NonNullable<typeof u>);
  }
  const wait = (): void => {
    if (gone || broken) return;
    if (get()) { o.onReady(); return; }
    setTimeout(wait, 30);
  };
  setTimeout(wait, 0);      // the owner is still being made: tell it nothing before it is whole
  return { prog, get, get built() { return u !== null; }, dispose() { gone = true; gl.deleteProgram(prog); } };
}

// ── the patch mesh ──────────────────────────────────────────────────────────

/** (SEGS+1)^2 ground vertices, then a skirt ring that hides the seam between two levels of detail: x, y in -1..1 over the
 *  patch, z = 1 on the skirt. */
export function patchMesh(gl: WebGL2RenderingContext): { vao: WebGLVertexArrayObject; count: number; dispose(): void } {
  const N = PATCH_SEGS + 1;
  const verts: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) verts.push((i / PATCH_SEGS) * 2 - 1, 1 - (j / PATCH_SEGS) * 2, 0);
  for (let j = 0; j < PATCH_SEGS; j++) for (let i = 0; i < PATCH_SEGS; i++) {
    const a = j * N + i;
    idx.push(a, a + N, a + 1, a + 1, a + N, a + N + 1);
  }
  const rim: number[] = [];
  for (let i = 0; i < PATCH_SEGS; i++) rim.push(i);
  for (let j = 0; j < PATCH_SEGS; j++) rim.push(j * N + PATCH_SEGS);
  for (let i = PATCH_SEGS; i > 0; i--) rim.push(PATCH_SEGS * N + i);
  for (let j = PATCH_SEGS; j > 0; j--) rim.push(j * N);
  const s0 = verts.length / 3;
  for (const r of rim) verts.push(verts[r * 3], verts[r * 3 + 1], 1);
  for (let i = 0; i < rim.length; i++) {
    const a = rim[i], b = rim[(i + 1) % rim.length], sa = s0 + i, sb = s0 + ((i + 1) % rim.length);
    idx.push(a, b, sa, b, sb, sa);
  }
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, count: idx.length, dispose() { gl.deleteBuffer(vbo); gl.deleteBuffer(ibo); gl.deleteVertexArray(vao); } };
}

// ── textures ────────────────────────────────────────────────────────────────

export interface TextureKit {
  /** made on unit 7, the one uploads bind to. */
  make(wrapS: number, upload: () => void, mips?: boolean): WebGLTexture;
  flat(rgba: number[]): WebGLTexture;
  /** send a whole map with its smaller levels, a little at a time; null once disposed. */
  map(m: MapPixels, wrapS: number): Promise<WebGLTexture | null>;
  height(r: ReliefData, wrapS: number): Promise<WebGLTexture | null>;
  drop(t: WebGLTexture | null): void;
  /** Three tries at getting a map, then it counts as failed and the caller's old picture stays. */
  attempt(what: string, once: () => Promise<void>): Promise<void>;
  dispose(): void;
}
export function textureKit(gl: WebGL2RenderingContext, o: { name: string; now: () => number; lowPower: boolean; signal: AbortSignal; onFail: () => void }): TextureKit {
  let disposed = false;
  const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
  const anisoMax = aniso ? Math.min(o.lowPower ? 2 : 4, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number) : 0;
  const textures = new Set<WebGLTexture>();
  function make(wrapS: number, upload: () => void, mips = true): WebGLTexture {
    const t = gl.createTexture()!;
    textures.add(t);
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    upload();
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (mips) {
      gl.generateMipmap(gl.TEXTURE_2D);
      if (aniso && anisoMax > 1) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, anisoMax);
    }
    return t;
  }
  // Sending textures: a few milliseconds of every sixtieth of a second, whichever map they belong to. A 4096-wide map
  // sent whole held the page for up to 220 ms, and so did a picture the browser had to unpack on the way.
  const SEND_MS = 4, SEND_BYTES = 4 << 20;
  let turnEnds = 0, spentMs = 0, spentBytes = 0;
  async function paced(bytes: number, send: () => void): Promise<void> {
    for (;;) {
      if (disposed) return;
      const t = o.now();
      if (t >= turnEnds) { turnEnds = t + 16; spentMs = spentBytes = 0; }
      if (spentMs < SEND_MS && spentBytes < SEND_BYTES) {
        spentBytes += bytes;
        send();
        spentMs += o.now() - t;
        return;
      }
      await new Promise((r) => setTimeout(r, Math.max(1, turnEnds - t)));
    }
  }
  return {
    make,
    flat: (v) => make(gl.CLAMP_TO_EDGE, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(v)), false),
    async map(m, wrapS) {
      const ch = m.data.length / (m.w * m.h), all = [m.data, ...m.mips];
      const [internal, format] = ch === 1 ? [gl.R8, gl.RED] : ch === 2 ? [gl.RG8, gl.RG] : [gl.RGBA8, gl.RGBA];
      const t = make(wrapS, () => gl.texStorage2D(gl.TEXTURE_2D, all.length, internal, m.w, m.h), false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (aniso && anisoMax > 1) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, anisoMax);
      for (let i = 0, w = m.w, h = m.h; i < all.length; i++, w = Math.max(1, w >> 1), h = Math.max(1, h >> 1)) {
        const rows = Math.max(1, Math.floor((1 << 20) / (w * ch)));
        for (let y = 0; y < h; y += rows) {
          const n = Math.min(rows, h - y);
          await paced(w * n * ch, () => {
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, t);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.texSubImage2D(gl.TEXTURE_2D, i, 0, y, w, n, format, gl.UNSIGNED_BYTE, all[i].subarray(y * w * ch, (y + n) * w * ch));
          });
        }
      }
      return disposed ? null : t;
    },
    async height(r, wrapS) {
      const { levels } = r;
      const t = make(wrapS, () => gl.texStorage2D(gl.TEXTURE_2D, levels.length, gl.R16F, levels[0].w, levels[0].h), false);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      for (let i = 0; i < levels.length; i++) {
        const l = levels[i];
        for (let y = 0; y < l.h; y += 256) {
          const n = Math.min(256, l.h - y);
          await paced(l.w * n * 2, () => {
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, t);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.texSubImage2D(gl.TEXTURE_2D, i, 0, y, l.w, n, gl.RED, gl.HALF_FLOAT, l.d.subarray(y * l.w, (y + n) * l.w));
          });
        }
      }
      return disposed ? null : t;
    },
    drop(t) { if (t) { gl.deleteTexture(t); textures.delete(t); } },
    async attempt(what, once) {
      for (let n = 0; ; n++) {
        try {
          await once();
          return;
        } catch (err) {
          if (disposed || o.signal.aborted) return;
          if (n >= 2) {
            o.onFail();
            console.error(`[${o.name}] ${what} did not load`, err);
            return;
          }
          await new Promise((r) => setTimeout(r, 500 * (n + 1)));
        }
      }
    },
    dispose() { disposed = true; textures.forEach((t) => gl.deleteTexture(t)); textures.clear(); },
  };
}

// ── smooth edges ────────────────────────────────────────────────────────────

/** Thin struts want smooth edges, and bare ground does not: four samples a pixel, only while the owner asks. */
export function softTarget(gl: WebGL2RenderingContext): { use(w: number, h: number): boolean; show(w: number, h: number): void; drop(): void } {
  let soft: { fb: WebGLFramebuffer; color: WebGLRenderbuffer; depth: WebGLRenderbuffer; w: number; h: number } | null = null;
  function drop(): void {
    if (!soft) return;
    gl.deleteFramebuffer(soft.fb); gl.deleteRenderbuffer(soft.color); gl.deleteRenderbuffer(soft.depth);
    soft = null;
  }
  return {
    drop,
    use(w, h) {
      if (soft && soft.w === w && soft.h === h) { gl.bindFramebuffer(gl.FRAMEBUFFER, soft.fb); return true; }
      drop();
      const fb = gl.createFramebuffer()!, color = gl.createRenderbuffer()!, depth = gl.createRenderbuffer()!;
      soft = { fb, color, depth, w, h };
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.bindRenderbuffer(gl.RENDERBUFFER, color);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, gl.RGBA8, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) return true;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      drop();
      return false;
    },
    show(w, h) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, soft!.fb);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    },
  };
}

// ── the browser wiring ──────────────────────────────────────────────────────

/** What a globe asks of the browser; a test hands in its own. */
export interface GlobeDeps {
  gl: WebGL2RenderingContext;
  /** fetch and unpack one map to plain bytes, off the page's thread where that is possible. */
  loadMap: (url: string, form: MapForm, signal: AbortSignal) => Promise<MapPixels>;
  /** fetch and prepare one elevation picture, off the page's thread where that is possible. */
  loadRelief: (url: string, spec: ReliefSpec, signal: AbortSignal) => Promise<ReliefData>;
  fetchTile: FetchLike;
  decodeTile: DecodeLike;
  now: () => number;
  lowPower?: boolean;
  /** something became drawable: the frame should paint again. */
  onUpdate: () => void;
}
/** How the globe is lit in one frame. */
export interface GlobeLight {
  /** false = the even-lit inspection mode (the panel's lighting switch). */
  realistic: boolean;
  /** 0 = real Sun, 1 = map light (relief lit from the west everywhere, no night side). */
  mapLight: number;
  /** 0..1 direct sunlight left by another body's shadow. */
  sunlit: number;
}
export interface OnCanvas { canvas: HTMLCanvasElement; resize(w: number, h: number, dpr: number): void }

type MapJob = { url: string; spec: ReliefSpec } | { url: string; form: MapForm };
/** The base maps and the elevation through one worker; on the page itself where the worker cannot start. */
function mapLoader(name: string): Pick<GlobeDeps, "loadMap" | "loadRelief"> & { close(): void } {
  let worker: Worker | null = null;
  let seq = 0;
  const open = new Map<number, { job: MapJob; ok: (d: unknown) => void; no: (e: Error) => void }>();
  const onPage = (job: MapJob): Promise<unknown> => fetchPixels(job.url, "form" in job ? job.form : "rgba", "form" in job)
    .then((m) => ("form" in job ? m : reliefFromPixels(m.data, job.spec)));
  const giveUp = (): void => {      // the worker is gone: what it held is done here instead
    worker?.terminate();
    worker = null;
    for (const [id, j] of Array.from(open)) { open.delete(id); onPage(j.job).then(j.ok, j.no); }
  };
  try {
    worker = new Worker(new URL("./moonReliefWorker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev: MessageEvent<{ id: number; data?: unknown; error?: string }>) => {
      const j = open.get(ev.data.id);
      if (!j) return;
      open.delete(ev.data.id);
      if (ev.data.data) j.ok(ev.data.data);
      else j.no(new Error(ev.data.error ?? "no answer"));
    };
    worker.onerror = giveUp;
  } catch (err) {
    console.debug(`[${name}] no worker, the maps are prepared on the page`, err);
  }
  const run = <T,>(job: MapJob, signal: AbortSignal): Promise<T> => new Promise<T>((done, no) => {
    const ok = done as (d: unknown) => void;
    if (signal.aborted) { no(new Error("aborted")); return; }
    if (!worker) { onPage(job).then(ok, no); return; }
    const id = ++seq;
    open.set(id, { job, ok, no });
    worker.postMessage({ id, ...job, url: new URL(job.url, location.href).href });
  });
  return {
    loadMap: (url, form, signal) => run<MapPixels>({ url, form }, signal),
    loadRelief: (url, spec, signal) => run<ReliefData>({ url, spec }, signal),
    close(): void { worker?.terminate(); worker = null; open.clear(); },
  };
}

/** An offscreen canvas, off-thread decoding, capability tier. Null where WebGL2 is missing: the caller then keeps the
 *  old CPU path. `name` = the module, `body` = who holds the context. */
export function mountGlobe<G extends { dispose(): void }>(name: string, body: string, onUpdate: () => void, create: (deps: GlobeDeps) => G): (G & OnCanvas) | null {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) return null;
  holdGl(gl, body);
  const opts: ImageBitmapOptions = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
  const nav = navigator as Navigator & { deviceMemory?: number };
  const maps = mapLoader(name);
  let globe: G;
  try {
    globe = create({
      gl,
      lowPower: isLowPowerDevice({
        deviceMemoryGB: nav.deviceMemory, hardwareConcurrency: nav.hardwareConcurrency,
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) as number, devicePixelRatio: surfacePixelRatio(),
      }),
      loadMap: maps.loadMap,
      loadRelief: maps.loadRelief,
      fetchTile: (url, init) => fetch(url, { signal: init.signal, mode: "cors" }),
      decodeTile: (blob) => createImageBitmap(blob as Blob, opts),
      now: () => performance.now(),
      onUpdate,
    });
  } catch (err) {
    maps.close();
    releaseGl(gl);
    console.error(`[${name}] falling back to the CPU ${body}`, err);
    return null;
  }
  const dispose = globe.dispose.bind(globe);
  return Object.assign(globe, {
    canvas,
    dispose(): void { maps.close(); dispose(); releaseGl(gl); },
    resize(w: number, h: number, dpr: number): void {
      const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== W) canvas.width = W;
      if (canvas.height !== H) canvas.height = H;
    },
  });
}
