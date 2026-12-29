// The drawing programs of the 3D craft, built in the background and shared.
//
// Measured on the owner's laptop (Intel Iris Xe, 2026-12-28): the craft program
// takes 3 to 5 seconds to build the first time, and asking whether it is done
// stops the whole map for that long. So:
//  · it is submitted and then only polled with COMPLETION_STATUS_KHR
//    (KHR_parallel_shader_compile), which never waits. Until it is ready the
//    layers keep drawing the plain shapes, as they do while a model downloads;
//  · planes, the selected plane and ships use one copy per map and projection
//    instead of building it once each.
// A browser without the extension builds it on the spot, as before.

import type { CustomRenderMethodInput } from "maplibre-gl";
import { inSpareTime } from "../mapOpening";

interface Entry { program: WebGLProgram; shaders: WebGLShader[]; ready: boolean; failed: boolean }
interface ParallelCompile { COMPLETION_STATUS_KHR: number }

const byGl = new WeakMap<WebGL2RenderingContext, Map<string, Entry>>();
const POLL_MS = 100;
const polls = new WeakMap<WebGL2RenderingContext, { wakes: Set<() => void>; timer: ReturnType<typeof setTimeout> }>();

function cacheOf(gl: WebGL2RenderingContext): Map<string, Entry> {
  let m = byGl.get(gl);
  if (!m) {
    byGl.set(gl, (m = new Map()));
    // the handles die with the context: a restored one starts over
    (gl.canvas as Partial<HTMLCanvasElement> | undefined)?.addEventListener?.("webglcontextlost", () => byGl.delete(gl), { once: true });
  }
  return m;
}

/** one timer per map, however many layers wait */
function wakeLater(gl: WebGL2RenderingContext, wake: () => void): void {
  const p = polls.get(gl);
  if (p) { p.wakes.add(wake); return; }
  const wakes = new Set([wake]);
  polls.set(gl, { wakes, timer: setTimeout(() => { polls.delete(gl); wakes.forEach((w) => w()); }, POLL_MS) });
}

/**
 * The program for `key`, or null while the driver is still building it (`wake`
 * is called a moment later to look again). One that does not build is reported
 * once and stays null: the layer keeps its plain shapes and nothing else on it
 * stops working.
 */
export function sharedProgram(gl: WebGL2RenderingContext, key: string, source: () => { vert: string; frag: string }, wake: () => void): WebGLProgram | null {
  const cache = cacheOf(gl);
  let e = cache.get(key);
  if (e?.ready) return e.program;
  if (e?.failed || gl.isContextLost()) return null; // a lost context starts over once it is restored
  const parallel = gl.getExtension("KHR_parallel_shader_compile") as ParallelCompile | null;
  if (!e) {
    const program = gl.createProgram() as WebGLProgram;
    const { vert, frag } = source();
    const shaders = ([[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]] as const).map(([type, src]) => {
      const s = gl.createShader(type) as WebGLShader;
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(program, s);
      return s;
    });
    gl.linkProgram(program);
    cache.set(key, (e = { program, shaders, ready: false, failed: false }));
    if (parallel) { wakeLater(gl, wake); return null; }
  }
  if (parallel && !gl.getProgramParameter(e.program, parallel.COMPLETION_STATUS_KHR)) { wakeLater(gl, wake); return null; }
  if (!gl.getProgramParameter(e.program, gl.LINK_STATUS)) {
    if (gl.isContextLost()) { cache.delete(key); return null; }
    const log = [gl.getProgramInfoLog(e.program), ...e.shaders.map((s) => gl.getShaderInfoLog(s))].filter(Boolean).join("\n");
    console.error(`3D models: ${key} did not build, the plain shapes stay: ${log}`);
    e.shaders.forEach((s) => gl.deleteShader(s)); gl.deleteProgram(e.program);
    e.failed = true;
    return null;
  }
  e.shaders.forEach((s) => gl.deleteShader(s)); e.shaders = [];
  e.ready = true;
  return e.program;
}

export interface ShaderKind { variantName: string; vertexShaderPrelude: string; define: string }
interface GlobeInside { style?: { projection?: { _verticalPerspectiveProjection?: { shaderVariantName?: unknown; shaderDefine?: unknown; shaderPreludeCode?: { vertexSource?: unknown } } } } }
const globeKind = new WeakMap<AnyGl, ShaderKind>();

/**
 * Which of MapLibre's two shader kinds the 3D craft are built with: always the
 * globe's. Drawn with transition 0 and the fallback matrix, which on a flat
 * frame IS the flat matrix, it gives the flat map's own positions, so one
 * program does both. With one per kind the second was first asked for when the
 * map crossed from globe to flat (about zoom 12), and the craft being looked at
 * was gone for the 10 seconds it took to build (live, 2026-12-28).
 * The other 3D layers (satellites, airspace, routes, replay) do the same: each
 * built its program again at every crossing and waited for the result, 0.1 to 0.2
 * seconds a layer in the middle of a fast zoom (owner's PC, 2026-12-28).
 * A flat-only map, or a MapLibre that hides its globe, keeps the kind it asks for.
 */
export function craftShaderKind(gl: AnyGl, map: unknown, sd: ShaderKind): ShaderKind {
  if (/^#define GLOBE\b/m.test(sd.define)) { if (!globeKind.has(gl)) globeKind.set(gl, sd); return sd; }
  return globeShaderKind(gl, map) ?? sd;
}
/**
 * The same for a layer whose own code builds for the kind it is handed (the
 * plane silhouettes, flight tracks): it is always handed the globe's. The first
 * zoom out of a visit stood still for 0.55 to 1.1 s while the silhouettes'
 * program was built again (owner's PC, 2026-12-28).
 */
export function oneShaderKind<L extends { render(gl: AnyGl, args: CustomRenderMethodInput): void }>(layer: L, map: unknown): L {
  const render = layer.render;
  layer.render = function (gl, args) { render.call(this, gl, { ...args, shaderData: craftShaderKind(gl, map, args.shaderData) }); };
  return layer;
}
/** the globe's kind before any frame has been drawn; null on a flat-only map */
function globeShaderKind(gl: AnyGl, map: unknown): ShaderKind | null {
  let k = globeKind.get(gl);
  if (!k) {
    const v = (map as GlobeInside | null)?.style?.projection?._verticalPerspectiveProjection, src = v?.shaderPreludeCode?.vertexSource;
    if (typeof v?.shaderVariantName !== "string" || typeof v.shaderDefine !== "string" || typeof src !== "string") return null;
    // the same two lines MapLibre itself puts in front (webgl/draw/draw_custom.ts)
    k = { variantName: v.shaderVariantName, define: v.shaderDefine, vertexShaderPrelude: `const float PI = 3.141592653589793;\nuniform mat4 u_projection_matrix;\n${src}` };
    globeKind.set(gl, k);
  }
  return k;
}

// ── begun when the layer is added, taken when it first draws ──
// Satellites, space junk and the polar caps draw only on the wide map, so each
// built its program in the middle of the first zoom out and the map stood still
// for it: 0.2 s for space junk, 0.17 for the caps, 0.04 to 0.09 for the
// satellites (owner's PC, 2026-12-28).
type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;
const begun = new WeakMap<AnyGl, Map<string, WebGLProgram[]>>();
const isLost = (gl: AnyGl) => !!gl.isContextLost?.();

/** Hand the program to the browser now; nobody waits for it. Without the extension that does this beside the page: nothing. */
export function beginProgram(gl: AnyGl, vert: string, frag: string): void {
  const key = `${vert}\n${frag}`, untaken = begun.get(gl)?.get(key)?.length ?? 0;
  // a layer switched off before it drew leaves its own for the next one
  if (untaken >= 2 || typeof gl.getExtension !== "function" || isLost(gl) || !gl.getExtension("KHR_parallel_shader_compile")) return;
  const program = gl.createProgram();
  if (!program) return;
  for (const [type, src] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]] as const) {
    const s = gl.createShader(type);
    if (!s) { gl.deleteProgram(program); return; }
    gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(program, s); gl.deleteShader(s); // goes with the program
  }
  gl.linkProgram(program);
  let mine = begun.get(gl);
  if (!mine) {
    begun.set(gl, (mine = new Map()));
    (gl.canvas as Partial<HTMLCanvasElement> | undefined)?.addEventListener?.("webglcontextlost", () => begun.delete(gl), { once: true });
  }
  const list = mine.get(key);
  if (list) list.push(program); else mine.set(key, [program]);
  const todo = unasked.get(gl);
  if (todo) todo.push(program); else { unasked.set(gl, [program]); inSpareTime(() => askNext(gl, 0), ASK_MS); }
}
/** The first question about a finished program goes to the graphics chip and waits for all it was given before: 30 to
 *  45 ms each in the middle of a zoom. So it is asked once in a spare moment, one program at a time; the browser keeps
 *  the answer, and where the program's variables are, for whoever takes it. */
const unasked = new WeakMap<AnyGl, WebGLProgram[]>(), ASK_MS = 250, ASKS = 80;
function askNext(gl: AnyGl, tries: number): void {
  const todo = unasked.get(gl) ?? [], ext = isLost(gl) ? null : (gl.getExtension("KHR_parallel_shader_compile") as ParallelCompile | null);
  if (!ext || !todo.length || tries >= ASKS) { unasked.delete(gl); return; }
  const i = todo.findIndex((p) => gl.isProgram(p) ? gl.getProgramParameter(p, ext.COMPLETION_STATUS_KHR) : true);
  if (i >= 0) {
    const [p] = todo.splice(i, 1);
    if (gl.isProgram(p) && gl.getProgramParameter(p, gl.LINK_STATUS)) gl.getUniformLocation(p, "u_matrix");
  }
  inSpareTime(() => askNext(gl, i >= 0 ? 0 : tries + 1), ASK_MS);
}
/** The same, for a layer whose vertex part is made for MapLibre's globe. */
export function beginGlobeProgram(gl: AnyGl, map: unknown, vert: (prelude: string, define: string) => string, frag: string): void {
  const k = globeShaderKind(gl, map);
  if (k) beginProgram(gl, vert(k.vertexShaderPrelude, k.define), frag);
}
/** The program begun for these very texts, now the caller's own to use and delete; null where none was begun or it did not link (building it afresh says why). */
export function takeProgram(gl: AnyGl, vert: string, frag: string): WebGLProgram | null {
  const program = begun.get(gl)?.get(`${vert}\n${frag}`)?.pop();
  if (!program || isLost(gl)) return null;
  if (gl.getProgramParameter(program, gl.LINK_STATUS)) return program;
  gl.deleteProgram(program);
  return null;
}
