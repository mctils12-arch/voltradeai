// photoTone — the satellite photo keeps one tone from far to near and from tile to tile.
//
// WHY (owner 2026-12-28: "not show tiles"). Esri's photo is put together from
// many: far out one even 15 m picture of the world, from about level 12 on
// scenes of different suppliers, years and seasons. Each level and scene has a
// tone of its own, so a tilted view, which shows several levels at once, broke
// into light and dark squares, and zooming changed the colour of the ground.
//
// WHAT THIS DOES. A tile from level 12 on takes over the broad tone of the
// coarser tile it lies in, which took it from the one above, down to level 9,
// the even picture. Broad: averages over a quarter of the tile's width, colour
// by colour. Both show the same ground there, so where the scenes agree nothing
// changes. Everything finer (fields, roads, roofs) is the tile's own.
// It is a power curve, so black stays black and white stays white. Open water
// keeps its own blue: the far picture shows it green near many coasts.
//
// The work is one small draw on the graphics chip when a tile arrives (its
// mipmaps already hold the averages). A tile whose coarser one is still on its
// way waits for it: groundFill.ts asks for that one first.
//
// It reads MapLibre internals, pinned by photoTone.test.ts; if one is missing
// the photo stays as Esri sends it. The published picture is not altered or
// stored, only how it is shown, like the contrast setting beside it.

import { anchorLevel, FIRST_LEVEL, type PhotoManagerLike, type TileIDLike } from "./groundFill.ts";

/** The first level that is matched; up to here the photo is one even picture. */
export const TONED_FROM = 12;
/** Limits of the curve: beyond them the two show different ground (snow, a new lake).
 *  A scene shot through haze needs about 2.4 (Georgia: 123/130/112 against 46/58/19). */
export const CURVE = [0.6, 2.6] as const;
/** The far picture has very little blue; matched to it in full, the near ground looks like paint. */
export const GREYER = 0.15;

/** One channel, as the shader does it: `own` and `want` are the broad averages, 0..1. */
export function toneCurve(value: number, own: number, want: number): number {
  const c = (v: number) => Math.min(0.97, Math.max(0.03, v));
  return value ** Math.min(CURVE[1], Math.max(CURVE[0], Math.log(c(want)) / Math.log(c(own))));
}

const VERT = `#version 300 es
out vec2 uv;
void main(){ vec2 p = vec2(float((gl_VertexID<<1)&2), float(gl_VertexID&2)); uv = p; gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }`;
const FRAG = `#version 300 es
precision highp float;
uniform sampler2D own; uniform sampler2D from; uniform vec4 at; uniform float lod;
in vec2 uv; out vec4 o;
void main(){
  vec4 c = texture(own, uv);
  // averages over a quarter of the tile, read between the middles of the outer cells: the same places in both
  vec2 m = clamp(uv, 0.125, 0.875);
  vec3 a = clamp(textureLod(own, m, 6.0).rgb, 0.03, 0.97);
  vec3 b = clamp(textureLod(from, m*at.z + at.xy, lod).rgb, 0.03, 0.97);
  b = mix(b, vec3(dot(b, vec3(0.299, 0.587, 0.114))), at.w);
  // open water keeps its own blue; land under blue haze has red in it and does not
  float sea = smoothstep(0.06, 0.16, a.b - a.r) * (1.0 - smoothstep(0.12, 0.22, a.r));
  o = vec4(pow(c.rgb, mix(clamp(log(b)/log(a), ${CURVE[0]}, ${CURVE[1]}), vec3(1.0), sea)), c.a);
}`;

interface TextureLike { texture: WebGLTexture; size: [number, number]; useMipmap?: boolean }
interface ContextLike { gl: WebGL2RenderingContext; setDirty(): void }
export interface TonedTile { tileID: TileIDLike; state?: string; aborted?: boolean; texture?: TextureLike | null; hasData(): boolean }

export type Matcher = (tile: TonedTile, coarser: TonedTile) => boolean;

/** The draw itself. Null when the graphics chip or MapLibre offers less than it needs. */
export function createMatcher(context: ContextLike | null | undefined): Matcher | null {
  const gl = context?.gl;
  if (!gl || typeof gl.texStorage2D !== "function" || typeof context?.setDirty !== "function") return null;
  let kit: { program: WebGLProgram; fbo: WebGLFramebuffer; vao: WebGLVertexArrayObject; at: WebGLUniformLocation | null; lod: WebGLUniformLocation | null; size: number } | null = null;
  const build = (size: number) => {
    const shader = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const program = gl.createProgram()!;
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "photo tone");
    const paper = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, paper);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, size, size);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, paper, 0);
    gl.useProgram(program);
    gl.uniform1i(gl.getUniformLocation(program, "own"), 0);
    gl.uniform1i(gl.getUniformLocation(program, "from"), 1);
    return { program, fbo, vao: gl.createVertexArray()!, at: gl.getUniformLocation(program, "at"), lod: gl.getUniformLocation(program, "lod"), size };
  };
  let broken = false;
  const sampled = (t: WebGLTexture, unit: number) => {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };
  return (tile, coarser) => {
    const own = tile.texture, from = coarser.texture;
    const size = own?.size[0] ?? 0;
    if (broken || !own?.texture || !from?.texture || size !== 256 || own.size[1] !== 256 || from.size[0] !== 256 || gl.isContextLost()) return false;
    const up = tile.tileID.canonical.z - coarser.tileID.canonical.z;
    if (up < 1 || up > 6) return false;
    try {
      kit ??= build(size);
      const s = 2 ** -up, { x, y } = tile.tileID.canonical;
      gl.bindVertexArray(kit.vao);
      gl.useProgram(kit.program);
      sampled(own.texture, 0); sampled(from.texture, 1);
      gl.uniform4f(kit.at, (x * s) % 1, (y * s) % 1, s, coarser.tileID.canonical.z < TONED_FROM ? GREYER : 0); // once, at the first step
      gl.uniform1f(kit.lod, 6 - up);
      gl.bindFramebuffer(gl.FRAMEBUFFER, kit.fbo);
      gl.viewport(0, 0, size, size);
      for (const off of [gl.BLEND, gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE, gl.SCISSOR_TEST]) gl.disable(off);
      gl.colorMask(true, true, true, true);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.activeTexture(gl.TEXTURE0); // the tile's own picture is replaced by the drawn one
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, size, size);
      gl.generateMipmap(gl.TEXTURE_2D);
      return true;
    } catch (e) { broken = true; console.debug("[VT] photo tone off:", e); return false; }
    finally {
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
      gl.bindVertexArray(null); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      context.setDirty(); // MapLibre sets everything it needs again
    }
  };
}

interface PhotoSourceLike { loadTile(tile: TonedTile): Promise<unknown>; abortTile?(tile: TonedTile): unknown }

/** Match every tile that arrives. A tile is shown once it is matched, or at once when its coarser one cannot come. */
export function installPhotoTone(tm: PhotoManagerLike | null | undefined, match: Matcher | null): (() => void) | null {
  const src = tm?._source as (PhotoManagerLike["_source"] & Partial<PhotoSourceLike>) | undefined;
  if (!tm || !src || !match || typeof src.loadTile !== "function") return null;
  const stock = src.loadTile;
  const settled = new WeakSet<object>(); // tiles that have the final tone
  const waiting = new Map<TonedTile, (() => void)[]>();
  const coarserOf = (t: TonedTile) => {
    const z = anchorLevel(t.tileID.canonical.z);
    return t.tileID.canonical.z < TONED_FROM || z < FIRST_LEVEL ? undefined : tm.getTile(t.tileID.scaledTo(z)) as TonedTile | undefined;
  };
  const done = (t: TonedTile) => {
    settled.add(t);
    const next = waiting.get(t);
    waiting.delete(t);
    next?.forEach((f) => f());
  };
  const patched = async function (this: unknown, tile: TonedTile): Promise<unknown> {
    let result: unknown;
    settled.delete(tile);
    try { result = await stock.call(this ?? src, tile); }
    catch (e) { done(tile); throw e; }
    const up = tile.hasData() ? coarserOf(tile) : undefined;
    if (!up) { done(tile); return result; }
    if (!settled.has(up)) {
      const was = tile.state;
      tile.state = "loading"; // not on the map yet
      await new Promise<void>((ok) => { const l = waiting.get(up); if (l) l.push(ok); else waiting.set(up, [ok]); });
      if (tile.aborted) { tile.state = "unloaded"; done(tile); return result; }
      tile.state = was;
    }
    if (up.hasData()) match(tile, up);
    done(tile);
    return result;
  };
  // a request that is given up never answers: whoever waits for it goes on without
  const stockAbort = src.abortTile;
  const abort = function (this: unknown, tile: TonedTile): unknown { done(tile); return stockAbort?.call(this ?? src, tile); };
  src.loadTile = patched as PhotoSourceLike["loadTile"];
  src.abortTile = abort;
  return () => { src.loadTile = stock; src.abortTile = stockAbort; };
}
