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
// keeps its own blue there: the far picture shows it green near many coasts. The
// painted sea of the levels before that has its own rule (lib/seaTone.ts).
//
// The work is one small draw on the graphics chip when a tile arrives (its
// mipmaps already hold the averages). A tile whose coarser one is still on its
// way waits for it: groundFill.ts asks for that one first.
//
// It reads MapLibre internals, pinned by photoTone.test.ts; if one is missing
// the photo stays as Esri sends it. The published picture is not altered or
// stored, only how it is shown, like the contrast setting beside it.

import { anchorLevel, FIRST_LEVEL, type PhotoManagerLike, type TileIDLike } from "./groundFill.ts";
import { SEA_GLSL, SEA_LAST, seaUniforms, setSea } from "./seaTone.ts";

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

const SEA_FRAG = `#version 300 es
precision highp float;
uniform sampler2D own; uniform vec2 lod;
in vec2 uv; out vec4 o;${SEA_GLSL}
void main(){
  vec4 c = texture(own, uv);
  o = vec4(seaTone(c.rgb, textureLod(own, uv, lod.x).rgb, textureLod(own, uv, lod.y).rgb), c.a);
}`;

export type Matcher = ((tile: TonedTile, coarser: TonedTile) => boolean) & {
  /** give the painted sea of a tile up to level SEA_LAST its colour */
  sea?(tile: TonedTile): boolean;
  /** the tile is gone, and what was kept of it can go too */
  drop?(tile: TonedTile): void;
};

/** The draw itself. Null when the graphics chip or MapLibre offers less than it needs. */
export function createMatcher(context: ContextLike | null | undefined): Matcher | null {
  const gl = context?.gl;
  if (!gl || typeof gl.texStorage2D !== "function" || typeof context?.setDirty !== "function") return null;
  interface Kit { fbo: WebGLFramebuffer; vao: WebGLVertexArrayObject; size: number
    land: { program: WebGLProgram; at: WebGLUniformLocation | null; lod: WebGLUniformLocation | null }
    sea: { program: WebGLProgram; lod: WebGLUniformLocation | null; at: ReturnType<typeof seaUniforms> } }
  let kit: Kit | null = null;
  const build = (size: number): Kit => {
    const shader = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const link = (frag: string) => {
      const program = gl.createProgram()!;
      gl.attachShader(program, shader(gl.VERTEX_SHADER, VERT));
      gl.attachShader(program, shader(gl.FRAGMENT_SHADER, frag));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "photo tone");
      gl.useProgram(program);
      gl.uniform1i(gl.getUniformLocation(program, "own"), 0);
      return program;
    };
    const land = link(FRAG);
    gl.uniform1i(gl.getUniformLocation(land, "from"), 1);
    const sea = link(SEA_FRAG);
    const paper = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, paper);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, size, size);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, paper, 0);
    return { fbo, vao: gl.createVertexArray()!, size,
      land: { program: land, at: gl.getUniformLocation(land, "at"), lod: gl.getUniformLocation(land, "lod") },
      sea: { program: sea, lod: gl.getUniformLocation(sea, "lod"), at: seaUniforms(gl, sea) } };
  };
  let broken = false;
  // a context that comes back has none of this any more
  (gl.canvas as Partial<HTMLCanvasElement> | undefined)?.addEventListener?.("webglcontextlost", () => { kit = null; before.clear(); });
  const sampled = (t: WebGLTexture, unit: number) => {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };
  /** The tile's own picture, redrawn through a program. */
  const redraw = (own: TextureLike, prepare: (k: Kit) => void): boolean => {
    if (broken || gl.isContextLost()) return false;
    try {
      const size = own.size[0];
      kit ??= build(size);
      gl.bindVertexArray(kit.vao);
      sampled(own.texture, 0);
      prepare(kit);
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
  const whole = (t: TextureLike | null | undefined): t is TextureLike => !!t?.texture && t.size[0] === 256 && t.size[1] === 256;

  // The land of level 12 is matched to the averages of level 9 as Esri sent it: a coast's
  // average would rise with its sea. A quarter-size copy (22 KB) is kept of those tiles.
  const before = new Map<TonedTile, WebGLTexture>();
  const drop = (tile: TonedTile) => { const t = before.get(tile); if (t) { before.delete(tile); gl.deleteTexture(t); } };
  const keep = (tile: TonedTile, own: TextureLike) => {
    drop(tile);
    const side = own.size[0] / 4, copy = gl.createTexture(), fbo = gl.createFramebuffer();
    if (!copy || !fbo) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, own.texture, 2);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, copy);
      gl.texStorage2D(gl.TEXTURE_2D, Math.log2(side) + 1, gl.RGBA8, side, side);
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, side, side);
      gl.generateMipmap(gl.TEXTURE_2D);
      before.set(tile, copy);
    } else gl.deleteTexture(copy);
    gl.deleteFramebuffer(fbo);
    gl.bindTexture(gl.TEXTURE_2D, own.texture);
  };

  const match: Matcher = (tile, coarser) => {
    const own = tile.texture, from = coarser.texture, up = tile.tileID.canonical.z - coarser.tileID.canonical.z;
    if (!whole(own) || !whole(from) || up < 1 || up > 6) return false;
    const copy = before.get(coarser);
    return redraw(own, ({ land }) => {
      const s = 2 ** -up, { x, y } = tile.tileID.canonical;
      gl.useProgram(land.program);
      sampled(copy ?? from.texture, 1);
      gl.uniform4f(land.at, (x * s) % 1, (y * s) % 1, s, coarser.tileID.canonical.z < TONED_FROM ? GREYER : 0); // once, at the first step
      gl.uniform1f(land.lod, Math.max(0, 6 - up - (copy ? 2 : 0)));
    });
  };
  match.sea = (tile) => {
    const own = tile.texture, { z } = tile.tileID.canonical;
    if (z > SEA_LAST || !whole(own)) return false;
    return redraw(own, ({ sea }) => {
      if (z === FIRST_LEVEL) keep(tile, own);
      gl.useProgram(sea.program);
      // the darker levels hold a depth in fewer steps, so their grain would show: wider averages
      if (z > 8) gl.uniform2f(sea.lod, 4, 2); else gl.uniform2f(sea.lod, 3, 0);
      setSea(gl, sea.at, z);
    });
  };
  match.drop = drop;
  return match;
}

interface PhotoSourceLike { loadTile(tile: TonedTile): Promise<unknown>; abortTile?(tile: TonedTile): unknown; unloadTile?(tile: TonedTile): unknown }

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
    if (tile.hasData()) match.sea?.(tile);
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
  const stockUnload = src.unloadTile;
  src.unloadTile = function (this: unknown, tile: TonedTile): unknown { match.drop?.(tile); return stockUnload?.call(this ?? src, tile); };
  return () => { src.loadTile = stock; src.abortTile = stockAbort; src.unloadTile = stockUnload; };
}

interface MapLike { style?: { tileManagers?: Record<string, PhotoManagerLike | undefined> }; on(ev: string, fn: () => void): unknown; painter?: { context?: ContextLike } }

/** The matcher of a map, made when first asked for. */
export function matcherOf(map: unknown): () => Matcher | null {
  let made: Matcher | null | undefined;
  return () => (made ??= createMatcher((map as MapLike).painter?.context));
}

/** The coarse copy under the photo (imagery-pin) takes the same tone, or its sea would show through a gap in another blue. */
export function tonePinned(map: unknown, source: string, matcher: () => Matcher | null): void {
  const m = map as MapLike;
  let on: PhotoManagerLike | undefined;
  const attach = () => {
    const tm = m.style?.tileManagers?.[source];
    if (tm && tm !== on) { on = tm; installPhotoTone(tm, matcher()); }
  };
  m.on("style.load", attach);
  attach();
}
