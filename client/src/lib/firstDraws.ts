// firstDraws — the programs of layers that haven't been in view yet, and their first draw.
//
// WHY (owner's PC, 43 layers, 2026-12-28). The first fast zoom out of a visit stood
// still for about a second. Asking the chip after every part of such a frame shows
// what it was busy with: the ends of the sea cables, 151 ms; the dots of old
// earthquakes, 75; dashed lines, 43; the masks on the globe, 85. Each was the first
// draw of a program. Two things make that slow. The layer had nothing in view before,
// so its program did not exist yet. And a finished program isn't quite finished: the
// browser compiles it once more at its first draw, for the kinds of numbers the layer
// hands it (whole numbers of two bytes, mostly).
//
// WHAT THIS DOES. For every layer that is on it says which programs MapLibre will
// draw it with (programsOf), and mapOpening.ts builds them in spare moments. Then each
// is drawn once with the same kinds of numbers, all zero, into a picture of one dot
// that nobody sees (drawOnce). The map's own picture isn't touched.

interface Values { [name: string]: unknown }
export interface AnyLayer {
  id: string; type: string; paint?: { _values?: Values; get(name: string): unknown };
  layout?: { get(name: string): unknown }; getPaintProperty?(name: string): unknown; _evaluatedVisibility?: string;
}
/** MapLibre's ProgramConfiguration: which settings of a layer are the same everywhere */
export type Config = new (layer: unknown, zoom: number, use: (property: string) => boolean) => { cacheKey: string };

/** what a setting is where it doesn't depend on the data; `other` where it does */
const same = (v: unknown, other: unknown) => {
  const p = v as { constantOr?(o: unknown): unknown } | null | undefined;
  return typeof p?.constantOr === "function" ? p.constantOr(other) : v;
};
const any = () => true;

/** The programs this layer is drawn with, as painter.useProgram is asked for them. */
export function programsOf(layer: AnyLayer, Config: Config, zoom: number, isSdf: (image: string) => boolean): [string, unknown[]][] {
  const { paint, type } = layer;
  if (!paint?._values || layer._evaluatedVisibility === "none") return [];
  const see = (name: string) => same(paint.get(name), 1) !== 0;
  if (type === "circle") return see("circle-opacity") || (see("circle-stroke-width") && see("circle-stroke-opacity")) ? [["circle", [new Config(layer, zoom, any)]]] : [];
  if (type === "fill") {
    if (!see("fill-opacity")) return [];
    const more = [new Config(layer, zoom, any)], image = !!same(paint.get("fill-pattern"), 1);
    const out: [string, unknown[]][] = [[image ? "fillPattern" : "fill", more]];
    if (paint.get("fill-antialias")) out.push([image && !layer.getPaintProperty?.("fill-outline-color") ? "fillOutlinePattern" : "fillOutline", more]);
    return out;
  }
  if (type === "line") {
    if (!see("line-opacity") || !see("line-width")) return [];
    const dash = !!same(paint.get("line-dasharray"), 1), gradient = !!layer.getPaintProperty?.("line-gradient");
    const name = same(paint.get("line-pattern"), 1) ? "linePattern" : dash && gradient ? "lineGradientSDF" : dash ? "lineSDF" : gradient ? "lineGradient" : "line";
    return [[name, [new Config(layer, zoom, any)]]];
  }
  if (type === "fill-extrusion") {
    if (!see("fill-extrusion-opacity")) return [];
    return [[same(paint.get("fill-extrusion-pattern"), 1) ? "fillExtrusionPattern" : "fillExtrusion", [new Config(layer, zoom, any)]]];
  }
  if (type === "symbol") {
    const out: [string, unknown[]][] = [], text = same(layer.layout?.get("text-field"), "data"), icon = same(layer.layout?.get("icon-image"), "data");
    if (icon && String(icon)) out.push([isSdf(String(icon)) ? "symbolSDF" : "symbolIcon", [new Config(layer, zoom, (p) => p.startsWith("icon"))]]);
    if (text && String(text)) out.push(["symbolSDF", [new Config(layer, zoom, (p) => p.startsWith("text"))]]);
    return out;
  }
  return [];
}

/** The kinds of numbers MapLibre hands a program, by the name of the value; every other value is a FLOAT. */
export const NUMBERS: Record<string, [number, "SHORT" | "UNSIGNED_SHORT" | "UNSIGNED_BYTE" | "UNSIGNED_INT"]> = {
  a_pos: [2, "SHORT"], a_pos3d: [3, "SHORT"], a_pos_normal: [2, "SHORT"], a_normal_ed: [4, "SHORT"], a_centroid: [2, "SHORT"],
  a_pos_offset: [4, "SHORT"], a_pixeloffset: [4, "SHORT"], a_fade_opacity: [1, "UNSIGNED_INT"],
  a_dasharray_from: [4, "UNSIGNED_SHORT"], a_dasharray_to: [4, "UNSIGNED_SHORT"], a_pattern_from: [4, "UNSIGNED_SHORT"], a_pattern_to: [4, "UNSIGNED_SHORT"],
  a_pixel_ratio_from: [1, "UNSIGNED_SHORT"], a_pixel_ratio_to: [1, "UNSIGNED_SHORT"],
};
/** a line and a label both call a value a_data */
export const numbersOf = (program: string, name: string): (typeof NUMBERS)[string] | undefined =>
  name === "a_data" ? [4, program.startsWith("line") ? "UNSIGNED_BYTE" : "UNSIGNED_SHORT"] : NUMBERS[name];

interface Slot<T = unknown> { get(): T; set(v: T): void }
interface ContextLike {
  gl: WebGL2RenderingContext; program?: Slot; bindVertexArray?: Slot; bindFramebuffer?: Slot; bindRenderbuffer?: Slot; bindVertexBuffer?: Slot; viewport?: Slot;
}
const SLOTS = ["program", "bindVertexArray", "bindFramebuffer", "bindRenderbuffer", "bindVertexBuffer", "viewport"] as const;
const STRIDE = 32, OWN = new WeakMap<object, { dot: WebGLFramebuffer; zeros: WebGLBuffer }>();

/** Draw this program once, where nobody sees it. MapLibre's notes on the state of the
 *  chip are kept right: everything goes through them and is put back. */
export function drawOnce(context_: unknown, program: { program: WebGLProgram; attributes?: Record<string, number>; failedToCreate?: boolean }, name: string): boolean {
  const context = context_ as ContextLike | undefined, gl = context?.gl;
  if (!context || !gl || typeof gl.createVertexArray !== "function" || !program.attributes || program.failedToCreate || gl.isContextLost()
    || SLOTS.some((s) => typeof context[s]?.set !== "function" || typeof context[s]?.get !== "function")) return false;
  const c = context as Required<ContextLike>, was = SLOTS.map((s) => c[s].get());
  const cells = gl.createVertexArray();
  try {
    let own = OWN.get(gl);
    if (!own) {
      const dot = gl.createFramebuffer()!, paper = gl.createRenderbuffer()!, zeros = gl.createBuffer()!;
      c.bindRenderbuffer.set(paper);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, 1, 1);
      c.bindFramebuffer.set(dot);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, paper);
      c.bindVertexBuffer.set(zeros);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(3 * STRIDE), gl.STATIC_DRAW);
      OWN.set(gl, (own = { dot, zeros }));
    }
    c.program.set(program.program);
    c.bindVertexArray.set(cells);
    c.bindVertexBuffer.set(own.zeros);
    for (const [value, at] of Object.entries(program.attributes)) {
      const [many, kind] = numbersOf(name, value) ?? [4, "FLOAT" as const];
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, many, gl[kind], false, STRIDE, 0);
    }
    c.bindFramebuffer.set(own.dot);
    c.viewport.set([0, 0, 1, 1]);
    gl.drawArrays(gl.TRIANGLES, 0, 3); // three times the same point: nothing to colour in
    return true;
  } finally {
    SLOTS.forEach((s, i) => c[s].set(was[i]));
    gl.deleteVertexArray(cells);
  }
}
