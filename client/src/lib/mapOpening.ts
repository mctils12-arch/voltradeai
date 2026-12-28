// THE MAP WHILE ITS LAYERS ARRIVE (2026-12-27, third part, after manyLayers.ts
// and loadedMap.ts; the owner's goal is every layer on without a slowdown).
//
// MEASURED on the live site at phone size with 47 layers and the first two
// parts installed. Once loaded, a frame took 50-80 ms; in the first 30 seconds
// the page still stood still for seconds at a time. Two causes, both work that
// does not need the page's own thread. Numbers: research/map_opening_2026-12-27.md.
//
//  A. sendPlainData(): before a layer's data goes to a map worker MapLibre
//     copies it by hand, one property at a time, and the browser then copies
//     that copy. The first copy is only needed for MapLibre's own classes. A
//     layer's GeoJSON is plain data, so the browser's copy is enough.
//  B. buildShadersInBackground(): the first draw of each kind of layer builds
//     a program for the graphics chip and waits for it. The browser can build it
//     beside the page; the layer is drawn as soon as it is ready.
//
// NOTHING IS LEFT OUT: the same data arrives in the workers, the same programs
// draw the same layers. These read MapLibre internals; each does nothing when
// a piece is missing, and mapOpening.test.ts pins the pieces against the
// installed source.

type Restore = () => void;
const none: Restore = () => undefined;

// ── A. a layer's data goes to the worker as it is ───────────────────────────

interface Message { type: string; data?: { data?: unknown } }
interface ActorLike {
  target?: { postMessage(message: unknown, ...rest: unknown[]): void };
  sendAsync?(message: Message, ...rest: unknown[]): Promise<unknown>;
}
/** MapLibre's MessageType.loadData, a constant in the build */
const LOAD_DATA = "LD";

/**
 * Patch the class of the map's worker connections. The message is built by the
 * stock code with the layer's data taken out, and the data is put back into the
 * message on its way to the worker. postMessage copies it at that moment, as
 * the stock code does, so a caller may change its object afterwards.
 */
export function sendPlainData(map: unknown): Restore {
  const actor = (map as { style?: { dispatcher?: { actors?: ActorLike[] } } } | null)?.style?.dispatcher?.actors?.[0];
  const proto = actor && (Object.getPrototypeOf(actor) as ActorLike & { __vtPlain?: true });
  const stock = proto?.sendAsync;
  if (!proto || typeof stock !== "function" || typeof actor?.target?.postMessage !== "function" || proto.__vtPlain) return none;
  const send = function (this: ActorLike, message: Message, ...rest: unknown[]): Promise<unknown> {
    const params = message?.data, data = params?.data, target = this.target;
    if (message?.type !== LOAD_DATA || !params || !data || typeof data !== "object" || !target) return stock.call(this, message, ...rest);
    let sent = false;
    this.target = {
      postMessage: (m: unknown, ...r: unknown[]) => {
        const out = m as Message;
        if (!sent && out.type === LOAD_DATA && out.data) { sent = true; out.data.data = data; }
        target.postMessage(m, ...r);
      },
    };
    try {
      return stock.call(this, { ...message, data: { ...params, data: null } }, ...rest);
    } finally { this.target = target; }
  };
  proto.sendAsync = send;
  proto.__vtPlain = true;
  return () => { if (proto.sendAsync === send) { proto.sendAsync = stock; delete proto.__vtPlain; } };
}

// ── B. programs for the graphics chip ───────────────────────────────────────

/** The kinds that are drawn afresh in every frame, so that one frame without
 *  them leaves nothing behind. Not here: what MapLibre keeps after drawing it
 *  once (hillshade, heat maps), and the ground, sky and masks. */
const MAY_WAIT = new Set([
  "fill", "fillPattern", "fillOutline", "fillOutlinePattern", "line", "lineGradient", "linePattern", "lineSDF", "lineGradientSDF",
  "circle", "symbolIcon", "symbolSDF", "symbolTextAndIcon", "fillExtrusion", "fillExtrusionPattern",
]);
/** …and of those, the ones terrain draws into its picture of the ground, which
 *  is kept until something on it changes. */
const ON_GROUND = /^(fill(?!Extrusion)|line)/;

interface ProgramLike { program: WebGLProgram; failedToCreate?: boolean }
interface PainterLike {
  context?: { gl?: WebGL2RenderingContext };
  cache?: Record<string, ProgramLike>;
  style?: { map?: unknown; projection?: Record<string, unknown> };
  useProgram?(name: string, ...rest: unknown[]): ProgramLike;
  render?(...args: unknown[]): unknown;
}
interface MapLike {
  painter?: PainterLike;
  terrain?: { tileManager?: { freeRtt?(): void } } | null;
  _placementDirty?: boolean;
}
/** one program being built, or built and not taken yet; `stubs` are the
 *  unfinished ones that a layer was given for it */
interface Build { program: WebGLProgram; ready: boolean; ground: boolean; stubs: ProgramLike[] }

/**
 * MapLibre's constructor of a program compiles, links and asks at once whether
 * it worked, and the asking is what waits. For the kinds in MAY_WAIT the
 * constructor is given a program that is still being built: MapLibre's own flag
 * for one that could not be made (`failedToCreate`) keeps it from drawing. When
 * the browser says the program is ready the unfinished one is dropped, the
 * constructor runs again and takes the finished program. An error in a program
 * is then thrown from there, as before.
 *
 * Only a kind of layer that was never drawn waits. MapLibre needs all programs
 * again when terrain is switched, and when the globe turns into the flat map
 * between zoom 11 and 12: there layers would blink, so those are built at once
 * as before. For the second, the other half is built ahead, one program a
 * frame, so that nothing is left to build in the middle of a zoom.
 */
export function buildShadersInBackground(map: unknown): Restore {
  const m = map as MapLike | null, painter = m?.painter, gl = painter?.context?.gl;
  const stockUse = painter?.useProgram, stockRender = painter?.render;
  if (!m || !painter || !gl || typeof stockUse !== "function" || typeof stockRender !== "function") return none;
  const ready = (gl.getExtension("KHR_parallel_shader_compile") as { COMPLETION_STATUS_KHR: number } | null)?.COMPLETION_STATUS_KHR;
  if (ready === undefined) return none;
  // by its full source, so that a program finds itself again whatever the key
  const builds = new Map<string, Build>();
  let waiting = 0;
  /** kinds of layer that have been drawn, and those whose other half is to come */
  const drawn = new Set<string>(), ahead: [string, unknown[]][] = [];
  /** the build is taken or done with: whoever was given an unfinished one asks again */
  const settle = (b: Build) => {
    if (!b.stubs.length) return;
    waiting--;
    for (const key in painter.cache) if (b.stubs.includes(painter.cache[key])) delete painter.cache[key];
    b.stubs = [];
  };
  // The constructor that is running, and what is wanted from it. It is handed
  // `asked` in place of the real context, which records what it wants built; no
  // other code sees it.
  let name = "", rest: unknown[] = [], aheadOnly = false;
  let kind = "", source: string[] = [], built: Build | null = null, unfinished = false;
  const asked = Object.create(gl, Object.fromEntries(Object.entries({
    isContextLost: () => gl.isContextLost(),
    createProgram: () => {
      source = [];
      kind = `${name} ${(rest[0] as { cacheKey?: string } | null | undefined)?.cacheKey ?? ""}`;
      return {};
    },
    createShader: (type: number) => ({ type }),
    shaderSource: (s: { type: number }, text: string) => { source.push(`${s.type}`, text); },
    compileShader: () => undefined,
    attachShader: () => undefined,
    deleteShader: () => undefined,
    getShaderParameter: () => true,
    bindAttribLocation: (_p: unknown, i: number, attribute: string) => { source.push(`${i}:${attribute}`); },
    linkProgram: () => {
      const key = source.join("\n");
      built = builds.get(key) ?? { program: start(gl, source), ready: false, ground: ON_GROUND.test(name), stubs: [] };
      unfinished = aheadOnly || (!built.ready && !drawn.has(kind));
      if (unfinished) builds.set(key, built);
      else { builds.delete(key); settle(built); }
      context.gl = gl; // the uniforms made next keep the real one
    },
    getProgramParameter: (_p: unknown, what: number) => (unfinished ? true : gl.getProgramParameter(built!.program, what)),
    getProgramInfoLog: () => gl.getProgramInfoLog(built!.program),
    getUniformLocation: (_p: unknown, uniform: string) => (unfinished ? null : gl.getUniformLocation(built!.program, uniform)),
  }).map(([k, value]) => [k, { value }]))) as WebGL2RenderingContext;
  const context = { gl: asked };

  const useProgram = function (this: PainterLike, which: string, ...more: unknown[]): ProgramLike {
    if (!MAY_WAIT.has(which)) return stockUse.call(this, which, ...more);
    const given = this.context;
    name = which; rest = more; built = null;
    context.gl = asked;
    this.context = context;
    try {
      const program = stockUse.call(this, which, ...more);
      const b = built as Build | null; // null: no constructor ran, the usual case
      if (b) {
        program.program = b.program;
        if (unfinished) {
          program.failedToCreate = true;
          if (!b.stubs.length) waiting++;
          b.stubs.push(program);
        } else if (!drawn.has(kind)) { drawn.add(kind); ahead.push([which, more]); }
      }
      return program;
    } finally { this.context = given; }
  };

  /** Begin the program that this kind of layer needs on the other side of the
   *  change from globe to flat map. Nobody waits for it. */
  const buildOther = ([which, more]: [string, unknown[]]) => {
    const style = painter.style, now = style?.projection;
    const other = now?.[now.useGlobeRendering ? "_mercatorProjection" : "_verticalPerspectiveProjection"];
    if (!style || !other) return;
    name = which; rest = more; aheadOnly = true;
    context.gl = asked;
    const beside = Object.create(painter, {
      cache: { value: {} }, context: { value: context }, style: { value: { map: style.map, projection: other } },
    }) as PainterLike;
    try { stockUse.call(beside, which, ...more); } finally { aheadOnly = false; }
  };

  const render = function (this: PainterLike, ...args: unknown[]): unknown {
    let redraw = false;
    if (waiting) for (const b of builds.values()) {
      if (b.ready || !(gl.isContextLost() || gl.getProgramParameter(b.program, ready))) continue;
      b.ready = true;
      redraw ||= b.ground && b.stubs.length > 0;
      settle(b);
    }
    if (redraw) m.terrain?.tileManager?.freeRtt?.(); // it was drawn without these layers
    const r = stockRender.apply(this, args);
    // the map is not at rest while a layer waits: ask for the next frame
    if (waiting) m._placementDirty = true;
    else if (ahead.length && !gl.isContextLost()) buildOther(ahead.shift()!);
    return r;
  };
  painter.useProgram = useProgram;
  painter.render = render;
  return () => {
    if (painter.useProgram === useProgram) painter.useProgram = stockUse;
    if (painter.render === render) painter.render = stockRender;
    for (const b of builds.values()) settle(b);
    builds.clear();
    ahead.length = 0;
  };
}

/** Compile and link without asking for the result. `source` as recorded above:
 *  shader type, text, type, text, then "index:attribute" for each attribute. */
function start(gl: WebGL2RenderingContext, source: string[]): WebGLProgram {
  const program = gl.createProgram() as WebGLProgram;
  for (const i of [0, 2]) {
    const shader = gl.createShader(Number(source[i])) as WebGLShader;
    gl.shaderSource(shader, source[i + 1]);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader); // goes with the program
  }
  for (const a of source.slice(4)) {
    const at = a.indexOf(":");
    gl.bindAttribLocation(program, Number(a.slice(0, at)), a.slice(at + 1));
  }
  gl.linkProgram(program);
  return program;
}

// ── both, on one map ────────────────────────────────────────────────────────

/** Install A and B, right after the map is made and before its layers. */
export function installMapOpening(map: unknown): Restore {
  const undo = [sendPlainData(map), buildShadersInBackground(map)];
  return () => undo.reverse().forEach((f) => f());
}
