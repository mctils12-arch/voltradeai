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

import { drawOnce, programsOf, type AnyLayer, type Config } from "./firstDraws.ts";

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
  style?: { map?: unknown; projection?: Record<string, unknown>; _order?: string[]; _layers?: Record<string, AnyLayer>; getImage?(id: string): { sdf?: boolean } | undefined };
  transform?: { zoom?: number };
  useProgram?(name: string, ...rest: unknown[]): ProgramLike;
  render?(...args: unknown[]): unknown;
}
interface MapLike {
  painter?: PainterLike;
  terrain?: { tileManager?: { freeRtt?(): void } } | null;
  _placementDirty?: boolean;
  isMoving?(): boolean;
}
/** one program being built, or built and not taken yet; `stubs` are the
 *  unfinished ones that a layer was given for it */
interface Build { program: WebGLProgram; ready: boolean; ground: boolean; stubs: ProgramLike[] }
/** a program built ahead for the other side of the change, to be put where the painter looks */
interface Ahead { which: string; more: unknown[]; projection: unknown; terrain: boolean; build: Build }
/** call back when the page has time to spare, `ms` from now at the earliest; returns the way to call it off */
type Spare = (work: () => void, ms: number) => Restore;
export const inSpareTime: Spare = (work, ms) => {
  if (typeof window === "undefined") return none;
  let idle = 0;
  const idleWait = window.requestIdleCallback as typeof window.requestIdleCallback | undefined;
  const timer = window.setTimeout(() => { if (idleWait) idle = window.requestIdleCallback(work, { timeout: 150 }); else work(); }, ms);
  return () => { window.clearTimeout(timer); if (idle) window.cancelIdleCallback(idle); };
};
/** layers that waited are given their finished programs a few a frame: taking one costs a few ms */
const TAKEN_A_FRAME = 4;
/** how often the finished ones are looked for, and how long after the last one that still goes on */
const LOOK_MS = 120, LOOKS = 100;
/** the pause after a program's first draw, which keeps the chip busy for up to 0.15 s, and how many layers are gone through at once */
const DRAW_MS = 250, LAYERS = 100;
/** What MapLibre draws on the globe alone, so that nothing on the flat map tells of it: the air's glow (0.9 s in the
 *  frame of the change, owner's PC, 2026-12-28), how far off the chip's globe is, and the globe's depth without 3D ground. */
const GLOBE_ONLY = ["atmosphere", "projectionErrorMeasurement"], GLOBE_BARE = "depth";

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
 * frame or in spare moments, and then also taken in a spare moment: taking one
 * asks the browser for its parts, 5 to 20 ms each while the chip is busy. The
 * first fast zoom out of a visit stood still for 1.5 seconds at the change, 0.6
 * of them for this (43 layers, owner's PC, 2026-12-28). That goes for every
 * kind MapLibre builds, the photo, the ground and the sky included, and again
 * after terrain is switched, which makes every program a new one.
 *
 * When those are done, the programs of the layers that had nothing in view yet
 * are built the same way, both halves, and every program made ahead is drawn once
 * out of sight: see firstDraws.ts.
 */
export function buildShadersInBackground(map: unknown, opts: { spare?: Spare } = {}): Restore {
  const m = map as MapLike | null, painter = m?.painter, gl = painter?.context?.gl;
  const stockUse = painter?.useProgram, stockRender = painter?.render;
  if (!m || !painter || !gl || typeof stockUse !== "function" || typeof stockRender !== "function") return none;
  const ready = (gl.getExtension("KHR_parallel_shader_compile") as { COMPLETION_STATUS_KHR: number } | null)?.COMPLETION_STATUS_KHR;
  if (ready === undefined) return none;
  // by its full source, so that a program finds itself again whatever the key
  const builds = new Map<string, Build>();
  let waiting = 0;
  /** kinds of layer that have been drawn, and those whose other half is to come */
  const drawn = new Set<string>(), ahead: [string, unknown[], ("this side" | "other side")?][] = [];
  /** programs made ahead that were never drawn */
  const undrawn: [string, ProgramLike][] = [];
  /** MapLibre's class of a layer's settings, seen on its way to a program; the programs asked for by it; the layers gone through */
  let Settings: Config | null = null, through = { of: "", at: 0 };
  const planned = new Set<string>();
  let coming: Ahead[] = [];
  /** once with 3D ground and once without: that makes other programs of them */
  const globeDone = new Set<boolean>();
  const globeOnly = () => {
    const ground = !!(painter.style?.map as { terrain?: unknown } | undefined)?.terrain, p = painter.style?.projection;
    if (!p?._verticalPerspectiveProjection || p.useGlobeRendering || globeDone.has(ground)) return;
    globeDone.add(ground);
    for (const which of ground ? GLOBE_ONLY : [...GLOBE_ONLY, GLOBE_BARE]) ahead.push([which, []]);
  };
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
  let kind = "", source: string[] = [], built: Build | null = null, unfinished = false, mayWait = false;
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
      unfinished = aheadOnly || (mayWait && !built.ready && !drawn.has(kind));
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
    const given = this.context, settings = more[0] as { cacheKey?: string; constructor: unknown } | null | undefined;
    if (!Settings && settings?.cacheKey !== undefined) Settings = settings.constructor as Config;
    name = which; rest = more; built = null; mayWait = MAY_WAIT.has(which);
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
        } else { drawn.add(kind); ahead.push([which, more]); globeOnly(); lookLater(); }
      }
      return program;
    } finally { this.context = given; }
  };

  /** Run MapLibre's own builder as if the map were drawn with `projection`. What it
   *  makes lands in the cache it is given; what the painter already has is not made. */
  const beside = (which: string, more: unknown[], projection: unknown): Record<string, ProgramLike> => {
    const made = Object.create(painter.cache ?? null) as Record<string, ProgramLike>;
    name = which; rest = more; built = null;
    context.gl = asked;
    const other = Object.create(painter, {
      cache: { value: made }, context: { value: context }, style: { value: { map: painter.style?.map, projection } },
    }) as PainterLike;
    stockUse.call(other, which, ...more);
    return made;
  };
  const terrainOn = () => !!(painter.style?.map as { terrain?: unknown } | undefined)?.terrain;
  /** Begin the program that this kind of layer needs on the other side of the
   *  change from globe to flat map. Nobody waits for it. */
  const buildOther = ([which, more, side = "other side"]: (typeof ahead)[0]) => {
    const now = painter.style?.projection;
    const projection = now?.[!!now.useGlobeRendering === (side === "other side") ? "_mercatorProjection" : "_verticalPerspectiveProjection"];
    if (!projection) return;
    aheadOnly = true;
    try { beside(which, more, projection); } finally { aheadOnly = false; }
    if (built) coming.push({ which, more, projection, terrain: terrainOn(), build: built });
  };
  /** Take one that is ready and put it where the painter looks for it. */
  const take = (a: Ahead) => {
    mayWait = false;
    try {
      const made = beside(a.which, a.more, a.projection), b = built as Build | null;
      for (const key of Object.keys(made)) { if (b) made[key].program = b.program; const cache = (painter.cache ??= {}); if (cache[key] || made[key].failedToCreate) continue; cache[key] = made[key]; undrawn.push([a.which, made[key]]); }
    } catch { /* it doesn't link: whoever needs it is told, as before */ }
  };
  const isReady = (b: Build) => (b.ready ||= !gl.isContextLost() && !!gl.getProgramParameter(b.program, ready));

  /** the programs of the next layers in line, whether or not they had something in view; false: all done */
  const nextLayers = (): boolean => {
    const st = painter.style, order = st?._order;
    if (!Settings || !order || !st?._layers) return false;
    const of = `${order.length} ${terrainOn()}`;
    if (through.at >= order.length && through.of !== of) through = { of, at: 0 };
    if (through.at >= order.length) return false;
    if (!through.at) through.of = of;
    for (const id of order.slice(through.at, (through.at += LAYERS))) {
      const l = st._layers[id];
      let all: ReturnType<typeof programsOf> = [];
      try { if (l) all = programsOf(l, Settings, painter.transform?.zoom ?? 0, (i) => !!st.getImage?.(i)?.sdf); } catch { all = []; } // it waits until it is drawn, as before
      for (const [which, more] of all) {
        const key = `${which} ${(more[0] as { cacheKey: string }).cacheKey} ${terrainOn()}`;
        if (planned.has(key)) continue;
        planned.add(key);
        ahead.push([which, more, "this side"], [which, more, "other side"]);
      }
    }
    return true;
  };

  const spare = opts.spare ?? inSpareTime;
  let callOff: Restore | null = null, looks = 0;
  const lookLater = () => { looks = 0; callOff ??= spare(look, LOOK_MS); };
  /** one program at a time, and none while the map moves or a layer waits */
  const look = () => {
    callOff = null;
    if (gl.isContextLost()) return;
    let found = false, pause = 0;
    if (!waiting && !m.isMoving?.()) {
      const here = terrainOn(), i = coming.findIndex((a) => a.terrain === here && isReady(a.build));
      if (i >= 0) { found = true; take(coming.splice(i, 1)[0]); }
      else if (ahead.length) { found = true; buildOther(ahead.shift()!); }
      else if (undrawn.length) { found = true; const [which, p] = undrawn.shift()!; if (drawOnce(painter.context, p as Parameters<typeof drawOnce>[1], which)) pause = DRAW_MS; }
      else found = nextLayers();
    }
    looks = found ? 0 : looks + 1;
    if ((found || ahead.length || coming.length) && looks < LOOKS) callOff = spare(look, found ? pause : LOOK_MS);
  };

  const render = function (this: PainterLike, ...args: unknown[]): unknown {
    let redraw = false, taken = 0;
    if (waiting) for (const b of builds.values()) {
      if (!b.stubs.length || (!b.ready && !gl.isContextLost() && (taken >= TAKEN_A_FRAME || !gl.getProgramParameter(b.program, ready)))) continue;
      b.ready = true;
      taken++;
      redraw ||= b.ground && b.stubs.length > 0;
      settle(b);
    }
    if (redraw) m.terrain?.tileManager?.freeRtt?.(); // it was drawn without these layers
    const r = stockRender.apply(this, args);
    // the map is not at rest while a layer waits: ask for the next frame
    if (waiting) m._placementDirty = true;
    else if (ahead.length && !ahead[0][2] && !gl.isContextLost()) buildOther(ahead.shift()!); // the layers not in view wait for a spare moment
    return r;
  };
  painter.useProgram = useProgram;
  painter.render = render;
  return () => {
    if (painter.useProgram === useProgram) painter.useProgram = stockUse;
    if (painter.render === render) painter.render = stockRender;
    callOff?.();
    callOff = null;
    for (const b of builds.values()) settle(b);
    builds.clear();
    ahead.length = 0;
    coming = [];
    undrawn.length = 0;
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
