// The mark of the GROUND SPOT: a shade, a ring and a dot, painted on the
// ground like a shadow at one place, over the hills where there is 3D ground.
//
// Owner, 2026-12-29, following a satellite on a phone: "it doesn't look like
// it's flat ... like had a 90-degree angle to the earth"; "the dot should chase
// the terrain ... it's painting almost like a shadow". For a day the mark had
// faced the reader (his words the day before: "I dont like the way the ground
// dot looks at weird angle"; that one was a flat dot of 5 px that turned into a
// sliver). Now it lies on the ground and is large enough to: seen at a slant it
// is drawn wider, so its short side stays readable, and no line of it gets
// thinner than a pixel and a half.
//
// Owner, the same day: "the dot at the bottom lags on the ground spot". The
// place is still this frame's own: every point of the mark is worked out here,
// in doubles, with the matrix the map is drawn with (glElev's projectFrameClip,
// the same place the dashed line's shader gives). No map source, no worker.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { FrameProjection, customLayerTransition, inDoubles, projectFrameClip } from "../glElev.js";
import { beginProgram, takeProgram } from "../models/programCache.js";
import { cameraFromClippingPlane, earthOccludes, mercatorToSphere, type Vec3 } from "./occlusion.js";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** CSS px from the middle out, seen from straight above: the dot, its dark rim, the ring, all in a soft shade. */
export const TARGET_PX = { dot: 4.5, rim: 6.5, ringIn: 12, ringOut: 14.5, shade: 24 } as const;
/** seen at a slant the mark is drawn this much wider at most */
export const WIDEST = 3;
/** the mark covers this much of the Earth at most, radians: from very far out it gets smaller instead */
const MOST_RAD = 0.12;

/** the mark's shape: circles of points around the middle, close enough together to follow a hillside */
const AROUND = 48, OUT = [0, 0.25, 0.45, 0.7, 0.85, 1];
export const MARK_POINTS = (AROUND + 1) * OUT.length;
/** where the 3D ground is asked for its height: the middle, then this many ways round at half and at full width */
export const ASK_AROUND = 8, ASK_POINTS = 1 + 2 * ASK_AROUND;

/** Pure: a point of the unit sphere `east`, `north` radians from `at`, as mercator x, y; x in the same world copy as `nearX`. */
export function besides(at: Vec3, east: number, north: number, nearX: number): { x: number; y: number } {
  const c = Math.hypot(at[0], at[2]) || 1e-12, ex = at[2] / c, ez = -at[0] / c; // east lies level
  const n: Vec3 = [-at[1] * at[0] / c, c, -at[1] * at[2] / c];
  const p = [at[0] + ex * east + n[0] * north, at[1] + n[1] * north, at[2] + ez * east + n[2] * north], l = Math.hypot(p[0], p[1], p[2]);
  const x = Math.atan2(p[0], p[2]) / (2 * Math.PI) + 0.5, s = Math.min(1 - 1e-12, Math.max(-1 + 1e-12, p[1] / l));
  return { x: x + Math.round(nearX - x), y: 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI) };
}

/** Where the heights of a mark this wide are asked for, as [east, north] radians. */
export function askAt(i: number, spanRad: number): [number, number] {
  if (i === 0) return [0, 0];
  const k = i - 1, r = k < ASK_AROUND ? spanRad / 2 : spanRad, a = (2 * Math.PI * (k % ASK_AROUND)) / ASK_AROUND;
  return [r * Math.sin(a), r * Math.cos(a)];
}

/** Take the jags out of the asked heights: the mark bends over a mountain, a single peak or gorge under it does not fold it up. */
export function gentle(h: Float64Array): void {
  let near = 0;
  for (const first of [1, 1 + ASK_AROUND]) {
    const v = Array.from({ length: ASK_AROUND }, (_, k) => h[first + k]);
    v.forEach((m, k) => { h[first + k] = m / 2 + (v[(k + 1) % ASK_AROUND] + v[(k + ASK_AROUND - 1) % ASK_AROUND]) / 4; });
    if (first === 1) near = v.reduce((a, m) => a + m, 0) / ASK_AROUND;
  }
  h[0] = (h[0] + near) / 2;
}

/** The ground's height under a point of the mark, a smooth hill through the ones asked for: `out` 0 in the middle to 1 at the rim, `turn` 0 to 1 round. */
export function heightAt(h: ArrayLike<number>, out: number, turn: number): number {
  const a = turn * ASK_AROUND, i = Math.floor(a), f = a - i;
  const round = (first: number) => { // Catmull-Rom round the circle
    const v = (k: number) => h[first + ((i + k + ASK_AROUND) % ASK_AROUND)], p = v(-1), q = v(0), r = v(1), s = v(2);
    return q + 0.5 * f * (r - p + f * (2 * p - 5 * q + 4 * r - s + f * (3 * (q - r) + s - p)));
  };
  const half = round(1), rim = round(1 + ASK_AROUND);
  return h[0] + out * (4 * half - 3 * h[0] - rim + out * 2 * (h[0] - 2 * half + rim)); // and one curve from the middle through half way to the rim
}

export const DOT_VERT_SRC = `#version 300 es
layout(location = 0) in vec3 a_clip;  // this frame's place, worked out in doubles: x, y, w
layout(location = 1) in vec2 a_at;    // how far out it is, in the mark's px; and whether the Earth hides it
out vec2 v_at;
void main() {
  v_at = a_at;
  gl_Position = vec4(a_clip.xy, 0.0, a_clip.z);
}`;

export const DOT_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_at;
out vec4 o;
const vec3 AMBER = vec3(1.0, 0.8196, 0.4), DARK = vec3(0.0431, 0.0706, 0.1255); // #ffd166, #0b1220
float px; // one screen pixel, in the mark's own px, along the way out: more of them where the slant squeezes it
float within(float d, float r) { return 1.0 - smoothstep(r - 0.5 * px, r + 0.5 * px, d); }
void over(vec3 c, float a) { o = vec4(c * a, a) + o * (1.0 - a); }
void main() {
  if (v_at.y > 0.5) discard; // behind the edge of the Earth
  float d = v_at.x;
  px = max(1e-4, length(vec2(dFdx(d), dFdy(d))));
  float mid = ${((TARGET_PX.ringIn + TARGET_PX.ringOut) / 2).toFixed(2)}, ring = max(${((TARGET_PX.ringOut - TARGET_PX.ringIn) / 2).toFixed(2)}, 0.75 * px); // never thinner than 1.5 screen px
  float dotR = max(${TARGET_PX.dot.toFixed(1)}, 1.2 * px), rim = dotR + ${(TARGET_PX.rim - TARGET_PX.dot).toFixed(1)};
  o = vec4(0.0);
  over(DARK, 0.6 * (1.0 - smoothstep(${(TARGET_PX.shade * 0.4).toFixed(1)}, ${TARGET_PX.shade.toFixed(1)}, d))); // a shadow: no edge
  over(DARK, 0.55 * (within(d, mid + ring + 1.0) - within(d, mid - ring - 1.0)));
  over(AMBER, within(d, mid + ring) - within(d, mid - ring));
  over(DARK, 0.8 * within(d, rim));
  over(AMBER, within(d, dotR));
}`;

/** The foot of the mark: mercator x, y, the ground's height there in metres as it is drawn, and around it (askAt's order), if there is 3D ground. */
export interface MarkFoot { x: number; y: number; m: number; around?: ArrayLike<number> | null }

export class GroundDotLayer implements CustomLayerInterface {
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;
  /** half the mark's width on the ground in the last frame, radians; 0 before the first */
  spanRad = 0;
  private map: MapLibreMap | null = null;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private points: WebGLBuffer | null = null;
  private order: WebGLBuffer | null = null;
  private at: MarkFoot | null = null;
  private failed = 0;
  private readonly frame = new FrameProjection();
  private readonly clip = new Float64Array(3);
  private readonly data = new Float32Array(MARK_POINTS * 5);

  constructor(readonly id: string) {}

  /** null for none */
  set(at: MarkFoot | null): void {
    this.at = at;
    this.map?.triggerRepaint();
  }

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map; this.gl = gl; this.forget(); this.failed = 0;
    beginProgram(gl, DOT_VERT_SRC, DOT_FRAG_SRC);
  }

  onRemove(_map: MapLibreMap | null, gl: AnyGl): void {
    if (this.program) gl.deleteProgram(this.program);
    if (this.points) gl.deleteBuffer(this.points);
    if (this.order) gl.deleteBuffer(this.order);
    this.forget(); this.map = null;
  }

  dispose(): void {
    if (this.gl) this.onRemove(null, this.gl);
    this.gl = null; this.at = null;
  }

  private forget(): void { this.program = null; this.points = null; this.order = null; }

  /** Every point of the mark on the screen, [x, y, w, px out, hidden] each; null when none of it is in view. */
  private lay(at: MarkFoot, eye: Vec3 | null, width: number, height: number): Float32Array | null {
    const c = this.clip, f = this.frame, n = mercatorToSphere(at.x, at.y, 0), e = 1e-4;
    projectFrameClip(f, at.x, at.y, at.m, c);
    if (!(c[2] > 0)) return null; // behind the reader
    const x0 = c[0] / c[2] * width / 2, y0 = c[1] / c[2] * height / 2;
    // how the ground lies to the eye: page px per radian to the east and to the north, then along its long and its short way
    const step = (east: number, north: number) => { const p = besides(n, east, north, at.x); projectFrameClip(f, p.x, p.y, at.m, c); return [(c[0] / c[2] * width / 2 - x0) / e, (c[1] / c[2] * height / 2 - y0) / e]; };
    const [a, b] = step(e, 0), [p, q] = step(0, e), s = a * a + b * b + p * p + q * q, d = a * q - b * p;
    const long = Math.sqrt((s + Math.sqrt(Math.max(0, s * s - 4 * d * d))) / 2), slant = Math.abs(d) / (long * long);
    if (!(long > 0)) return null;
    const wide = Math.min(WIDEST, 1 / Math.sqrt(Math.max(1e-6, slant))), span = Math.min(MOST_RAD, (TARGET_PX.shade * wide) / long);
    this.spanRad = span;
    const o = this.data; let i = 0, seen = false, l = Infinity, r = -Infinity, t = Infinity, u = -Infinity;
    for (const out of OUT) for (let k = 0; k <= AROUND; k++) {
      const turn = (k % AROUND) / AROUND, w = 2 * Math.PI * turn, m = at.around ? heightAt(at.around, out, turn) : at.m;
      const v = besides(n, span * out * Math.sin(w), span * out * Math.cos(w), at.x);
      projectFrameClip(f, v.x, v.y, m, c);
      o[i++] = c[0]; o[i++] = c[1]; o[i++] = c[2]; o[i++] = out * TARGET_PX.shade;
      const hidden = !!eye && earthOccludes(eye, mercatorToSphere(v.x, v.y, m));
      o[i++] = hidden ? 1 : 0; seen ||= !hidden;
      if (c[2] > 0) { l = Math.min(l, c[0] / c[2]); r = Math.max(r, c[0] / c[2]); t = Math.min(t, c[1] / c[2]); u = Math.max(u, c[1] / c[2]); }
    }
    return seen && l < 1 && r > -1 && t < 1 && u > -1 ? o : null; // behind the Earth, or out of view
  }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    const map = this.map, at = this.at;
    if (!at || !map || this.failed >= 5) return;
    const pd = args.defaultProjectionData, t = customLayerTransition(map, pd);
    this.frame.capture(inDoubles(map, pd), t);
    // the globe hides its far side by the line's own rule, so the two go together
    const eye = t > 0 ? cameraFromClippingPlane(pd.clippingPlane as unknown as ArrayLike<number>) : null;
    const { width, height } = map.transform, data = this.lay(at, eye, width, height);
    if (!data) return;
    try {
      const p = this.program ?? this.build(gl);
      gl.useProgram(p);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.points);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.order);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.CULL_FACE);
      gl.drawElements(gl.TRIANGLES, ORDER.length, gl.UNSIGNED_SHORT, 0);
      gl.disableVertexAttribArray(0); gl.disableVertexAttribArray(1);
      this.failed = 0;
    } catch (e) {
      this.failed++;
      this.forget(); // a lost context's handles are no good any more
      console.error("[ground spot] could not draw", e);
    }
  }

  private build(gl: AnyGl): WebGLProgram {
    let p = takeProgram(gl, DOT_VERT_SRC, DOT_FRAG_SRC);
    if (!p) {
      p = gl.createProgram();
      if (!p) throw new Error("no program");
      for (const [type, src] of [[gl.VERTEX_SHADER, DOT_VERT_SRC], [gl.FRAGMENT_SHADER, DOT_FRAG_SRC]] as const) {
        const s = gl.createShader(type);
        if (!s) throw new Error("no shader");
        gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s); gl.deleteShader(s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`link: ${gl.getProgramInfoLog(p)}`);
    }
    this.points = gl.createBuffer(); this.order = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.order);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ORDER, gl.STATIC_DRAW);
    return (this.program = p);
  }
}

/** the triangles between the circles, the same for every mark */
const ORDER = (() => {
  const o: number[] = [], row = AROUND + 1;
  for (let j = 0; j + 1 < OUT.length; j++) for (let k = 0; k < AROUND; k++) {
    const a = j * row + k, b = a + row;
    if (j) o.push(a, a + 1, b); // the first circle is the middle: one point
    o.push(a + 1, b + 1, b);
  }
  return new Uint16Array(o);
})();

// Law IV: one mark, one small buffer written each frame
export const maxFeatures = 1;
export const vramBudget = 0.02; // MB
