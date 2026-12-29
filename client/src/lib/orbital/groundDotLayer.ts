// The target of the GROUND SPOT: a shade, a ring and a dot, always facing the
// reader, at one place on the ground.
//
// Owner, 2026-12-29, following FLYLAB2: "the dot at the bottom lags on the
// ground spot look at this". The target was three circle layers on a geojson
// source, given a new position every frame. MapLibre sends that to a worker,
// waits, then has the worker build the tiles again, and holds newer positions
// back until the last one is through: the dot was drawn where the satellite HAD
// been, and the busier the map the longer ago. The dashed line (arcLayer) and
// the satellite are drawn from this frame's position. Now the target is too.
//
// The place is worked out here in doubles (glElev's projectFrameClip, the same
// place the line's shader gives); the chip only draws one square of a few px.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { FrameProjection, customLayerTransition, inDoubles, projectFrameClip } from "../glElev.js";
import { beginProgram, takeProgram } from "../models/programCache.js";
import { cameraFromClippingPlane, earthOccludes, mercatorToSphere } from "./occlusion.js";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** CSS px, from the middle out: the dot, its dark rim, then the ring, all on a soft dark disc. */
export const TARGET_PX = { dot: 4.5, rim: 6, ringIn: 11, ringOut: 13, shade: 15 } as const;
const HALF = TARGET_PX.shade + 1; // one more for the soft edge

export const DOT_VERT_SRC = `#version 300 es
uniform vec2 u_at;    // where it stands on the screen, -1 to 1
uniform vec2 u_half;  // half the square's size, same units
out vec2 v_px;        // CSS px from the middle
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  v_px = c * ${HALF.toFixed(1)};
  gl_Position = vec4(u_at + c * u_half, 0.0, 1.0);
}`;

export const DOT_FRAG_SRC = `#version 300 es
precision highp float;
uniform float u_soft;  // half a screen pixel, in CSS px
in vec2 v_px;
out vec4 o;
const vec3 AMBER = vec3(1.0, 0.8196, 0.4), DARK = vec3(0.0431, 0.0706, 0.1255); // #ffd166, #0b1220
float within(float d, float r) { return 1.0 - smoothstep(r - u_soft, r + u_soft, d); }
void over(vec3 c, float a) { o = vec4(c * a, a) + o * (1.0 - a); }
void main() {
  float d = length(v_px);
  o = vec4(0.0);
  over(DARK, 0.45 * within(d, ${TARGET_PX.shade.toFixed(1)}));
  over(AMBER, within(d, ${TARGET_PX.ringOut.toFixed(1)}) - within(d, ${TARGET_PX.ringIn.toFixed(1)}));
  over(DARK, within(d, ${TARGET_PX.rim.toFixed(1)}));
  over(AMBER, within(d, ${TARGET_PX.dot.toFixed(1)}));
}`;

export class GroundDotLayer implements CustomLayerInterface {
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;
  private map: MapLibreMap | null = null;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private uAt: WebGLUniformLocation | null = null;
  private uHalf: WebGLUniformLocation | null = null;
  private uSoft: WebGLUniformLocation | null = null;
  private at: { x: number; y: number; m: number } | null = null;
  private failed = 0;
  private readonly frame = new FrameProjection();
  private readonly clip = new Float64Array(3);

  constructor(readonly id: string) {}

  /** mercator x, y and the ground's height in metres as it is drawn; null for none */
  set(at: { x: number; y: number; m: number } | null): void {
    this.at = at;
    this.map?.triggerRepaint();
  }

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map; this.gl = gl; this.program = null; this.failed = 0;
    beginProgram(gl, DOT_VERT_SRC, DOT_FRAG_SRC);
  }

  onRemove(_map: MapLibreMap | null, gl: AnyGl): void {
    if (this.program) gl.deleteProgram(this.program);
    this.program = null; this.map = null;
  }

  dispose(): void {
    if (this.gl) this.onRemove(null, this.gl);
    this.gl = null; this.at = null;
  }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    const map = this.map, at = this.at;
    if (!at || !map || this.failed >= 5) return;
    const pd = args.defaultProjectionData, t = customLayerTransition(map, pd);
    // the globe hides its far side by the line's own rule, so the two go together
    const eye = t > 0 ? cameraFromClippingPlane(pd.clippingPlane as unknown as ArrayLike<number>) : null;
    if (eye && earthOccludes(eye, mercatorToSphere(at.x, at.y, at.m))) return;
    this.frame.capture(inDoubles(map, pd), t);
    const c = projectFrameClip(this.frame, at.x, at.y, at.m, this.clip);
    if (!(c[2] > 0)) return; // behind the reader
    const { width, height } = map.transform, x = c[0] / c[2], y = c[1] / c[2];
    const hx = (2 * HALF) / width, hy = (2 * HALF) / height;
    if (!(Math.abs(x) < 1 + hx && Math.abs(y) < 1 + hy)) return; // out of view
    try {
      const p = this.program ?? this.build(gl);
      gl.useProgram(p);
      gl.uniform2f(this.uAt, x, y);
      gl.uniform2f(this.uHalf, hx, hy);
      gl.uniform1f(this.uSoft, (0.5 * width) / (gl.drawingBufferWidth || width));
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.CULL_FACE);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      this.failed = 0;
    } catch (e) {
      this.failed++;
      this.program = null; // a lost context's handles are no good any more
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
    this.uAt = gl.getUniformLocation(p, "u_at");
    this.uHalf = gl.getUniformLocation(p, "u_half");
    this.uSoft = gl.getUniformLocation(p, "u_soft");
    return (this.program = p);
  }
}

// Law IV: one target, no buffers at all
export const maxFeatures = 1;
export const vramBudget = 0.01; // MB
