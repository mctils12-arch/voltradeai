// SATELLITE MESHES — the drawing half of SatModelLayer for the designed
// models (/models/sat_*.vtm and nasa_*.vtm). The layer decides which craft,
// where and how big on screen; this draws a lit mesh there.
//
// Model axes: x along the solar wings, y the direction of flight, z away from
// Earth. The craft is shown at a constant screen size with a camera-driven
// attitude (SatModelLayer's rule: the model holds still, turning the map
// turns the view of it), so the attitude is typical of the design, not a
// measured one. The sunlight is real: the sun's direction at the craft's
// position now, and dim while it is in Earth's shadow.

import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { VT_PROJ_ELEV_GLSL, VT_PROJECT_3D_GLSL, VT_NEAR_GLSL, NearFrame, bindNear, inDoubles, customLayerTransition, projectFrameClip, type FrameProjection } from "../glElev.js";
import { VT_LIT_GLSL } from "./litShader.js";
import { craftUrl, requestCraft, sunEnu } from "./craftField.js";
import { craftShaderKind, sharedProgram } from "./programCache.js";
import { boundsBox, type PixelBox } from "./smoothPass.js";
import { VTM2_VERTEX_BYTES, craftMeshNow, type CraftMesh } from "./vtm2.js";

/** half the model's longest side, in the same units as the class forms */
const HALF = 1.2;
const EARTH_KM = 6371;

export const SAT_MESH_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
${VT_NEAR_GLSL}
in vec3 a_pos; in vec2 a_meta; in vec4 a_nrm; in vec4 a_col;
uniform vec3 u_anchor;     // mercX, mercY, altMeters
uniform vec3 u_mn, u_mx;
uniform mat3 u_att;        // model -> screen (x right, y up, z to the viewer)
uniform float u_scaleClip, u_aspect, u_unit;
out vec3 v_nrm; out vec4 v_col; out vec3 v_loc;
flat out ivec2 v_kind;
void main() {
  v_nrm = a_nrm.xyz; v_col = a_col; v_kind = ivec2(int(a_nrm.w * 127.0 + 0.5), int(a_meta.y + 0.5));
  vec3 loc = mix(u_mn, u_mx, a_pos);
  v_loc = loc * u_unit * 4.0; // foil grain at the same scale on any craft
#ifdef GLOBE
  // far-side cull on the anchor, identical to satLayer/modelLayer
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 satPos = projectToSphere(u_anchor.xy) * (1.0 + u_anchor.z / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = satPos - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) {
      vec3 closest = cam + t * v;
      if (dot(closest, closest) < 0.998001) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    }
  }
#endif
  vec4 anchor = vtNear3D(vec2(0.0), u_vtRef.z); // worked out in doubles: 32 bits on the whole earth jump by metres
  vec3 p = u_att * ((loc - 0.5 * (u_mn + u_mx)) * u_unit);
  gl_Position = anchor + vec4(p.x * u_scaleClip / u_aspect, p.y * u_scaleClip, 0.0, 0.0) * anchor.w;
  gl_Position.z = (-p.z * 0.4 - ((v_kind.y & 1) != 0 ? 0.002 : 0.0)) * gl_Position.w;
}`;

const SAT_MESH_FRAG_SRC = `#version 300 es
precision highp float;
${VT_LIT_GLSL}
in vec3 v_nrm; in vec4 v_col; in vec3 v_loc;
flat in ivec2 v_kind;
uniform vec3 u_view, u_sun;  // both in the model's own axes
uniform float u_day;
out vec4 o;
void main() {
  vec3 N = normalize(v_nrm);
  float facing = dot(N, u_view);
  if ((v_kind.y & 5) != 0 && facing < 0.0) discard; // markings and one-sided panels
  if (facing < 0.0) N = -N;
  o = vtLit(v_col.rgb, v_kind.x, N, u_view, u_sun, v_col.a, u_day, 1.0, v_loc);
}`;

/** What is left of the light in Earth's shadow. The photo map under a craft is
 *  bright at any hour, so a darker one crossed it as a solid black shape. */
const IN_SHADOW = 0.6;
/** Pure: IN_SHADOW inside Earth's shadow, 1 in sunlight. */
export function satSunlight(sunUp: number, altKm: number): number {
  if (sunUp >= 0) return 1;
  const miss = Math.sqrt(Math.max(0, 1 - sunUp * sunUp)) * (EARTH_KM + Math.max(0, altKm));
  return miss < EARTH_KM ? IN_SHADOW : 1;
}

/** Pure: model->screen attitude from the layer's column-major screen rotation
 *  (model z, away from Earth, stands up on screen). */
export function satAttitude(rot: ArrayLike<number>): Float32Array {
  const c = (i: number) => [rot[i * 3], rot[i * 3 + 1], rot[i * 3 + 2]];
  const x = c(0), y = c(1), z = c(2);
  return new Float32Array([...x, -z[0], -z[1], -z[2], ...y]);
}

/** Pure: the attitude of a craft flying its course (lib/orbital/craftPose
 *  modelRotation, forward = +z) as satAttitude takes it, where the designs
 *  fly the other way along z: half a turn about the vertical. */
export function noseForward(r: ArrayLike<number>): Float32Array {
  return new Float32Array([-r[0], -r[1], -r[2], r[3], r[4], r[5], -r[6], -r[7], -r[8]]);
}

/** Turn that shows a craft's best side at north up; the station's sunward
 *  wings face away in NASA's model. */
export const satViewYaw = (model: string): number => (model === "nasa_iss" ? 0.35 + Math.PI : 0.6);

/** Pure: how far above the craft's own horizon the camera looks from. A map
 *  seen from straight above looks down on it, a tilted map sees its side. Kept
 *  off the exact top and edge so the shape always reads in three dimensions. */
export function satViewElevation(mapPitchRad: number, model?: string): number {
  // the station's wings stand on edge in NASA's model: from high above they vanish
  return Math.min(model === "nasa_iss" ? 0.42 : 1.0, Math.max(0.28, Math.PI / 2 - mapPitchRad - 0.35));
}

/** Pure: light direction for shading, in the model's axes. The true sun, but
 *  never from behind the craft or from below its horizon, where the shader
 *  gives no light at all: it must stay recognisable. */
export function satLight(sun: readonly [number, number, number], view: readonly [number, number, number]): [number, number, number] {
  const d = sun[0] * view[0] + sun[1] * view[1] + sun[2] * view[2], add = d < 0.6 ? 0.6 - d : 0;
  const v = [sun[0] + view[0] * add, sun[1] + view[1] * add, Math.max(0.35, sun[2] + view[2] * add)], l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

/** Pure: a model's box corners on screen, px from its middle (x right, y up), its longest side `px` long. */
export function satCorners(m: Pick<CraftMesh, "bboxMin" | "bboxMax">, att: ArrayLike<number>, px: number): number[] {
  const s = [0, 1, 2].map((k) => m.bboxMax[k] - m.bboxMin[k]), k = px / Math.max(...s), out: number[] = [];
  for (let i = 0; i < 8; i++) { const c = s.map((v, j) => (i >> j & 1 ? 0.5 : -0.5) * v * k); for (const r of [0, 1]) out.push(att[r] * c[0] + att[3 + r] * c[1] + att[6 + r] * c[2]); }
  return out;
}
const _clip = new Float64Array(3);

const U = ["u_projection_matrix", "u_projection_tile_mercator_coords", "u_projection_clipping_plane", "u_projection_transition", "u_projection_fallback_matrix", "u_vtRef", "u_vtRefFlat", "u_vtRefGlobe", "u_anchor", "u_mn", "u_mx", "u_att", "u_scaleClip", "u_aspect", "u_unit", "u_view", "u_sun", "u_day"] as const;
interface GpuMesh { vbo: WebGLBuffer; ibo: WebGLBuffer; mesh: CraftMesh; used: number }

export interface SatPose { mercX: number; mercY: number; altMeters: number; /** screen rotation, column-major */ rot: ArrayLike<number>; /** longest side, device px */ px: number; hi: boolean }

export class SatMeshes {
  private program: WebGLProgram | null = null;
  private u: Partial<Record<(typeof U)[number], WebGLUniformLocation | null>> = {};
  private a = { pos: -1, meta: -1, nrm: -1, col: -1 };
  private meshes = new Map<string, GpuMesh>();
  private frame = 0;
  private readonly near = new NearFrame();
  private view: { pd: ReturnType<typeof inDoubles>; t: number } | null = null;
  constructor(private readonly budgetMB: number) {}

  /** True once this design can be drawn; otherwise its download starts. */
  ready(model: string, onReady: () => void): boolean { return requestCraft(model, onReady); }

  /** True when the program can draw; otherwise it is being
   *  built in the background and `wake` asks again. Call before begin(). */
  prepare(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, map: unknown, wake: () => void): boolean {
    const sd = craftShaderKind(gl, map, args.shaderData);
    const p = sharedProgram(gl, "satellites:" + sd.variantName, () => ({ vert: SAT_MESH_VERT_SRC(sd.vertexShaderPrelude, sd.define), frag: SAT_MESH_FRAG_SRC }), wake);
    if (!p) return false;
    if (p !== this.program) {
      this.program = p;
      for (const n of U) this.u[n] = gl.getUniformLocation(p, n);
      this.a = { pos: gl.getAttribLocation(p, "a_pos"), meta: gl.getAttribLocation(p, "a_meta"), nrm: gl.getAttribLocation(p, "a_nrm"), col: gl.getAttribLocation(p, "a_col") };
    }
    return true;
  }

  begin(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, map: MapLibreMap | null): void {
    const pd = args.defaultProjectionData, u = this.u;
    this.frame++;
    gl.useProgram(this.program);
    if (u.u_projection_matrix) gl.uniformMatrix4fv(u.u_projection_matrix, false, pd.mainMatrix);
    if (u.u_projection_tile_mercator_coords) gl.uniform4f(u.u_projection_tile_mercator_coords, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1], pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
    if (u.u_projection_clipping_plane) gl.uniform4f(u.u_projection_clipping_plane, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
    if (u.u_projection_transition) gl.uniform1f(u.u_projection_transition, customLayerTransition(map, pd));
    this.view = { pd: inDoubles(map, pd), t: customLayerTransition(map, pd) };
    if (u.u_projection_fallback_matrix) gl.uniformMatrix4fv(u.u_projection_fallback_matrix, false, pd.fallbackMatrix);
    gl.uniform1f(u.u_aspect!, (gl.drawingBufferWidth || 1) / (gl.drawingBufferHeight || 1));
    gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    gl.depthRange(0, 0.004); // in front of planes and ships (craftField DEPTH_SLICE)
    for (const l of Object.values(this.a)) if (l >= 0) { gl.enableVertexAttribArray(l); gl.vertexAttribDivisor(l, 0); }
  }

  /** The pixels this craft can touch, for SmoothPass: its box's corners at the attitude it is drawn in. */
  boxOf(gl: WebGL2RenderingContext, frame: FrameProjection, model: string, p: SatPose): PixelBox | "off" | null {
    const m = craftMeshNow(craftUrl(model)), c = projectFrameClip(frame, p.mercX, p.mercY, p.altMeters, _clip); if (!m || !(c[2] > 0)) return null;
    const w = gl.drawingBufferWidth || 1, h = gl.drawingBufferHeight || 1, x = (c[0] / c[2] * 0.5 + 0.5) * w, y = (c[1] / c[2] * 0.5 + 0.5) * h;
    return boundsBox(satCorners(m, satAttitude(p.rot), p.px).map((v, i) => v + (i % 2 ? y : x)), w, h) ?? "off";
  }

  draw(gl: WebGL2RenderingContext, model: string, p: SatPose, dateMs: number): void {
    const g = this.upload(gl, model); if (!g || !this.program) return;
    g.used = this.frame;
    const u = this.u, m = g.mesh, mn = m.bboxMin, mx = m.bboxMax;
    const ext = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
    const att = satAttitude(p.rot);
    const lon = p.mercX * 360 - 180, lat = (2 * Math.atan(Math.exp(Math.PI * (1 - 2 * p.mercY))) - Math.PI / 2) * 180 / Math.PI;
    const sun = sunEnu(lon, lat, dateMs), view: [number, number, number] = [att[2], att[5], att[8]];
    gl.uniform3f(u.u_anchor!, p.mercX, p.mercY, p.altMeters);
    if (this.view) bindNear(gl, { ref: u.u_vtRef!, flat: u.u_vtRefFlat!, globe: u.u_vtRefGlobe! }, this.near.aim(this.view.pd, this.view.t, p.mercX, p.mercY, p.altMeters));
    gl.uniform3fv(u.u_mn!, mn); gl.uniform3fv(u.u_mx!, mx);
    gl.uniformMatrix3fv(u.u_att!, false, att);
    gl.uniform1f(u.u_unit!, (2 * HALF) / ext);
    gl.uniform1f(u.u_scaleClip!, ((p.px / (2 * HALF)) * 2) / (gl.drawingBufferHeight || 1));
    gl.uniform3fv(u.u_view!, view);
    gl.uniform3fv(u.u_sun!, satLight(sun, view));
    gl.uniform1f(u.u_day!, satSunlight(sun[2], p.altMeters / 1000));
    gl.bindBuffer(gl.ARRAY_BUFFER, g.vbo);
    const S = VTM2_VERTEX_BYTES, A = this.a;
    if (A.pos >= 0) gl.vertexAttribPointer(A.pos, 3, gl.UNSIGNED_SHORT, true, S, 0);
    if (A.meta >= 0) gl.vertexAttribPointer(A.meta, 2, gl.UNSIGNED_BYTE, false, S, 6);
    if (A.nrm >= 0) gl.vertexAttribPointer(A.nrm, 4, gl.BYTE, true, S, 8);
    if (A.col >= 0) gl.vertexAttribPointer(A.col, 4, gl.UNSIGNED_BYTE, true, S, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, g.ibo);
    const r = p.hi ? m.hi : m.lo;
    gl.drawElements(gl.TRIANGLES, r.count, gl.UNSIGNED_SHORT, r.start * 2);
  }

  end(gl: WebGL2RenderingContext): void {
    for (const l of Object.values(this.a)) if (l >= 0) gl.disableVertexAttribArray(l);
    gl.depthRange(0, 1); gl.disable(gl.BLEND);
    let n = 0; this.meshes.forEach((m) => { n += m.mesh.bytes; });
    for (const [k, m] of Array.from(this.meshes).sort((p, q) => p[1].used - q[1].used)) {
      if (n <= this.budgetMB * 1024 * 1024 || m.used === this.frame) break;
      gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); this.meshes.delete(k); n -= m.mesh.bytes;
    }
  }

  dropGl(gl: WebGLRenderingContext | WebGL2RenderingContext | null): void {
    try {
      if (gl) { this.meshes.forEach((m) => { gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); }); }
    } catch (e) { console.warn("SatMeshes: GL handles already gone:", e); }
    this.program = null; this.meshes.clear();
  }

  private upload(gl: WebGL2RenderingContext, model: string): GpuMesh | null {
    let g = this.meshes.get(model); if (g) return g;
    const mesh = craftMeshNow(craftUrl(model)); if (!mesh) return null;
    const vbo = gl.createBuffer(), ibo = gl.createBuffer(); if (!vbo || !ibo) return null;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    g = { vbo, ibo, mesh, used: this.frame }; this.meshes.set(model, g);
    return g;
  }
}
