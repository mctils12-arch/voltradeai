// THE GROUND'S DISTANCE HAZE, FOR WHAT WE DRAW OVER IT (owner, 2026-12-28: a trail that runs far away looks as if it
// floats). On 3D ground MapLibre mixes the photo with the sky's haze the farther away it is, from 60 degrees of tilt on
// (terrain.fragment.glsl). Our own layers skipped that: a trail 60 miles off kept the color it has beside the camera and
// stood in front of the ridges it runs behind. This is MapLibre's own sum, by the same numbers, for a custom layer.
import type { SkySpecification } from "maplibre-gl";

/** Lines and shapes never vanish in it: at the horizon this much of the haze lies over them, and they let more through. */
const HAZE_MOST = 0.68, HAZE_THIN = 0.4;

/** GLSL for a fragment shader (highp): `vtHaze(color)` is the color as far away as the pixel is. */
export const VT_HAZE_GLSL = `
uniform vec4 u_haze;     // near, far (view depth, map pixels), where the haze starts (0..1), its strength (0 = none)
uniform vec4 u_hazeFog;  // haze color, where it turns into the horizon's
uniform vec3 u_hazeSky;  // the horizon's color
vec4 vtHaze(vec4 c) {
  if (u_haze.w <= 0.0) return c;
  float depth = clamp(u_haze.y * (1.0 - u_haze.x * gl_FragCoord.w) / (u_haze.y - u_haze.x), 0.0, 1.0);
  if (depth <= u_haze.z) return c;
  float k = (depth - u_haze.z) / (1.0 - u_haze.z), share = k * k * u_haze.w;
  vec3 away = mix(pow(u_hazeFog.rgb, vec3(2.2)), pow(u_hazeSky, vec3(2.2)), smoothstep(0.0, 1.0, max((depth - u_hazeFog.w) / max(1.0 - u_hazeFog.w, 1e-4), 0.0)));
  return vec4(pow(mix(pow(c.rgb, vec3(2.2)), away, share * ${HAZE_MOST}), vec3(1.0 / 2.2)), c.a * (1.0 - share * ${HAZE_THIN}));
}
`;

export interface Haze { near: number; far: number; from: number; strength: number; fog: [number, number, number]; horizon: [number, number, number]; toHorizon: number }

interface HazeMap {
  getTerrain?: () => unknown;
  getPitch?: () => number;
  getSky?: () => SkySpecification | undefined;
  transform?: { cameraToCenterDistance?: number; elevation?: number; pixelsPerMeter?: number; farZ?: number };
}

const rgb = (c: unknown, or: [number, number, number]): [number, number, number] => {
  const m = typeof c === "string" ? /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(c) : null;
  return m ? [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255, parseInt(m[3], 16) / 255] : or;
};
const num = (v: unknown, or: number): number => (typeof v === "number" && Number.isFinite(v) ? v : or);

/** Pure: the haze the ground has in this frame; null where it has none (no 3D ground, the globe, less than 60° of tilt). */
export function hazeOf(map: unknown, globe: number, farZ?: number): Haze | null {
  const m = map as HazeMap | null, t = m?.transform, pitch = m?.getPitch?.() ?? 0;
  if (!m || !t || globe > 0 || !(pitch > 60) || !m.getTerrain?.()) return null;
  const c = num(t.cameraToCenterDistance, 0), far = num(farZ, num(t.farZ, 0));
  // MapLibre's own near end of it: how far the camera stands from sea level, along its view
  const near = Math.max(c / 2, c + (num(t.elevation, 0) * num(t.pixelsPerMeter, 0)) / Math.cos((Math.min(pitch, 89.25) * Math.PI) / 180));
  if (!(near > 0 && far > near)) return null;
  const s = (m.getSky?.() ?? {}) as Record<string, unknown>;
  return {
    near, far, from: num(s["fog-ground-blend"], 0.5), strength: Math.min(1, (pitch - 60) / 10),
    fog: rgb(s["fog-color"], [1, 1, 1]), horizon: rgb(s["horizon-color"], [1, 1, 1]), toHorizon: num(s["horizon-fog-blend"], 0.8),
  };
}

/** Pure mirror of the shader's share of haze (0..1) at a view depth, before the colors are mixed. */
export function hazeShare(h: Haze | null, w: number): number {
  if (!h || !(w > 0)) return 0;
  const depth = Math.min(1, Math.max(0, (h.far * (1 - h.near / w)) / (h.far - h.near)));
  return depth <= h.from ? 0 : ((depth - h.from) / (1 - h.from)) ** 2 * h.strength;
}

export interface HazeUniforms { haze: WebGLUniformLocation | null; fog: WebGLUniformLocation | null; sky: WebGLUniformLocation | null }
type Gl = WebGLRenderingContext | WebGL2RenderingContext;
export const hazeUniforms = (gl: Gl, p: WebGLProgram): HazeUniforms =>
  ({ haze: gl.getUniformLocation(p, "u_haze"), fog: gl.getUniformLocation(p, "u_hazeFog"), sky: gl.getUniformLocation(p, "u_hazeSky") });
export function bindHaze(gl: Gl, u: HazeUniforms | null, h: Haze | null): void {
  if (!u) return;
  if (u.haze) gl.uniform4f(u.haze, h?.near ?? 0, h?.far ?? 1, h?.from ?? 1, h?.strength ?? 0);
  if (h && u.fog) gl.uniform4f(u.fog, h.fog[0], h.fog[1], h.fog[2], h.toHorizon);
  if (h && u.sky) gl.uniform3f(u.sky, h.horizon[0], h.horizon[1], h.horizon[2]);
}

/** Pure: from which view depth on a line over the map thins out; 0 on the globe, where depth is measured otherwise. */
export function farWidth(map: unknown, globe: number): number {
  const c = (map as HazeMap | null)?.transform?.cameraToCenterDistance;
  return globe > 0 || !(typeof c === "number" && c > 0) ? 0 : c;
}
