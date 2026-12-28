// WHAT RUNS BEHIND A MOUNTAIN IS SEEN TO (map sweep, 2026-12-28). With 3D ground MapLibre draws the ground into the map as
// a picture and leaves no depth for our own layers, so a trail showed through every ridge in front of it as strong as over
// the valley, and looked as if it hung before the mountain. MapLibre does keep a picture of how far away the ground is at
// each pixel (its labels fade by it). This reads that picture: the part of a line behind the ground is drawn faint, so the
// flight can still be followed through.
//
// Only where MapLibre's flat projection is in use; on the globe nothing changes. It reads one MapLibre internal, the depth
// picture of the terrain, pinned by the test; if it is missing the lines are as they were.

/** how strong a line is behind the ground */
export const BEHIND_ALPHA = 0.2;
/** a line this share of the way behind the ground at its pixel starts to fade, and here it is faint: the ground's own line and
 *  a trail's foot lie on the ground, and the ground is drawn coarser far away */
export const BEHIND_FROM = 0.015, BEHIND_TO = 0.045;
/** texture unit, away from the ones the craft models use */
const UNIT = 9;

/** GLSL for a fragment shader (highp): `vtBehind()` is 1 in front of the ground, BEHIND_ALPHA behind it. */
export const VT_BEHIND_GLSL = `
uniform highp sampler2D u_groundDepth;
uniform vec4 u_behind; // near, far (view depth, map pixels), 1 / viewport width and height; far 0 = off
float vtBehind() {
  if (u_behind.y <= 0.0) return 1.0;
  vec4 t = texture(u_groundDepth, gl_FragCoord.xy * u_behind.zw);
  if (t.r + t.g + t.b + t.a == 0.0) return 1.0; // the sky
  // four bytes of 256ths, stored as 255ths: back to the 256ths they were
  vec4 s = floor(t * 255.0 + 0.5); s += step(127.5, s);
  float z = dot(s / 256.0, vec4(1.0 / 16777216.0, 1.0 / 65536.0, 1.0 / 256.0, 1.0)) + 2e-5;
  float n = u_behind.x, f = u_behind.y, ground = 2.0 * n * f / max(f + n - z * (f - n), 1e-6), here = 1.0 / gl_FragCoord.w;
  float over = (here - ground - 6.0) / ground;
  return mix(1.0, ${BEHIND_ALPHA.toFixed(2)}, smoothstep(${BEHIND_FROM.toFixed(3)}, ${BEHIND_TO.toFixed(3)}, over));
}
`;

/** Pure mirror of the shader: how strong a line at view depth `here` is where the ground's depth picture holds `z`. */
export function behindShare(here: number, z: number | null, near: number, far: number): number {
  if (z == null || !(far > near)) return 1;
  const ground = (2 * near * far) / Math.max(far + near - (z + 2e-5) * (far - near), 1e-6);
  const t = Math.min(1, Math.max(0, ((here - ground - 6) / ground - BEHIND_FROM) / (BEHIND_TO - BEHIND_FROM)));
  return 1 + (BEHIND_ALPHA - 1) * t * t * (3 - 2 * t);
}

interface DepthMap { terrain?: { _fboDepthTexture?: { texture?: WebGLTexture | null } | null } | null; transform?: { nearZ?: number; farZ?: number } }
export interface BehindUniforms { tex: WebGLUniformLocation | null; at: WebGLUniformLocation | null }
type Gl = WebGLRenderingContext | WebGL2RenderingContext;
export const behindUniforms = (gl: Gl, p: WebGLProgram): BehindUniforms =>
  ({ tex: gl.getUniformLocation(p, "u_groundDepth"), at: gl.getUniformLocation(p, "u_behind") });

/** Once per draw, with the program in use. `globe` 0 = the flat projection. Leaves texture unit 0 active, as MapLibre has it. */
export function bindBehind(gl: Gl, u: BehindUniforms | null, map: unknown, globe: number, nearZ?: number, farZ?: number): void {
  if (!u?.at) return;
  const m = map as DepthMap | null, tex = m?.terrain?._fboDepthTexture?.texture;
  const near = nearZ ?? m?.transform?.nearZ ?? 0, far = farZ ?? m?.transform?.farZ ?? 0;
  if (u.tex) gl.uniform1i(u.tex, UNIT); // always its own unit: a sampler left at 0 would read whatever is bound there
  if (!tex || globe > 0 || !(near > 0 && far > near)) { gl.uniform4f(u.at, 0, 0, 0, 0); return; }
  gl.activeTexture(gl.TEXTURE0 + UNIT);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform4f(u.at, near, far, 1 / (gl.drawingBufferWidth || 1), 1 / (gl.drawingBufferHeight || 1));
}
