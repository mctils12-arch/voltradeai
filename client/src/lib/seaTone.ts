// seaTone — the open sea in the satellite photo keeps one blue from far to near.
//
// WHY (owner's screen, 2026-12-29 20:40 ET: a hard straight line across the sea
// off the US East Coast, at 32 N, the water a quarter darker below it). Esri
// paints the open sea into its photo, in one scale of blues from deep to
// shallow, and paints it darker at every level from 6 to 11: the same water off
// South Carolina is 116 green at level 6, 88 at 7, 65 at 8, 45 at 9, 36 at 10.
// A tilted view shows near ground from a finer level than far ground, so two
// blues met along the edge of a row of tiles; 32 N is an edge of levels 5, 6
// and 7. Land looks the same in all of them, so the line stopped at the coast.
//
// WHAT THIS DOES. The scale of each level was measured (2026-12-29, the same
// places at each level: US East Coast, Bahamas, Mediterranean, Black Sea, Sea of
// Japan, North Sea; within 2 of 255 everywhere). A pixel on its level's scale is
// moved to the same depth on ONE scale, about what level 7 to 8 looks like. The
// levels above 9 lead over in small steps to the photo's own dark water, which
// starts at 12 and is left alone.
//
// ONLY THE PAINTED SEA. Lakes, bays, reefs and coasts are real photo and lie off
// the scale: they keep their colour. The shift is read from an average over a few
// pixels and added, so relief and grain stay exactly as strong as they were.
//
// It is one small draw on the graphics chip when a tile arrives, like the tone of
// the land (photoTone.ts), and nothing per frame. The published picture is not
// stored or altered, only how it is shown.

export type Rgb = readonly [number, number, number];
/** The two ends of a scale of blues, 0..255. */
export interface Scale { deep: Rgb; shallow: Rgb }

/** Esri's painted sea, by level; up to level 6 it is one scale. */
const FAR: Scale = { deep: [1, 48, 68], shallow: [46, 116, 128] };
const OWN: Record<number, Scale> = {
  7: { deep: [0, 38, 57], shallow: [32.5, 88, 101] },
  8: { deep: [0, 33, 50], shallow: [26.5, 65, 80] },
  9: { deep: [11, 30, 44], shallow: [22, 44.7, 58.7] },
  10: { deep: [9, 27, 41], shallow: [15, 35.5, 49.5] },
  11: { deep: [6, 24.5, 38.5], shallow: [12, 30.3, 44] },
};
/** The last level with painted sea of its own; from here on the photo is left alone. */
export const SEA_LAST = 11;

/** What is shown. One scale up to level 9, then down to level 12's own (9,25,38 to 9,37,50). */
const SHOWN: Scale = { deep: [1, 34, 53], shallow: [18, 63, 79] };
const LEAD: Record<number, Scale> = {
  10: { deep: [4, 31.5, 49], shallow: [15.5, 55, 71] },
  11: { deep: [6, 28.5, 44], shallow: [12.5, 46, 60] },
};

export const ownScale = (z: number): Scale => OWN[z] ?? FAR;
export const shownScale = (z: number): Scale => LEAD[z] ?? SHOWN;
/** How far off the scale a pixel may be: fully sea up to the first, not at all from the second.
 *  It narrows as the scale gets darker and lakes come closer to it. From level 10 on dark
 *  water moves so little that lakes no longer matter, and coasts blend in more gently. */
export function reach(z: number): readonly [number, number] {
  const r = z > 9 ? 16 : Math.min(24, 0.22 * ownScale(z).shallow[1]);
  return [0.4 * r, r];
}

/** Where a colour is on a scale: how deep (0) to shallow (1), and how far off it. */
function place(c: Rgb, s: Scale): [number, number] {
  let vv = 0, cv = 0;
  for (let i = 0; i < 3; i++) { const v = s.shallow[i] - s.deep[i]; vv += v * v; cv += (c[i] - s.deep[i]) * v; }
  const t = Math.min(1, Math.max(0, cv / vv));
  return [t, Math.hypot(...[0, 1, 2].map((i) => c[i] - s.deep[i] - t * (s.shallow[i] - s.deep[i])))];
}
const step = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** One pixel, as the shader does it. `here` decides whether it is sea and `around` how deep:
 *  averages of a few pixels and of a wider neighbourhood, or the pixel itself. */
export function seaTone(c: Rgb, z: number, around: Rgb = c, here: Rgb = c): Rgb {
  if (z > SEA_LAST) return c;
  const own = ownScale(z), to = shownScale(z), [r0, r1] = reach(z);
  const [t, off] = place(here, own), [ta, offA] = place(around, own);
  const sea = 1 - step(r0, r1, off), at = ta + (t - ta) * step(r0, r1, offA);
  return [0, 1, 2].map((i) => c[i] + sea * ((to.deep[i] - own.deep[i]) * (1 - at) + (to.shallow[i] - own.shallow[i]) * at)) as unknown as Rgb;
}

/** The same in GLSL, colours 0..1. Needs the uniforms of `seaUniforms`. */
export const SEA_GLSL = `
uniform vec3 seaDeep, seaSpan, seaDeepBy, seaShallowBy; uniform vec2 seaReach;
vec2 seaPlace(vec3 c){ float t = clamp(dot(c - seaDeep, seaSpan)/dot(seaSpan, seaSpan), 0.0, 1.0); return vec2(t, distance(c, seaDeep + t*seaSpan)); }
vec3 seaTone(vec3 c, vec3 around, vec3 here){
  vec2 p = seaPlace(here), a = seaPlace(around);
  float at = mix(a.x, p.x, smoothstep(seaReach.x, seaReach.y, a.y));
  return c + (1.0 - smoothstep(seaReach.x, seaReach.y, p.y))*mix(seaDeepBy, seaShallowBy, at);
}`;
const NAMES = ["seaDeep", "seaSpan", "seaDeepBy", "seaShallowBy", "seaReach"] as const;
type Where = Record<(typeof NAMES)[number], WebGLUniformLocation | null>;
type UniformGL = Pick<WebGLRenderingContext, "getUniformLocation" | "uniform3f" | "uniform2f">;
export const seaUniforms = (gl: UniformGL, program: WebGLProgram): Where =>
  Object.fromEntries(NAMES.map((n) => [n, gl.getUniformLocation(program, n)])) as Where;
/** Set them for a tile of level `z`. */
export function setSea(gl: UniformGL, at: Where, z: number, [a, b]: readonly [number, number] = reach(z)): void {
  const own = ownScale(z), to = shownScale(z), three = (l: WebGLUniformLocation | null, f: (i: number) => number) => gl.uniform3f(l, f(0) / 255, f(1) / 255, f(2) / 255);
  three(at.seaDeep, (i) => own.deep[i]);
  three(at.seaSpan, (i) => own.shallow[i] - own.deep[i]);
  three(at.seaDeepBy, (i) => to.deep[i] - own.deep[i]);
  three(at.seaShallowBy, (i) => to.shallow[i] - own.shallow[i]);
  gl.uniform2f(at.seaReach, a / 255, b / 255);
}
