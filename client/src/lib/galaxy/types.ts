// galaxy/types: what the parts of deep space (everything past the planets) agree on. One WebGL2 canvas under the space
// view's own 2D canvas holds all of it: the Milky Way's gas, the stars, star systems, black holes, other galaxies. Each
// is a DeepPart that draws into one linear, high-range picture; deepSky.ts turns that into what the screen shows.
//
// POSITIONS are metres from the Sun in the space view's own frame (the ecliptic, spaceFrame.ts), in doubles. Only
// camera-relative numbers ever go to the graphics chip: at the galactic centre a single-precision metre is 10 billion
// kilometres.

import type { SpaceCard } from "../celestial/spaceCards";

export interface Vec3 { x: number; y: number; z: number }
export interface Basis { f: Vec3; r: Vec3; u: Vec3 }

export const PC_M = 3.0856775814913673e16;
export const LY_M = 9.4607304725808e15;
export const AU_M = 149_597_870_700;
export const SUN_RADIUS_M = 6.957e8;
export const EARTH_RADIUS_M = 6.371e6;
export const JUPITER_RADIUS_M = 6.9911e7;

/** One frame's camera. Screen: x = cx + k*dot(rel,r)/dot(rel,f), y = cy - k*dot(rel,u)/dot(rel,f), in CSS px, y down. */
export interface DeepView {
  cam: Vec3;
  basis: Basis;
  /** pixels per unit of tangent. */
  k: number;
  cx: number; cy: number; w: number; h: number;
  /** picture dots per CSS px. */
  dpr: number;
  timeMs: number;
  /** the camera moves: draw cheaper, finish when it rests. */
  moving: boolean;
  lowPower: boolean;
  /** names are wanted (the panel's Labels switch). */
  labels: boolean;
  /** 0..1: the panel's Milky Way and Stars switches, and the sky's fade near the Earth (1 when left out). */
  gas?: number;
  stars?: number;
}

export type DeepKind = "star" | "system" | "planet" | "blackhole" | "nebula" | "cluster" | "galaxy" | "place";

/** A thing you can tap, fly to and read about. */
export interface DeepTarget {
  id: string;
  name: string;
  kind: DeepKind;
  at(timeMs: number): Vec3;
  /** its real radius, metres (a star, a planet, a black hole's shadow; for a cloud or a galaxy, about its extent). */
  radiusM: number;
  /** how far away the camera stops when you fly to it, and how close it may be taken by hand. */
  viewM: number;
  nearM: number;
  /** the direction to arrive from (unit, target to camera), where one side is the good one. */
  from?(timeMs: number): Vec3;
  parentId?: string;
}

/** A name on the picture this frame, for the space view to write and to hit-test. */
export interface DeepSpot {
  id: string;
  name: string;
  /** a second, dimmer half of the label ("7 planets"). */
  note?: string;
  x: number; y: number;
  /** how far around it a tap counts, CSS px. */
  r: number;
  /** bigger wins the room. */
  rank: number;
  /** 0..1, names fade in and out with distance. */
  alpha: number;
}

/** The graphics half of one part. The caller has bound a linear RGBA16F picture with no depth and set the viewport;
 *  blending is premultiplied (ONE, ONE_MINUS_SRC_ALPHA). A part may change any state but the bound framebuffer. */
export interface DeepPart {
  /** true while it is still loading or wants another frame. `alpha`: the whole sky's fade near Earth.
   *  `under`: what is drawn so far, as a texture, for a part that asked for it. */
  draw(v: DeepView, alpha: number, under: WebGLTexture | null): boolean;
  /** asks for a copy of the picture so far this frame (a black hole bends it). */
  wantsUnder?(v: DeepView): boolean;
  spots(v: DeepView): DeepSpot[];
  targets(): readonly DeepTarget[];
  card(id: string, timeMs: number, camDistM: number): SpaceCard | null;
  /** what each source asks to have said about what is on screen now. */
  credits(v: DeepView): { text: string; short?: string }[];
  dispose(): void;
}

export interface DeepPartDeps {
  gl: WebGL2RenderingContext;
  lowPower: boolean;
  signal: AbortSignal;
  /** something became drawable: paint again. */
  onUpdate(): void;
}

export const v3 = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
export const add = (a: Vec3, b: Vec3): Vec3 => v3(a.x + b.x, a.y + b.y, a.z + b.z);
export const sub = (a: Vec3, b: Vec3): Vec3 => v3(a.x - b.x, a.y - b.y, a.z - b.z);
export const mul = (a: Vec3, s: number): Vec3 => v3(a.x * s, a.y * s, a.z * s);
export const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
export const cross = (a: Vec3, b: Vec3): Vec3 => v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
export const len = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);
export const unit = (a: Vec3): Vec3 => mul(a, 1 / (len(a) || 1));

/** Where a world point lands on screen; null behind the camera. */
export function toScreen(p: Vec3, v: DeepView): { x: number; y: number; depth: number } | null {
  const q = sub(p, v.cam), depth = dot(q, v.basis.f);
  if (!(depth > 0)) return null;
  return { x: v.cx + (v.k * dot(q, v.basis.r)) / depth, y: v.cy - (v.k * dot(q, v.basis.u)) / depth, depth };
}
