// volumeParts — a volume layer hands the graphics chip only the pieces that are in view.
//
// WHY (owner 2026-12-29: "work on speed fixes for all the layers"). The controlled airspace of the whole country is one
// buffer of 1.19 million corners, and all of it went through the chip on every frame, also with the map on one city.
// MEASURED on the owner's PC (2026-12-29, 03:25 ET, every layer on): 2.0 ms of the chip's 10 ms a frame in a small
// window, and the same 1.9 ms in a 2560 x 1440 one: it is the corners that cost, not what they cover.
//
// WHAT THIS DOES. When a layer hands over its geometry, its triangles are cut into runs that lie close together. Before a
// frame is drawn a run is left out if all its corners are past the same edge of the window; the chip would have thrown its
// triangles away itself, one by one. The rest is drawn in the order it had, so what is see-through mixes as before: the
// picture is the same, pixel for pixel. A run between two that are drawn goes along when it is short.
//
// The test is the shader's own projection (glElev vtProject3D) with bounds in place of corners: a box on the flat map, a
// ball on the globe, and in the band between the two a run must be past the same edge on both, since a blend of two
// numbers below zero is below zero.

import { GLOBE_RADIUS_M, mercatorToSphere } from "../orbital/occlusion.ts";

/** a run holds at most this many triangles */
export const RUN_TRIANGLES = 512;
/** and is no wider than this, in shares of the world (0.003 is 85 to 120 km); a longer single triangle stands alone */
export const RUN_WIDTH = 0.003;
/** out of view, but fewer corners than this between two runs in view: one draw instead of two */
export const GAP = 3072;
/** the window is taken this much wider than it is, for the chip's 32-bit numbers */
const WIDER = 1.1;
/** the ball the shader takes for the earth, in earth radii (its 0.998001 is this squared), a little smaller to be sure */
const EARTH = 0.9989;
/** metres around the globe MapLibre draws */
const AROUND = 2 * Math.PI * GLOBE_RADIUS_M;

export interface VolumeParts {
  /** first index of each run, and the end of the last: one longer than the number of runs */
  starts: Uint32Array;
  /** per run on the flat map: middle x, y, z and half widths, in mercator units */
  boxes: Float64Array;
  /** per run on the globe: middle and radius, in earth radii */
  balls: Float64Array;
}

/** how many times longer a step on the flat map is than on the ground, at mercator y */
const stretch = (y: number): number => Math.cosh(Math.PI * (1 - 2 * y));

/** Cut a geometry into runs. `stride` floats a corner, of which the first three are mercator x, y and metres.
 *  One pass over the triangles: 1.19 million corners take 15 to 35 ms on the test bench, once, when a layer's data lands. */
export function partsOf(verts: Float32Array, indices: Uint32Array, stride: number): VolumeParts {
  const starts: number[] = [], boxes: number[] = [], balls: number[] = [];
  let first = -1, x0 = 0, x1 = 0, y0 = 0, y1 = 0, h0 = 0, h1 = 0;
  const close = () => {
    const w = (x1 - x0) / 2, h = (y1 - y0) / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    // on the flat map height grows with the distance from the equator, on the globe widths shrink with it
    const most = Math.max(stretch(y0), stretch(y1)), least = y0 < 0.5 && y1 > 0.5 ? 1 : Math.min(stretch(y0), stretch(y1));
    const z0 = (h0 < 0 ? h0 * most : 0) / AROUND, z1 = (h1 > 0 ? h1 * most : 0) / AROUND, c = mercatorToSphere(mx, my, 0);
    boxes.push(mx, my, (z0 + z1) / 2, w, h, (z1 - z0) / 2);
    balls.push(c[0], c[1], c[2], (2 * Math.PI * Math.hypot(w, h)) / least + Math.max(Math.abs(h0), Math.abs(h1)) / GLOBE_RADIUS_M);
  };
  const end = indices.length - (indices.length % 3);
  for (let i = 0; i < end; i += 3) {
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity, c0 = Infinity, c1 = -Infinity;
    for (let k = 0; k < 3; k++) {
      const o = indices[i + k] * stride, x = verts[o], y = verts[o + 1], h = verts[o + 2];
      if (x < a0) a0 = x; if (x > a1) a1 = x; if (y < b0) b0 = y; if (y > b1) b1 = y; if (h < c0) c0 = h; if (h > c1) c1 = h;
    }
    if (first >= 0) {
      if (i - first < RUN_TRIANGLES * 3 && (a1 > x1 ? a1 : x1) - (a0 < x0 ? a0 : x0) <= RUN_WIDTH && (b1 > y1 ? b1 : y1) - (b0 < y0 ? b0 : y0) <= RUN_WIDTH) {
        if (a0 < x0) x0 = a0; if (a1 > x1) x1 = a1; if (b0 < y0) y0 = b0; if (b1 > y1) y1 = b1; if (c0 < h0) h0 = c0; if (c1 > h1) h1 = c1;
        continue;
      }
      close();
    }
    starts.push(i); first = i; x0 = a0; x1 = a1; y0 = b0; y1 = b1; h0 = c0; h1 = c1;
  }
  if (first >= 0) close();
  starts.push(end);
  return { starts: Uint32Array.from(starts), boxes: Float64Array.from(boxes), balls: Float64Array.from(balls) };
}

const flat = new Float64Array(16), globe = new Float64Array(20);

/**
 * The runs to draw for this frame, as pairs of first index and count, written into `out`; returns how many pairs.
 * `main`, `fallback` and `t` are what the frame is drawn with (glElev FrameProjection), `clip` is the shader's
 * u_projection_clipping_plane: what is wholly behind the earth is left out too, as the shader drops it.
 */
export function drawnRuns(parts: VolumeParts, main: ArrayLike<number>, fallback: ArrayLike<number>, t: number, out: number[], clip?: ArrayLike<number>): number {
  const { starts, boxes, balls } = parts, n = starts.length - 1, onFlat = t <= 0.999, onGlobe = t > 0, F = onGlobe ? fallback : main;
  // the four edges of the window as numbers that are below zero past them: w + x, w - x, w + y, w - y
  for (let e = 0; e < 4; e++) for (let c = 0; c < 4; c++) {
    const s = e & 1 ? -1 : 1, axis = e >> 1;
    flat[e * 4 + c] = F[c * 4 + 3] * WIDER + s * F[c * 4 + axis];
    globe[e * 5 + c] = main[c * 4 + 3] * WIDER + s * main[c * 4 + axis];
    if (c === 2) globe[e * 5 + 4] = Math.hypot(globe[e * 5], globe[e * 5 + 1], globe[e * 5 + 2]);
  }
  // the shadow the earth casts for an eye at `far` earth radii: past the plane through its edge, and inside its cone
  const behind = clip !== undefined && t > 0 && clip[3] < 0, len = behind ? Math.hypot(clip[0], clip[1], clip[2]) : 0, far = behind ? -len / clip[3] : 0;
  const shade = behind && far > EARTH, ux = shade ? clip[0] / len : 0, uy = shade ? clip[1] / len : 0, uz = shade ? clip[2] / len : 0;
  const sin = shade ? EARTH / far : 0, cos = Math.sqrt(1 - sin * sin), edge = shade ? (EARTH * EARTH) / far : 0;
  let pairs = 0, from = -1, to = -1;
  for (let r = 0; r < n; r++) {
    const b = r * 6, g = r * 4;
    let past = false;
    for (let e = 0; e < 4 && !past; e++) {
      const p = e * 4, q = e * 5;
      past = (!onFlat || flat[p] * boxes[b] + flat[p + 1] * boxes[b + 1] + flat[p + 2] * boxes[b + 2] + flat[p + 3]
          + Math.abs(flat[p]) * boxes[b + 3] + Math.abs(flat[p + 1]) * boxes[b + 4] + Math.abs(flat[p + 2]) * boxes[b + 5] < 0)
        && (!onGlobe || globe[q] * balls[g] + globe[q + 1] * balls[g + 1] + globe[q + 2] * balls[g + 2] + globe[q + 3] + globe[q + 4] * balls[g + 3] < 0);
    }
    if (!past && shade) {
      const x = balls[g], y = balls[g + 1], z = balls[g + 2], r3 = balls[g + 3], up = x * ux + y * uy + z * uz;
      past = up + r3 < edge && (far - up) * sin - Math.sqrt(Math.max(0, x * x + y * y + z * z - up * up)) * cos > r3;
    }
    if (past) continue;
    if (from >= 0 && starts[r] - to <= GAP) { to = starts[r + 1]; continue; }
    if (from >= 0) { out[pairs * 2] = from; out[pairs * 2 + 1] = to - from; pairs++; }
    from = starts[r]; to = starts[r + 1];
  }
  if (from >= 0) { out[pairs * 2] = from; out[pairs * 2 + 1] = to - from; pairs++; }
  return pairs;
}
