// LARGE METEORS AT THEIR BURST ALTITUDE — the pure half (Map Master Prompt
// Part 19.5 step 5, "move the remaining layers onto their bands, one family
// at a time": the upper-atmosphere family).
//
// What it draws: for every CNEOS event whose peak-brightness altitude NASA/JPL
// publishes (`alt`, km — a MEASURED height from the US Government sensors, 14
// to 90.5 km across the catalogue), a burst marker at that altitude and a thin
// drop line from it straight down to the ground point the existing surface
// symbol already marks. Tilt the globe and the blast reads where it happened:
// tens of kilometres up, above the aircraft, below the aurora.
//
// What it never draws: a height NASA did not publish. An event with no `alt`
// stays a surface symbol only, and the layer row counts those events by name.
//
// THE WAY IN (open_questions mb1, 2026-12-28): where NASA also publishes the
// pre-entry velocity vector, the server derives the entry angle below the
// horizon (`ent`) and the vector's own speed (`vsp`) beside the ground heading.
// A placed burst with a consistent vector gets a DASHED path from the burst
// back along the reversed direction of travel, straight, up to 100 km (where
// a meteor starts to glow). Dashed because it is approximate: the direction is
// NASA's, the straight line through it is ours (a real path bends a little
// with gravity and slowing, and CNEOS publishes no path). A vector that
// contradicts itself (pointing upward, or a speed more than 1 km/s from the
// published speed) draws no path, and the row counts those by name too.
//
// Sizes are world metres (a drop line 5 km wide, a burst 6 to 24 km across by
// blast energy, a marker size and not the fireball's own) so the geometry is built once and the camera only transforms
// it (Law I); at globe scale it shrinks under the screen-sized surface symbol,
// which stays the tap target there.
//
// RAW overlay of an official catalogue. No predictive claim, no trading use.

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { meteorSeverity } from "../meteors.ts";
import { EARTH_MEAN_RADIUS_KM } from "../orbital/geometry.ts";

export const METEOR_BURST_LAYER_ID = "meteors-burst";
export const METEOR_REGISTRY_ID = "meteors";

/** The registry band (datacore/layers.json meteors.band; a test holds them equal). */
export const METEOR_BAND_FLOOR_M = 14_000;
export const METEOR_BAND_CEIL_M = 90_500;

/** floats per vertex: mercator x, y, height (m), r, g, b, a — the shared volume layout */
export const BURST_STRIDE = 7;

/** CNEOS holds about a thousand events since 1988; this cap leaves headroom
 *  for decades of accumulation. Above it the faintest blasts go first. */
export const maxFeatures = 5000;

/** drop line: two crossed vertical quads (8 vertices); burst: an octahedron (6 vertices, 8 triangles) */
const VERTS_PER_BURST = 8 + 6;
const INDICES_PER_BURST = 2 * 6 + 8 * 3;

/** the entry path is cut into this many equal pieces; every other one is drawn (the dashes) */
export const ENTRY_SEGMENTS = 10;
const ENTRY_DASHES = ENTRY_SEGMENTS / 2;
/** per dash: two crossed quads (8 vertices, 12 indices), like the drop line */
const VERTS_PER_PATH = ENTRY_DASHES * 8;
const INDICES_PER_PATH = ENTRY_DASHES * 12;

export function worstCaseBytes(n: number = maxFeatures): number {
  return n * ((VERTS_PER_BURST + VERTS_PER_PATH) * BURST_STRIDE * 4 + (INDICES_PER_BURST + INDICES_PER_PATH) * 4);
}
/** 5,000 bursts, every one with a path: ~7.6 MB vertices + 1.9 MB indices -> 10 MB
 *  budget (was 4 before the paths; the live catalogue is ~1,000 events, ~1.9 MB) */
export const vramBudget = 10;

/** where the path starts: 100 km, the conventional top of the atmosphere a meteor starts to glow in */
export const ENTRY_TOP_M = 100_000;
/** a vector whose own speed is further than this from the published speed contradicts itself: no path */
export const ENTRY_SPEED_TOL_KMS = 1;
/** half the path's width, metres (thinner than the drop line: it is the approximate part) */
export const ENTRY_HALF_WIDTH_M = 1_500;
/** sphere radius for the path's straight line (the same mean radius the orbital code uses) */
const R_M = EARTH_MEAN_RADIUS_KM * 1000;

/** half the drop line's width, metres */
export const DROP_HALF_WIDTH_M = 2_500;
/** burst radius bounds, metres */
export const BURST_MIN_R_M = 3_000;
export const BURST_MAX_R_M = 12_000;
/** a tap this close (CSS px) to a burst's projected centre picks it */
export const PICK_RADIUS_PX = 14;

const M_PER_DEG_LAT = 111_320;
const MAX_MERC_LAT = 85.0511;

export interface Burst {
  t: number;
  date: string;
  la: number;
  lo: number;
  /** peak-brightness altitude, metres (published) */
  altM: number;
  /** blast energy, kt TNT */
  imp: number;
  /** flash energy, 10^10 J */
  e: number;
  vel: number | null;
  hdg: number | null;
  /** entry angle below the horizon, degrees (server-derived from NASA's vector); absent = none */
  ent?: number | null;
  /** the vector's own speed, km/s */
  vsp?: number | null;
}

const num = (x: unknown): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);

/** The events NASA published an altitude for, capped at maxFeatures keeping
 *  the largest blasts; `unplaced` counts the events left on the ground. */
export function burstsOf(d: unknown): { bursts: Burst[]; unplaced: number; total: number; capped: boolean } {
  const evs = (d && typeof d === "object" ? (d as { events?: unknown }).events : null);
  if (!Array.isArray(evs)) return { bursts: [], unplaced: 0, total: 0, capped: false };
  const out: Burst[] = [];
  let unplaced = 0;
  let total = 0;
  for (const raw of evs) {
    if (!raw || typeof raw !== "object") continue;
    const ev = raw as Record<string, unknown>;
    const la = num(ev.la), lo = num(ev.lo), t = num(ev.t);
    if (la == null || lo == null || t == null) continue;
    total++;
    const alt = num(ev.alt);
    if (alt == null || alt <= 0) { unplaced++; continue; }
    out.push({
      t, date: typeof ev.date === "string" ? ev.date : "", la, lo, altM: alt * 1000,
      imp: num(ev.imp) ?? 0, e: num(ev.e) ?? 0, vel: num(ev.vel), hdg: num(ev.hdg),
      ent: num(ev.ent), vsp: num(ev.vsp),
    });
  }
  if (out.length <= maxFeatures) return { bursts: out, unplaced, total, capped: false };
  out.sort((a, b) => b.imp - a.imp);
  return { bursts: out.slice(0, maxFeatures), unplaced, total, capped: true };
}

/** Burst radius from blast energy: log-scaled and bounded, like the surface icon. */
export function burstRadiusM(impKt: number): number {
  const r = BURST_MIN_R_M + 2_500 * Math.log10(1 + Math.max(0, impKt) * 10);
  return Math.min(BURST_MAX_R_M, r);
}

export type EntryStatus = "none" | "refused" | "drawn";

/** Whether a burst gets an entry path: "none" without a vector (no heading or
 *  angle), "refused" when the vector contradicts itself (pointing upward or
 *  level, or its own speed off the published one by more than the tolerance),
 *  "drawn" otherwise. Never a guessed direction. */
export function entryStatus(b: Pick<Burst, "hdg" | "ent" | "vsp" | "vel">): EntryStatus {
  if (b.hdg == null || b.ent == null) return "none";
  if (!(b.ent > 0) || b.ent > 90) return "refused";
  if (b.vel != null && b.vsp != null && Math.abs(b.vsp - b.vel) > ENTRY_SPEED_TOL_KMS) return "refused";
  return "drawn";
}

/** how many placed bursts have a path, and how many vectors were refused */
export function entryCounts(bursts: readonly Burst[]): { drawn: number; refused: number } {
  let drawn = 0, refused = 0;
  for (const b of bursts) {
    const s = entryStatus(b);
    if (s === "drawn") drawn++;
    else if (s === "refused") refused++;
  }
  return { drawn, refused };
}

type V3 = [number, number, number];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

/** Earth-fixed point (m) on a sphere of radius R_M + altM */
function toEcef(lon: number, lat: number, altM: number): V3 {
  const l = (lon * Math.PI) / 180, p = (lat * Math.PI) / 180, r = R_M + altM;
  return [r * Math.cos(p) * Math.cos(l), r * Math.cos(p) * Math.sin(l), r * Math.sin(p)];
}
/** back to lon/lat/alt; longitude kept within 180° of `refLon` so a path over the antimeridian stays one piece */
function fromEcef(q: V3, refLon: number): { lon: number; lat: number; altM: number } {
  const r = Math.hypot(q[0], q[1], q[2]);
  let lon = (Math.atan2(q[1], q[0]) * 180) / Math.PI;
  while (lon - refLon > 180) lon -= 360;
  while (lon - refLon < -180) lon += 360;
  return { lon, lat: (Math.asin(q[2] / r) * 180) / Math.PI, altM: r - R_M };
}

/** the travel direction and two unit axes across it, Earth-fixed, at the burst */
function entryFrame(b: Burst): { P: V3; back: V3; w1: V3; w2: V3 } {
  const l = (b.lo * Math.PI) / 180, p = (b.la * Math.PI) / 180;
  const E: V3 = [-Math.sin(l), Math.cos(l), 0];
  const N: V3 = [-Math.sin(p) * Math.cos(l), -Math.sin(p) * Math.sin(l), Math.cos(p)];
  const U: V3 = [Math.cos(p) * Math.cos(l), Math.cos(p) * Math.sin(l), Math.sin(p)];
  const h = ((b.hdg as number) * Math.PI) / 180, a = ((b.ent as number) * Math.PI) / 180;
  // direction of travel: along the heading, `ent` below the horizon
  const travel = add(add([0, 0, 0], E, Math.sin(h) * Math.cos(a)), add(add([0, 0, 0], N, Math.cos(h) * Math.cos(a)), U, -Math.sin(a)));
  const back = unit([-travel[0], -travel[1], -travel[2]]);
  const w1 = unit(cross(back, U));
  const w2 = unit(cross(back, w1));
  return { P: toEcef(b.lo, b.la, b.altM), back, w1, w2 };
}

/**
 * The ENTRY_SEGMENTS + 1 points of a burst's entry path, burst first: a straight
 * line from the burst back along the reversed direction of travel until it
 * reaches ENTRY_TOP_M above the sphere. null unless entryStatus is "drawn" (or
 * the burst is already at or above the top).
 */
export function entryPath(b: Burst): Array<{ lon: number; lat: number; altM: number }> | null {
  if (entryStatus(b) !== "drawn" || b.altM >= ENTRY_TOP_M) return null;
  const { P, back } = entryFrame(b);
  // |P + s·back| = R + top  ->  s = -P·back + sqrt((P·back)^2 - |P|^2 + (R + top)^2)
  const pb = dot(P, back), rt = R_M + ENTRY_TOP_M;
  const s = -pb + Math.sqrt(pb * pb - dot(P, P) + rt * rt);
  const out: Array<{ lon: number; lat: number; altM: number }> = [];
  for (let k = 0; k <= ENTRY_SEGMENTS; k++) out.push(fromEcef(add(P, back, (s * k) / ENTRY_SEGMENTS), b.lo));
  return out;
}

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export interface BurstGeometry {
  verts: Float32Array;
  indices: Uint32Array;
}

/** degrees of longitude / latitude spanned by `m` metres at latitude `la` */
function dLonDeg(m: number, la: number): number {
  return m / (M_PER_DEG_LAT * Math.max(0.05, Math.cos((la * Math.PI) / 180)));
}

/**
 * World-space geometry, built ONCE per landed payload (Law I). Per burst:
 * a drop line from the ground (0 m) to the burst altitude — two crossed
 * vertical quads so it reads from any bearing, fading toward the ground — and
 * an octahedron centred at the burst altitude, sized by blast energy and
 * coloured by the surface symbol's severity ramp (one legend, two heights).
 */
export function buildBurstGeometry(bursts: readonly Burst[]): BurstGeometry {
  let paths = 0;
  for (const b of bursts) if (entryStatus(b) === "drawn" && b.altM < ENTRY_TOP_M) paths++;
  const verts = new Float32Array((bursts.length * VERTS_PER_BURST + paths * VERTS_PER_PATH) * BURST_STRIDE);
  const indices = new Uint32Array(bursts.length * INDICES_PER_BURST + paths * INDICES_PER_PATH);
  let v = 0, ix = 0;
  const put = (lon: number, lat: number, alt: number, rgb: readonly number[], a: number) => {
    const m = lonLatToMercator(lon, Math.max(-MAX_MERC_LAT, Math.min(MAX_MERC_LAT, lat)));
    const o = v * BURST_STRIDE;
    verts[o] = m.x; verts[o + 1] = m.y; verts[o + 2] = alt;
    verts[o + 3] = rgb[0]; verts[o + 4] = rgb[1]; verts[o + 5] = rgb[2]; verts[o + 6] = a;
    return v++;
  };
  for (const b of bursts) {
    const rgb = hexRgb(meteorSeverity(b.imp).color);
    const hwLon = dLonDeg(DROP_HALF_WIDTH_M, b.la);
    const hwLat = DROP_HALF_WIDTH_M / M_PER_DEG_LAT;
    // drop line, east-west quad then north-south quad: ground faint, top strong
    for (const [dx, dy] of [[hwLon, 0], [0, hwLat]] as const) {
      const g0 = put(b.lo - dx, b.la - dy, 0, rgb, 0.08);
      const g1 = put(b.lo + dx, b.la + dy, 0, rgb, 0.08);
      const t1 = put(b.lo + dx, b.la + dy, b.altM, rgb, 0.55);
      const t0 = put(b.lo - dx, b.la - dy, b.altM, rgb, 0.55);
      indices.set([g0, g1, t1, g0, t1, t0], ix);
      ix += 6;
    }
    // burst: octahedron of radius r at the published altitude
    const r = burstRadiusM(b.imp);
    const rLon = dLonDeg(r, b.la), rLat = r / M_PER_DEG_LAT;
    const E = put(b.lo + rLon, b.la, b.altM, rgb, 0.7);
    const N = put(b.lo, b.la + rLat, b.altM, rgb, 0.7);
    const W = put(b.lo - rLon, b.la, b.altM, rgb, 0.7);
    const S = put(b.lo, b.la - rLat, b.altM, rgb, 0.7);
    const U = put(b.lo, b.la, b.altM + r, rgb, 0.85);
    const D = put(b.lo, b.la, Math.max(0, b.altM - r), rgb, 0.6);
    const ring = [E, N, W, S];
    for (let k = 0; k < 4; k++) {
      const a = ring[k], c = ring[(k + 1) % 4];
      indices.set([a, c, U, a, c, D], ix);
      ix += 6;
    }
    // the way in: dashes from the burst up to ENTRY_TOP_M, strong at the burst, faint at the top
    const path = entryPath(b);
    if (path) {
      const { w1, w2 } = entryFrame(b);
      const ecef = path.map((q) => toEcef(q.lon, q.lat, q.altM));
      for (let d = 0; d < ENTRY_DASHES; d++) {
        const k0 = 2 * d, k1 = 2 * d + 1;
        const a0 = 0.6 - (0.5 * k0) / ENTRY_SEGMENTS, a1 = 0.6 - (0.5 * k1) / ENTRY_SEGMENTS;
        for (const w of [w1, w2]) {
          const at = (k: number, sgn: number, a: number) => {
            const q = fromEcef(add(ecef[k], w, sgn * ENTRY_HALF_WIDTH_M), b.lo);
            return put(q.lon, q.lat, Math.max(0, q.altM), rgb, a);
          };
          const p0 = at(k0, -1, a0), p1 = at(k0, 1, a0), p2 = at(k1, 1, a1), p3 = at(k1, -1, a1);
          indices.set([p0, p1, p2, p0, p2, p3], ix);
          ix += 6;
        }
      }
    }
  }
  return { verts, indices };
}

type Project = (lon: number, lat: number, altM: number) => { x: number; y: number } | null;

/** The burst whose projected centre is nearest the tap, within PICK_RADIUS_PX;
 *  ties go to the larger blast. -1 when none. */
export function pickBurst(bursts: readonly Burst[], project: Project, px: number, py: number): number {
  let best = -1, bestD = Infinity;
  for (let k = 0; k < bursts.length; k++) {
    const b = bursts[k];
    const p = project(b.lo, b.la, b.altM);
    if (!p) continue;
    const d = Math.hypot(p.x - px, p.y - py);
    if (d > PICK_RADIUS_PX) continue;
    if (d < bestD - 0.5 || (Math.abs(d - bestD) <= 0.5 && best >= 0 && b.imp > bursts[best].imp)) { best = k; bestD = d; }
  }
  return best;
}

export const METEOR_HEIGHT_NOTE =
  "drawn at the peak-brightness altitude NASA/JPL CNEOS publishes (a measured height), with a line down to the ground point; events without a published altitude stay on the ground";

/** Law V + honesty: the row's altitude clause — how many blasts sit at their
 *  published altitude and how many could not be placed, never a silent drop. */
export function burstStatusNote(placed: number, unplaced: number, entry?: { drawn: number; refused: number }): string {
  const parts = [`${placed} at published burst altitude`];
  if (unplaced > 0) parts.push(`${unplaced} altitude not published (ground only)`);
  if (entry && entry.drawn > 0) parts.push(`${entry.drawn} with entry path (dashed: approximate)`);
  if (entry && entry.refused > 0) parts.push(`${entry.refused} entry vector inconsistent (no path)`);
  return parts.join(" · ");
}

export const METEOR_PATH_NOTE =
  "The dashed line above the blast is the way it came in: NASA/JPL's published direction of travel, drawn as a straight line from the blast back up to 100 km. The direction is measured; the straight line is an approximation (the real path bends slightly and is not published).";
