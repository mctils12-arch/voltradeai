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
// No entry angle either: the server keeps the ground heading only, so the
// direction streak stays on the ground (the 3D trajectory is a filed
// follow-on, open_questions.md mb1).
//
// Sizes are world metres (a drop line 5 km wide, a burst 6 to 24 km across by
// blast energy, a marker size and not the fireball's own) so the geometry is built once and the camera only transforms
// it (Law I); at globe scale it shrinks under the screen-sized surface symbol,
// which stays the tap target there.
//
// RAW overlay of an official catalogue. No predictive claim, no trading use.

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { meteorSeverity } from "../meteors.ts";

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

export function worstCaseBytes(n: number = maxFeatures): number {
  return n * (VERTS_PER_BURST * BURST_STRIDE * 4 + INDICES_PER_BURST * 4);
}
/** 5,000 bursts: ~2.0 MB vertices + 0.7 MB indices -> 4 MB budget */
export const vramBudget = 4;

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
  const verts = new Float32Array(bursts.length * VERTS_PER_BURST * BURST_STRIDE);
  const indices = new Uint32Array(bursts.length * INDICES_PER_BURST);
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
export function burstStatusNote(placed: number, unplaced: number): string {
  const parts = [`${placed} at published burst altitude`];
  if (unplaced > 0) parts.push(`${unplaced} altitude not published (ground only)`);
  return parts.join(" · ");
}
