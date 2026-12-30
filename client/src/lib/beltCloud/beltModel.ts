// beltModel - space radiation around the Earth (the Van Allen belts), the pure
// half: where it is, how full it is today, how the camera sees it, the words.
//
// WHAT IS MEASURED AND WHAT IS A MODEL (said in the panel too)
//  · How much radiation is in each belt: MEASURED, by three satellites.
//    NOAA's GOES counts electrons over 2 MeV at 35,786 km, minutes behind, and
//    the cloud there is set to that count itself. MetOp-B and MetOp-C fly under
//    every belt 14 times a day; their counts for the inner belt, the gap, the
//    outer belt and the protons, days behind, are held to their own typical day
//    and move each belt by as much (server/goesBelts.ts, metopBelts.ts).
//  · Between and around those places: a MODEL, because no satellite is there to
//    count. NASA's AE-8 (electrons over 2 MeV) and AP-8 (protons over 10 MeV),
//    averages of satellite readings, baked by scripts/radiation_belts_build.py
//    on a tilted, off-centre magnetic dipole (IGRF-14). Checked 2026-12-27
//    against the same model on the full IGRF field: correlation 0.96 to 1.00
//    from 3,000 km up. Below about 1,000 km the simple dipole is rough (0.64),
//    so no reading near the ground is drawn from it.
//  · The wisps: decoration, and they add nothing: 1 on average.
//
// TRUE SCALE: heights are not stretched. Nothing here is a dose or a forecast.
//
// Hermetic: no DOM, no clock. Tested by beltCloud.test.ts.

import field from "./beltField.json";
import { KM_PER_MI, fmtKm, type UnitSystem } from "../units.ts";

export const BELT_REGISTRY_ID = "radiation_belts";
export const BELT_LAYER_ID = "radiation-belts-view";
/** The heights the registry names for it (its lod; a test holds them equal). */
export const BELT_LOD = { camMinKm: 6000, fadeBandKm: 12000 } as const;
/** How the cloud comes in: faint from well under BELT_LOD on, so that going up from the northern lights
 *  (lib/auroraShell, full from 2,000 km) there is always light ahead, and as good as full where BELT_LOD had it at a third. */
export const BELT_FADE = { camMinKm: 2000, fadeBandKm: 8000 } as const;
export const EARTH_R_KM = 6371;

export type V3 = readonly [number, number, number];
const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

// ── the field ───────────────────────────────────────────────────────────────

export const FIELD = {
  nr: field.nr, ns: field.ns, rMax: field.rMax,
  electron: field.electron, proton: field.proton,
  geoElectronPerSr: field.geoElectronPerSr,
};
/** geographic axes, Earth radii: x to 0E, y to 90E, z to the north pole */
export const MAG_POLE = field.pole as unknown as V3;
export const MAG_CENTRE = field.centre as unknown as V3;

/** both species as one two-channel texture, electrons then protons */
export function fieldTexels(): Uint8Array {
  const e = atob(field.e), p = atob(field.p), out = new Uint8Array(e.length * 2);
  for (let i = 0; i < e.length; i++) { out[i * 2] = e.charCodeAt(i); out[i * 2 + 1] = p.charCodeAt(i); }
  return out;
}

let texels: Uint8Array | null = null;
/** particles per cm2 per s from the model at a point (Earth radii, geographic); 0 where it has none */
export function fluxAt(p: V3): { electrons: number; protons: number } {
  texels ??= fieldTexels();
  const q = sub(p, MAG_CENTRE), r = Math.hypot(q[0], q[1], q[2]);
  if (r < 1 || r > FIELD.rMax) return { electrons: 0, protons: 0 };
  const x = Math.round((Math.log(r) / Math.log(FIELD.rMax)) * (FIELD.nr - 1));
  const y = Math.round((Math.abs(dot(q, MAG_POLE)) / r) * (FIELD.ns - 1));
  const i = (y * FIELD.nr + x) * 2;
  const v = (b: number, c: { lo: number; hi: number }): number => (b ? 10 ** (c.lo + (b / 255) * (c.hi - c.lo)) : 0);
  return { electrons: v(texels[i], FIELD.electron), protons: v(texels[i + 1], FIELD.proton) };
}

/** Repeating soft noise for the smoke, `size`³ bytes, the same every time. */
export function smokeNoise(size = 48): Uint8Array {
  let a = 0x9e3779b9;
  const rnd = (): number => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
  const sum = new Float32Array(size ** 3);
  let total = 0;
  for (const [cells, amp] of [[4, 0.5], [8, 0.275], [16, 0.151]] as const) {
    total += amp;
    const g = Float32Array.from({ length: cells ** 3 }, rnd);
    const lo = new Uint8Array(size), hi = new Uint8Array(size), f = new Float32Array(size);
    for (let i = 0; i < size; i++) { const x = (i * cells) / size, k = Math.floor(x), t = x - k; lo[i] = k; hi[i] = (k + 1) % cells; f[i] = t * t * (3 - 2 * t); }
    for (let z = 0, o = 0; z < size; z++) for (let y = 0; y < size; y++) {
      const at = (zz: number, yy: number, xx: number): number => g[(zz * cells + yy) * cells + xx];
      for (let x = 0; x < size; x++, o++) {
        const row = (zz: number, yy: number): number => at(zz, yy, lo[x]) + (at(zz, yy, hi[x]) - at(zz, yy, lo[x])) * f[x];
        const near = row(lo[z], lo[y]) + (row(lo[z], hi[y]) - row(lo[z], lo[y])) * f[y];
        const far = row(hi[z], lo[y]) + (row(hi[z], hi[y]) - row(hi[z], lo[y])) * f[y];
        sum[o] += amp * (near + (far - near) * f[z]);
      }
    }
  }
  return Uint8Array.from(sum, (v) => Math.min(255, Math.max(0, Math.round((v / total) * 255))));
}

/** Four unlike noises in one texture (the same one, moved), so one read gives several. */
export function smokeTexels(size = 48): Uint8Array {
  const n = smokeNoise(size), out = new Uint8Array(n.length * 4), wrap = (i: number): number => i % size;
  for (let z = 0, o = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    for (let c = 0; c < 4; c++) out[o++] = n[(wrap(z + c * 17) * size + wrap(y + c * 29)) * size + wrap(x + c * 11)];
  }
  return out;
}

// ── the camera ──────────────────────────────────────────────────────────────

/** A camera in geographic axes, Earth radii. A pixel at (nx, ny) in -1..1 looks along fwd + nx * right + ny * up. */
export interface BeltPose { cam: V3; fwd: V3; right: V3; up: V3 }

/** The globe's own matrix (unit sphere to clip) turned back into a camera; null when it can't be. */
export function poseFromGlobeMatrix(m: ArrayLike<number>): BeltPose | null {
  const inv = invert4(m);
  if (!inv) return null;
  // MapLibre's sphere: x to 90E, y to the north pole, z to 0E
  const at = (x: number, y: number, z: number, w: number): [number, number, number, number] =>
    [0, 1, 2, 3].map((i) => inv[i] * x + inv[4 + i] * y + inv[8 + i] * z + inv[12 + i] * w) as [number, number, number, number];
  const geo = (p: readonly number[]): V3 => [p[2] / p[3], p[0] / p[3], p[1] / p[3]];
  const eye = at(0, 0, 1, 0);
  if (!(Math.abs(eye[3]) > 1e-12)) return null;
  const cam = geo(eye);
  const ray = (nx: number, ny: number): V3 => sub(geo(at(nx, ny, 0, 1)), cam);
  // points of one clip depth lie on one plane, so rays add up; scale by the middle one
  const c = ray(0, 0), l = Math.hypot(c[0], c[1], c[2]);
  if (!(l > 0) || !Number.isFinite(l)) return null;
  const rx = sub(ray(1, 0), c), uy = sub(ray(0, 1), c), s = 1 / l;
  return { cam, fwd: [c[0] * s, c[1] * s, c[2] * s], right: [rx[0] * s, rx[1] * s, rx[2] * s], up: [uy[0] * s, uy[1] * s, uy[2] * s] };
}

function invert4(m: ArrayLike<number>): Float64Array | null {
  const a = Float64Array.from({ length: 16 }, (_, i) => m[i]), o = new Float64Array(16);
  for (let i = 0; i < 4; i++) o[i * 5] = 1;
  for (let c = 0; c < 4; c++) { // Gauss-Jordan on columns, largest pivot first
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[c * 4 + r]) > Math.abs(a[c * 4 + p])) p = r;
    if (!(Math.abs(a[c * 4 + p]) > 1e-300)) return null;
    for (let k = 0; k < 4; k++) for (const x of [a, o]) { const t = x[k * 4 + c]; x[k * 4 + c] = x[k * 4 + p]; x[k * 4 + p] = t; }
    const d = 1 / a[c * 4 + c];
    for (let k = 0; k < 4; k++) { a[k * 4 + c] *= d; o[k * 4 + c] *= d; }
    for (let r = 0; r < 4; r++) if (r !== c) { const f = a[c * 4 + r]; if (f) for (let k = 0; k < 4; k++) { a[k * 4 + r] -= f * a[k * 4 + c]; o[k * 4 + r] -= f * o[k * 4 + c]; } }
  }
  return o;
}

/** The parts of the space view's own state (SpaceFrameHandle.getState) the cloud needs. */
export interface SpaceEarth {
  anchor: { visible: boolean; dxPx: number; dyPx: number; rollDeg: number; subLatDeg: number; subLonDeg: number } | null;
  bodies: ReadonlyArray<{ id: string; behind: boolean; layoutDistM: number }>;
}
/**
 * The space view's camera around the Earth, posed the way that view poses the
 * live map on its Earth: over (subLat, subLon), rolled, and slid to where the
 * Earth is on screen. Null when the Earth is behind the camera or hidden.
 */
export function poseFromSpace(s: SpaceEarth | null, w: number, h: number, fovDeg = 36.87): BeltPose | null {
  const a = s?.anchor, earth = s?.bodies.find((b) => b.id === "earth");
  if (!a || !a.visible || !earth || earth.behind) return null;
  const rad = Math.PI / 180, c = Math.cos(a.subLatDeg * rad), dist = earth.layoutDistM / (EARTH_R_KM * 1000);
  const to: V3 = [-c * Math.cos(a.subLonDeg * rad), -c * Math.sin(a.subLonDeg * rad), -Math.sin(a.subLatDeg * rad)];
  const east = unit(cross(to, [0, 0, 1])), north = cross(east, to), cr = Math.cos(a.rollDeg * rad), sr = Math.sin(a.rollDeg * rad);
  const half = Math.tan((fovDeg / 2) * rad), k = h / 2 / half;
  const r = [0, 1, 2].map((i) => east[i] * cr + north[i] * sr), u = [0, 1, 2].map((i) => north[i] * cr - east[i] * sr);
  return {
    cam: [-to[0] * dist, -to[1] * dist, -to[2] * dist],
    fwd: [0, 1, 2].map((i) => to[i] - (a.dxPx / k) * r[i] + (a.dyPx / k) * u[i]) as unknown as V3,
    right: r.map((v) => (v * half * w) / h) as unknown as V3,
    up: u.map((v) => v * half) as unknown as V3,
  };
}

/** A point (Earth radii) to -1..1 across and up; null behind the camera or behind the Earth. */
export function projectPose(p: BeltPose, q: V3): { x: number; y: number } | null {
  const v = sub(q, p.cam), n = cross(p.right, p.up), depth = dot(v, n) / dot(p.fwd, n);
  if (!(depth > 0)) return null;
  // stops at the ground?
  const b = dot(p.cam, v), a = dot(v, v), c = dot(p.cam, p.cam) - 0.999, d = b * b - a * c;
  if (d > 0) { const t = (-b - Math.sqrt(d)) / a; if (t > 0 && t < 0.999) return null; }
  const off: V3 = [v[0] / depth - p.fwd[0], v[1] / depth - p.fwd[1], v[2] / depth - p.fwd[2]];
  return { x: dot(off, p.right) / dot(p.right, p.right), y: dot(off, p.up) / dot(p.up, p.up) };
}

const MAG_X = unit(cross([0, 1, 0], MAG_POLE)), MAG_Y = cross(MAG_POLE, MAG_X);
/** geographic axes to the magnetic frame the shader works in */
export const toMag = (v: V3): V3 => [dot(v, MAG_X), dot(v, MAG_Y), dot(v, MAG_POLE)];

export interface BeltUniforms { cam: V3; fwd: V3; right: V3; up: V3; earth: V3; light: V3; near: number; dense: number; ground: number }
export function uniformsOf(p: BeltPose): BeltUniforms {
  const r = unit(p.right), u = unit(p.up), f = unit(p.fwd), far = Math.hypot(p.cam[0], p.cam[1], p.cam[2]);
  const back = Math.min(1, Math.max(0, (far - 3) / 9)), ease = back * back * (3 - 2 * back);
  return {
    cam: toMag(sub(p.cam, MAG_CENTRE)), fwd: toMag(p.fwd), right: toMag(p.right), up: toMag(p.up),
    earth: toMag([-MAG_CENTRE[0], -MAG_CENTRE[1], -MAG_CENTRE[2]]),
    light: toMag(unit([0, 1, 2].map((i) => u[i] * 0.75 - r[i] * 0.5 - f[i] * 0.3) as unknown as V3)),
    near: Math.max(0.01, Math.min(6, 0.8 * far)),
    dense: 0.42 + 0.58 * ease, ground: 0.45,
  };
}

// ── today's reading ─────────────────────────────────────────────────────────

/** GET /api/data/spaceweather/belts (server/goesBelts.ts, server/metopBelts.ts) */
export interface BeltReading {
  /** GOES: mean of the last day, electrons over 2 MeV per cm2 per s per steradian */
  electrons: number | null;
  /** newest 5-minute value and its time */
  latest: number | null; at: string | null;
  satellite: number | null;
  error?: string | null;
  /** MetOp: how many times a typical day's count, by belt */
  metop?: {
    day: string | null; satellites: string[];
    electrons: { inner: number | null; gap: number | null; outer: number | null };
    protons: number | null; outerRank: number | null; error?: string | null;
  } | null;
}

/** Today against the field, in field units: electrons in the inner belt, the gap, the outer belt, at GOES height; then the protons. 0 = NASA's average. */
export interface BeltGains { electrons: readonly [number, number, number, number]; protons: number }
export const NO_GAINS: BeltGains = { electrons: [0, 0, 0, 0], protons: 0 };
/** limits: a storm brightens the cloud, never whites it out, and a quiet day never empties it */
const LIMIT = { lo: -0.3, hi: 0.15 } as const;
const inUnits = (times: number | null | undefined, c: { lo: number; hi: number }): number | null =>
  times != null && times > 0 && Number.isFinite(times) ? Math.max(LIMIT.lo, Math.min(LIMIT.hi, Math.log10(times) / (c.hi - c.lo))) : null;

/** Each belt gets its own measurement; the outer belt and its far edge stand in for each other when one is missing. */
export function gainsOf(r: BeltReading | null): BeltGains {
  const m = r?.metop?.electrons, geo = inUnits(r?.electrons == null ? null : r.electrons / FIELD.geoElectronPerSr, FIELD.electron), outer = inUnits(m?.outer, FIELD.electron);
  return {
    electrons: [inUnits(m?.inner, FIELD.electron) ?? 0, inUnits(m?.gap, FIELD.electron) ?? 0, outer ?? geo ?? 0, geo ?? outer ?? 0],
    protons: inUnits(r?.metop?.protons, FIELD.proton) ?? 0,
  };
}

/** NOAA alerts when these electrons pass 1,000 per cm2 per s per steradian; the other two steps are ours. */
export function beltLevel(electrons: number | null | undefined): "quiet" | "ordinary" | "raised" | "high" | null {
  if (electrons == null || !(electrons >= 0)) return null;
  return electrons >= 1000 ? "high" : electrons >= 300 ? "raised" : electrons >= 30 ? "ordinary" : "quiet";
}

const ago = (ms: number): string => { const m = Math.max(0, Math.round(ms / 60_000)); return m < 90 ? `${m} min ago` : m < 2880 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} days ago`; };
/** "2026-12-24" to "Dec 24" (the satellites' own UTC day) */
const dayText = (d: string): string => new Date(`${d}T00:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
/** 0.77 to "0.8 times a typical day" */
const timesText = (v: number): string => (v >= 0.9 && v <= 1.1 ? "like a typical day" : `${v < 10 ? v.toFixed(1) : Math.round(v)} times a typical day`);

/** The layer row's line. */
export function beltStatusNote(r: BeltReading | null, nowMs: number, why: "below" | "flat" | null): string {
  const at = r?.at ? Date.parse(r.at) : NaN, level = beltLevel(r?.electrons), m = r?.metop;
  const far = r && level && Number.isFinite(at) ? `its far edge ${level} ${nowMs - at > 6 * 3_600_000 ? "when last measured" : "today"} (NOAA GOES${r.satellite ? `-${r.satellite}` : ""}, ${ago(nowMs - at)})` : null;
  const heart = m?.day && m.electrons.outer != null ? `outer belt ${timesText(m.electrons.outer)} on ${dayText(m.day)} (NOAA, ${m.satellites.join(" and ")})` : null;
  const today = heart && far ? `${heart}, ${far}` : heart ?? far?.replace(/^its far edge/, "outer belt") ?? "satellite counts not available, drawn at NASA's average";
  const seen = why === "below" ? "zoom out to see it" : why === "flat" ? "switch to the globe to see it" : null;
  return [seen, today, "true scale; NASA's model fills in between the satellites"].filter(Boolean).join(" · ");
}

/** What the satellites counted, for a height label; null with no reading. */
export function markReading(m: HeightMark, r: BeltReading | null): string | null {
  const day = r?.metop?.day, v = m.reads === "inner" ? r?.metop?.protons : m.reads === "outer" ? r?.metop?.electrons.outer : null;
  if (day && v != null) return `${v >= 0.9 && v <= 1.1 ? "typical" : `${v < 10 ? v.toFixed(1) : Math.round(v)}× typical`}, ${dayText(day)}`;
  const level = m.reads === "goes" ? beltLevel(r?.electrons) : null;
  return level ? `radiation ${level} today` : null;
}

// ── the height scale ────────────────────────────────────────────────────────

export interface HeightMark { km: number; label: string; minor?: boolean; about?: boolean; reads?: "inner" | "outer" | "goes" }
/** Heights above the equator. The two belt marks are where the model peaks (a test holds them to the field). */
export const BELT_PEAK_KM = { inner: 4700, outer: 19100 } as const;
export const HEIGHT_MARKS: readonly HeightMark[] = [
  { km: 420, label: "Space Station", minor: true },
  { km: BELT_PEAK_KM.inner, label: "Inner belt, fast protons", about: true, reads: "inner" },
  { km: BELT_PEAK_KM.outer, label: "Outer belt, fast electrons", about: true, reads: "outer" },
  { km: 35786, label: "TV and weather satellites", reads: "goes" },
];
export const markText = (m: HeightMark, units: UnitSystem, short = false): string => {
  // a belt has no edge: its strongest height is said to the nearest 100
  const per = units === "metric" ? 1 : KM_PER_MI, km = m.about ? Math.round(m.km / per / 100) * 100 * per : m.km;
  return `${short ? m.label.replace(/,.*| and weather/, "") : m.label} · ${m.about && !short ? "about " : ""}${fmtKm(km, 0, units).replace(/\B(?=(\d{3})+(?!\d))/g, ",")} up`;
};

/** The scale's line: out from the magnetic equator, toward the left of the screen (the layers panel and the compass sit on the right). */
export function scaleAxis(p: BeltPose): V3 {
  const r = unit(p.right), k = dot(r, MAG_POLE);
  return unit([MAG_POLE[0] * k - r[0], MAG_POLE[1] * k - r[1], MAG_POLE[2] * k - r[2]]);
}
