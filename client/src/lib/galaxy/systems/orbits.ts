// systems/orbits: where a planet of another star is, in metres from that star, in the space view's own axes. Pure.
//
// What telescopes measure is given against the line of sight: the tilt `i` (90 = edge on, as for every planet that
// crosses its star), the turn `w` of the long axis, and for a few the turn `node` on the sky. A planet that crosses its
// star at a timed moment was between it and us then, and that is where this puts it.
import { fromRaDec } from "../frames";
import { add, cross, dot, mul, sub, unit, AU_M, type Vec3 } from "../types";
import type { PlanetFacts, SystemRow } from "./catalog";

const D = Math.PI / 180;

/** Kepler's equation: the angle E for a mean anomaly M (radians) at eccentricity e. */
export function eccentricAnomaly(M: number, e: number): number {
  const m = Math.atan2(Math.sin(M), Math.cos(M));
  let E = e < 0.8 ? m + e * Math.sin(m) : m >= 0 ? Math.PI : -Math.PI;
  for (let i = 0; i < 20; i++) {
    const d = (E - e * Math.sin(E) - m) / (1 - e * Math.cos(E));
    E -= d;
    if (Math.abs(d) < 1e-13) break;
  }
  return E;
}

/** Toward us, north and east on the sky, seen from a star. */
export interface SkyAxes { earth: Vec3; north: Vec3; east: Vec3 }
export function skyAxes(pos: Vec3): SkyAxes {
  const earth = mul(unit(pos), -1), pole = unit(fromRaDec(0, 90, 1));
  let north = sub(pole, mul(earth, dot(pole, earth)));
  if (Math.hypot(north.x, north.y, north.z) < 1e-6) north = cross(earth, { x: 1, y: 0, z: 0 });
  north = unit(north);
  return { earth, north, east: unit(cross(earth, north)) };
}

/** A small steady number for a name: what is not measured is drawn the same way every time. */
export function chance(name: string, n = 0): number {
  let h = 2166136261 ^ (n * 16777619);
  for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
  h ^= h >>> 15; h = Math.imul(h, 2246822507); h ^= h >>> 13;
  return (h >>> 0) / 4294967296;
}

export interface Orbit {
  /** A = to the closest point, a long; B = a quarter on, b long; N = the axis it goes round. Metres. */
  A: Vec3; B: Vec3; N: Vec3;
  a: number; e: number;
  /** milliseconds round, and the mean anomaly (radians) at `epochMs`. */
  periodMs: number; M0: number; epochMs: number;
}

export const jdToMs = (jd: number): number => (jd - 2440587.5) * 86_400_000;

export function orbitOf(p: Pick<PlanetFacts, "a" | "e" | "P" | "w" | "i" | "node" | "M0">, sky: SkyAxes, epochJd: number, fill: { i: number; node: number; M0: number }): Orbit {
  const i = (p.i ?? fill.i) * D, O = (p.node ?? fill.node) * D, a = p.a * AU_M;
  const at = (u: number): Vec3 => add(add(
    mul(sky.north, Math.cos(O) * Math.cos(u) - Math.sin(O) * Math.sin(u) * Math.cos(i)),
    mul(sky.east, Math.sin(O) * Math.cos(u) + Math.cos(O) * Math.sin(u) * Math.cos(i))),
    mul(sky.earth, Math.sin(u) * Math.sin(i)));
  const P = at(p.w * D), Q = at(p.w * D + Math.PI / 2);
  return { A: mul(P, a), B: mul(Q, a * Math.sqrt(1 - p.e * p.e)), N: unit(cross(P, Q)), a, e: p.e, periodMs: p.P * 86_400_000, M0: (p.M0 ?? fill.M0) * D, epochMs: jdToMs(epochJd) };
}

export const orbitAngle = (o: Orbit, timeMs: number): number =>
  eccentricAnomaly(o.M0 + 2 * Math.PI * (((timeMs - o.epochMs) / o.periodMs) % 1), o.e);

export const onOrbit = (o: Orbit, E: number): Vec3 => add(mul(o.A, Math.cos(E) - o.e), mul(o.B, Math.sin(E)));

/** What stands in where a system's own orbits were not measured: the tilt of a sibling, else one steady guess. */
export function fillFor(row: Pick<SystemRow, "slug">, planets: readonly PlanetFacts[], k: number): { i: number; node: number; M0: number } {
  const known = planets.find((p) => p.i !== undefined)?.i, node = planets.find((p) => p.node !== undefined)?.node;
  return {
    i: known ?? 35 + 50 * chance(row.slug, 1),
    node: node ?? 360 * chance(row.slug, 2),
    M0: (360 * chance(row.slug, 3) + 137.5 * k) % 360,
  };
}
