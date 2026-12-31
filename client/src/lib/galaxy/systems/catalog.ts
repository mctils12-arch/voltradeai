// systems/catalog: the stars that have known planets, and what is known of each planet. Built from the Open Exoplanet
// Catalogue by scripts/space/build_systems.py; that file says what each letter in `x` marks as worked out, not measured.
//
// Fetched in two steps: the list of stars (99 KB) when the camera leaves the planets, one file of about 60 systems (6 KB)
// for the one it comes near.
import { fromRaDec } from "../frames";
import { AU_M, LY_M, PC_M, type Vec3 } from "../types";

export const SYSTEMS_URL = "/space/deep/systems.json";

export interface SystemRow {
  slug: string; name: string; pos: Vec3; pc: number;
  tempK: number; radiusSun: number; planets: number; shard: number;
  /** 0 where the star catalogue the sky is drawn from does not hold it: then this part draws its point. */
  hip: number;
  widestAu: number;
  /** 0..9: how likely someone looks for it. */
  fame: number;
}
export interface Systems { rows: SystemRow[]; bySlug: Map<string, SystemRow>; asOf: string; source: string; url: string; epochJd: number }

export interface PlanetFacts {
  n: string; r: number; m?: number; P: number; a: number; e: number; i?: number; w: number; node?: number; M0?: number; T?: number;
  y?: number; by?: string; x: string; look?: string; note?: string;
}
export interface StarFacts { n: string; m?: number; r?: number; t?: number; sp?: string; age?: number; k?: string; x?: string }
export interface SystemFacts {
  stars: StarFacts[]; L?: number; planets: PlanetFacts[];
  /** two stars round each other, with the planets round both. */
  pair?: { a: number; P: number; e: number };
  comp?: { n: string; au?: number }[];
  about?: string; src?: { label: string; href: string }[]; rev?: string;
}

export const slugOf = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

type Row = [string, number, number, number, number, number, number, number, number, number, number];
export function readSystems(d: { asOf: string; source: string; url: string; epochJd: number; systems: Row[] }): Systems {
  const rows = d.systems.map((r): SystemRow => ({
    slug: slugOf(r[0]), name: r[0], pos: fromRaDec(r[1], r[2], r[3]), pc: r[3], tempK: r[4] || 5000, radiusSun: r[5] || 0.5,
    planets: r[6], shard: r[7], hip: r[8], widestAu: r[9], fame: r[10],
  }));
  return { rows, bySlug: new Map(rows.map((r) => [r.slug, r])), asOf: d.asOf, source: d.source, url: d.url, epochJd: d.epochJd };
}

async function json<T>(url: string, signal: AbortSignal): Promise<T> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json() as Promise<T>;
}
export const loadSystems = async (signal: AbortSignal): Promise<Systems> => readSystems(await json(SYSTEMS_URL, signal));
export const loadShard = (n: number, signal: AbortSignal): Promise<Record<string, SystemFacts>> => json(`/space/deep/systems/${n}.json`, signal);

/** The band round a star where a planet with air like ours could keep water liquid (Kopparapu and others, 2014), metres. */
export function temperateBand(lum: number, tempK: number): { inner: number; outer: number } | null {
  if (!(lum > 0) || !(tempK > 0)) return null;
  const t = Math.min(7200, Math.max(2600, tempK)) - 5780;
  const s = (c: readonly number[]): number => c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * c[4])));
  return {
    inner: Math.sqrt(lum / s([1.107, 1.332e-4, 1.58e-8, -8.308e-12, -1.931e-15])) * AU_M,
    outer: Math.sqrt(lum / s([0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16])) * AU_M,
  };
}

/** Close enough that tides are thought to have stopped the planet's own turning: one side always faces the star. */
export const keepsOneSide = (p: Pick<PlanetFacts, "a" | "e">, starMass = 1): boolean => p.a < 0.35 * Math.cbrt(starMass) && p.e < 0.12;

export const lightYears = (m: number): number => m / LY_M;
export const parsecs = (m: number): number => m / PC_M;
