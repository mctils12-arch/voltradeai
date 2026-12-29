// THE FRONT PAGE'S MOVING EARTH (2026-12-28). The site's data needs an account
// (accountGate.ts); the front page still shows a live globe to everybody. It gets
// a thinned picture of it and nothing more: a capped sample, positions rounded to
// a tenth of a degree, and no tail number, flight, ship name or id.
import type { Express, Request, Response } from "express";
import type { SnapRow } from "./globalSnapshot";
import type { VesselSnapshot } from "./liveDelta";

export const AIR_SAMPLE = 1200;
export const SEA_SAMPLE = 800;
export const GLOBE_CACHE_MS = 30_000;

export interface GlobeSite { lat: number; lon: number; category?: string }
export interface PublicGlobe {
  at: number;
  aircraft: { lat: number; lon: number; heading: number; type: string | null; category: string | null }[];
  vessels: { lat: number; lon: number; cog: number; shiptype: number | null }[];
  sites: GlobeSite[];
}

/** Every n-th row, so the sample is spread over the whole list. */
export function thin<T>(rows: readonly T[], max: number): T[] {
  if (rows.length <= max) return rows.slice();
  const step = rows.length / max;
  return Array.from({ length: max }, (_, i) => rows[Math.floor(i * step)]);
}
const tenth = (v: number) => Math.round(v * 10) / 10;

export function buildPublicGlobe(air: readonly SnapRow[], sea: VesselSnapshot["vessels"], sites: readonly GlobeSite[], at: number): PublicGlobe {
  return {
    at,
    aircraft: thin(air.filter((a) => !a.gnd), AIR_SAMPLE).map((a) => ({
      lat: tenth(a.lat), lon: tenth(a.lon), heading: Math.round(a.trk ?? 0), type: a.type, category: a.cat })),
    vessels: thin(sea, SEA_SAMPLE).map((v) => ({
      lat: tenth(v.lat), lon: tenth(v.lon), cog: Math.round(v.cog ?? 0), shiptype: v.shiptype })),
    sites: sites.map((s) => ({ lat: s.lat, lon: s.lon, category: s.category })),
  };
}

export function registerPublicGlobe(app: Express, deps: {
  aircraft: () => readonly SnapRow[]; vessels: () => VesselSnapshot["vessels"]; sites: () => readonly GlobeSite[]; now?: () => number;
}) {
  const now = deps.now ?? Date.now;
  let kept: PublicGlobe | null = null;
  app.get("/api/public/globe", (_req: Request, res: Response) => {
    const t = now();
    if (!kept || t - kept.at >= GLOBE_CACHE_MS) kept = buildPublicGlobe(deps.aircraft(), deps.vessels(), deps.sites(), t);
    res.set("Cache-Control", "public, max-age=30");
    res.json(kept);
  });
}
