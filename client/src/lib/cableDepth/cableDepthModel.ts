// cableDepthModel - internet cables at the depth they lie at: the pure half.
//
// With the ocean drained the map already has a real 3D sea floor (NOAA ETOPO1
// through the open Terrain Tiles). A cable lies on that floor or is buried just
// under it, so its depth at a place is the floor's depth there. No public file
// lists a cable's own surveyed depth, and the legend says so.
//
// Only charted routes are used (EMODnet and OpenStreetMap, the same lines the
// flat layer draws, curved the same way), never the approximate drawings.

import { curveCableLines, withoutSuperseded } from "../submarineCables.ts";
import { KM_PER_MI, M_PER_FT, type UnitSystem } from "../units.ts";

/** pts: lon and lat by turns, one block a line: as pairs the world's cables held twice the memory */
export interface CableLine { id: string; name: string; pts: Float64Array; box: readonly [number, number, number, number] }
export interface CableRun { id: string; name: string; lon: Float64Array; lat: Float64Array; km: Float64Array }
export interface View { lon: number; lat: number; radiusKm: number }

export const MAX_SAMPLES = 3000; // points along cables in one view (Law IV)
export const MAX_MARKS = 14;
/** shallower than this there is no wall and no number: the floor model is too coarse near a beach */
export const MIN_DEPTH_M = 60;

const RAD = Math.PI / 180;
export function kmBetween(aLon: number, aLat: number, bLon: number, bLat: number): number {
  const s = Math.sin(((bLat - aLat) * RAD) / 2) ** 2 + Math.cos(aLat * RAD) * Math.cos(bLat * RAD) * Math.sin(((bLon - aLon) * RAD) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(s)));
}

/** The served cable file to plain lines with a box each. */
export function parseCables(doc: unknown): CableLine[] {
  const out: CableLine[] = [];
  for (const f of ((doc as { features?: unknown[] } | null)?.features ?? []) as Array<{ properties?: Record<string, unknown>; geometry?: { type?: string; coordinates?: unknown } }>) {
    const p = f.properties ?? {}, g = f.geometry;
    if (p.st === "planned" || p.t === "other") continue; // not on the sea floor (yet), or a ferry or mooring line
    const lines = (g?.type === "LineString" ? [g.coordinates] : g?.type === "MultiLineString" ? g.coordinates : []) as Array<Array<[number, number]>>;
    for (const pts of lines) {
      if (pts.length < 2) continue;
      let w = 180, s = 90, e = -180, n = -90;
      for (const [x, y] of pts) { w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y); }
      if (e - w > 180) continue; // crosses the date line: left to the flat line
      const flat = new Float64Array(pts.length * 2);
      pts.forEach(([x, y], i) => { flat[i * 2] = x; flat[i * 2 + 1] = y; });
      out.push({ id: String(p.id ?? ""), name: typeof p.n === "string" ? p.n : "", pts: flat, box: [w, s, e, n] });
    }
  }
  return out;
}

type Doc = { features?: Array<{ properties?: Record<string, unknown> }>; superseded?: { osm?: number[] } };
/** The two served files to one list, each cable once: the charted European lines first, then every mapped line they do not replace. */
export function chartedCables(osm: unknown, extra: unknown): CableLine[] {
  const x = extra as Doc | null, curve = (d: unknown): unknown => curveCableLines(d as Parameters<typeof curveCableLines>[0]).doc;
  const charted = { type: "FeatureCollection", features: (x?.features ?? []).filter((f) => f.properties?.source === "emodnet") };
  return [...parseCables(curve(charted)), ...parseCables(curve(withoutSuperseded(osm as Parameters<typeof withoutSuperseded>[0], x?.superseded?.osm)))];
}

/** The parts of the cables inside the view, sampled every `stepKm`, nearest cables first, never more than `cap` points. */
export function runsInView(lines: readonly CableLine[], v: View, stepKm: number, cap = MAX_SAMPLES): CableRun[] {
  const dLat = v.radiusKm / 111.2, dLon = dLat / Math.max(0.1, Math.cos(v.lat * RAD));
  const found: Array<{ near: number; run: CableRun }> = [];
  for (const l of lines) {
    if (l.box[0] > v.lon + dLon || l.box[2] < v.lon - dLon || l.box[1] > v.lat + dLat || l.box[3] < v.lat - dLat) continue;
    let lon: number[] = [], lat: number[] = [], km: number[] = [], along = 0, near = Infinity;
    const close = (): void => {
      if (lon.length > 1) found.push({ near, run: { id: l.id, name: l.name, lon: Float64Array.from(lon), lat: Float64Array.from(lat), km: Float64Array.from(km) } });
      lon = []; lat = []; km = []; near = Infinity;
    };
    for (let i = 0; i + 3 < l.pts.length; i += 2) {
      const ax = l.pts[i], ay = l.pts[i + 1], bx = l.pts[i + 2], by = l.pts[i + 3], leg = kmBetween(ax, ay, bx, by), n = Math.min(4000, Math.max(1, Math.ceil(leg / stepKm)));
      for (let k = i === 0 ? 0 : 1; k <= n; k++) {
        const x = ax + ((bx - ax) * k) / n, y = ay + ((by - ay) * k) / n, d = kmBetween(v.lon, v.lat, x, y);
        if (d <= v.radiusKm) { lon.push(x); lat.push(y); km.push(along + (leg * k) / n); near = Math.min(near, d); } else close();
      }
      along += leg;
    }
    close();
  }
  found.sort((a, b) => a.near - b.near);
  const out: CableRun[] = [];
  let used = 0;
  for (const f of found) { if (used + f.run.lon.length > cap) break; used += f.run.lon.length; out.push(f.run); }
  return out;
}

export interface DepthMark { lon: number; lat: number; depthM: number; name: string }
/** Where the depth is written: evenly along each cable, deep enough to matter, nearest cables first. */
export function depthMarks(runs: readonly CableRun[], floorM: ReadonlyArray<ArrayLike<number>>, everyKm: number, max = MAX_MARKS): DepthMark[] {
  const out: DepthMark[] = [];
  runs.forEach((r, k) => {
    if (out.length >= max) return;
    let next = r.km[0] + everyKm * 0.4;
    for (let i = 0; i < r.lon.length && out.length < max; i++) {
      const depth = -floorM[k][i];
      if (r.km[i] < next || !(depth >= MIN_DEPTH_M)) continue;
      if (out.some((m) => kmBetween(m.lon, m.lat, r.lon[i], r.lat[i]) < everyKm * 0.6)) { next = r.km[i] + everyKm * 0.2; continue; }
      out.push({ lon: r.lon[i], lat: r.lat[i], depthM: depth, name: r.name });
      next = r.km[i] + everyKm;
    }
  });
  return out;
}

export function depthText(m: number, units: UnitSystem): string {
  if (units === "metric") return m < 1000 ? `${Math.round(m / 10) * 10} m down` : `${(m / 1000).toFixed(1)} km down`;
  const mi = m / 1000 / KM_PER_MI;
  return mi >= 0.5 ? `${mi.toFixed(1)} mi down` : `${(Math.round((m / M_PER_FT) / 50) * 50).toLocaleString("en-US")} ft down`;
}

/** 0 above the reach, 1 well inside it: drawn only from a camera close enough for the depth to show. */
export function depthFade(zoom: number): number { return Math.min(1, Math.max(0, (zoom - 6.4) / 0.8)); }
