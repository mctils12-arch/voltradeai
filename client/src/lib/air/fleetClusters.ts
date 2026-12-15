// fleetClusters.ts — "Take me there" on an airline (2026-12-10): where most
// of a fleet is, as ranked clusters, from the worldwide positions
// GET /api/data/aircraft/group returns. Pure; no map, no fetch.
//
// THE RULE (a grid DBSCAN on the sphere):
//  1. Bin every position into equal-area-ish cells: CELL_DEG-tall latitude
//     bands, each band cut into floor(360·cos(band centre)/CELL_DEG) (at
//     least 1) equal longitude cells — so a cell is ~CELL_DEG·111 km on a
//     side everywhere, and the bands at the poles hold a few wide cells
//     instead of hundreds of slivers.
//  2. A cell holding at least max(CORE_MIN, ceil(CORE_SHARE·n)) planes is a
//     CORE cell (dense airspace); the rest are sparse.
//  3. Two cells are neighbours when their centres are within ADJ_KM on the
//     great circle (≈1.5 cells). Great-circle distance, not lon/lat
//     differences, so the antimeridian (179°E next to 179°W) and the poles
//     need no special case.
//  4. Connected core cells form a cluster. A sparse cell joins the cluster of
//     its nearest neighbouring core cell; sparse cells with no core neighbour
//     form clusters among themselves (outliers, a few planes each).
//     Sparse cells never connect two core clusters, so a thin stream of
//     planes across an ocean does not merge two continents into one blob.
//  5. Clusters are ranked by plane count (ties: west to east, then north to
//     south). The FIRST is where most of the matched planes are — never a
//     bounding box of every outlier.
//  6. A cluster's centre is the normalised mean of its members' unit vectors
//     (antimeridian- and pole-safe); its radius is the 90th-percentile
//     distance of its members from that centre (outliers in it do not widen
//     the view).

import { WEB_MERCATOR_CIRCUMFERENCE_M } from "../lod";

export const CELL_DEG = 4;
export const CORE_MIN = 2;
export const CORE_SHARE = 0.01;
const KM_PER_DEG = 111.195;
export const ADJ_KM = 1.5 * CELL_DEG * KM_PER_DEG;
const R_KM = 6371; // mean Earth radius; clustering needs no more
const RAD = Math.PI / 180;

export interface FleetPoint { lon: number; lat: number }

export interface FleetCluster {
  count: number;
  center: { lon: number; lat: number };
  /** 90th-percentile distance of the members from the centre, km */
  radiusKm: number;
  /** indexes into the input array */
  members: number[];
}

interface Cell { key: string; lat: number; lon: number; members: number[] }

function wrapLon(lon: number): number {
  let l = ((lon + 180) % 360 + 360) % 360 - 180;
  if (l === -180 && lon > 0) l = 180;
  return l;
}

export function greatCircleKm(aLat: number, aLon: number, bLat: number, bLon: number): number {
  const dLat = (bLat - aLat) * RAD;
  const dLon = (bLon - aLon) * RAD;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(aLat * RAD) * Math.cos(bLat * RAD) * Math.sin(dLon / 2) ** 2;
  return 2 * R_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

function cellOf(lat: number, lon: number): { key: string; lat: number; lon: number } {
  const bands = Math.round(180 / CELL_DEG);
  const band = Math.min(bands - 1, Math.max(0, Math.floor((lat + 90) / CELL_DEG)));
  const latc = -90 + (band + 0.5) * CELL_DEG;
  const nLon = Math.max(1, Math.floor((360 * Math.cos(latc * RAD)) / CELL_DEG));
  const w = 360 / nLon;
  const col = Math.min(nLon - 1, Math.max(0, Math.floor((wrapLon(lon) + 180) / w)));
  return { key: `${band}:${col}`, lat: latc, lon: -180 + (col + 0.5) * w };
}

/** Normalised mean of unit vectors (antimeridian- and pole-safe). */
export function sphericalCenter(pts: readonly FleetPoint[]): { lon: number; lat: number } {
  let x = 0, y = 0, z = 0;
  for (const p of pts) {
    const la = p.lat * RAD, lo = p.lon * RAD;
    x += Math.cos(la) * Math.cos(lo); y += Math.cos(la) * Math.sin(lo); z += Math.sin(la);
  }
  const h = Math.hypot(x, y);
  if (h < 1e-12 && Math.abs(z) < 1e-12) return { lon: 0, lat: 0 };
  return { lon: h < 1e-12 ? 0 : Math.atan2(y, x) / RAD, lat: Math.atan2(z, h) / RAD };
}

/** Ranked clusters of the positions (the rule is in the header). */
export function clusterFleet(points: readonly FleetPoint[]): FleetCluster[] {
  const cells = new Map<string, Cell>();
  points.forEach((p, i) => {
    if (!Number.isFinite(p.lat) || !Number.isFinite(p.lon)) return;
    const c = cellOf(p.lat, p.lon);
    const cell = cells.get(c.key) ?? { ...c, members: [] };
    cell.members.push(i);
    cells.set(c.key, cell);
  });
  const list = Array.from(cells.values());
  const n = list.reduce((s, c) => s + c.members.length, 0);
  if (!n) return [];
  const coreMin = Math.max(CORE_MIN, Math.ceil(CORE_SHARE * n));
  const isCore = list.map((c) => c.members.length >= coreMin);
  // neighbour lists (great-circle between cell centres)
  const nbr: number[][] = list.map(() => []);
  const dist: number[][] = list.map(() => []);
  for (let i = 0; i < list.length; i++) {
    for (let j = i + 1; j < list.length; j++) {
      const d = greatCircleKm(list[i].lat, list[i].lon, list[j].lat, list[j].lon);
      if (d <= ADJ_KM) { nbr[i].push(j); dist[i].push(d); nbr[j].push(i); dist[j].push(d); }
    }
  }
  const comp = new Array<number>(list.length).fill(-1);
  let next = 0;
  const flood = (start: number, allow: (k: number) => boolean) => {
    const id = next++;
    const stack = [start];
    comp[start] = id;
    while (stack.length) {
      const k = stack.pop() as number;
      for (const m of nbr[k]) if (comp[m] < 0 && allow(m)) { comp[m] = id; stack.push(m); }
    }
  };
  // 4: core components first
  for (let i = 0; i < list.length; i++) if (isCore[i] && comp[i] < 0) flood(i, (k) => isCore[k]);
  // sparse cells join their nearest core neighbour
  for (let i = 0; i < list.length; i++) {
    if (isCore[i]) continue;
    let best = -1, bestD = Infinity;
    nbr[i].forEach((m, k) => { if (isCore[m] && dist[i][k] < bestD) { bestD = dist[i][k]; best = m; } });
    if (best >= 0) comp[i] = comp[best];
  }
  // sparse cells with no core neighbour: clusters among themselves
  for (let i = 0; i < list.length; i++) if (comp[i] < 0) flood(i, (k) => !isCore[k] && comp[k] < 0);

  const byComp = new Map<number, number[]>();
  list.forEach((c, i) => {
    const arr = byComp.get(comp[i]) ?? [];
    arr.push(...c.members);
    byComp.set(comp[i], arr);
  });
  const out: FleetCluster[] = [];
  byComp.forEach((members) => {
    const pts = members.map((k) => points[k]);
    const center = sphericalCenter(pts);
    const ds = pts.map((p) => greatCircleKm(center.lat, center.lon, p.lat, p.lon)).sort((a, b) => a - b);
    const radiusKm = ds.length ? ds[Math.min(ds.length - 1, Math.floor(0.9 * (ds.length - 1)))] : 0;
    out.push({ count: members.length, center, radiusKm, members: members.sort((a, b) => a - b) });
  });
  return out.sort((a, b) => b.count - a.count || a.center.lon - b.center.lon || b.center.lat - a.center.lat);
}

/** Map zoom that fits a cluster of `radiusKm` (plus margin) into the shorter
 *  side of a `minPx` viewport at the cluster's latitude (web mercator). */
export function clusterZoom(c: Pick<FleetCluster, "radiusKm" | "center">, minPx: number): number {
  const r = Math.max(150, c.radiusKm);
  const kmPerPxAtZ0 = ((WEB_MERCATOR_CIRCUMFERENCE_M / 1000) * Math.cos(Math.min(85, Math.abs(c.center.lat)) * RAD)) / 512;
  const z = Math.log2((kmPerPxAtZ0 * Math.max(200, minPx)) / (2.6 * r));
  return Math.max(1.5, Math.min(9, Math.round(z * 4) / 4));
}
