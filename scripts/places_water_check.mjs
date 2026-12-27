#!/usr/bin/env node
// PLACES WATER CHECK — which "water" labels in places.pmtiles sit on dry land.
//
// Mike, Map Master Prompt Part 17 (2026-12-15): bay/cove/hole names ("Nye
// Cove", "Haw Cove", "Willis Run Bay", "Wilson Hole", "Jakes Hole") render on
// dry land in West Virginia and Kentucky. Cause: the GeoNames gazetteer files
// many Appalachian valleys ("cove", "hole" = a small valley) and point-located
// reservoir arms under its water feature class, and our places tile labels
// every one of them as water.
//
// RULE (a reading of real data, never a guess): a water label is kept when
//   (a) JRC Global Surface Water (1984-2021 occurrence, the same tiles the
//       map's Surface water layer draws) shows water within RADIUS_M (150 m,
//       about the size of the label's own anchor at street zoom) of the
//       point (its z10 geometry, ~10 m), or
//   (b) the point is at or below sea level in the AWS Terrain Tiles
//       terrarium DEM (bathymetry included) — the open sea, where GSW is not
//       mapped, or
//   (c) the sea is within 1 km (DEM minimum ≤ 1 m), or the point is less
//       than 50 m up: a coastal bay whose gazetteer point sits on the shore
//       keeps its label — only clearly inland misfiles are dropped.
// Everything else is written to the drop list the map reads
// (lib/placesWater.ts): name, lon, lat as the tile stores them.
//
// Usage: node scripts/places_water_check.mjs [--cc US,CA] [--out path] [--conc 12]
// Network: storage.googleapis.com (GSW), s3.amazonaws.com (terrarium).

import { PMTiles } from "pmtiles";
import { VectorTile } from "@mapbox/vector-tile";
import Pbf from "pbf";
import pngjs from "pngjs";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const { PNG } = pngjs;
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const CC = arg("--cc", null)?.split(",") ?? null;
const OUT = arg("--out", path.join(ROOT, "client", "public", "tiles", "places_water_dry.json"));
const CONC = Number(arg("--conc", "12"));
const PLACES = path.join(ROOT, "client", "public", "tiles", "places.pmtiles");
export const RADIUS_M = Number(arg("--radius", "150"));
const GSW_Z = 12, DEM_Z = 10;
const GSW_URL = (z, x, y) => `https://storage.googleapis.com/global-surface-water/tiles2021/occurrence/${z}/${x}/${y}.png`;
const DEM_URL = (z, x, y) => `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;

class FileSrc {
  constructor(p) { this.fd = fs.openSync(p, "r"); this.p = p; }
  getKey() { return this.p; }
  async getBytes(off, len) { const b = Buffer.alloc(len); fs.readSync(this.fd, b, 0, len, off); return { data: b.buffer.slice(b.byteOffset, b.byteOffset + len) }; }
}

const worldPx = (lon, lat, z) => {
  const n = 256 * 2 ** z;
  const s = Math.sin((Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI) / 180);
  return [((lon + 180) / 360) * n, (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n];
};

const cache = new Map(); // LRU: decoded tiles are 256 KB each
const CACHE_MAX = 1500;
async function tile(url) {
  if (cache.has(url)) { const v = cache.get(url); cache.delete(url); cache.set(url, v); return v; }
  if (cache.size >= CACHE_MAX) cache.delete(cache.keys().next().value);
  const p = (async () => {
    for (let i = 0; i < 3; i++) {
      try {
        const r = await fetch(url);
        if (r.status === 404 || r.status === 403) return null; // no tile: nothing mapped there
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return PNG.sync.read(Buffer.from(await r.arrayBuffer()));
      } catch (e) { if (i === 2) throw e; await new Promise((s) => setTimeout(s, 500 * (i + 1))); }
    }
  })();
  cache.set(url, p);
  return p;
}

/** any GSW water pixel (alpha > 0) within RADIUS_M of the point */
async function gswWaterNear(lon, lat) {
  const mPerPx = (156543.03392 * Math.cos((lat * Math.PI) / 180)) / 2 ** GSW_Z;
  const r = Math.max(1, Math.round(RADIUS_M / mPerPx));
  const [wx, wy] = worldPx(lon, lat, GSW_Z);
  const tiles = new Map();
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    if (dx * dx + dy * dy > r * r) continue;
    const px = Math.floor(wx + dx), py = Math.floor(wy + dy);
    const k = `${Math.floor(px / 256)}/${Math.floor(py / 256)}`;
    if (!tiles.has(k)) tiles.set(k, []);
    tiles.get(k).push([px & 255, py & 255]);
  }
  for (const [k, pts] of tiles) {
    const [x, y] = k.split("/").map(Number);
    const png = await tile(GSW_URL(GSW_Z, x, y));
    if (!png) continue;
    for (const [u, v] of pts) if (png.data[(v * 256 + u) * 4 + 3] > 0) return true;
  }
  return false;
}

export const DROP_MIN_ELEV_M = 50;
export const EXTENT_M = 1000;
export const SMALL_SHARE = 0.05;
/** share of GSW water pixels within EXTENT_M — how big the water body is
 *  around the label (a cove on a 100 m reservoir arm vs an open bay) */
async function gswShareNear(lon, lat) {
  const mPerPx = (156543.03392 * Math.cos((lat * Math.PI) / 180)) / 2 ** GSW_Z;
  const r = Math.max(1, Math.round(EXTENT_M / mPerPx));
  const [wx, wy] = worldPx(lon, lat, GSW_Z);
  let n = 0, w = 0;
  for (let dy = -r; dy <= r; dy += 2) for (let dx = -r; dx <= r; dx += 2) {
    if (dx * dx + dy * dy > r * r) continue;
    const px = Math.floor(wx + dx), py = Math.floor(wy + dy);
    const png = await tile(GSW_URL(GSW_Z, Math.floor(px / 256), Math.floor(py / 256)));
    n++;
    if (png && png.data[((py & 255) * 256 + (px & 255)) * 4 + 3] > 0) w++;
  }
  return n ? w / n : 0;
}

/** terrarium elevation (m) at the point, and the LOWEST within COAST_M —
 *  a gazetteer point on a harbour's shore has the sea within a kilometre */
export const COAST_M = 1000;
async function demElevation(lon, lat) {
  const [wx, wy] = worldPx(lon, lat, DEM_Z);
  const read = async (px, py) => {
    const png = await tile(DEM_URL(DEM_Z, Math.floor(px / 256), Math.floor(py / 256)));
    if (!png) return null;
    const i = ((Math.floor(py) & 255) * 256 + (Math.floor(px) & 255)) * 4;
    return png.data[i] * 256 + png.data[i + 1] + png.data[i + 2] / 256 - 32768;
  };
  const at = await read(wx, wy);
  if (at == null) return { at: null, min: null };
  const mPerPx = (156543.03392 * Math.cos((lat * Math.PI) / 180)) / 2 ** DEM_Z;
  const r = Math.max(1, Math.round(COAST_M / mPerPx));
  let min = at;
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    if (dx * dx + dy * dy > r * r) continue;
    const e = await read(wx + dx, wy + dy);
    if (e != null && e < min) min = e;
  }
  return { at, min };
}

async function main() {
  const pm = new PMTiles(new FileSrc(PLACES));
  const z = 5; // every water label is in the z5 tiles (rank 3 and 5)
  const seen = new Map();
  for (let x = 0; x < 2 ** z; x++) for (let y = 0; y < 2 ** z; y++) {
    const t = await pm.getZxy(z, x, y);
    if (!t) continue;
    const L = new VectorTile(new Pbf(new Uint8Array(t.data))).layers.places;
    if (!L) continue;
    for (let i = 0; i < L.length; i++) {
      const f = L.feature(i);
      const p = f.properties;
      if (p.kind !== "water" || (CC && !CC.includes(p.cc))) continue;
      // the tile carries no coordinates as properties: the point's own
      // geometry (z5 quantization ~150 m, inside RADIUS_M)
      const [lon, lat] = f.toGeoJSON(x, y, z).geometry.coordinates;
      seen.set(`${p.name}|${p.cc}|${lon.toFixed(3)},${lat.toFixed(3)}`, { name: String(p.name), cc: String(p.cc), lon, lat });
    }
  }
  // refine each point to its z10 geometry (~10 m), so the radius can be tight
  const z10 = new Map();
  for (const p of seen.values()) {
    const [wx, wy] = worldPx(p.lon, p.lat, 10);
    const k = `${Math.floor(wx / 256)}/${Math.floor(wy / 256)}`;
    if (!z10.has(k)) z10.set(k, []);
    z10.get(k).push(p);
  }
  for (const [k, ps] of z10) {
    const [x, y] = k.split("/").map(Number);
    if (x < 0 || y < 0 || x >= 1024 || y >= 1024) continue; // the antimeridian / polar edge: keep the z5 point
    const t = await pm.getZxy(10, x, y);
    const L = t && new VectorTile(new Pbf(new Uint8Array(t.data))).layers.places;
    if (!L) continue;
    for (let i = 0; i < L.length; i++) {
      const f = L.feature(i);
      if (f.properties.kind !== "water") continue;
      const [lon, lat] = f.toGeoJSON(x, y, 10).geometry.coordinates;
      for (const p of ps) if (p.name === f.properties.name && Math.abs(p.lon - lon) < 0.01 && Math.abs(p.lat - lat) < 0.01) { p.lon = lon; p.lat = lat; }
    }
  }
  const pts = [...seen.values()];
  console.log(`[water] ${pts.length} water labels${CC ? ` in ${CC.join(",")}` : ""}`);
  const dry = []; const wetKeys = []; const smallKeys = []; let done = 0, sea = 0, wet = 0, errs = 0;
  let next = 0;
  async function worker() {
    while (next < pts.length) {
      const p = pts[next++];
      try {
        if (await gswWaterNear(p.lon, p.lat)) {
          wet++;
          if ((await gswShareNear(p.lon, p.lat)) < SMALL_SHARE) smallKeys.push(`${p.cc}|${p.name}`);
          else wetKeys.push(`${p.cc}|${p.name}`);
        }
        else {
          const e = await demElevation(p.lon, p.lat);
          // at or below sea level here, or the sea within COAST_M: coastal — kept
          if (e.at == null || e.min <= 1) { sea++; wetKeys.push(`${p.cc}|${p.name}`); }
          else dry.push({ name: p.name, cc: p.cc, lon: p.lon, lat: p.lat, elevM: Math.round(e.at) });
        }
      } catch { errs++; wetKeys.push(`${p.cc}|${p.name}`); } // unreadable: kept (never dropped on an error)
      if (++done % 2000 === 0) console.log(`[water] ${done}/${pts.length} wet ${wet} sea ${sea} dry ${dry.length} errors ${errs} tiles ${cache.size}`);
    }
  }
  await Promise.all(Array.from({ length: CONC }, worker));
  dry.sort((a, b) => a.cc.localeCompare(b.cc) || a.name.localeCompare(b.name) || a.lon - b.lon);
  // The map filters by NAME within a country (the tile has no stable id or
  // coordinates to key on), so a name is dropped only when EVERY label with
  // that name in that country is on dry land; any wet or unreadable twin keeps it.
  // Only CLEARLY INLAND misfiles are dropped: a dry point at or above
  // DROP_MIN_ELEV_M. A coastal bay whose gazetteer point sits on the shore
  // (a few metres up, often from rounded coordinates) keeps its label.
  const wetNames = new Set(wetKeys);
  for (const d of dry) if (d.elevM == null || d.elevM < DROP_MIN_ELEV_M) wetNames.add(`${d.cc}|${d.name}`);
  const dropNames = {};
  for (const d of dry) {
    if (wetNames.has(`${d.cc}|${d.name}`)) continue;
    (dropNames[d.cc] ||= new Set()).add(d.name);
  }
  const drop = Object.fromEntries(Object.entries(dropNames).map(([cc, n]) => [cc, [...n].sort()]));
  // SMALL: on water, but under SMALL_SHARE of the ground within EXTENT_M is
  // water (a river pool, a reservoir arm) — the label waits for a zoom where
  // that water can be seen. A name is small only when no occurrence of it in
  // that country is a large water body.
  const smallNames = {};
  for (const k of new Set(smallKeys)) {
    if (wetNames.has(k)) continue;
    const [cc, ...rest] = k.split("|");
    (smallNames[cc] ||= new Set()).add(rest.join("|"));
  }
  const small = Object.fromEntries(Object.entries(smallNames).map(([cc, n]) => [cc, [...n].sort()]));
  const out = {
    generated: new Date().toISOString().slice(0, 10),
    rule: `dropped: GeoNames water labels at least ${DROP_MIN_ELEV_M} m above sea level with no JRC GSW water (1984-2021 occurrence, z${GSW_Z}) within ${RADIUS_M} m AND above sea level in AWS Terrain Tiles (terrarium z${DEM_Z}); unreadable points kept`,
    scope: CC ? CC.join(",") : "world",
    checked: pts.length, kept_water: wet, kept_sea: sea, errors_kept: errs,
    small_rule: `on water, but under ${SMALL_SHARE * 100}% water within ${EXTENT_M} m: shown from zoom 12`,
    small_names: small,
    small_count: Object.values(small).reduce((a, n) => a + n.length, 0),
    drop_names: drop,
    drop_count: Object.values(drop).reduce((a, n) => a + n.length, 0),
    dry: dry.map((d) => [d.name, +d.lon.toFixed(4), +d.lat.toFixed(4), d.cc, d.elevM]),
  };
  fs.writeFileSync(OUT, JSON.stringify(out));
  console.log(`[water] checked ${pts.length}: on water ${wet}, at sea level ${sea}, DRY ${dry.length} (names dropped ${out.drop_count}), errors kept ${errs} → ${OUT}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
