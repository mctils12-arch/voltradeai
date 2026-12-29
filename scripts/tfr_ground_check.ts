// TFR GROUND CHECK (open_questions tc1, the DATA gate for the ground under
// above-ground limits). The flight restriction columns now stand an FT HEI
// limit on the terrain model's ground at the area's centre (client/src/lib/
// tfrColumns/tfrColumnModel.ts, ground from lib/elevation.ts: AWS Terrain
// Tiles, terrarium, z9). This checks that ground against an external truth:
// the published field elevation (OurAirports, datacore/aircraft/airports_min.json)
// of the nearest airport within 5 NM of each such area's centre.
//
// Pass rule (written before the first run, tc1's testable form): for areas
// within 5 NM of a field, |DEM - field elevation| < 50 m. Reported as a share
// and a median; hilly sites are expected to miss more and are listed, not
// hidden.
//
// Usage:
//   npx tsx scripts/tfr_ground_check.ts [tfrs.json | --live] [--out research/x.json]
// --live (default) reads https://voltradeai.com/api/data/swim/notam/tfrs.
// The same pure functions the map uses: areaCentre, tileCoord, bilinearSample,
// decodeTerrariumRGBA, limitHeight. No new decode, no new geometry.

import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { PNG } from "pngjs";
import { parseFlightRestrictions } from "../client/src/lib/air/flightRestrictions.ts";
import { areaCentre, limitHeight } from "../client/src/lib/tfrColumns/tfrColumnModel.ts";
import { bilinearSample, tileCoord, ELEV_TILE_Z } from "../client/src/lib/elevation.ts";
import { decodeTerrariumRGBA } from "../client/src/lib/elevationDecode.ts";

export const NEAR_KM = 5 * 1.852;
export const PASS_M = 50;
const LIVE = "https://voltradeai.com/api/data/swim/notam/tfrs";
const TILE = (z: number, x: number, y: number) => `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;

export interface Airport { id: string; n: string; la: number; lo: number; el: number | null; ty: string }

export function haversineKm(la1: number, lo1: number, la2: number, lo2: number): number {
  const r = Math.PI / 180;
  const a = Math.sin(((la2 - la1) * r) / 2) ** 2 + Math.cos(la1 * r) * Math.cos(la2 * r) * Math.sin(((lo2 - lo1) * r) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(a));
}

/** nearest field with a published elevation within maxKm; heliports excluded
 *  (a rooftop helipad's elevation is the roof, not the ground) */
export function nearestField(airports: readonly Airport[], lon: number, lat: number, maxKm = NEAR_KM): (Airport & { km: number }) | null {
  let best: (Airport & { km: number }) | null = null;
  for (const a of airports) {
    if (a.el == null || a.ty === "H" || Math.abs(a.la - lat) > 0.2) continue;
    const km = haversineKm(lat, lon, a.la, a.lo);
    if (km <= maxKm && (!best || km < best.km)) best = { ...a, km };
  }
  return best;
}

export interface Row { notice: string; place: string; area: string; lon: number; lat: number; demM: number | null; field: string | null; fieldKm: number | null; fieldM: number | null; diffM: number | null }

export function summarize(rows: readonly Row[]): { areas: number; compared: number; within: number; share: number | null; medianAbsM: number | null; pass: boolean | null } {
  const d = rows.filter((r) => r.diffM != null).map((r) => Math.abs(r.diffM!)).sort((a, b) => a - b);
  const within = d.filter((x) => x < PASS_M).length;
  const median = d.length ? (d.length % 2 ? d[(d.length - 1) / 2] : (d[d.length / 2 - 1] + d[d.length / 2]) / 2) : null;
  const share = d.length ? within / d.length : null;
  return { areas: rows.length, compared: d.length, within, share, medianAbsM: median, pass: share == null ? null : share >= 0.8 };
}

async function demAt(lon: number, lat: number, cache: Map<string, { grid: Int16Array; size: number } | null>): Promise<number | null> {
  const t = tileCoord(lon, lat, ELEV_TILE_Z);
  const tx = Math.floor(t.x), ty = Math.floor(t.y);
  const key = `${tx}/${ty}`;
  if (!cache.has(key)) {
    try {
      const r = await fetch(TILE(ELEV_TILE_Z, tx, ty));
      if (!r.ok) throw new Error(String(r.status));
      const png = PNG.sync.read(Buffer.from(await r.arrayBuffer()));
      cache.set(key, { grid: decodeTerrariumRGBA(png.data, png.width), size: png.width });
    } catch { cache.set(key, null); }
  }
  const e = cache.get(key);
  return e ? bilinearSample(e.grid, e.size, (t.x - tx) * e.size, (t.y - ty) * e.size) : null;
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const outI = args.indexOf("--out");
  const out = outI >= 0 ? args[outI + 1] : null;
  const src = args.find((a, i) => !a.startsWith("--") && (outI < 0 || i !== outI + 1));
  const body = src ? JSON.parse(readFileSync(src, "utf8")) : await (await fetch(LIVE, { ...(process.env.DIAG_TOKEN ? { headers: { "x-diag-token": process.env.DIAG_TOKEN } } : {}) })).json();
  const v = parseFlightRestrictions(body);
  if (!v) throw new Error("the route's shape did not parse");
  const airports: Airport[] = JSON.parse(readFileSync(path.join(process.cwd(), "datacore", "aircraft", "airports_min.json"), "utf8")).airports;
  const cache = new Map<string, { grid: Int16Array; size: number } | null>();
  const rows: Row[] = [];
  for (const r of v.rows) {
    if (r.shape !== "faa" || !r.faa || r.faa.areas.length !== r.rings.length) continue;
    for (let i = 0; i < r.faa.areas.length; i++) {
      const a = r.faa.areas[i];
      if (!(limitHeight(a.lower)?.aboveGround || limitHeight(a.upper)?.aboveGround)) continue;
      const c = areaCentre(r.rings[i]);
      if (!c) continue;
      const dem = await demAt(c[0], c[1], cache);
      const f = nearestField(airports, c[0], c[1]);
      rows.push({ notice: r.notice, place: r.faa.place ?? "", area: a.name ?? `area ${i + 1}`, lon: +c[0].toFixed(5), lat: +c[1].toFixed(5),
        demM: dem == null ? null : Math.round(dem), field: f ? `${f.id} ${f.n}` : null, fieldKm: f ? +f.km.toFixed(2) : null,
        fieldM: f?.el ?? null, diffM: dem != null && f?.el != null ? Math.round(dem - f.el) : null });
    }
  }
  const summary = summarize(rows);
  const report = { at: new Date().toISOString(), source: src ?? LIVE, dem: TILE(ELEV_TILE_Z, 0, 0).replace("/0/0.png", "/{x}/{y}.png"),
    truth: "OurAirports field elevation (public domain), nearest non-heliport within 5 NM", passRule: `|DEM - field| < ${PASS_M} m for >= 80% of compared areas`, summary, rows };
  if (out) writeFileSync(out, JSON.stringify(report, null, 1) + "\n");
  console.log(JSON.stringify(summary));
  for (const r of rows) console.log(`${r.notice.padEnd(11)} ${r.place.slice(0, 30).padEnd(30)} ${String(r.area).padEnd(14)} dem ${String(r.demM).padStart(5)}  ${r.field ? `${r.field.slice(0, 34).padEnd(34)} ${String(r.fieldKm).padStart(5)} km ${String(r.fieldM).padStart(5)} m  diff ${r.diffM}` : "no field within 5 NM"}`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
