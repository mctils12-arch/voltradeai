// GPS INTERFERENCE CLOUD — the pure half (Map Master Prompt Part 19.3).
//
// What it draws: for each grid cell and altitude band (low / mid / cruise),
// the share of airborne aircraft broadcasting zero GPS integrity containment
// (NIC 0) out of all that broadcast an integrity reading, counted by the
// server from our own aircraft archive (server/replayGnss.ts
// buildGnssBandsAt). Each (cell, band) is a translucent slab at the band's
// real floor and ceiling: green, yellow or red by share, gray when too few
// aircraft were seen to say anything ("not enough data", never "clean").
//
// RAW data-quality overlay. No predictive claim, no trading use. NIC 0 is
// what jamming leaves in ADS-B (gpsjam.org's method), but equipment faults,
// spoofing and receiver gaps produce it too; the card says so.
//
// The thresholds are the Time Machine GPS layer's (lib/replay/gnssReplay.ts)
// so the two views of the same counts can never disagree.

import { gnssCellClass, GNSS_CLASS_COLOR, GNSS_HIGH_SHARE, GNSS_MID_SHARE, GNSS_MIN_AIRCRAFT, type GnssClass } from "../replay/gnssReplay.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { fmtClock } from "../timeDisplay.ts";

export { GNSS_HIGH_SHARE, GNSS_MID_SHARE, GNSS_MIN_AIRCRAFT };

export const GNSS_CLOUD_REGISTRY_ID = "gnss_cloud";
export const GNSS_CLOUD_LAYER_ID = "gnss-cloud-slabs";
export const GNSS_CLOUD_NAME = "GPS interference (estimated from aircraft reports)";

/** the server's slab cap (server/replayGnss.ts GNSS_CLOUD_MAX_SLABS) */
export const maxFeatures = 3000;
/** floats per vertex: mercX, mercY, altM, r, g, b, a */
export const SLAB_STRIDE = 7;
/** quads per slab at the finest subdivision used (2 x 2 faces + 4 x 2 sides) */
const MAX_QUADS_PER_SLAB = 2 * 4 + 4 * 2;

/** Worst-case resident bytes: every slab at the 2x2 subdivision. */
export function worstCaseBytes(slabs: number = maxFeatures): number {
  const quads = slabs * MAX_QUADS_PER_SLAB;
  return quads * 4 * SLAB_STRIDE * 4 + quads * 6 * 4;
}
/** 3,000 slabs x 16 quads: ~5.4 MB vertices + 1.2 MB indices -> 8 MB budget */
export const vramBudget = 8;

/** The registry's lod envelope for gnss_cloud (datacore/layers.json; a test
 *  holds the two equal): slabs a few km thick are noise from beyond ~20,000 km,
 *  so they fade out between 20,000 and 30,000 km of camera altitude. */
export const GNSS_CLOUD_LOD = { camMaxKm: 30000, fadeBandKm: 10000 } as const;

export type GnssBandCell = [number, number, number, number, number, number, number];

export interface GnssCloudAnswer {
  kind: "raw";
  layer: "gnss_cloud";
  at: number;
  span_sec: number;
  from: number;
  bbox: [number, number, number, number];
  zoom: number;
  cell_deg: number;
  cells: GnssBandCell[];
  cells_total: number;
  capped: boolean;
  fixes: number;
  fixes_without_altitude: number;
  bands: readonly string[];
  band_edges_m: ReadonlyArray<readonly [number, number]>;
  newest_fix: number | null;
  age_sec: number | null;
  status: "ok" | "none" | "missing" | "expired";
  note: string;
  basis: string;
  generated_at: string;
}

/** the harness answers unknown routes with {}: only a real answer counts */
export function asGnssCloudAnswer(d: unknown): GnssCloudAnswer | null {
  if (!d || typeof d !== "object") return null;
  const a = d as Partial<GnssCloudAnswer>;
  if (a.layer !== "gnss_cloud" || !Array.isArray(a.cells) || typeof a.at !== "number" ||
      !Array.isArray(a.band_edges_m) || typeof a.status !== "string") return null;
  return a as GnssCloudAnswer;
}

export const BAND_LABEL = ["low (below 10,000 ft)", "mid (10,000 to 25,000 ft)", "cruise (25,000 ft and up)"] as const;

/** Per class: [r, g, b] 0..1 from the shared hex colors, and the slab alpha.
 *  A thin (not-enough-data) slab is faint gray: present, never green. */
const SLAB_ALPHA: Record<GnssClass, number> = { high: 0.42, mid: 0.32, low: 0.16, thin: 0.1 };
function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
export function slabRgba(cls: GnssClass): [number, number, number, number] {
  const [r, g, b] = hexRgb(GNSS_CLASS_COLOR[cls]);
  return [r, g, b, SLAB_ALPHA[cls]];
}

export interface Slab {
  south: number;
  west: number;
  deg: number;
  band: number;
  floorM: number;
  ceilM: number;
  fixes: number;
  fixesNic0: number;
  aircraft: number;
  aircraftNic0: number;
  cls: GnssClass;
}

/** a small gap so stacked bands read as separate slabs (fraction of thickness) */
const BAND_GAP = 0.06;
const MAX_MERC_LAT = 85.0511;

export function slabsOf(a: GnssCloudAnswer | null): Slab[] {
  if (!a) return [];
  const out: Slab[] = [];
  for (const [s, w, b, f, fz, ac, acz] of a.cells.slice(0, maxFeatures)) {
    const edge = a.band_edges_m[b];
    if (!edge) continue; // a band the client does not know is never guessed
    const th = edge[1] - edge[0];
    out.push({
      south: s, west: w, deg: a.cell_deg, band: b,
      floorM: edge[0] + (b === 0 ? 0 : th * BAND_GAP / 2), ceilM: edge[1] - th * BAND_GAP / 2,
      fixes: f, fixesNic0: fz, aircraft: ac, aircraftNic0: acz, cls: gnssCellClass(ac, acz),
    });
  }
  return out;
}

/** Subdivisions per cell edge so a face follows the globe (a 2° cell's
 *  chord sags ~970 m mid-cell; two steps keep it under ~250 m). */
export function subdivisionsFor(deg: number): number {
  return deg >= 2 ? 2 : 1;
}

export interface SlabGeometry {
  verts: Float32Array;
  indices: Uint32Array;
  slabs: Slab[];
}

/**
 * World-space slab geometry, built ONCE per answer (never on a camera
 * event, Law I): top and bottom faces subdivided over the cell, four side
 * walls. Vertices are mercator x/y + altitude in metres + RGBA.
 */
export function buildSlabGeometry(slabs: readonly Slab[]): SlabGeometry {
  let quads = 0;
  for (const s of slabs) { const n = subdivisionsFor(s.deg); quads += 2 * n * n + 4 * n; }
  const verts = new Float32Array(quads * 4 * SLAB_STRIDE);
  const indices = new Uint32Array(quads * 6);
  let v = 0, q = 0;
  const put = (lon: number, lat: number, alt: number, c: readonly number[], shade: number) => {
    const m = lonLatToMercator(lon, Math.max(-MAX_MERC_LAT, Math.min(MAX_MERC_LAT, lat)));
    const o = v * SLAB_STRIDE;
    verts[o] = m.x; verts[o + 1] = m.y; verts[o + 2] = alt;
    verts[o + 3] = c[0] * shade; verts[o + 4] = c[1] * shade; verts[o + 5] = c[2] * shade; verts[o + 6] = c[3];
    v++;
  };
  const quad = (p: Array<[number, number, number]>, c: readonly number[], shade: number) => {
    const base = v;
    for (const [lon, lat, alt] of p) put(lon, lat, alt, c, shade);
    const i = q * 6;
    indices[i] = base; indices[i + 1] = base + 1; indices[i + 2] = base + 2;
    indices[i + 3] = base; indices[i + 4] = base + 2; indices[i + 5] = base + 3;
    q++;
  };
  for (const s of slabs) {
    const c = slabRgba(s.cls);
    const n = subdivisionsFor(s.deg);
    const st = s.deg / n;
    const n2 = Math.min(90, s.south + s.deg);
    const lat = (j: number) => Math.min(n2, s.south + j * st);
    const lon = (i: number) => s.west + i * st;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        quad([[lon(i), lat(j), s.ceilM], [lon(i + 1), lat(j), s.ceilM], [lon(i + 1), lat(j + 1), s.ceilM], [lon(i), lat(j + 1), s.ceilM]], c, 1);
        quad([[lon(i), lat(j), s.floorM], [lon(i + 1), lat(j), s.floorM], [lon(i + 1), lat(j + 1), s.floorM], [lon(i), lat(j + 1), s.floorM]], c, 0.85);
      }
    }
    for (let i = 0; i < n; i++) {
      // south, north, west, east walls: slightly darker so the edges read when tilted
      quad([[lon(i), lat(0), s.floorM], [lon(i + 1), lat(0), s.floorM], [lon(i + 1), lat(0), s.ceilM], [lon(i), lat(0), s.ceilM]], c, 0.75);
      quad([[lon(i), lat(n), s.floorM], [lon(i + 1), lat(n), s.floorM], [lon(i + 1), lat(n), s.ceilM], [lon(i), lat(n), s.ceilM]], c, 0.75);
      quad([[lon(0), lat(i), s.floorM], [lon(0), lat(i + 1), s.floorM], [lon(0), lat(i + 1), s.ceilM], [lon(0), lat(i), s.ceilM]], c, 0.65);
      quad([[lon(n), lat(i), s.floorM], [lon(n), lat(i + 1), s.floorM], [lon(n), lat(i + 1), s.ceilM], [lon(n), lat(i), s.ceilM]], c, 0.65);
    }
  }
  return { verts, indices, slabs: [...slabs] };
}

type Project = (lon: number, lat: number, altM: number) => { x: number; y: number } | null;

export function inQuad(px: number, py: number, q: Array<{ x: number; y: number }>): boolean {
  // convex quad (a projected cell face): same-side test on all four edges
  let sign = 0;
  for (let k = 0; k < 4; k++) {
    const a = q[k], b = q[(k + 1) % 4];
    const cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
    if (Math.abs(cross) < 1e-9) continue;
    const sg = cross > 0 ? 1 : -1;
    if (sign === 0) sign = sg;
    else if (sg !== sign) return false;
  }
  return sign !== 0;
}

/**
 * The slab under a screen point: its projected top face (or bottom face)
 * contains the point. Among stacked hits the highest band wins — seen from
 * above, the top slab is the one in front. -1 when none.
 */
export function pickSlab(slabs: readonly Slab[], project: Project, px: number, py: number): number {
  let best = -1;
  for (let k = 0; k < slabs.length; k++) {
    const s = slabs[k];
    if (best >= 0 && slabs[best].band >= s.band) continue;
    const e = s.west + s.deg, n = Math.min(MAX_MERC_LAT, s.south + s.deg), so = Math.max(-MAX_MERC_LAT, s.south);
    for (const alt of [s.ceilM, s.floorM]) {
      const c = [project(s.west, so, alt), project(e, so, alt), project(e, n, alt), project(s.west, n, alt)];
      if (c.some((p) => !p)) continue;
      if (inQuad(px, py, c as Array<{ x: number; y: number }>)) { best = k; break; }
    }
  }
  return best;
}

function fmtAge(sec: number): string {
  if (sec < 90) return `${Math.max(0, Math.round(sec))} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}

const CLASS_WORDS: Record<GnssClass, string> = {
  high: `over ${GNSS_HIGH_SHARE * 100}% of aircraft reporting no GPS accuracy`,
  mid: `${GNSS_MID_SHARE * 100}-${GNSS_HIGH_SHARE * 100}% of aircraft reporting no GPS accuracy`,
  low: `under ${GNSS_MID_SHARE * 100}% of aircraft reporting no GPS accuracy`,
  thin: `not enough data (fewer than ${GNSS_MIN_AIRCRAFT} aircraft)`,
};
export const CLASS_LEGEND: ReadonlyArray<readonly [GnssClass, string]> = [
  ["high", CLASS_WORDS.high], ["mid", CLASS_WORDS.mid], ["low", CLASS_WORDS.low], ["thin", CLASS_WORDS.thin],
];

export const GNSS_CLOUD_CAVEAT =
  "Estimated from what aircraft broadcast: NIC 0 means the aircraft reported no GPS integrity containment. " +
  "Jamming does this, but so do equipment faults, spoofing, and receiver gaps. Counts only airborne aircraft that " +
  "broadcast their own position (multilateration and TIS-B positions are excluded). A raw data-quality overlay with " +
  "no predictive claim and no trading use.";

export interface SlabCard {
  title: string;
  subtitle: string;
  stats: Array<{ label: string; value: string }>;
  facts: Array<{ label: string; value: string }>;
  body: string;
  sourceTag: string;
}

/** The shared detail card's content for one slab (counts, share, band, window, caveats). */
export function slabCard(s: Slab, a: GnssCloudAnswer, nowSec: number): SlabCard {
  const share = s.aircraft > 0 ? s.aircraftNic0 / s.aircraft : 0;
  // chip values stay short (the 390 px card truncates past ~8 characters)
  const shareTxt = s.cls === "thin" ? "too few" : `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}%`;
  const fmtDeg = (x: number, pos: string, neg: string) => `${Math.abs(x).toFixed(1)}°${x >= 0 ? pos : neg}`;
  // the site-wide time setting (Local / Zulu), lib/timeDisplay.ts
  const win = `${fmtClock(a.from * 1000)}–${fmtClock(a.at * 1000)}`;
  const age = a.newest_fix == null ? "—" : fmtAge(nowSec - a.newest_fix);
  return {
    title: `GPS · ${BAND_LABEL[s.band]?.split(" (")[0] ?? "unknown"} band`,
    subtitle: `${CLASS_WORDS[s.cls]} · cell ${fmtDeg(s.south, "N", "S")} ${fmtDeg(s.west, "E", "W")}, ${s.deg}° square`,
    stats: [
      { label: "NIC 0", value: shareTxt },
      { label: "Aircraft", value: `${s.aircraftNic0} of ${s.aircraft}` },
      { label: "Reports", value: `${s.fixesNic0} of ${s.fixes}` },
      { label: "Age", value: age },
    ],
    facts: [
      { label: "Band", value: BAND_LABEL[s.band] ?? String(s.band) },
      { label: "Window", value: `${win} (${Math.round(a.span_sec / 60)} min)` },
      { label: "Not enough data below", value: `${GNSS_MIN_AIRCRAFT} aircraft in the slab` },
      { label: "Yellow from", value: `${GNSS_MID_SHARE * 100}% of aircraft at NIC 0` },
      { label: "Red from", value: `${GNSS_HIGH_SHARE * 100}% of aircraft at NIC 0` },
    ],
    body: `${GNSS_CLOUD_NAME}. Newest report ${age === "—" ? "unknown" : `${age} old`}; the share is of aircraft, not of reports.\n\n${GNSS_CLOUD_CAVEAT}${a.note ? `\n\n${a.note}.` : ""}`,
    sourceTag: "ADS-B · own archive",
  };
}

/** Law V: one line saying what is drawn and how old it is. */
export function cloudStatusLine(a: GnssCloudAnswer | null, nowSec: number, loading: boolean): string {
  if (!a) return loading ? "reading the aircraft archive…" : "no read yet";
  if (a.status === "missing") return "the archive recorded no aircraft in the last 15 minutes";
  if (a.status === "expired") return "past the archive's retention";
  if (a.status === "none") return "no airborne aircraft broadcast an integrity reading in this view";
  const red = a.cells.filter((c) => gnssCellClass(c[5], c[6]) === "high").length;
  const age = a.newest_fix == null ? "" : ` · newest report ${fmtAge(nowSec - a.newest_fix)} old`;
  return `${a.cells.length}${a.capped ? ` of ${a.cells_total}` : ""} slabs, ${red} red${age}`;
}
