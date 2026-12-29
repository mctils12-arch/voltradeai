// moonGlobeMath — the pure half of the GPU Moon (moonGlobe.ts): which tiles a view needs, where each imagery source
// applies, the camera-relative patch frame, and the lit arrival. No DOM, no GL, so all of it is testable.
//
// WHY THIS EXISTS (2026-12-27). The Moon was ray-cast on the CPU into a buffer of at most 1100 px, rebuilt only once
// the camera stood still, and stretched over the disc while it moved: soft, and sliding under the site labels, which
// were placed with the live camera. The detail mosaic was stitched whole before any of it showed, in a different grey
// from the base texture, so the loaded area read as a rectangle. Here the graphics chip draws real geometry every
// frame from the live camera, tile by tile, and every imagery source is brought to one tone in the shader.

import { MOON_TREK, APOLLO_NAC_SITES, degPerTile, matrixWidth, matrixHeight, tileUrl as trekTileUrl, type TrekScheme, type BboxDeg } from "./lroc.ts";
import type { TileId } from "../../render/tileCore.ts";

export interface Vec3 { x: number; y: number; z: number }

const D2R = Math.PI / 180;
export const MOON_RADIUS_M = 1_737_400;

/** height_2k.webp: metres = (R*256 + G) * STEP_M + BASE_M (scripts/moon_bake.py). */
export const HEIGHT = { W: 2048, H: 1024, STEP_M: 4, BASE_M: -9200, MAX_M: 10_800 } as const;

/** Tiles below this level add nothing: the pinned global WAC texture is 4096 px wide, exactly Trek level 3. */
export const FIRST_TILE_LEVEL = 4;
/** Coarsest geometry patch drawn (45 degrees). */
export const ROOT_LEVEL = 2;
/** Quads along one patch edge. */
export const PATCH_SEGS = 32;
/** Split a tile while one of its texels covers more than this many device pixels. */
export const SPLIT_TEXEL_PX = 1.35;

// ── imagery ladder ──────────────────────────────────────────────────────────

export interface MoonSource {
  id: string;
  scheme: TrekScheme;
  minZ: number;
  maxZ: number;
  bbox: BboxDeg | null;
  /** multiplies the tile's grey (0..1) into the WAC mosaic's scale. */
  gain: number;
  /** close-up strips only: the grey is raised to this power before the gain. */
  pow?: number;
  /** close-up strips only: longitudes the strip is used between, where its mosaic has a join on either side. */
  cut?: readonly [lonMin: number, lonMax: number];
  credit: string;
}

const KAGUYA_SCHEME: TrekScheme = {
  baseUrl: "https://trek.nasa.gov/tiles/Moon/EQ/Kaguya_TCortho_Mosaic_Global_4096ppd/1.0.0/default/default028mm",
  tilePx: 256, maxZ: 10, ext: "png",
};

/** The finest level whose pictures cover the whole Moon; beyond it there are only strips. */
export const WHOLE_MOON_LEVEL = 10;

/** Close-ups beyond the Apollo sites, 0.5 to 0.8 m a pixel. NASA Trek serves about 40 such mosaics; most are strips of
 *  different days side by side, with a step in light or place at every join.
 *  These two hold together on the globe; Tycho and Aristarchus were tried there too and showed their joins. */
const NAC_AREAS: readonly (readonly [label: string, maxZ: number, lonMin: number, latMin: number, lonMax: number, latMax: number])[] = [
  ["LRO_NAC_Mosaic_19N005E_50cmp", 14, 5.229, 18.129, 5.505, 19.086],          // Ina
  ["LRO_NAC_Mosaic_0_82mpp_Shioli", 15, 25.060, -14.173, 25.844, -12.587],     // SLIM's landing site
];

/** gain and power that take each strip's greys to Kaguya's (in the WAC scale), fitted over 140 to 1100 cells of 700 m on
 *  2026-12-27; what is left over is 1 to 10%, and changes slowly. One curve for a whole mosaic: matching tile by tile
 *  instead drew every tile as a faint square, because a crater shades differently in the two pictures. */
const STRIP_TONE: Record<string, readonly [gain: number, pow: number]> = {
  apollo11: [0.352, 0.656], apollo12: [0.642, 0.828], apollo14: [0.495, 0.747], apollo15: [0.508, 0.753],
  apollo16: [0.988, 0.567], apollo17: [0.412, 0.448],
  LRO_NAC_Mosaic_19N005E_50cmp: [0.331, 0.786], LRO_NAC_Mosaic_0_82mpp_Shioli: [0.796, 0.881],
};
const tone = (id: string): { gain: number; pow: number } => ({ gain: STRIP_TONE[id][0], pow: STRIP_TONE[id][1] });
/** The Apollo 17 mosaic is several strips side by side; the landing valley is inside the middle one. */
const A17_CUT = [30.585, 30.965] as const;

/** Coarse to fine. WAC and Kaguya cover the whole Moon; the NAC strips cover the Apollo sites.
 *  Kaguya's gain is measured: 60 Trek tiles spread over the sphere sat at 1/1.13 of the WAC tile under them. */
export const MOON_SOURCES: readonly MoonSource[] = [
  { id: "wac", scheme: MOON_TREK, minZ: FIRST_TILE_LEVEL, maxZ: 8, bbox: null, gain: 1, credit: "NASA LRO WAC" },
  { id: "kaguya", scheme: KAGUYA_SCHEME, minZ: 9, maxZ: 10, bbox: null, gain: 1.13, credit: "JAXA/SELENE Kaguya" },
  ...APOLLO_NAC_SITES.map((s) => {
    const cut = s.id === "apollo17" ? A17_CUT : undefined;
    return {
      id: s.id, scheme: s.scheme, minZ: 11, maxZ: s.scheme.maxZ, credit: "NASA LRO NAC", ...tone(s.id), cut,
      bbox: cut ? { ...s.bbox, lonMin: cut[0], lonMax: cut[1] } : s.bbox,
    };
  }),
  ...NAC_AREAS.map(([label, maxZ, lonMin, latMin, lonMax, latMax]) => ({
    id: label, scheme: { baseUrl: `https://trek.nasa.gov/tiles/Moon/EQ/${label}/1.0.0/default/default028mm`, tilePx: 256, maxZ, ext: "png" as const },
    minZ: 11, maxZ, bbox: { lonMin, lonMax, latMin, latMax }, credit: "NASA LRO NAC", ...tone(label),
  })),
];

export function tileBbox(t: TileId): BboxDeg {
  const d = degPerTile(t.level);
  const lonMin = -180 + t.x * d;
  const latMax = 90 - t.y * d;
  return { lonMin, lonMax: lonMin + d, latMin: latMax - d, latMax };
}

const overlaps = (a: BboxDeg, b: BboxDeg): boolean =>
  a.lonMin < b.lonMax && a.lonMax > b.lonMin && a.latMin < b.latMax && a.latMax > b.latMin;

/** The source that serves a tile, or null when nothing published covers it at that level. */
export function sourceForTile(t: TileId): MoonSource | null {
  for (const s of MOON_SOURCES) {
    if (t.level < s.minZ || t.level > s.maxZ) continue;
    if (!s.bbox || overlaps(s.bbox, tileBbox(t))) return s;
  }
  return null;
}

export function moonTileUrl(t: TileId): string {
  const s = sourceForTile(t);
  return s ? trekTileUrl({ z: t.level, x: t.x, y: t.y }, s.scheme) : "";
}

/** Metres per texel of the finest imagery published at a point: what decides how low the camera may go. */
export function finestMetresPerTexel(lonDeg: number, latDeg: number): number {
  const lon = ((lonDeg + 180) % 360 + 360) % 360 - 180;
  let z = 0;
  for (const s of MOON_SOURCES) {
    const b = s.bbox;
    if (b && !(lon >= b.lonMin && lon <= b.lonMax && latDeg >= b.latMin && latDeg <= b.latMax)) continue;
    if (s.maxZ > z) z = s.maxZ;
  }
  return (degPerTile(z) * D2R * MOON_RADIUS_M) / 256;
}

/** Lowest useful camera altitude over a point, metres: the finest texel spans about three screen pixels there. */
export function minAltitudeM(lonDeg: number, latDeg: number, k: number): number {
  return Math.max(400, (finestMetresPerTexel(lonDeg, latDeg) * Math.max(1, k)) / 3);
}

// ── the camera, in the Moon's own frame ─────────────────────────────────────

/** Everything the renderer needs for one frame. Lengths in Moon radii, directions in the body frame (x = lon 0,
 *  y = lon 90 E, z = north), screen quantities in CSS px. */
export interface MoonView {
  eye: Vec3;
  r: Vec3; u: Vec3; f: Vec3;
  /** toward the Sun, unit. */
  sun: Vec3;
  k: number; cx: number; cy: number; w: number; h: number;
  dpr: number;
}

const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const len = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);

export function lonLatToBody(lonDeg: number, latDeg: number): Vec3 {
  const lo = lonDeg * D2R, la = latDeg * D2R, c = Math.cos(la);
  return { x: c * Math.cos(lo), y: c * Math.sin(lo), z: Math.sin(la) };
}

export function bodyToLonLat(n: Vec3): { lonDeg: number; latDeg: number } {
  const l = len(n) || 1;
  return { lonDeg: Math.atan2(n.y, n.x) / D2R, latDeg: Math.asin(Math.max(-1, Math.min(1, n.z / l))) / D2R };
}

/** Rotate a world vector into the body frame: X the equator node, Z the spin axis, Y = Z x X, W the prime meridian
 *  angle (the moonSurface.ts factorisation, so the GPU Moon and the far sprite agree on every feature). */
export function worldToBody(v: Vec3, X: Vec3, Y: Vec3, Z: Vec3, wDeg: number): Vec3 {
  const a = dot(v, X), b = dot(v, Y), c = Math.cos(wDeg * D2R), s = Math.sin(wDeg * D2R);
  return { x: a * c + b * s, y: -a * s + b * c, z: dot(v, Z) };
}

// ── what to draw ────────────────────────────────────────────────────────────

/** One patch: its centre and local axes. A vertex is centre + a small offset in (e, n, up), so the GPU's 32-bit
 *  floats only ever hold small numbers near the camera and the ground cannot jitter. */
export interface PatchFrame { lon0: number; lat0: number; half: number; c: Vec3; e: Vec3; n: Vec3 }

export function patchFrame(t: TileId): PatchFrame {
  const d = degPerTile(t.level) * D2R;
  const lon0 = -Math.PI + (t.x + 0.5) * d;
  const lat0 = Math.PI / 2 - (t.y + 0.5) * d;
  const cl = Math.cos(lon0), sl = Math.sin(lon0), cp = Math.cos(lat0), sp = Math.sin(lat0);
  return {
    lon0, lat0, half: d / 2,
    c: { x: cp * cl, y: cp * sl, z: sp },
    e: { x: -sl, y: cl, z: 0 },
    n: { x: -sp * cl, y: -sp * sl, z: cp },
  };
}

/** Offset of (dlon, dlat) from the patch centre in (e, n, up), unit radius. The half-angle forms keep full precision
 *  for tiny angles. The vertex shader computes the same thing; the test pins the two against plain trigonometry. */
export function patchOffset(f: PatchFrame, dlon: number, dlat: number): Vec3 {
  const lat = f.lat0 + dlat, sh = Math.sin(dlon / 2), sv = Math.sin(dlat / 2), oneMinusCos = 2 * sh * sh;
  return {
    x: Math.cos(lat) * Math.sin(dlon),
    y: Math.sin(dlat) + Math.cos(lat) * Math.sin(f.lat0) * oneMinusCos,
    z: -2 * sv * sv - Math.cos(lat) * Math.cos(f.lat0) * oneMinusCos,
  };
}

export interface DrawTile { id: TileId; frame: PatchFrame; dist: number; screen: number }

const MAX_H = HEIGHT.MAX_M / MOON_RADIUS_M;

/** The patches to draw for a view: finest where the screen needs it, nothing behind the horizon or off screen. */
export function selectTiles(view: MoonView, opts: {
  splitPx?: number; maxTiles?: number; groundM?: number;
  /** lowest and highest ground of a tile, metres (rangeOf in moonRelief.ts). Without it every tile might hold the Moon's
   *  highest peak, and from a mile up that is ten kilometres of ground beyond the picture's edge. */
  range?: (t: TileId) => readonly [number, number];
  /** finest level the GROUND is cut to when the pictures end before it: beside a lander one piece of a 5 km tile is 166 m
   *  long, and the ground between its corners is metres off the elevation. The picture is then the coarser one's part. */
  groundTo?: number;
  /** a piece of that is cut again while it is longer than this many times its distance from the eye. */
  groundCut?: number;
  /** another body than the Moon: its radius, its highest ground, and how far its pictures go. */
  body?: { radiusM: number; maxM: number; canSplit: (t: TileId) => boolean };
} = {}): DrawTile[] {
  const RM = opts.body?.radiusM ?? MOON_RADIUS_M, maxH = opts.body ? opts.body.maxM / RM : MAX_H, splits = opts.body?.canSplit ?? canSplit;
  // Work on the ground really under the eye, not the mean sphere. The seas lie 2 to 3 km below it, so a camera low over
  // Hadley or Tranquility is INSIDE the mean sphere, and every distance and horizon below came out as nonsense: the
  // sharpest pictures at the Apollo sites loaded and were then never drawn.
  const s = 1 / (1 + (opts.groundM ?? 0) / RM);
  const v: MoonView = { ...view, eye: { x: view.eye.x * s, y: view.eye.y * s, z: view.eye.z * s } };
  const splitPx = opts.splitPx ?? SPLIT_TEXEL_PX;
  const maxTiles = opts.maxTiles ?? 260;
  const trueLen = len(v.eye), eyeLen = Math.max(1.000001, trueLen);   // 2 m at the least
  const horizon = Math.acos(1 / eyeLen);     // a peak beyond it still shows: each tile adds the horizon of its own top
  const eyeDir = { x: v.eye.x / trueLen, y: v.eye.y / trueLen, z: v.eye.z / trueLen };
  // frustum side planes through the eye (inward normals), from the pinhole and the view rectangle
  const pad = 24;
  const plane = (a: Vec3, sa: number, m: number): Vec3 => {
    const n = { x: a.x * sa * v.k + v.f.x * m, y: a.y * sa * v.k + v.f.y * m, z: a.z * sa * v.k + v.f.z * m };
    const l = len(n) || 1;
    return { x: n.x / l, y: n.y / l, z: n.z / l };
  };
  const planes = [plane(v.r, 1, v.cx + pad), plane(v.r, -1, v.w - v.cx + pad), plane(v.u, -1, v.cy + pad), plane(v.u, 1, v.h - v.cy + pad)];
  let out: DrawTile[] = [];
  let split = splitPx, full = false;
  // Beside a craft the walk goes nearest first: if the budget runs out all the same (a phone's is 150), the ground under
  // the craft has been cut and only the far hills stay coarse. The other way round Spirit stood a metre deep in its slope.
  const off = (t: TileId): number => -dot(patchFrame(t).c, eyeDir);
  const walk = (ts: TileId[]): void => { (opts.groundTo ? ts.map((t) => [off(t), t] as const).sort((a, b) => a[0] - b[0]).map((q) => q[1]) : ts).forEach(visit); };
  const visit = (t: TileId): void => {
    const f = patchFrame(t);
    const ang = Math.min(Math.PI, f.half * (1 + Math.cos(Math.max(0, Math.abs(f.lat0) - f.half))));  // bounding cap, a little generous
    const toC = Math.acos(Math.max(-1, Math.min(1, dot(f.c, eyeDir))));
    const [lo, hi] = opts.range ? opts.range(t).map((m) => (1 + m / RM) * s - 1) : [-maxH, maxH];
    const mid = (lo + hi) / 2;
    if (toC - ang > horizon + (hi > 0 ? Math.acos(1 / (1 + hi)) : 0)) return;
    const rel = { x: f.c.x * (1 + mid) - v.eye.x, y: f.c.y * (1 + mid) - v.eye.y, z: f.c.z * (1 + mid) - v.eye.z };
    const br = 2 * Math.sin(Math.min(Math.PI, ang) / 2) + (hi - lo) / 2;
    for (const p of planes) if (dot(rel, p) < -br) return;
    // nearest ground of the patch: straight below the eye when it is inside, else across the arc
    const gap = Math.max(0, toC - ang);
    const alt = eyeLen - 1;
    const dist = Math.max(1e-6, Math.sqrt(alt * alt + 4 * eyeLen * Math.sin(gap / 2) ** 2));
    // ground seen edge-on needs fewer texels: scale the demand by how squarely the eye sees it (never below 0.3)
    const cosView = Math.max(0.3, Math.min(1, (eyeLen * Math.cos(gap) - 1) / dist));
    const texelPx = (((degPerTile(t.level) * D2R) / 256) / dist) * v.k * v.dpr * Math.sqrt(cosView);
    const kids = t.level < ROOT_LEVEL + 1 || (texelPx > split && splits(t))
      || (t.level < (opts.groundTo ?? 0) && degPerTile(t.level) * D2R > dist * (opts.groundCut ?? GROUND_CUT));
    if (kids && out.length >= maxTiles) full = true;
    if (kids && !full) {
      walk([0, 1, 2, 3].map((i) => ({ level: t.level + 1, x: t.x * 2 + (i & 1), y: t.y * 2 + (i >> 1) })));
      return;
    }
    const depth = Math.max(1e-9, dot(rel, v.f));
    const sx = (v.k * dot(rel, v.r)) / depth, sy = (v.k * dot(rel, v.u)) / depth;
    out.push({ id: t, frame: f, dist, screen: Math.hypot(sx, sy) });
  };
  // Over the budget, whatever came last in the walk used to stay at the coarsest level, wherever on screen it was.
  // Ask for a little less sharpness everywhere instead, until the view fits.
  for (let tries = 0; tries < 10; tries++, split *= 1.2) {
    out = [];
    full = false;
    const roots: TileId[] = [];
    for (let y = 0; y < matrixHeight(ROOT_LEVEL); y++) for (let x = 0; x < matrixWidth(ROOT_LEVEL); x++) roots.push({ level: ROOT_LEVEL, x, y });
    walk(roots);
    if (!full) break;
  }
  return out;
}

/** `groundTo`: a tile is cut again while it is longer than this many times its distance from the eye. */
const GROUND_CUT = 0.8;

/** A tile splits while its children are served, or while they still lead to the first served level. */
export function canSplit(t: TileId): boolean {
  if (t.level + 1 < FIRST_TILE_LEVEL) return true;
  if (t.level + 1 <= WHOLE_MOON_LEVEL) return true;
  const b = tileBbox(t);
  return MOON_SOURCES.some((s) => !!s.bbox && t.level + 1 <= s.maxZ && overlaps(s.bbox, b));
}

/** Any close-up strip reaches into this tile. */
export function onStrip(t: TileId): boolean {
  const b = tileBbox(t);
  return MOON_SOURCES.some((s) => !!s.bbox && overlaps(s.bbox, b));
}

// ── arrival ─────────────────────────────────────────────────────────────────

/** Turn an arrival direction (unit, body to camera) toward the Sun until the disc it shows is at least `minLit` lit.
 *  Flying to the Moon used to land over whichever side faced away from where you came from: near new moon that is the
 *  night side, a black disc. */
export function litArrivalDir(dir: Vec3, toSun: Vec3, minLit = 0.72): Vec3 {
  const maxPhase = Math.acos(Math.max(-1, Math.min(1, 2 * minLit - 1)));
  const c = Math.max(-1, Math.min(1, dot(dir, toSun)));
  const ang = Math.acos(c);
  if (ang <= maxPhase) return dir;
  let px = dir.x - toSun.x * c, py = dir.y - toSun.y * c, pz = dir.z - toSun.z * c;
  let pl = Math.hypot(px, py, pz);
  if (pl < 1e-6) {   // exactly behind: any perpendicular will do
    const a = Math.abs(toSun.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 };
    px = toSun.y * a.z - toSun.z * a.y; py = toSun.z * a.x - toSun.x * a.z; pz = toSun.x * a.y - toSun.y * a.x;
    pl = Math.hypot(px, py, pz) || 1;
  }
  const s = Math.sin(maxPhase) / pl, q = Math.cos(maxPhase);
  return { x: toSun.x * q + px * s, y: toSun.y * q + py * s, z: toSun.z * q + pz * s };
}

// ── elevation on the CPU (labels, camera floor) ─────────────────────────────

const same = (m: number): number => m;
/** Bilinear height in metres from the decoded grid; longitude wraps, latitude clamps. */
export function sampleHeightM(grid: Int16Array | null, lonDeg: number, latDeg: number, w: number = HEIGHT.W, h: number = HEIGHT.H, as: (m: number) => number = same): number {
  if (!grid) return 0;
  const fx = (((lonDeg + 180) / 360) * w - 0.5 + w * 4) % w;
  const fy = Math.max(0, Math.min(h - 1, ((90 - latDeg) / 180) * h - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = (x0 + 1) % w, y1 = Math.min(h - 1, y0 + 1), a = fx - x0, b = fy - y0;
  return (as(grid[y0 * w + x0]) * (1 - a) + as(grid[y0 * w + x1]) * a) * (1 - b) + (as(grid[y1 * w + x0]) * (1 - a) + as(grid[y1 * w + x1]) * a) * b;
}
