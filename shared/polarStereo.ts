// Polar stereographic (WGS84) — the two projections NASA GIBS serves its
// polar imagery in, shared by the server bake (server/polarImagery.ts: what
// box to ask for) and the globe's pole caps (client/src/lib/poleCapLayer.ts:
// where each cap vertex falls on that image). One formula, two consumers, so
// the texture can never drift off the ground it shows.
//
//   north: EPSG:3413 — NSIDC Sea Ice Polar Stereographic North,
//          latitude of true scale 70°N, central meridian 45°W
//   south: EPSG:3031 — Antarctic Polar Stereographic,
//          latitude of true scale 71°S, central meridian 0°
//
// Snyder, "Map Projections — A Working Manual" (USGS PP 1395), eqs 15-9,
// 14-15, 21-33/21-34 (ellipsoidal polar stereographic with a standard
// parallel). Pure and dependency-free.

export type Pole = "north" | "south";

export interface PolarCrs {
  pole: Pole;
  epsg: "EPSG:3413" | "EPSG:3031";
  /** latitude of true scale, degrees (signed) */
  latTs: number;
  /** central meridian, degrees */
  lon0: number;
}

export const POLAR_CRS: Record<Pole, PolarCrs> = {
  north: { pole: "north", epsg: "EPSG:3413", latTs: 70, lon0: -45 },
  south: { pole: "south", epsg: "EPSG:3031", latTs: -71, lon0: 0 },
};

const A = 6378137.0;
const F = 1 / 298.257223563;
const E = Math.sqrt(2 * F - F * F);
const RAD = Math.PI / 180;

function tFn(phi: number): number {
  const s = Math.sin(phi);
  return Math.tan(Math.PI / 4 - phi / 2) / Math.pow((1 - E * s) / (1 + E * s), E / 2);
}

/** projected (x, y) in metres for a lon/lat (degrees) in that pole's CRS */
export function polarForward(pole: Pole, lonDeg: number, latDeg: number): [number, number] {
  const crs = POLAR_CRS[pole];
  // the south aspect is the north formula on the mirrored sphere (Snyder p.161)
  const sgn = pole === "north" ? 1 : -1;
  const phi = sgn * latDeg * RAD;
  const phiC = sgn * crs.latTs * RAD;
  const lam = sgn * (lonDeg - crs.lon0) * RAD;
  const mc = Math.cos(phiC) / Math.sqrt(1 - E * E * Math.sin(phiC) ** 2);
  const rho = (A * mc * tFn(phi)) / tFn(phiC);
  const x = rho * Math.sin(lam);
  const y = -rho * Math.cos(lam);
  return [sgn * x, sgn * y];
}

/** distance from the pole (metres, projected) of a latitude circle */
export function polarRadiusM(pole: Pole, latDeg: number): number {
  const [x, y] = polarForward(pole, 0, latDeg);
  return Math.hypot(x, y);
}

/**
 * Texture coordinate of a lon/lat on a square image covering
 * [-halfM, halfM]² in that pole's CRS (WMS image: row 0 = maxy).
 */
export function polarUv(pole: Pole, lonDeg: number, latDeg: number, halfM: number): [number, number] {
  const [x, y] = polarForward(pole, lonDeg, latDeg);
  return [0.5 + x / (2 * halfM), 0.5 - y / (2 * halfM)];
}

/** the baked cap images cover latitudes poleward of this */
export const POLAR_IMAGE_MIN_LAT = 84.0;
/** half-width of the baked square, metres: just past the 84° circle on both poles */
export const POLAR_IMAGE_HALF_M = 660_000;
/** baked image size, px (≈645 m/px — VIIRS true colour is 250 m native) */
export const POLAR_IMAGE_PX = 2048;
