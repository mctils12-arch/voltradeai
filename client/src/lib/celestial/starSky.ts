// THE REAL STARS AS SEEN FROM OVER THE EARTH: turns the catalog's fixed
// directions into the globe's own frame at a moment in time. Pure.
//
// The catalog (starCatalog.ts, Yale Bright Star Catalog) gives directions in
// the J2000 sky. The Earth's axis has drifted about 0.4 degrees against it
// since, and the Earth turns under it once a sidereal day: precession, then
// the sidereal angle. Precise to a few hundredths of a degree (nutation and
// the stars' own motion are left out), less than a pixel or two on screen.

import { gmstDeg } from "./ephemeris";

const D2R = Math.PI / 180;
const J2000_MS = Date.UTC(2000, 0, 1, 12);

/**
 * J2000 equatorial -> MapLibre's globe frame (y = north pole, longitude 0 on
 * +z, 90 east on +x), as a 3x3 matrix, column-major.
 */
export function skyToGlobe(dateMs: number): Float64Array {
  // IAU 1976 precession angles, arcseconds; T in Julian centuries
  const T = (dateMs - J2000_MS) / 86_400_000 / 36525, as = D2R / 3600;
  const zeta = (2306.2181 * T + 0.30188 * T * T) * as, z = (2306.2181 * T + 1.09468 * T * T) * as;
  const th = (2004.3109 * T - 0.42665 * T * T) * as;
  const g = gmstDeg(dateMs) * D2R;
  const out = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    let x = i === 0 ? 1 : 0, y = i === 1 ? 1 : 0, w = i === 2 ? 1 : 0;
    const spin = (a: number) => { const c = Math.cos(a), s = Math.sin(a), x0 = x; x = c * x + s * y; y = c * y - s * x0; };
    spin(-zeta);
    { const c = Math.cos(th), s = Math.sin(th), x0 = x; x = c * x - s * w; w = s * x0 + c * w; }
    spin(-z);
    spin(g); // the Earth has turned: longitude = right ascension - sidereal time
    out[i * 3] = y; out[i * 3 + 1] = w; out[i * 3 + 2] = x;
  }
  return out;
}

/** A star's direction in the globe frame. */
export function starOnGlobe(m: ArrayLike<number>, d: ArrayLike<number>): [number, number, number] {
  return [
    m[0] * d[0] + m[3] * d[1] + m[6] * d[2],
    m[1] * d[0] + m[4] * d[1] + m[7] * d[2],
    m[2] * d[0] + m[5] * d[1] + m[8] * d[2]];
}
