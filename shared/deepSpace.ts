// deepSpace: the craft far from Earth that the space view shows, and the maths both sides share (owner, 2026-12-29:
// "can we see other sat far out in space?"). Positions are NASA/JPL's own (the Horizons system): the server asks for
// each craft now and then and keeps a copy (server/deepSpace.ts), the page works out where it is between two of them.
//
// WHO IS IN: craft beyond the satellite catalogue that JPL has positions for today (its Time Spans page, read
// 2026-12-29). Not in, because JPL's positions have ended: MAVEN (given up by NASA in June 2026), Mars Odyssey (mission
// ended Dec 7, 2026), CAPSTONE, STEREO-B, Akatsuki. Chinese probes are not in JPL's list. A craft whose positions run
// out leaves the view by itself: nothing is carried on by guesswork.
//
// Pure: no I/O, no clock.

/** What a craft's positions are measured from. It is also what it rides along with in the squeezed layout. */
export type CraftHome = "sun" | "mercury" | "earth" | "moon" | "mars" | "jupiter";

/** NASA's number for the middle of each. */
export const HORIZONS_CENTER: Record<CraftHome, string> = {
  sun: "500@10", mercury: "500@199", earth: "500@399", moon: "500@301", mars: "500@499", jupiter: "500@599",
};

/** How long a stretch to ask for and how close together: enough for the path drawn, and for the view to run for days on
 *  an old copy. `everyH`: how old a copy may get. */
export interface CraftPlan { backD: number; aheadD: number; stepMin: number; everyH: number }
const LOW: CraftPlan = { backD: 0.1, aheadD: 2, stepMin: 5, everyH: 20 };           // round its body in about two hours
const WIDE: CraftPlan = { backD: 2, aheadD: 6, stepMin: 10, everyH: 48 };           // in hours to days
const HALO: CraftPlan = { backD: 90, aheadD: 90, stepMin: 6 * 60, everyH: 72 };     // the still points beside Earth: half a year
const CRUISE: CraftPlan = { backD: 365, aheadD: 365, stepMin: 2 * 1440, everyH: 7 * 24 };
const DIVE: CraftPlan = { backD: 60, aheadD: 60, stepMin: 180, everyH: 7 * 24 };    // Parker: 88 days round the Sun
const OUT: CraftPlan = { backD: 6 * 365, aheadD: 365, stepMin: 20 * 1440, everyH: 30 * 24 };

export interface CraftOrbit { id: string; naif: string; home: CraftHome; plan: CraftPlan }
const c = (id: string, naif: string | number, home: CraftHome, plan: CraftPlan): CraftOrbit => ({ id, naif: String(naif), home, plan });

export const CRAFT_ORBITS: readonly CraftOrbit[] = Object.freeze([
  c("webb", -170, "earth", HALO), c("euclid", -680, "earth", HALO), c("roman", -211, "earth", HALO),
  c("soho", -21, "earth", HALO), c("ace", -92, "earth", HALO), c("wind", -8, "earth", HALO), c("dscovr", -78, "earth", HALO),
  c("solar1", -231, "earth", HALO), c("imap", -43, "earth", HALO), c("carruthers", -171, "earth", HALO),
  c("lro", -85, "moon", LOW), c("danuri", -155, "moon", LOW), c("chandrayaan2", -152, "moon", LOW),
  c("artemis-p1", -192, "moon", WIDE), c("artemis-p2", -193, "moon", WIDE),
  c("mro", -74, "mars", LOW), c("tgo", -143, "mars", LOW), c("mars-express", -41, "mars", WIDE), c("hope", -62, "mars", WIDE),
  c("bepicolombo", -121, "mercury", LOW),
  c("juno", -61, "jupiter", { backD: 20, aheadD: 25, stepMin: 10, everyH: 7 * 24 }),
  c("parker", -96, "sun", DIVE), c("solar-orbiter", -144, "sun", { ...CRUISE, backD: 120, aheadD: 120, stepMin: 1440 }),
  c("stereo-a", -234, "sun", CRUISE),
  c("clipper", -159, "sun", CRUISE), c("juice", -28, "sun", CRUISE), c("psyche", -255, "sun", CRUISE), c("lucy", -49, "sun", CRUISE),
  c("hera", -91, "sun", CRUISE), c("hayabusa2", -37, "sun", CRUISE), c("osiris-apex", -64, "sun", CRUISE), c("mmx", -239, "sun", CRUISE),
  c("escapade-blue", -9, "sun", CRUISE), c("escapade-gold", -10, "sun", CRUISE),
  c("new-horizons", -98, "sun", OUT), c("voyager1", -31, "sun", OUT), c("voyager2", -32, "sun", OUT),
  c("pioneer10", -23, "sun", OUT), c("pioneer11", -24, "sun", OUT),
  c("gaia", -139479, "sun", CRUISE), c("kepler", -227, "sun", CRUISE), c("spitzer", -79, "sun", CRUISE), c("herschel", -486, "sun", CRUISE),
  c("planck", -489, "sun", CRUISE), c("ulysses", -55, "sun", CRUISE), c("dawn", -203, "sun", CRUISE), c("roadster", -143205, "sun", CRUISE),
]);

/** One craft's kept positions: rows of [seconds after t0, x, y, z km, vx, vy, vz km/s], J2000 ecliptic, from its home. */
export interface CraftTrack { t0: number; rows: number[][]; gotAt: number }

/** What the server hands the page. */
export interface DeepSpaceAnswer {
  source: string;
  craft: Record<string, CraftTrack>;
  /** craft in the list we have nothing for yet, or nothing for now, with the reason in a few words. */
  missing: Record<string, string>;
}

/** The place and speed between two rows, from both rows' places and speeds (a cubic): out[o..o+2] in the rows' unit. */
export function between(a: readonly number[], b: readonly number[], s: number, out: { [i: number]: number }, o = 0): void {
  const h = b[0] - a[0], u = h > 0 ? (s - a[0]) / h : 0, u2 = u * u, u3 = u2 * u;
  const pa = 2 * u3 - 3 * u2 + 1, pb = 3 * u2 - 2 * u3, va = (u3 - 2 * u2 + u) * h, vb = (u3 - u2) * h;
  for (let k = 0; k < 3; k++) out[o + k] = pa * a[1 + k] + pb * b[1 + k] + va * a[4 + k] + vb * b[4 + k];
}

/** The row at or before `s` (rows are in order of time), kept inside the list. */
export function rowAt(rows: readonly (readonly number[])[], s: number): number {
  let lo = 0, hi = rows.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (rows[m][0] <= s) lo = m; else hi = m; }
  return lo;
}

/** How far a thinned track may leave JPL's own rows, km: a hundred thousandth of the distance, never finer than 1 km. */
export const trackTolKm = (r: number): number => Math.max(1, r * 1e-5);

/** Leave out every row the cubic gives back by itself. A quiet stretch of two years becomes a handful of rows. */
export function thinTrack(rows: readonly number[][]): number[][] {
  if (rows.length < 3) return rows.map((r) => r.slice());
  const out = [rows[0]], p = [0, 0, 0];
  const holds = (i: number, j: number): boolean => {
    for (let k = i + 1; k < j; k++) {
      const r = rows[k];
      between(rows[i], rows[j], r[0], p);
      if (Math.hypot(p[0] - r[1], p[1] - r[2], p[2] - r[3]) > trackTolKm(Math.hypot(r[1], r[2], r[3]))) return false;
    }
    return true;
  };
  for (let i = 0; i < rows.length - 1;) {
    let ok = i + 1, step = 1;
    while (ok + step < rows.length && holds(i, ok + step)) { ok += step; step *= 2; }      // stride out, then close in
    for (; step >= 1; step = step >> 1) if (ok + step < rows.length && holds(i, ok + step)) ok += step;
    out.push(rows[ok]);
    i = ok;
  }
  return out;
}

export const trackFrom = (t: CraftTrack): number => t.t0 + t.rows[0][0] * 1000;
export const trackTo = (t: CraftTrack): number => t.t0 + t.rows[t.rows.length - 1][0] * 1000;
