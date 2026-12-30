// shootPath: the one flight between two places in space, whatever is between them: a moon two radii away, Neptune, a star
// (4e16 m), another galaxy (2e22 m). Pull out, cross, go in, on one curve: van Wijk and Nuij's "smooth and efficient
// zooming and panning" (2003), on which the picture never slides faster than the eye can follow. Pure; spaceFrame.ts flies
// it, and so may anything else that has a target.
//
// WHAT WAS WRONG: the point looked at went from A to B in a straight eased line while the height eased by its logarithm. From
// 10,000 km over Earth to Neptune (4.5e12 m) that crosses half the solar system while still zoomed in: the screen is empty,
// then the planet is suddenly there.
//
// NUMBERS. Everything is a double, and the place is counted from the end that is nearer along the curve, never on from the
// start: at a star, start + (almost all of the way) is good to only a few metres, and a galaxy to thousands of kilometres,
// which would be a jump on arrival.

export interface Vec3 { x: number; y: number; z: number }

/** How the curve trades travel for zoom; 1.42 is what people liked best in van Wijk's test. */
const RHO = 1.42;
const RHO2 = RHO * RHO;

export interface ShootPath {
  /** the whole way in the curve's own measure: about 7 to the Moon, 17 to Neptune, 50 to a star. */
  readonly length: number;
  readonly durMs: number;
  /** At eased time 0..1: how high over the place looked at, how much of the way is behind (0..1), and how much is left. */
  at(e: number): { height: number; gone: number; left: number };
}

/** `gapM` between the two places, `fromM` and `toM` the height over each. */
export function shootPath(gapM: number, fromM: number, toM: number, swingDeg = 0): ShootPath {
  const w0 = Math.max(1e-6, fromM), w1 = Math.max(1e-6, toM), L = Math.max(0, gapM);
  // hardly any way to go: only a zoom
  const flat = L < 1e-3 * Math.min(w0, w1);
  const k = Math.log(w1 / w0);
  let r0 = 0, r1 = 0, S = Math.abs(k) / RHO;
  if (!flat) {
    // (asinh and sinh ratios, because the book's own forms cancel to nothing at 1e10 times the height)
    r0 = -Math.asinh((w1 * w1 - w0 * w0 + RHO2 * RHO2 * L * L) / (2 * w0 * RHO2 * L));
    r1 = -Math.asinh((w1 * w1 - w0 * w0 - RHO2 * RHO2 * L * L) / (2 * w1 * RHO2 * L));
    S = (r1 - r0) / RHO;
  }
  const share = (w: number, s: number, r: number): number => (S > 0 ? Math.min(1, Math.max(0, ((w / RHO2) * ratio(RHO * s, RHO * s + r)) / L)) : 1);
  return {
    length: S,
    durMs: shootMs(S, swingDeg),
    at(e) {
      const t = Math.min(1, Math.max(0, e)), s = t * S;
      if (t <= 0) return { height: w0, gone: 0, left: 1 };
      if (t >= 1) return { height: w1, gone: 1, left: 0 };
      if (flat) return { height: w0 * Math.exp(k * t), gone: t, left: 1 - t };
      // from whichever end is nearer along the curve
      if (t < 0.5) {
        const gone = share(w0, s, r0);
        return { height: w0 * coshRatio(r0, RHO * s + r0), gone, left: 1 - gone };
      }
      const back = S - s, left = share(w1, back, -r1);
      return { height: w1 * coshRatio(-r1, RHO * back - r1), gone: 1 - left, left };
    },
  };
}
/** sinh(a) / cosh(b) and cosh(a) / cosh(b) without overflow: the arguments reach 60 on the way to a galaxy. */
const ratio = (a: number, b: number): number => {
  const m = Math.max(Math.abs(a), Math.abs(b));
  return (Math.exp(a - m) - Math.exp(-a - m)) / (Math.exp(b - m) + Math.exp(-b - m));
};
const coshRatio = (a: number, b: number): number => {
  const m = Math.max(Math.abs(a), Math.abs(b));
  return (Math.exp(a - m) + Math.exp(-a - m)) / (Math.exp(b - m) + Math.exp(-b - m));
};

/** 1.6 s for a hop between moons, 3 s to the Moon, 5 to Neptune, never over 7. */
export const shootMs = (length: number, swingDeg = 0): number => Math.round(Math.min(7000, Math.max(1300, 1100 + 200 * length + 4 * swingDeg)));

/** The eased clock: a soft start and a longer, softer landing. */
export function shootEase(raw: number): number {
  const t = Math.min(1, Math.max(0, raw));
  return t * t * t * (t * (6 * t - 15) + 10);
}

/** The point looked at, counted from the nearer end: `from` + v or `to` + v. */
export function shootPoint(from: Vec3, to: Vec3, p: { gone: number; left: number }): { end: "from" | "to"; v: Vec3 } {
  const d = { x: to.x - from.x, y: to.y - from.y, z: to.z - from.z };
  return p.gone < 0.5 ? { end: "from", v: { x: d.x * p.gone, y: d.y * p.gone, z: d.z * p.gone } } : { end: "to", v: { x: -d.x * p.left, y: -d.y * p.left, z: -d.z * p.left } };
}
