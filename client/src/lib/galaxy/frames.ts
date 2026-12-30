// galaxy/frames: catalogue coordinates to the space view's frame. Pure.
//
// The space view works in the ecliptic of date; the tilt it is turned by changes by 0.013 degrees a century, so one
// fixed date serves every star and galaxy here and nothing is worked out again as the clock runs.
import { eqToEclDir } from "../celestial/starCatalog";
import { galacticBasisEcl } from "../celestial/textureSphere";
import { PC_M, add, mul, v3, type Vec3 } from "./types";

export const FRAME_MS = Date.UTC(2027, 0, 1);
const D = Math.PI / 180;

/** Right ascension, declination (J2000 degrees) and parsecs to metres from the Sun. */
export function fromRaDec(raDeg: number, decDeg: number, pc: number): Vec3 {
  const c = Math.cos(decDeg * D);
  return mul(eqToEclDir(v3(c * Math.cos(raDeg * D), c * Math.sin(raDeg * D), Math.sin(decDeg * D)), FRAME_MS), pc * PC_M);
}

/** X toward the galactic centre, Y the way the Sun travels round it, Z the north galactic pole. */
export const GAL = galacticBasisEcl(FRAME_MS);

/** Galactic longitude and latitude (degrees) and parsecs to metres from the Sun. */
export function fromGal(lDeg: number, bDeg: number, pc: number): Vec3 {
  const c = Math.cos(bDeg * D);
  return add(add(mul(GAL.X, c * Math.cos(lDeg * D) * pc * PC_M), mul(GAL.Y, c * Math.sin(lDeg * D) * pc * PC_M)), mul(GAL.Z, Math.sin(bDeg * D) * pc * PC_M));
}
