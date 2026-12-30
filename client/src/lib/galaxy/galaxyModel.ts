// galaxy/galaxyModel: where things are in the Milky Way. Pure numbers; milkyWay.ts draws them.
//
// MEASURED: the Sun is 26,670 light years (8.178 kpc) from the centre (GRAVITY 2019) and 68 light years above the
// middle of the disc (Bennett & Bovy 2019). The arms follow the curves fitted to about 200 young star-forming regions
// with radio parallaxes (Reid et al. 2019, ApJ 885, 131, table 2): that covers the near side, roughly a third of each
// arm. The bar is 28 to 30 degrees off the line to the Sun and about 5 kpc long each way (Wegg et al. 2015; Bland-
// Hawthorn & Gerhard 2016). The dark clouds within 3,000 light years stand where starlight behind them says they are
// (Zucker et al. 2019, 2020).
// MODELLED: the far side of the arms (the same curves wound on), every single wisp of gas, and the stars that make up
// the glow. The cards say so.
//
// THE FRAME here: kiloparsecs from the galactic centre, X from the Sun toward the centre and on, Y the way the Sun
// travels, Z toward the north galactic pole. Azimuth b is 0 at the Sun and grows the way the galaxy turns.
import { GAL } from "./frames";
import { PC_M, add, dot, mul, v3, type Vec3 } from "./types";

export const R_SUN_KPC = 8.178;
export const Z_SUN_KPC = 0.0208;
export const KPC_M = PC_M * 1000;
export const BAR_ANGLE_DEG = 28;
export const DISC_KPC = 16;
export const SUN_KPC: Vec3 = v3(-R_SUN_KPC, 0, Z_SUN_KPC);

/** metres from the Sun (the space view's frame) to kiloparsecs from the galactic centre, and back. */
export const toGalaxy = (m: Vec3): Vec3 => add(SUN_KPC, v3(dot(m, GAL.X) / KPC_M, dot(m, GAL.Y) / KPC_M, dot(m, GAL.Z) / KPC_M));
export const fromGalaxy = (k: Vec3): Vec3 => { const d = add(k, mul(SUN_KPC, -1)); return mul(add(add(mul(GAL.X, d.x), mul(GAL.Y, d.y)), mul(GAL.Z, d.z)), KPC_M); };
/** a direction into the galaxy's axes. */
export const dirToGalaxy = (d: Vec3): Vec3 => v3(dot(d, GAL.X), dot(d, GAL.Y), dot(d, GAL.Z));
/** the middle of the galaxy, metres from the Sun. */
export const CENTRE_M: Vec3 = fromGalaxy(v3(0, 0, 0));

export interface Arm {
  id: string; name: string;
  /** azimuth in degrees and radius in kpc along the arm, from its outer end in. */
  nodes: readonly (readonly [number, number])[];
  /** how wide its young stars lie to each side, kpc, and how bright it is beside the others. */
  width: number; light: number;
  /** the azimuths Reid's fit was measured over. */
  measured: readonly [number, number];
}
const T = Math.PI / 180;
/** a log spiral on from (b, r) by `db` degrees at pitch `psi`: out for negative db. */
const on = (b: number, r: number, db: number, psi: number): [number, number] => [b + db, r * Math.exp(-db * T * Math.tan(psi * T))];
const arm = (kb: number, kr: number, lo: number, hi: number, pOut: number, pIn: number, wideOut: number, psiOut: number, wideIn: number, psiIn: number): [number, number][] => {
  const a = on(kb, kr, lo - kb, pOut), c = on(kb, kr, hi - kb, pIn);
  return [on(a[0], a[1], -wideOut, psiOut), a, [kb, kr], c, on(c[0], c[1], wideIn, psiIn)];
};
export const ARMS: readonly Arm[] = [
  { id: "scutum", name: "Scutum-Centaurus Arm", nodes: arm(23, 4.91, 0, 104, 14.1, 12.1, 372, 9.8, 12, 9), width: 0.3, light: 1.15, measured: [0, 104] },
  { id: "sagittarius", name: "Sagittarius-Carina Arm", nodes: arm(24, 6.04, 2, 97, 17.1, 1.0, 285, 10, 150, 12), width: 0.29, light: 0.85, measured: [2, 97] },
  { id: "perseus", name: "Perseus Arm", nodes: arm(40, 8.87, -23, 115, 10.3, 8.7, 150, 10, 215, 11), width: 0.36, light: 1.1, measured: [-23, 115] },
  // the Norma arm goes once round and comes back as the Outer arm
  { id: "norma", name: "Norma and Outer Arm", nodes: [on(-376, 13.34, -45, 11), [-376, 13.34], [-342, 12.24], [-289, 10.5], on(18, 4.46, -13, -1), [18, 4.46], on(18, 4.46, 36, 19.5), on(54, 3.57, 20, 10)], width: 0.34, light: 0.9, measured: [5, 54] },
  { id: "local", name: "Orion Arm (ours)", nodes: [on(-8, 9.26, -22, 14), on(9, 8.26, -17, 11.4), [9, 8.26], on(9, 8.26, 25, 11.4), on(34, 7.56, 26, 13)], width: 0.27, light: 0.6, measured: [-8, 34] },
];
export const ARM_NODES = 8;

/** A place on an arm, for its name. */
export function armPoint(a: Arm, bDeg: number): Vec3 {
  const n = a.nodes;
  let i = 0;
  while (i < n.length - 2 && bDeg > n[i + 1][0]) i++;
  const t = (bDeg - n[i][0]) / (n[i + 1][0] - n[i][0]), r = Math.exp(Math.log(n[i][1]) + (Math.log(n[i + 1][1]) - Math.log(n[i][1])) * t);
  return v3(-r * Math.cos(bDeg * T), r * Math.sin(bDeg * T), 0);
}

/** Dark clouds near the Sun: galactic longitude and latitude, distance in parsecs, radius along the sky and depth in
 *  parsecs, how thick. Places and distances: Zucker et al. 2019 (ApJ 879, 125) and 2020 (A&A 633, A51); the Rift's
 *  sheets are drawn from the same survey's Aquila, Serpens and Cygnus sightlines. */
export const DARK_CLOUDS: readonly { name: string; l: number; b: number; pc: number; r: number; k: number }[] = [
  { name: "Taurus", l: 171, b: -15, pc: 141, r: 26, k: 1 }, { name: "Rho Ophiuchi", l: 353.5, b: 17, pc: 139, r: 15, k: 1.1 },
  { name: "Lupus", l: 338.5, b: 14, pc: 160, r: 22, k: 0.7 }, { name: "Chamaeleon", l: 299, b: -15, pc: 190, r: 18, k: 0.7 },
  { name: "Pipe", l: 0.5, b: 5, pc: 160, r: 14, k: 1.1 }, { name: "Coalsack", l: 302, b: 0, pc: 188, r: 15, k: 1.4 },
  { name: "Perseus", l: 159.5, b: -20, pc: 294, r: 24, k: 0.9 }, { name: "Orion A", l: 211, b: -19.3, pc: 432, r: 42, k: 1 },
  { name: "Orion B", l: 205.5, b: -14.5, pc: 423, r: 38, k: 1 }, { name: "California", l: 162, b: -9, pc: 470, r: 42, k: 0.8 },
  { name: "Cepheus", l: 108, b: 15, pc: 350, r: 48, k: 0.8 }, { name: "Serpens", l: 30, b: 3.5, pc: 440, r: 48, k: 1.4 },
  { name: "Aquila Rift", l: 24, b: 6, pc: 255, r: 36, k: 1.3 }, { name: "Aquila South", l: 38, b: -6, pc: 135, r: 18, k: 0.7 },
  { name: "Rift, middle", l: 42, b: 1.5, pc: 480, r: 52, k: 1.1 }, { name: "Rift, Vulpecula", l: 56, b: 1, pc: 560, r: 55, k: 1 },
  { name: "Cygnus Rift", l: 74, b: 2.5, pc: 760, r: 80, k: 1.3 }, { name: "North America", l: 84.5, b: -0.5, pc: 795, r: 42, k: 1.2 },
  { name: "Vela", l: 266, b: 1, pc: 900, r: 75, k: 0.9 }, { name: "Monoceros", l: 214, b: -12.5, pc: 780, r: 50, k: 0.8 },
  { name: "Lagoon", l: 8, b: -1, pc: 1220, r: 65, k: 1 }, { name: "Corona Australis", l: 0, b: -19, pc: 151, r: 10, k: 0.9 },
];

/** Clouds of glowing hydrogen bright enough to colour the band, where they stand in the sky (galactic degrees; size about as
 *  photographs show it). Positions: Messier and Sharpless catalogues. */
export const NEBULAE: readonly { name: string; l: number; b: number; deg: number; k: number }[] = [
  { name: "Lagoon", l: 6, b: -1.2, deg: 0.9, k: 2.2 }, { name: "Eagle and Omega", l: 16, b: 0, deg: 1, k: 1.8 },
  { name: "Cygnus X", l: 79, b: 1.2, deg: 3.6, k: 0.8 }, { name: "North America", l: 85, b: -1, deg: 1.7, k: 1.5 },
  { name: "Elephant's Trunk", l: 99.3, b: 3.7, deg: 1.8, k: 0.7 }, { name: "Heart and Soul", l: 136, b: 1, deg: 1.9, k: 1 },
  { name: "California", l: 160.5, b: -12.5, deg: 1.2, k: 0.8 }, { name: "Rosette", l: 206.3, b: -2, deg: 1, k: 1.5 },
  { name: "Orion", l: 209, b: -19.4, deg: 0.9, k: 2.2 }, { name: "Orion's Belt", l: 206.5, b: -16.5, deg: 1.3, k: 0.9 },
  { name: "Gum", l: 262, b: -3, deg: 8, k: 0.22 }, { name: "Carina", l: 287.6, b: -0.7, deg: 1.5, k: 2.8 },
  { name: "Lambda Centauri", l: 294.8, b: -1.7, deg: 1, k: 1 }, { name: "Cat's Paw and Lobster", l: 352, b: 0.8, deg: 1.2, k: 1.4 },
];

/** The dust round the Sun, one byte a cell, by direction and the logarithm of distance: longitude, latitude, depth. The
 *  shader's own noise tears each lump up; round the Sun itself lies the empty Local Bubble. */
export const NEAR = { nl: 180, nb: 48, nd: 28, bMax: 34, d0: 60, d1: 2_000 } as const;
export function nearDust(): Uint8Array {
  const { nl, nb, nd, bMax, d0, d1 } = NEAR, out = new Uint8Array(nl * nb * nd), span = Math.log(d1 / d0);
  for (const c of DARK_CLOUDS) {
    const a = Math.max(1.8, (c.r / c.pc) / T), deep = Math.max(0.16, (c.r * 1.6) / c.pc), al = a * 1.5, ab = a * 0.8, L = Math.log(c.pc / d0);
    for (let k = 0; k < nd; k++) {
      const z = (((k + 0.5) / nd) * span - L) / deep;
      if (Math.abs(z) > 2.5) continue;
      for (let j = 0; j < nb; j++) {
        const b = ((j + 0.5) / nb * 2 - 1) * bMax, y = (b - c.b) / ab;
        if (Math.abs(y) > 2.5) continue;
        for (let i = 0; i < nl; i++) {
          const x = (((i + 0.5) * 360) / nl - c.l + 540) % 360 - 180, u = (x * Math.cos(b * T)) / al;
          if (Math.abs(u) > 2.5) continue;
          const o = (k * nb + j) * nl + i;
          out[o] = Math.min(255, out[o] + c.k * 150 * Math.exp(-(u * u + y * y + z * z)));
        }
      }
    }
  }
  return out;
}
