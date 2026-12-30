// probeShapes: which 3D model stands for which craft, its size, and what it keeps turned toward what. The sizes are the
// ones in client/public/models/MODELS.json (probes.test.ts holds the two together); the page does not load that list here.
import type { V3 } from "./probeModels";

export interface ProbeShape {
  model: string;
  /** half its longest side, metres. */
  halfM: number;
  /** the middle of its body from the middle of the file, metres, on its own axes: what the camera turns about. */
  bodyAt: readonly [number, number, number];
  /** what has to fit in the picture, metres: long thin booms may run out of it. */
  frameM: number;
  /** what its working side is kept toward. */
  faces: "earth" | "sun" | "home";
  /** its working side is +z in the file (MAVEN's maker drew it so), not -z. */
  flip?: true;
}
const s = (model: string, halfM: number, bodyAt: [number, number, number], frameM: number, faces: ProbeShape["faces"]): ProbeShape => ({ model, halfM, bodyAt, frameM, faces });
const VOYAGER = s("nasa_voyager", 8.14, [0, -4.09, 3.36], 8.4, "earth"), PIONEER = s("nasa_pioneer", 4.13, [0, 2.66, 0], 5.2, "earth");

export const PROBE_SHAPES: Readonly<Record<string, ProbeShape>> = Object.freeze({
  voyager1: VOYAGER, voyager2: VOYAGER, pioneer10: PIONEER, pioneer11: PIONEER,
  "new-horizons": s("sat_newhorizons", 1.7, [0, 0, 0], 3.4, "earth"),
  cassini: s("nasa_cassini", 9, [-0.01, -4.52, -1.85], 11, "earth"),
  galileo: s("nasa_galileo", 6.85, [-0.01, -4.17, -0.66], 9, "earth"),
  juno: s("nasa_juno", 9.27, [-2.71, 0.01, -0.24], 17, "earth"),
  messenger: s("nasa_messenger", 3.07, [0, -0.06, -1.5], 5.4, "sun"),
  rosetta: s("nasa_rosetta", 16, [0, 0.46, -0.39], 17, "sun"),
  dawn: s("nasa_dawn", 9.85, [0, 0, 0], 13, "sun"),
  parker: s("nasa_parker", 3.4, [0, 0, -1.88], 6.4, "sun"),
  webb: s("nasa_jwst", 11.37, [0, 0.11, -2.67], 20, "sun"),
  soho: s("nasa_soho", 4.75, [0, 0, 1.57], 8.5, "sun"),
  lro: s("nasa_lro", 2.75, [-0.63, -0.25, -1.42], 5.5, "home"),
  mro: s("nasa_mro", 6.8, [0, 0, 0], 12, "home"),
  "mars-express": s("sat_marsexpress", 20, [0, 0, 0], 12.5, "home"),
  tgo: s("sat_tracegasorbiter", 8.72, [0, 0, 0], 14, "home"),
});

const dot = (a: V3, b: V3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: V3, b: V3): V3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const unit = (a: V3): V3 => { const l = Math.hypot(a.x, a.y, a.z) || 1; return { x: a.x / l, y: a.y / l, z: a.z / l }; };

/** Pure: how it is turned: its working side toward `toward`, and its long side as near to `along` as that leaves room. */
export function probeAxes(toward: V3, along: V3): { ax: V3; ay: V3; az: V3 } {
  const t = unit(toward), az = { x: -t.x, y: -t.y, z: -t.z };
  let d = dot(along, az), y = { x: along.x - az.x * d, y: along.y - az.y * d, z: along.z - az.z * d };
  if (Math.hypot(y.x, y.y, y.z) < 0.05 * Math.hypot(along.x, along.y, along.z) || !(Math.hypot(y.x, y.y, y.z) > 0)) {
    const o = Math.abs(az.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 };
    d = dot(o, az); y = { x: o.x - az.x * d, y: o.y - az.y * d, z: o.z - az.z * d };
  }
  const ay = unit(y);
  return { ax: cross(ay, az), ay, az };
}
