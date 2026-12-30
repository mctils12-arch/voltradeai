// galaxy/starList: the real stars with their real distances (scripts/space/build_stars.mjs writes the file). Pure.
import { kelvinToRGB } from "../celestial/starCatalog";
import { fromRaDec } from "./frames";
import { PC_M, type Vec3 } from "./types";

export interface StarList {
  count: number;
  /** parsecs from the Sun in the space view's frame, three a star; then absolute magnitude and linear colour, four. */
  at: Float32Array; look: Float32Array;
  mag: Float32Array; bv: Float32Array;
  /** 1 = a rough distance, 2 = its distance isn't known, only that it is far. */
  flags: Uint8Array;
}
/** Ballesteros 2012: a black body's temperature from its B-V colour. */
export const kelvinFromBv = (bv: number): number => 4600 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62));
/** screen colour to linear light, a little deeper than a black body's so the eye can tell them apart. */
export function starColor(bv: number): [number, number, number] {
  const c = kelvinToRGB(kelvinFromBv(Math.max(-0.35, Math.min(2.2, bv)))).map((v) => Math.pow(v / 255, 2.2 * 1.35)), m = Math.max(...c);
  return [c[0] / m, c[1] / m, c[2] / m];
}

export function decodeStars(buf: ArrayBuffer): StarList {
  const v = new DataView(buf), D = 180 / Math.PI;
  for (let i = 0; i < 8; i++) if (v.getUint8(i) !== "VTSTAR02".charCodeAt(i)) throw new Error("not a star list");
  const n = v.getUint32(8, true), step = v.getUint32(12, true);
  if (step !== 10 || buf.byteLength < 16 + n * step) throw new Error("star list cut short");
  const s: StarList = { count: n, at: new Float32Array(n * 3), look: new Float32Array(n * 4), mag: new Float32Array(n), bv: new Float32Array(n), flags: new Uint8Array(n) };
  const colors = new Map<number, [number, number, number]>();
  for (let i = 0; i < n; i++) {
    const o = 16 + i * step;
    let x = v.getInt16(o, true) / 32767, y = v.getInt16(o + 2, true) / 32767;
    const z = 1 - Math.abs(x) - Math.abs(y);
    if (z < 0) [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
    const l = Math.hypot(x, y, z), pc = 10 ** ((v.getUint16(o + 4, true) / 65535) * 5) - 1, m = v.getInt16(o + 6, true) / 100, b = v.getUint8(o + 8);
    const p = fromRaDec(Math.atan2(y, x) * D, Math.asin(z / l) * D, pc);
    s.at[i * 3] = p.x / PC_M; s.at[i * 3 + 1] = p.y / PC_M; s.at[i * 3 + 2] = p.z / PC_M;
    let c = colors.get(b);
    if (!c) colors.set(b, (c = starColor(b / 100 - 0.5)));
    s.look.set([m - 5 * Math.log10(pc / 10), c[0], c[1], c[2]], i * 4);
    s.mag[i] = m; s.bv[i] = b / 100 - 0.5; s.flags[i] = v.getUint8(o + 9);
  }
  return s;
}
export const starAt = (s: StarList, i: number): Vec3 => ({ x: s.at[i * 3] * PC_M, y: s.at[i * 3 + 1] * PC_M, z: s.at[i * 3 + 2] * PC_M });
/** the names file: [index, Hipparcos number, name, Bayer letter and constellation] */
export interface StarNames { source: string; url: string; license: string; built: string; names: [number, number, string, string][] }
