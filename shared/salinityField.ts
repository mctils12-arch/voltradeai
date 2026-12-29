/**
 * The ocean-salinity field as the server sends it and the map reads it: one file, a small JSON header and two grids.
 *
 *   u32 length of the header (little endian) | header (JSON, UTF-8, padded to an even length)
 *   SAL_NX x SAL_NY u16: salinity x 50 (0.02 steps), 0 = no value; each row holds differences from the cell to its west
 *   SAT_NX x SAT_NY u8: how much of the value is the satellite's, 0-100 %
 *
 * Row 0 is the northernmost, column 0 starts at 180 W; a cell is SAL_STEP degrees and its value is its centre's.
 * Salinity is grams of salt in a kilogram of sea water (the practical scale, "PSU", reads the same to 2 digits).
 */
export const SAL_STEP = 0.25, SAL_NX = 1440, SAL_NY = 720, SAT_NX = 360, SAT_NY = 180;
const SCALE = 50;

export interface SalinityHeader {
  /** NASA SMAP: the date of the 8-day average used, or null when the satellite had none */
  satelliteDate: string | null;
  /** NOAA CFSv2: the run and the hour its field is for (ISO) */
  modelRun: string;
  modelValid: string;
  /** depth of the model's top level, metres */
  modelDepthM: number;
  bakedAt: string;
}
export interface SalinityField { header: SalinityHeader; values: Float32Array; satPct: Uint8Array }

export function packSalinity(f: SalinityField): Uint8Array {
  if (f.values.length !== SAL_NX * SAL_NY || f.satPct.length !== SAT_NX * SAT_NY) throw new Error("salinity: wrong grid size");
  let json = JSON.stringify(f.header);
  let head = new TextEncoder().encode(json);
  if (head.length % 2) head = new TextEncoder().encode((json += " "));
  const out = new Uint8Array(4 + head.length + SAL_NX * SAL_NY * 2 + f.satPct.length), dv = new DataView(out.buffer);
  dv.setUint32(0, head.length, true);
  out.set(head, 4);
  let p = 4 + head.length;
  for (let y = 0; y < SAL_NY; y++) {
    let west = 0;
    for (let x = 0; x < SAL_NX; x++, p += 2) {
      const v = f.values[y * SAL_NX + x], q = Number.isNaN(v) ? 0 : Math.max(1, Math.min(65535, Math.round(v * SCALE)));
      dv.setUint16(p, (q - west) & 0xffff, true);
      west = q;
    }
  }
  out.set(f.satPct, p);
  return out;
}

export function unpackSalinity(b: ArrayBuffer): SalinityField {
  const dv = new DataView(b), n = b.byteLength >= 4 ? dv.getUint32(0, true) : 0;
  if (b.byteLength !== 4 + n + SAL_NX * SAL_NY * 2 + SAT_NX * SAT_NY) throw new Error("salinity: not the file expected");
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as SalinityHeader;
  const values = new Float32Array(SAL_NX * SAL_NY);
  let p = 4 + n;
  for (let y = 0; y < SAL_NY; y++) {
    let q = 0;
    for (let x = 0; x < SAL_NX; x++, p += 2) { q = (q + dv.getUint16(p, true)) & 0xffff; values[y * SAL_NX + x] = q ? q / SCALE : NaN; }
  }
  return { header, values, satPct: new Uint8Array(b.slice(p)) };
}
