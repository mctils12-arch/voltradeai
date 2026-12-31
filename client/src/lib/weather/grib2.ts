// grib2 — the small part of GRIB edition 2 that NOAA's GFS files use.
//
// Decodes ONE message holding ONE global regular lat/lon field:
//   grid template 3.0 (regular lat/lon), data templates 5.0 (simple packing),
//   5.2 (complex packing) and 5.3 (complex packing + spatial differencing).
// Every gfs.*.pgrb2.0p25 surface field ships as 5.3 (read 2026-12-27).
// Anything else throws: a field we cannot read is never guessed at.
//
// Pure (no DOM, no fetch). Checked value by value against ECMWF's eccodes on
// real GFS wind and temperature messages; the committed test packs its own
// small messages, so it needs no network and no large fixture.

export interface GribField {
  /** columns (west to east) and rows */
  ni: number;
  nj: number;
  /** degrees of the first grid point, and the step (positive numbers) */
  lat0: number;
  lon0: number;
  dLat: number;
  dLon: number;
  /** true when row 0 is the NORTHERNMOST row (GFS) */
  northFirst: boolean;
  /** reference time, ms UTC */
  refTimeMs: number;
  discipline: number;
  category: number;
  parameter: number;
  values: Float32Array;
}

/** MSB-first bit reader over a byte range. */
class Bits {
  private pos: number;
  constructor(private readonly b: Uint8Array, byteOffset: number) { this.pos = byteOffset * 8; }
  read(n: number): number {
    let v = 0;
    let left = n;
    while (left > 0) {
      const byte = this.b[this.pos >> 3];
      if (byte === undefined) throw new Error("GRIB2: data section ends early");
      const avail = 8 - (this.pos & 7);
      const take = Math.min(avail, left);
      v = v * (1 << take) + ((byte >> (avail - take)) & ((1 << take) - 1));
      this.pos += take;
      left -= take;
    }
    return v;
  }
  /** skip to the next byte boundary */
  align(): void { this.pos = (this.pos + 7) & ~7; }
}

/** GRIB2 signed integers are sign-and-magnitude, not two's complement. */
const signed = (raw: number, bits: number): number => {
  const half = 2 ** (bits - 1);
  return raw >= half ? -(raw - half) : raw;
};

export function decodeGrib2(buf: ArrayBuffer | Uint8Array): GribField {
  const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.length < 16 || String.fromCharCode(b[0], b[1], b[2], b[3]) !== "GRIB") throw new Error("GRIB2: not a GRIB message");
  if (b[7] !== 2) throw new Error(`GRIB2: edition ${b[7]} is not supported`);
  const discipline = b[6];

  let at = 16;
  let refTimeMs = NaN;
  let grid: Omit<GribField, "values" | "refTimeMs" | "discipline" | "category" | "parameter"> | null = null;
  let category = -1, parameter = -1;
  let s5 = -1;
  while (at + 5 <= b.length) {
    if (b[at] === 0x37 && b[at + 1] === 0x37 && b[at + 2] === 0x37 && b[at + 3] === 0x37) break; // "7777"
    const len = dv.getUint32(at);
    const sec = b[at + 4];
    if (len < 5 || at + len > b.length) throw new Error("GRIB2: message is cut short");
    if (sec === 1) {
      refTimeMs = Date.UTC(dv.getUint16(at + 12), b[at + 14] - 1, b[at + 15], b[at + 16], b[at + 17], b[at + 18]);
    } else if (sec === 3) {
      const tpl = dv.getUint16(at + 12);
      if (tpl !== 0) throw new Error(`GRIB2: grid template 3.${tpl} is not supported`);
      const scan = b[at + 71];
      if (scan & 0x80 || scan & 0x20) throw new Error("GRIB2: scan order is not supported");
      grid = {
        ni: dv.getUint32(at + 30), nj: dv.getUint32(at + 34),
        lat0: signed(dv.getUint32(at + 46), 32) / 1e6, lon0: signed(dv.getUint32(at + 50), 32) / 1e6,
        dLon: dv.getUint32(at + 63) / 1e6, dLat: dv.getUint32(at + 67) / 1e6,
        northFirst: !(scan & 0x40),
      };
    } else if (sec === 4) {
      category = b[at + 9];
      parameter = b[at + 10];
    } else if (sec === 5) {
      s5 = at;
    } else if (sec === 6) {
      if (b[at + 5] !== 255) throw new Error("GRIB2: bitmaps are not supported");
    } else if (sec === 7) {
      if (!grid || s5 < 0) throw new Error("GRIB2: data before its description");
      const n = dv.getUint32(s5 + 5);
      if (n !== grid.ni * grid.nj) throw new Error("GRIB2: point count does not match the grid");
      const values = unpack(b, dv, s5, at, n);
      return { ...grid, refTimeMs, discipline, category, parameter, values };
    }
    at += len;
  }
  throw new Error("GRIB2: no data section");
}

function unpack(b: Uint8Array, dv: DataView, s5: number, s7: number, n: number): Float32Array {
  const tpl = dv.getUint16(s5 + 9);
  const R = dv.getFloat32(s5 + 11);
  const E = signed(dv.getUint16(s5 + 15), 16);
  const D = signed(dv.getUint16(s5 + 17), 16);
  const nbits = b[s5 + 19];
  const scale = 2 ** E, dec = 10 ** -D;
  const out = new Float32Array(n);

  if (tpl === 0) {
    if (nbits === 0) return out.fill(R * dec);
    const r = new Bits(b, s7 + 5);
    for (let i = 0; i < n; i++) out[i] = (R + r.read(nbits) * scale) * dec;
    return out;
  }
  if (tpl !== 2 && tpl !== 3) throw new Error(`GRIB2: data template 5.${tpl} is not supported`);
  if (b[s5 + 22] !== 0) throw new Error("GRIB2: missing-value groups are not supported");

  const ng = dv.getUint32(s5 + 31);
  const refWidth = b[s5 + 35], widthBits = b[s5 + 36];
  const refLen = dv.getUint32(s5 + 37), lenInc = b[s5 + 41];
  const lastLen = dv.getUint32(s5 + 42), lenBits = b[s5 + 46];
  const order = tpl === 3 ? b[s5 + 47] : 0;
  const extraOctets = tpl === 3 ? b[s5 + 48] : 0;
  if (order > 2) throw new Error("GRIB2: spatial differencing order is not supported");

  let at = s7 + 5;
  const uintAt = (o: number, k: number) => { let v = 0; for (let i = 0; i < k; i++) v = v * 256 + b[o + i]; return v; };
  const first: number[] = [];
  let gMin = 0;
  if (order > 0) {
    for (let i = 0; i < order; i++) { first.push(signed(uintAt(at, extraOctets), extraOctets * 8)); at += extraOctets; }
    gMin = signed(uintAt(at, extraOctets), extraOctets * 8);
    at += extraOctets;
  }

  const r = new Bits(b, at);
  const refs = new Int32Array(ng), widths = new Uint8Array(ng), lens = new Uint32Array(ng);
  for (let g = 0; g < ng; g++) refs[g] = nbits ? r.read(nbits) : 0;
  r.align();
  for (let g = 0; g < ng; g++) widths[g] = refWidth + (widthBits ? r.read(widthBits) : 0);
  r.align();
  for (let g = 0; g < ng; g++) lens[g] = refLen + lenInc * (lenBits ? r.read(lenBits) : 0);
  r.align();
  lens[ng - 1] = lastLen;

  const x = new Float64Array(n);
  let k = 0;
  for (let g = 0; g < ng; g++) {
    const w = widths[g], ref = refs[g], L = lens[g];
    if (k + L > n) throw new Error("GRIB2: groups overrun the grid");
    for (let j = 0; j < L; j++) x[k++] = ref + (w ? r.read(w) : 0);
  }
  if (k !== n) throw new Error("GRIB2: groups do not fill the grid");

  if (order === 1) {
    x[0] = first[0];
    for (let i = 1; i < n; i++) x[i] += gMin + x[i - 1];
  } else if (order === 2) {
    x[0] = first[0];
    x[1] = first[1];
    for (let i = 2; i < n; i++) x[i] += gMin + 2 * x[i - 1] - x[i - 2];
  }
  for (let i = 0; i < n; i++) out[i] = (R + x[i] * scale) * dec;
  return out;
}
