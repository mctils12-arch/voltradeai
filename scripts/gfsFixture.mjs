// gfsFixture — a stand-in for NOAA's GFS files, for the visual harness and the
// weather layers' tests. Packs real GRIB2 messages (simple packing, global
// 0.25° grid) from a formula, and answers the two requests the map makes:
// the .idx listing and a byte range. No network, no large file in the repo.

const NI = 1440, NJ = 721;

/** One message: values are `R + n * 2^E` with n one byte, computed by `at(lon, lat)`. */
export function packMessage({ category, parameter, refTimeMs, R, E, at, ni = NI, nj = NJ, step = 0.25 }) {
  const n = ni * nj, scale = 2 ** E;
  const sec = [16, 21, 72, 34, 21, 6, 5 + n, 4];
  const total = sec.reduce((a, b) => a + b, 0);
  const b = new Uint8Array(total), dv = new DataView(b.buffer);
  b.set([0x47, 0x52, 0x49, 0x42, 0, 0, 0, 2]); // "GRIB", discipline 0 (weather), edition 2
  dv.setBigUint64(8, BigInt(total));
  let o = 16;
  const head = (len, id) => { dv.setUint32(o, len); b[o + 4] = id; };
  head(21, 1);
  const d = new Date(refTimeMs);
  dv.setUint16(o + 12, d.getUTCFullYear()); b[o + 14] = d.getUTCMonth() + 1; b[o + 15] = d.getUTCDate(); b[o + 16] = d.getUTCHours();
  o += 21;
  head(72, 3);
  dv.setUint32(o + 6, n); dv.setUint32(o + 30, ni); dv.setUint32(o + 34, nj);
  dv.setUint32(o + 46, 90e6); dv.setUint32(o + 50, 0);
  dv.setUint32(o + 63, step * 1e6); dv.setUint32(o + 67, step * 1e6);
  o += 72;
  head(34, 4); b[o + 9] = category; b[o + 10] = parameter;
  o += 34;
  head(21, 5);
  dv.setUint32(o + 5, n); dv.setUint16(o + 9, 0); dv.setFloat32(o + 11, R);
  dv.setUint16(o + 15, E < 0 ? 0x8000 | -E : E); dv.setUint16(o + 17, 0); b[o + 19] = 8;
  o += 21;
  head(6, 6); b[o + 5] = 255;
  o += 6;
  head(5 + n, 7);
  for (let j = 0; j < nj; j++) for (let i = 0; i < ni; i++) {
    const v = Math.round((at(i * step, 90 - j * step) - R) / scale);
    b[o + 5 + j * ni + i] = Math.min(255, Math.max(0, v));
  }
  o += 5 + n;
  b.set([0x37, 0x37, 0x37, 0x37], o);
  return b;
}

/** a westerly that strengthens toward 45°, and air that cools toward the poles */
export const FIXTURE_FIELDS = {
  UGRD: { level: "10 m above ground", category: 2, parameter: 2, R: -30, E: -2, at: (lon, lat) => 4 + 12 * Math.exp(-(((Math.abs(lat) - 45) / 14) ** 2)) },
  VGRD: { level: "10 m above ground", category: 2, parameter: 3, R: -30, E: -2, at: (lon) => 6 * Math.sin((lon * Math.PI) / 30) },
  TMP: { level: "2 m above ground", category: 0, parameter: 0, R: 230, E: -1, at: (lon, lat) => 303 - 0.011 * lat * lat },
};

const packed = new Map();
/** the three messages of one run laid end to end, with their .idx text */
export function gfsFile(runMs) {
  const hit = packed.get(runMs);
  if (hit) return hit;
  const parts = [], lines = [];
  let at = 0, k = 0;
  for (const [param, f] of Object.entries(FIXTURE_FIELDS)) {
    const m = packMessage({ ...f, refTimeMs: runMs });
    lines.push(`${++k}:${at}:d=0:${param}:${f.level}:fcst:`);
    parts.push(m); at += m.length;
  }
  lines.push(`${++k}:${at}:d=0:END:surface:fcst:`);
  const body = new Uint8Array(at);
  let o = 0;
  for (const p of parts) { body.set(p, o); o += p.length; }
  const out = { body, idx: lines.join("\n") };
  packed.set(runMs, out);
  return out;
}

const PATH = /\/gfs\.(\d{4})(\d{2})(\d{2})\/(\d{2})\/atmos\/gfs\.t\d{2}z\.pgrb2\.0p25\.f\d{3}(\.idx)?$/;

/** { status, headers, body } for a request to one of NOAA's copies, or null when the URL is something else. */
export function gfsAnswer(url, range) {
  const m = PATH.exec(url);
  if (!m || !/noaa-gfs-bdp-pds|noaagfs\.blob/.test(url)) return null;
  const headers = { "access-control-allow-origin": "*" };
  const file = gfsFile(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4]));
  if (m[5]) return { status: 200, headers, body: file.idx };
  const r = /^bytes=(\d+)-(\d+)$/.exec(range || "");
  if (!r) return { status: 200, headers, body: "the whole file" };
  return { status: 206, headers, body: file.body.subarray(+r[1], +r[2] + 1) };
}
