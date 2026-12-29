// THE FAR SHAPE of a plane: what is drawn while it is only a few dozen pixels long (2026-12-28).
// Counted on the live map: with 110 planes in view their light shapes were 158,000 triangles a frame, most of them
// smaller than a pixel. Written behind each aircraft's stored model as a third list of triangles over the same corners
// (client/src/lib/models/vtm2.ts reads it):  "FAR1", u32 triangle count, then the indices as differences, low bytes
// first, then high bytes.   Put it on models that are already built:  node scripts/models/far.mjs
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

/** a craft up to this long on the screen (the screen's own pixels, not CSS ones) is drawn with the far shape */
export const FAR_MAX_PX = 60;
/** how far, in those pixels, its outline may move from the light shape's */
const FAR_OFF_PX = 0.4;

/**
 * Pure: the light shape with the detail that can not show at FAR_MAX_PX taken out, as triangles over the same corners.
 * A corner is moved onto a neighbour for as long as every surface it belonged to stays within FAR_OFF_PX (the plane
 * sums of Garland and Heckbert, 1997), paint edges stay where they are, and no surface turns over.
 */
export function farIndices(v, idx, mn, mx) {
  const dv = new DataView(v.buffer, v.byteOffset, v.byteLength), S = 16, size = [0, 1, 2].map((k) => mx[k] - mn[k]);
  const px = Math.max(...size) / FAR_MAX_PX, tol = FAR_OFF_PX * FAR_OFF_PX;
  // corners at one place are one point; positions in far pixels
  const point = new Map(), byPlace = new Map(), P = [], corners = [];
  const pointOf = (i) => {
    let p = point.get(i); if (p != null) return p;
    const q = [0, 1, 2].map((k) => dv.getUint16(i * S + k * 2, true)), key = q.join();
    p = byPlace.get(key); if (p == null) { byPlace.set(key, (p = P.length)); P.push(q.map((n, k) => (n / 65535) * size[k] / px)); corners.push([]); }
    corners[p].push(i); point.set(i, p);
    return p;
  };
  const kind = (i) => v[i * S + 6] | (v[i * S + 7] << 8) | (v[i * S + 11] << 16);
  const cross = (a, b, c) => {
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
  };
  // triangles: three corners (paint and light come from these) and their three points
  const tris = [], of = [];
  for (let t = 0; t < idx.length; t += 3) {
    const c = [idx[t], idx[t + 1], idx[t + 2]], p = c.map(pointOf);
    if (p[0] === p[1] || p[1] === p[2] || p[0] === p[2]) continue;
    p.forEach((n) => { (of[n] ??= new Set()).add(tris.length); }); tris.push({ c, p });
  }
  // the sum of squared distances to every surface (and to every open or painted edge) met at a point
  const Q = P.map(() => new Float64Array(10));
  const plane = (n, a, b, c, d) => { const q = Q[n]; q[0] += a * a; q[1] += a * b; q[2] += a * c; q[3] += a * d; q[4] += b * b; q[5] += b * c; q[6] += b * d; q[7] += c * c; q[8] += c * d; q[9] += d * d; };
  const edges = new Map(), N = P.length;
  for (const { c, p } of tris) {
    const n = cross(P[p[0]], P[p[1]], P[p[2]]), l = Math.hypot(n[0], n[1], n[2]); if (!(l > 1e-9)) continue;
    const u = n.map((x) => x / l), d = -(u[0] * P[p[0]][0] + u[1] * P[p[0]][1] + u[2] * P[p[0]][2]);
    p.forEach((q) => plane(q, u[0], u[1], u[2], d));
    for (let e = 0; e < 3; e++) {
      const a = Math.min(p[e], p[(e + 1) % 3]), b = Math.max(p[e], p[(e + 1) % 3]), key = a * N + b, had = edges.get(key);
      if (!had) edges.set(key, { n: u, k: kind(c[0]), count: 1, a, b }); else { had.count++; if (had.k !== kind(c[0])) had.count = 99; }
    }
  }
  edges.forEach(({ n, count, a, b }) => {
    if (count === 2) return;
    const A = P[a], e = P[b].map((x, k) => x - A[k]), w = [e[1] * n[2] - e[2] * n[1], e[2] * n[0] - e[0] * n[2], e[0] * n[1] - e[1] * n[0]], l = Math.hypot(w[0], w[1], w[2]); if (!(l > 1e-9)) return;
    const u = w.map((x) => x / l), d = -(u[0] * A[0] + u[1] * A[1] + u[2] * A[2]);
    plane(a, u[0], u[1], u[2], d); plane(b, u[0], u[1], u[2], d);
  });
  const cost = (q, r, [x, y, z]) => {
    const g = (k) => q[k] + r[k];
    return g(0) * x * x + 2 * g(1) * x * y + 2 * g(2) * x * z + 2 * g(3) * x + g(4) * y * y + 2 * g(5) * y * z + 2 * g(6) * y + g(7) * z * z + 2 * g(8) * z + g(9);
  };
  // the corner at `to` that carries the same paint and faces most nearly the same way
  const like = (i, to) => {
    let best = -1, d = -2; const k = kind(i), n = [8, 9, 10].map((o) => dv.getInt8(i * S + o) / 127);
    for (const j of corners[to]) { if (kind(j) !== k) continue; const e = (n[0] * dv.getInt8(j * S + 8) + n[1] * dv.getInt8(j * S + 9) + n[2] * dv.getInt8(j * S + 10)) / 127; if (e > d) { d = e; best = j; } }
    return best;
  };
  // wing tips, nose, tail and fin top stay: they are what the size is read by
  const ends = [0, 1, 2].map((k) => P.reduce(([a, b], q) => [Math.min(a, q[k]), Math.max(b, q[k])], [Infinity, -Infinity]));
  const end = P.map((q) => q.some((x, k) => (k < 2 && x < ends[k][0] + 0.3) || x > ends[k][1] - 0.3));
  const move = (from, to) => {
    if (end[from] && !end[to]) return false;
    const next = [];
    for (const t of of[from]) {
      const { c, p } = tris[t]; if (p.includes(to)) continue;
      const s = p.indexOf(from), j = like(c[s], to); if (j < 0) return false;
      const was = cross(P[p[0]], P[p[1]], P[p[2]]), q = p.slice(); q[s] = to; const now = cross(P[q[0]], P[q[1]], P[q[2]]);
      if (was[0] * now[0] + was[1] * now[1] + was[2] * now[2] < 0.2 * Math.hypot(was[0], was[1], was[2]) * Math.hypot(now[0], now[1], now[2])) return false;
      const cc = c.slice(); cc[s] = j; next.push([t, cc, q]);
    }
    // a blade or an aerial thinner than a pixel would fall flat and be gone: its last long triangles stay
    const flat = [...of[from]].filter((t) => tris[t].p.includes(to));
    for (const t of flat) {
      const [a, b, c] = tris[t].p.map((n) => P[n]), long = Math.max(Math.hypot(...a.map((x, k) => x - b[k])), Math.hypot(...b.map((x, k) => x - c[k])), Math.hypot(...a.map((x, k) => x - c[k])));
      if (long < 1.5) continue;
      for (const n of tris[t].p) if (n !== from && of[n].size + (n === to ? next.length : 0) - flat.filter((q) => tris[q].p.includes(n)).length <= 0) return false;
    }
    for (const t of of[from]) if (tris[t].p.includes(to)) { tris[t].p.forEach((n) => { if (n !== from) of[n].delete(t); }); tris[t].p = []; }
    for (const [t, c, p] of next) { tris[t] = { c, p }; of[to].add(t); }
    of[from] = new Set(); for (let k = 0; k < 10; k++) Q[to][k] += Q[from][k];
    return true;
  };
  for (let round = 0; round < 24; round++) {
    const want = [], met = new Set();
    for (const { p } of tris) for (let e = 0; e < p.length; e++) {
      const a = p[e], b = p[(e + 1) % 3], key = Math.min(a, b) * N + Math.max(a, b); if (met.has(key)) continue; met.add(key);
      const ab = cost(Q[a], Q[b], P[b]), ba = cost(Q[a], Q[b], P[a]);
      if (Math.min(ab, ba) <= tol) want.push(ab <= ba ? [ab, a, b] : [ba, b, a]);
    }
    want.sort((x, y) => x[0] - y[0]);
    const busy = new Set(); let moved = 0;
    for (const [, from, to] of want) {
      if (busy.has(from) || busy.has(to)) continue;
      const around = [from, to]; for (const t of of[from]) around.push(...tris[t].p);
      if (!move(from, to)) continue;
      around.forEach((n) => busy.add(n)); moved++;
    }
    if (!moved) break;
  }
  const out = []; for (const { c, p } of tris) if (p.length) out.push(...c);
  return Uint16Array.from(out);
}

/** a packed model (meshkit packVtm) with its far shape behind it; one that has it already is given a new one */
export function withFar(packed, { v, idx, mn, mx }) {
  const V = packed.readUInt32LE(4), n = (packed.readUInt32LE(8) + packed.readUInt32LE(12)) * 3, end = 48 + V * 16 + n * 2;
  const f = farIndices(v, idx, mn, mx), t = Buffer.alloc(8 + f.length * 2);
  t.write("FAR1", 0, "ascii"); t.writeUInt32LE(f.length / 3, 4);
  for (let i = 0, p = 0; i < f.length; i++) { const d = (f[i] - p) & 65535, z = ((d << 1) ^ (d & 32768 ? 0x1ffff : 0)) & 65535; p = f[i]; t[8 + i] = z & 255; t[8 + f.length + i] = z >> 8; }
  return Buffer.concat([packed.subarray(0, end), t]);
}

/** Pure: a packed model's corners and its light triangles, as farIndices reads them. */
export function lightOf(packed) {
  const S = 16, V = packed.readUInt32LE(4), hi = packed.readUInt32LE(8), lo = packed.readUInt32LE(12), n = (hi + lo) * 3, v = new Uint8Array(V * S), all = new Uint16Array(n), f = (o) => packed.readFloatLE(o);
  let o = 48;
  for (let k = 0; k < 3; k++, o += 2 * V) for (let i = 0, p = 0; i < V; i++) { const z = packed[o + i] | (packed[o + V + i] << 8); p = (p + ((z >>> 1) ^ -(z & 1))) & 65535; v[i * S + k * 2] = p & 255; v[i * S + k * 2 + 1] = p >> 8; }
  for (let k = 6; k < S; k++, o += V) for (let i = 0, p = 0; i < V; i++) v[i * S + k] = p = (p + packed[o + i]) & 255;
  for (let i = 0, top = 0; i < n; i++) { const c = packed[o + i] | (packed[o + n + i] << 8); all[i] = top - c; if (!c) top++; }
  return { v, idx: lo ? all.subarray(hi * 3) : null, mn: [f(16), f(20), f(24)], mx: [f(28), f(32), f(36)] };
}

/** aircraft only: ships and satellites are few and drawn large */
export const wantsFar = (file) => file.endsWith(".vtm") && !/^(ship|sat|nasa)_|-x\.vtm$/.test(file);

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../client/public/models"), sum = [0, 0, 0, 0], list = path.join(OUT, "MODELS.json");
  let rows = fs.readFileSync(list, "utf8");
  for (const f of fs.readdirSync(OUT).filter(wantsFar)) {
    const file = path.join(OUT, f), was = fs.readFileSync(file), packed = zlib.gunzipSync(was), L = lightOf(packed); if (!L.idx) continue;
    const out = withFar(packed, L), gz = zlib.gzipSync(out, { level: 9 }), at = 48 + packed.readUInt32LE(4) * 16 + (packed.readUInt32LE(8) + packed.readUInt32LE(12)) * 6;
    fs.writeFileSync(file, gz);
    rows = rows.replace(new RegExp(`("id":"${f.slice(0, -4)}",.*?"bytes":)\\d+`), `$1${gz.length}`);
    sum[0]++; sum[1] += L.idx.length / 3; sum[2] += out.readUInt32LE(at + 4); sum[3] += gz.length - was.length;
  }
  fs.writeFileSync(list, rows);
  console.log(`${sum[0]} aircraft: ${Math.round(sum[1] / sum[0])} triangles light, ${Math.round(sum[2] / sum[0])} far; ${(sum[3] / 1024).toFixed(0)} KB more in all`);
}
