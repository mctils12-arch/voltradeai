// INSIDE-OUT PARTS: node scripts/models/insideout.mjs [id,id] [0|1|2]
// A surface whose normals point into the craft is lit from the wrong side and
// shows as a dark patch. For each triangle rays leave both ways: when none gets
// away on the side its normal points to and most do on the other, it is inside
// out. Prints the area by place; exits 1 when it finds a patch.
import { FLEET } from "./aircraft.mjs";
import { FLEET2 } from "./aircraft2.mjs";
import { buildAircraft } from "./airframe.mjs";
import { FLAG, MAT } from "./meshkit.mjs";

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** box tree over the triangles; `hit(o, d)` says whether a ray meets any */
function tree(T) {
  const C = T.map((t) => [0, 1, 2].map((k) => (t[0][k] + t[1][k] + t[2][k]) / 3));
  const make = (I) => {
    const lo = [9e9, 9e9, 9e9], hi = [-9e9, -9e9, -9e9]; for (const i of I) for (const p of T[i]) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
    if (I.length <= 6) return { lo, hi, I };
    const d = sub(hi, lo), k = d[0] > d[1] ? (d[0] > d[2] ? 0 : 2) : d[1] > d[2] ? 1 : 2; I.sort((a, b) => C[a][k] - C[b][k]); const m = I.length >> 1;
    return { lo, hi, a: make(I.slice(0, m)), b: make(I.slice(m)) };
  };
  const root = make(T.map((_, i) => i));
  return (o, d) => {
    const inv = d.map((q) => 1 / (Math.abs(q) < 1e-12 ? 1e-12 : q)), st = [root];
    while (st.length) {
      const n = st.pop(); let t0 = 0, t1 = 9e9;
      for (let k = 0; k < 3; k++) { const a = (n.lo[k] - o[k]) * inv[k], b = (n.hi[k] - o[k]) * inv[k]; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
      if (t0 > t1) continue; if (n.a) { st.push(n.a, n.b); continue; }
      for (const i of n.I) {
        const [a, b, c] = T[i], e = sub(b, a), g = sub(c, a), p = cross(d, g), det = dot(e, p); if (Math.abs(det) < 1e-14) continue;
        const s = sub(o, a), u = dot(s, p) / det; if (u < -1e-9 || u > 1) continue; const q = cross(s, e), v = dot(d, q) / det; if (v < -1e-9 || u + v > 1) continue; if (dot(g, q) / det > 0) return true;
      }
    }
    return false;
  };
}
export function insideOut(m, L) {
  const T = [], N = [], K = m.t.filter((t) => !(m.v[t[0]].flags & FLAG.DECAL) && m.v[t[0]].mat !== MAT.DISC); for (const t of K) { const p = t.map((i) => m.v[i].p); T.push(p); N.push(t.some((i) => !m.v[i].n) ? null : [0, 1, 2].map((k) => t.reduce((s, i) => s + m.v[i].n[k], 0))); }
  const hit = tree(T), eps = L * 2e-4, out = [];
  T.forEach((t, i) => {
    const g = cross(sub(t[1], t[0]), sub(t[2], t[0])), A = Math.hypot(...g) / 2; if (A < L * L * 2e-6) return;
    const f = g.map((q) => q / (2 * A)), n = N[i] && dot(f, N[i]) < 0 ? f.map((q) => -q) : f; // no stored normal: it comes from the winding
    const c = [0, 1, 2].map((k) => (t[0][k] + t[1][k] + t[2][k]) / 3), u = Math.abs(n[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0], x = cross(n, u), xl = Math.hypot(...x), X = x.map((q) => q / xl), Yv = cross(n, X);
    const free = (s) => { let k = 0; const o = c.map((q, j) => q + n[j] * eps * s); for (let r = 0; r < 9; r++) { const a = r * 2.4, h = r / 9.5, w = Math.sqrt(1 - (1 - h) ** 2) , d = n.map((q, j) => s * q * (1 - h) + X[j] * w * Math.cos(a) + Yv[j] * w * Math.sin(a)); if (!hit(o, d)) k++; if (s > 0 && k) return 1; } return k; };
    if (!free(1) && free(-1) >= 5) out.push({ A, c, n, f: m.v[K[i][0]].flags, slot: m.v[K[i][0]].slot, mat: m.v[K[i][0]].mat });
  });
  return out;
}

if (process.argv[1]?.endsWith("insideout.mjs")) {
  const want = process.argv[2]?.split(",").filter(Boolean), lv = +(process.argv[3] ?? 1); let bad = 0;
  for (const s of [...FLEET, ...FLEET2]) if (!want?.length || want.includes(s.id)) {
    const o = insideOut(process.argv.includes('--drawn') ? buildAircraft(s, lv) : buildAircraft(s, lv).faceOut(), s.L), A = o.reduce((q, t) => q + t.A, 0); if (A < s.L * s.L * 1e-4) continue; bad++;
    const B = [0, 1, 2].map((k) => [Math.min(...o.map((t) => t.c[k])), Math.max(...o.map((t) => t.c[k]))]);
    console.log(`${s.id} ${A.toFixed(2)} m2 in ${o.length} pieces, s ${(s.L / 2 - B[1][1]).toFixed(1)}..${(s.L / 2 - B[1][0]).toFixed(1)} x ${B[0].map((q) => q.toFixed(2)).join("..")} z ${B[2].map((q) => q.toFixed(2)).join("..")}`);
  }
  console.log(bad ? `${bad} with inside-out parts` : "none inside out"); process.exit(bad ? 1 : 0);
}
