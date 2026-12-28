// LOOSE PARTS: node scripts/models/loose.mjs [id,id] [0|1|2]
// Every piece of a craft has to touch the rest of it. Pieces are found by
// shared corner points, then joined when they come within a voxel of each
// other; anything not joined to the biggest one is floating and is listed with
// where it is. Exits 1 when it finds one.
import { FLEET } from "./aircraft.mjs";
import { FLEET2 } from "./aircraft2.mjs";
import { buildAircraft } from "./airframe.mjs";
import { FLAG, MAT, SLOT } from "./meshkit.mjs";

export function looseParts(m, L, tolM) {
  const V = m.v, T = m.t.flat(), vox = Math.max(0.03, tolM ?? L / 700), id = new Map(), at = V.map((v) => { const k = v.p.map((q) => Math.round(q * 2000)).join(); let i = id.get(k); if (i == null) id.set(k, (i = id.size)); return i; });
  const mk = (n) => { const p = Int32Array.from({ length: n }, (_, i) => i); const f = (i) => { while (p[i] !== i) i = p[i] = p[p[i]]; return i; }; return { f, u: (a, b) => { p[f(a)] = f(b); } }; };
  const S = mk(id.size), n = T.length / 3;
  for (let i = 0; i < n; i++) { S.u(at[T[i * 3]], at[T[i * 3 + 1]]); S.u(at[T[i * 3]], at[T[i * 3 + 2]]); }
  const comp = (i) => S.f(at[T[i * 3]]), J = mk(id.size), grid = new Map(), area = new Map(), box = new Map();
  for (let i = 0; i < n; i++) {
    const [a, b, c] = [0, 1, 2].map((k) => V[T[i * 3 + k]].p), k = comp(i), e = b.map((q, j) => q - a[j]), g = c.map((q, j) => q - a[j]);
    const l = Math.max(Math.hypot(...e), Math.hypot(...g), Math.hypot(...e.map((q, j) => q - g[j]))), s = Math.max(1, Math.ceil(l / (vox * 0.7)));
    const cr = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]]; area.set(k, (area.get(k) ?? 0) + Math.hypot(...cr) / 2);
    const B = box.get(k) ?? [[9e9, 9e9, 9e9], [-9e9, -9e9, -9e9]]; for (const p of [a, b, c]) p.forEach((q, j) => { B[0][j] = Math.min(B[0][j], q); B[1][j] = Math.max(B[1][j], q); }); box.set(k, B);
    for (let u = 0; u <= s; u++) for (let v = 0; v <= s - u; v++) {
      const p = a.map((q, j) => Math.floor((q + e[j] * u / s + g[j] * v / s) / vox)), key = (p[0] + 5000) * 1e8 + (p[1] + 5000) * 1e4 + p[2] + 5000, o = grid.get(key);
      if (o == null) grid.set(key, k); else if (o !== k) J.u(o, k);
    }
  }
  for (const [key, k] of grid) for (const d of [1, 1e4, 1e8]) { const o = grid.get(key + d); if (o != null && o !== k) J.u(o, k); }
  const sum = new Map(); for (const [k, q] of area) { const r = J.f(k), o = sum.get(r) ?? { a: 0, b: [[9e9, 9e9, 9e9], [-9e9, -9e9, -9e9]] }; o.a += q; for (let j = 0; j < 3; j++) { o.b[0][j] = Math.min(o.b[0][j], box.get(k)[0][j]); o.b[1][j] = Math.max(o.b[1][j], box.get(k)[1][j]); } sum.set(r, o); }
  return [...sum.values()].sort((x, y) => y.a - x.a).slice(1).filter((q) => q.a > 0.035); // a helicopter's stand-in wing is a speck inside the body
}

/** window glass that got dragged along the skin: triangles far longer than any pane */
export function smearedGlass(m, L, hi) {
  const lim = (hi === 2 ? 0.45 : 0.9) * Math.max(1, L / 14); let n = 0;
  for (const t of m.t) {
    const v = t.map((i) => m.v[i]); if (!(v[0].flags & FLAG.DECAL) || v[0].slot === SLOT.STRIPE || ![MAT.GLASS, MAT.MATTE, MAT.WINDOW].includes(v[0].mat)) continue;
    if ([0, 1, 2].some((i) => Math.hypot(...v[i].p.map((q, k) => q - v[(i + 1) % 3].p[k])) > lim)) n++;
  }
  return n;
}
/** panes that are honestly long: the F-16's one-piece canopy and the DA62's side screen */
export const LONG_GLASS = new Set(["f16", "da62"]);

if (process.argv[1]?.endsWith("loose.mjs")) {
  const want = process.argv[2]?.split(",").filter(Boolean), lv = process.argv[3] ? [+process.argv[3]] : [2, 1];
  let bad = 0;
  for (const s of [...FLEET, ...FLEET2]) if (!want?.length || want.includes(s.id)) for (const hi of lv) {
    const L = looseParts(buildAircraft(s, hi), s.L); if (!L.length) continue; bad++;
    console.log(s.id, hi, L.slice(0, 6).map((q) => `${q.a.toFixed(2)}m2 @s ${(s.L / 2 - q.b[1][1]).toFixed(1)}..${(s.L / 2 - q.b[0][1]).toFixed(1)} x ${q.b[0][0].toFixed(2)}..${q.b[1][0].toFixed(2)} z ${q.b[0][2].toFixed(2)}..${q.b[1][2].toFixed(2)}`).join(" | "));
  }
  console.log(bad ? `${bad} with loose parts` : "no loose parts"); process.exit(bad ? 1 : 0);
}
