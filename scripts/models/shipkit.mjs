// SHIPKIT — the parts ships are put together from: a hull with real lines
// (entrance, flare, stem, transom, forecastle), deckhouses, bridges, funnels,
// cranes, boats, deck gear, containers, and the foam a moving hull leaves.
// Metres; x starboard, y bow, z up, z = 0 the waterline.
//
// Three levels of detail share every call: lod 0 (a few hundred triangles, for
// ships a finger wide), 1 (thousands) and 2 (close up, tens of thousands).
// Parts too small to see at a level simply draw nothing there.
import { MAT, SLOT, FLAG, hex, lerp } from "./meshkit.mjs";

export const C = {
  white: hex("#e9ebea"), offwhite: hex("#dcdcd4"), cream: hex("#e6dcc0"), glass: hex("#141c25"), black: hex("#17191c"), soot: hex("#222426"),
  steel: hex("#868d94"), galv: hex("#a9afb3"), dark: hex("#3a4046"), boot: hex("#8a2f28"), orange: hex("#ea6d28"), yellow: hex("#d8ae2c"), buff: hex("#c4ab72"),
  green: hex("#3f5347"), oxide: hex("#5f3d35"), teak: hex("#a98558"), rope: hex("#c9b98d"),
};
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };

export function kit(b, lod) {
  const hi = lod >= 1, x2 = lod >= 2;
  const k = { b, lod, hi, x2 };
  /** steel painted for a deckhouse / for the hull */
  const HOUSE = { mat: MAT.HULL, slot: SLOT.TAIL };
  const dir = (p, q) => { const d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], l = Math.hypot(...d) || 1; return d.map((v) => v / l); };
  const cr = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  /** flat ribbon from p to q, w wide along the direction v */
  const ribbon = (p, q, w, v) => { const h = v.map((e) => e * w / 2), o = (r, s) => [r[0] + h[0] * s, r[1] + h[1] * s, r[2] + h[2] * s]; b.quad(o(p, -1), o(q, -1), o(q, 1), o(p, 1)); };
  /** thin bar: two crossed ribbons (4 triangles), or a square section */
  const bar = (p, q, w, solid = false) => {
    const d = dir(p, q), a = Math.abs(d[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1], u = dir([0, 0, 0], cr(d, a)), v = cr(d, u);
    if (!solid) { ribbon(p, q, w, u); ribbon(p, q, w, v); return; }
    const o = (r, i, j) => [0, 1, 2].map((t) => r[t] + (u[t] * i + v[t] * j) * w / 2);
    for (const [i, j, m, n] of [[-1, -1, 1, -1], [1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1]]) b.quad(o(p, i, j), o(p, m, n), o(q, m, n), o(q, i, j));
  };
  Object.assign(k, { ribbon, bar, HOUSE });

  /** walls only, optionally a roof: [x0,x1] x [y0,y1] x [z0,z1] */
  k.block = (x0, x1, y0, y1, z0, z1, roof = true) => {
    b.quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]); b.quad([x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]);
    b.quad([x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]); b.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]);
    if (roof) b.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]);
  };
  /** guard rail along a path; close up only */
  k.rail = (pts, { h = 1.1, bars = 3, step = 2, c = C.white, w = 0.055 } = {}) => {
    if (!x2) return;
    b.with({ c, mat: MAT.MATTE }, () => {
      for (let i = 0; i < pts.length - 1; i++) {
        const p = pts[i], q = pts[i + 1], len = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]); if (len < 0.05) continue;
        const n = Math.max(1, Math.round(len / step)), up = (r, z) => [r[0], r[1], r[2] + z], d = dir(p, q), side = [-d[1], d[0], 0];
        for (let j = 1; j <= bars; j++) ribbon(up(p, h * j / bars), up(q, h * j / bars), w, [0, 0, 1]);
        ribbon(up(p, h), up(q, h), w * 1.4, side);
        for (let j = i ? 1 : 0; j <= n; j++) { const r = p.map((e, t) => lerp(e, q[t], j / n)); ribbon(r, up(r, h), w * 1.2, d); }
      }
    });
  };
  /** sloping stair with treads */
  k.stair = (p, q, w = 0.8, c = C.galv) => {
    if (!x2) return;
    const d = dir([p[0], p[1], 0], [q[0], q[1], 0]), s = [-d[1], d[0], 0], n = Math.max(3, Math.round((q[2] - p[2]) / 0.45));
    b.with({ c, mat: MAT.MATTE }, () => {
      for (const e of [-1, 1]) { const o = (r, z) => [r[0] + s[0] * w / 2 * e, r[1] + s[1] * w / 2 * e, r[2] + z]; ribbon(o(p, 0), o(q, 0), 0.18, [0, 0, 1]); ribbon(o(p, 1), o(q, 1), 0.06, [0, 0, 1]); }
      for (let i = 1; i < n; i++) { const r = p.map((e, t) => lerp(e, q[t], i / n)); b.quad([r[0] - s[0] * w / 2 - d[0] * 0.12, r[1] - s[1] * w / 2 - d[1] * 0.12, r[2]], [r[0] + s[0] * w / 2 - d[0] * 0.12, r[1] + s[1] * w / 2 - d[1] * 0.12, r[2]], [r[0] + s[0] * w / 2 + d[0] * 0.12, r[1] + s[1] * w / 2 + d[1] * 0.12, r[2]], [r[0] - s[0] * w / 2 + d[0] * 0.12, r[1] - s[1] * w / 2 + d[1] * 0.12, r[2]]); }
    });
  };

  // ---- hull ---------------------------------------------------------------
  /** Shell, transom and decks from a few line-plan numbers. t runs 0 (stern)
   *  to 1 (stem); every level converges on its own stem line. */
  k.hull = (o) => {
    const { L, B, deck, c = C.black, c2 = null, z2 = 0, deckC = C.oxide, deckMat = MAT.DECK, boot = C.boot, bootZ = 0.9, stripe = null,
      entry = 0.2, blunt = 2.3, entryW = entry * 1.35, bluntW = 1.7, run = 0.14, sternW = 0.9, sternWl = 0.55, corner = 0.05, counter = 0.01,
      rake = 0.03, clip = 1.35, flare = 1.7, tuck = 0.6, fore = null, foreAt = 0.92, poop = null, poopAt = 0.1, sheer = 0, bul = [[0, 0], [1, 0]], step = 0.018, bulb = 0, inner = null, clean = false, sheerAft = 0.35 } = o; // clean: a passenger ship's or yacht's well-kept paint
    const h = B / 2, under = Math.min(0.6, 0.004 * L + 0.12);
    const zd = (t) => { // deck height
      let z = deck + sheer * clamp((t - 0.45) / 0.55) ** 2 + sheer * sheerAft * clamp((0.35 - t) / 0.35) ** 2;
      if (fore != null && t >= foreAt) z += fore - deck; if (poop != null && t <= poopAt) z += poop - deck;
      return z;
    };
    const bw = (t) => { let i = 0; while (i < bul.length - 2 && t > bul[i + 1][0]) i++; return lerp(bul[i][1], bul[i + 1][1], clamp((t - bul[i][0]) / (bul[i + 1][0] - bul[i][0] || 1))); };
    const top = (t) => { // shell edge: ramps up to the raised decks instead of jumping
      let z = zd(t); if (fore != null && t < foreAt && t > foreAt - step) z = lerp(z, zd(foreAt), smooth(0, 1, (t - foreAt + step) / step)); if (poop != null && t > poopAt && t < poopAt + step) z = lerp(zd(poopAt), z, smooth(0, 1, (t - poopAt) / step));
      return z + bw(t);
    };
    const aft = (t, w, r) => (t < r ? lerp(w, 1, Math.sin(clamp(t / r) * Math.PI / 2) ** 0.85) : 1) * (t < 0.012 ? 1 - corner * (1 - t / 0.012) ** 2 : 1);
    const wDeck = (t) => { const q = clamp((t - 1 + entry) / entry); return h * aft(t, sternW, run) * Math.max(0, 1 - q ** blunt) ** 0.62; };
    const wWl = (t) => { const q = clamp((t - 1 + entryW) / entryW); return h * aft(t, sternWl, run * 1.7) * Math.max(0, 1 - q ** bluntW) ** 0.96; };
    const yS = (e) => -L / 2 + counter * L * (1 - e) ** 1.6, yB = (e) => L / 2 - rake * L * (1 - e ** clip);
    const width = (t, e) => { const m = smooth(0.35, 0.75, t); return lerp(wWl(t), wDeck(t), clamp(e) ** lerp(tuck, flare, m)); };
    const pt = (t, z, s) => { const e = clamp(z / top(t)); return [s * width(t, e) * (z < 0 ? 0.985 : 1), lerp(yS(e), yB(e), t), z]; };
    // stations: dense at the ends and at the forecastle break
    const nA = [3, 7, 14][lod], nM = [1, 3, 10][lod], nF = [5, 12, 30][lod], ts = new Set();
    for (let i = 0; i <= nA; i++) ts.add(0.2 * (i / nA) ** 1.6);
    for (let i = 1; i <= nM; i++) ts.add(lerp(0.2, 1 - entryW, i / nM));
    for (let i = 1; i <= nF; i++) ts.add(1 - entryW * (1 - i / nF) ** 1.7);
    if (hi) { ts.add(0.012); if (x2) { ts.add(0.003); ts.add(0.0065); } }
    if (fore != null) { ts.add(foreAt); ts.add(foreAt - step); if (hi) ts.add(foreAt - step / 2); } if (poop != null) { ts.add(poopAt); ts.add(poopAt + step); }
    for (const e of bul) ts.add(clamp(e[0]));
    const T = [...ts].filter((t) => t >= 0 && t <= 1).sort((p, q) => p - q).filter((t, i, a) => !i || t - a[i - 1] > 5e-4);
    // levels: hard colour breaks are two rows at one height
    const nZ = [2, 5, 9][lod], levels = [{ z: () => -under, c: boot }, { z: () => bootZ, c: boot }];
    let base = bootZ;
    if (stripe && hi) { levels.push({ z: () => bootZ, c: stripe }, { z: () => bootZ * 1.22 + 0.1, c: stripe }); base = bootZ * 1.22 + 0.1; }
    if (c2) { const a = base; levels.push({ z: () => a, c }, { z: () => (a + z2) / 2, c }, { z: () => z2, c }); base = z2; }
    const cT = c2 || c; levels.push({ z: () => base, c: cT }); for (let j = 1; j <= nZ; j++) levels.push({ z: (t) => lerp(base, top(t), j / nZ), c: cT });
    const M = levels.length, sty = (j) => ({ c: levels[j].c, mat: MAT.HULL, slot: levels[j].c === boot ? SLOT.NONE : clean ? SLOT.TAIL : SLOT.BODY });
    for (const s of [1, -1]) b.grid(T.map((t) => { const r = levels.map((l) => pt(t, l.z(t), s)); return s > 0 ? r : r.reverse(); }), { styleAt: (i, j) => sty(s > 0 ? j : M - 1 - j) });
    for (let j = 0; j < M - 1; j++) { const p = pt(0, levels[j].z(0), 1), q = pt(0, levels[j + 1].z(0), 1); if (q[2] - p[2] < 1e-6) continue; b.with(sty(j + 1), () => b.quad([-p[0], p[1], p[2]], p, q, [-q[0], q[1], q[2]])); }
    if (inner && hi) b.with({ c: inner, mat: MAT.MATTE }, () => { for (const s of [1, -1]) b.grid(T.filter((t) => bw(t) > 0.3).map((t) => { const z = zd(t), m = (zz) => { const p = pt(t, zz, s); return [p[0] - s * 0.06, p[1] - (t > 0.97 ? 0.08 : 0), zz]; }; return s > 0 ? [m(z), m(top(t))] : [m(top(t)), m(z)]; }), { rev: true }); });
    // decks, split where the level jumps
    const cuts = [0, ...(poop != null ? [poopAt] : []), ...(fore != null ? [foreAt] : []), 1];
    b.with({ c: deckC, mat: deckMat }, () => { for (let i = 0; i < cuts.length - 1; i++) { const e = 1e-6, a = cuts[i], z = cuts[i + 1], ps = T.filter((t) => t >= a - 1e-9 && t <= z + 1e-9).map((t) => { const u = clamp(t, a + (i && fore != null && i === cuts.length - 2 ? 0 : e), z - (i < cuts.length - 2 ? e : 0)), zz = zd(u), p = pt(u, zz, 1); const w = Math.max(0, p[0] - 0.02); return [[-w, p[1], zz], [w, p[1], zz]]; }); b.grid(ps); } });
    const bulkhead = (t, z0, z1, f) => { const p = pt(t - (f ? 1e-6 : -1e-6), z0, 1), q = pt(t, z1, 1), w0 = p[0], w1 = q[0] * 0.998, y = p[1] + (f ? -0.05 : 0.05), y1 = q[1]; b.with({ c: cT, ...HOUSE }, () => (f ? b.quad([-w0, y, z0], [w0, y, z0], [w1, y1, z1], [-w1, y1, z1]) : b.quad([w0, y, z0], [-w0, y, z0], [-w1, y1, z1], [w1, y1, z1]))); };
    if (fore != null) bulkhead(foreAt, zd(foreAt - 1e-6), zd(foreAt), true); if (poop != null) bulkhead(poopAt, zd(poopAt + 1e-6), zd(poopAt), false);
    if (bulb && hi) b.with({ c: boot, mat: MAT.HULL }, () => { const y0 = yB(0) - L * 0.02, at = b.v.length; b.lathe([0, y0, -bulb * 0.74], [0, 1, 0.04], [[0, bulb * 0.9], [L * 0.02, bulb], [L * 0.03, bulb * 0.86], [L * 0.036, bulb * 0.5], [L * 0.038, 0]], x2 ? 18 : 10, { squash: [0.9, 1] }); for (let i = at; i < b.v.length; i++) b.v[i].p[2] = Math.max(b.v[i].p[2], -0.3); }); // only what shows above the water
    /** t of a point y at height z, half width there, deck height there */
    const tAt = (y, z) => { let t = clamp(y / L + 0.5); for (let i = 0; i < 6; i++) { const e = clamp(z / top(t)); t = clamp((y - yS(e)) / (yB(e) - yS(e))); } return t; };
    const H = { L, B, o, zd: (y) => zd(clamp(y / L + 0.5)), top: (y) => top(clamp(y / L + 0.5)), w: (y, z) => { const zz = z ?? zd(clamp(y / L + 0.5)); return width(tAt(y, zz), clamp(zz / top(tAt(y, zz)))); }, pt, tAt, T,
      stem: (z) => yB(clamp(z / top(1))), stern: (z) => yS(clamp(z / top(0))) };
    /** mark on both sides of the hull, following its shape */
    H.mark = (y, z, w, ht, col, st = {}) => { for (const s of [1, -1]) { const p = (yy, zz) => [s * (H.w(yy, zz) + 0.05), yy, zz], q = [p(y - w / 2, z - ht / 2), p(y + w / 2, z - ht / 2), p(y + w / 2, z + ht / 2), p(y - w / 2, z + ht / 2)]; b.with({ c: col, mat: MAT.PAINT, flags: FLAG.DECAL, ...st }, () => b.poly(s > 0 ? q : q.reverse())); } };
    /** rail along the deck edge between two stations (fractions of the length) */
    H.rail = (t0, t1, opt = {}) => { if (!x2) return; const n = Math.max(2, Math.round((t1 - t0) * 34)); for (const s of [1, -1]) k.rail(Array.from({ length: n + 1 }, (_, i) => { const t = lerp(t0, t1, i / n), z = top(t), p = pt(t, z, s); return [p[0] - s * 0.12, p[1], z]; }), opt); };
    if (x2) { // draught marks, load line, chocks
      const zt = deck * 0.72;
      for (const y of [H.stem(0) - L * 0.035, 0, H.stern(0) + L * 0.055]) for (let z = bootZ + 0.5, i = 0; z < Math.min(zt, bootZ + 7) && L > 60; z += 0.5, i++) H.mark(y, z, i % 2 ? 0.28 : 0.55, 0.16, C.white);
      if (L > 60) { H.mark(-2.2, deck * 0.55, 1.1, 0.1, C.white); H.mark(L * 0.33, bootZ + deck * 0.3, 0.9, 0.9, C.white); H.mark(L * 0.33, bootZ + deck * 0.3, 0.5, 0.5, cT); }
    }
    return H;
  };
  /** anchors housed in pockets either side of the bow */
  k.anchors = (H, { y, z, s = 1 }) => {
    if (!hi) return;
    for (const e of [1, -1]) {
      const w = H.w(y, z), p = [e * (w + 0.12 * s), y, z], q = (dy, dz, o = 0) => [e * (H.w(y + dy, z + dz) + 0.06 + o), y + dy, z + dz];
      b.with({ c: C.soot, mat: MAT.MATTE, flags: FLAG.DECAL }, () => { const r = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => q(Math.cos(i * 0.7854) * 1.5 * s, Math.sin(i * 0.7854) * 1.5 * s)); b.poly(e > 0 ? r : r.reverse()); });
      if (x2) b.with({ c: C.dark, mat: MAT.MATTE }, () => { bar([p[0], y, z + 1.0 * s], [p[0] + e * 0.1, y, z - 1.0 * s], 0.32 * s, true); b.box(p[0] + e * 0.05, y, z - 1.05 * s, 0.5 * s, 2.0 * s, 0.45 * s); for (const d of [1, -1]) bar([p[0] + e * 0.12, y + d * 0.8 * s, z - 1.0 * s], [p[0] + e * 0.2, y + d * 1.05 * s, z + 0.1 * s], 0.3 * s, true); });
    }
  };

  // ---- foam ---------------------------------------------------------------
  /** Flat sheets at the waterline; strength 0..1 goes in v.ao. */
  k.foam = (H, { bow = 1, wake = 1, arms = 1, wakeW = 1, len = 1.7 } = {}) => {
    const { L, B } = H, z = 0.06, h = B / 2, col = hex("#f4f8f8");
    const sheet = (rows, f) => { const at = b.v.length; b.with({ c: col, mat: MAT.FOAM }, () => b.grid(rows)); const nv = rows[0].length; for (let i = at; i < b.v.length; i++) { b.v[i].n = [0, 0, 1]; b.v[i].ao = clamp(f(Math.floor((i - at) / nv), (i - at) % nv)); } };
    const y0 = H.stem(0) + L * 0.004, y1 = H.stern(0), nS = [5, 16, 44][lod], nD = [3, 5, 9][lod], reach = Math.max(B * 0.62, L * 0.075);
    for (const s of [1, -1]) { // along the side: the bow wave peels off and leaves scraps against the plating
      const rows = [], F = [];
      for (let i = 0; i <= nS; i++) {
        const u = (i / nS) ** 1.35, y = lerp(y0, y1, u), w = Math.max(0, H.w(Math.min(y, H.stem(0) - 0.01), 0.02) - 0.15), out = reach * Math.min(1, 0.05 + u * 2.6), crest = out * (0.30 + 0.32 * smooth(0, 0.5, u)), r = [], g = [];
        for (let j = 0; j <= nD; j++) {
          const d = out * (j / nD) ** 1.15, q = (d - crest) / (out * 0.30);
          r.push([s * (w + d), y - d * 0.12, z]);
          const front = Math.exp(-q * q) * 0.98 * bow * Math.exp(-u * 3.4) * smooth(-0.02, 0.05, u + 0.02), side = Math.exp(-d / (reach * 0.16)) * (0.62 * Math.exp(-u * 1.1) + 0.30 * wake * smooth(0.6, 1, u)), patch = 0.36 * bow * Math.exp(-(((u - 0.42) / 0.26) ** 2)) * Math.exp(-q * q * 0.7);
          g.push(j === nD ? 0 : Math.min(1, front * 0.92 + side + patch));
        }
        rows.push(r); F.push(g);
      }
      sheet(rows, (i, j) => F[i][j]);
    }
    { // churned water astern
      const n = [4, 10, 26][lod], m = [4, 6, 10][lod], rows = [], F = [];
      for (let i = 0; i <= n; i++) {
        const u = (i / n) ** 1.4, y = y1 + L * 0.004 - u * L * len, w = h * wakeW * (0.86 + 0.75 * u ** 0.6), r = [], g = [];
        for (let j = 0; j <= m; j++) { const e = (j / m) * 2 - 1; r.push([e * w, y, z]); const edge = 1 - Math.abs(e) ** 2.4, twin = 0.76 + 0.24 * Math.exp(-(((Math.abs(e) - 0.55) / 0.25) ** 2)); g.push(edge * twin * wake * (0.80 * Math.exp(-u * 3.6) + 0.22) * (1 - u) ** 0.8); }
        rows.push(r); F.push(g);
      }
      sheet(rows, (i, j) => F[i][j]);
    }
    if (arms && hi) for (const s of [1, -1]) { // diverging waves off the bow: short crests in echelon
      const n = [2, 4, 9][lod], tan = 0.34;
      for (let i = 0; i < n; i++) {
        const u = (i + 0.6) / n, y = y0 - L * (0.10 + 0.95 * u), xx = h * 0.95 + reach * 0.75 + (0.10 + 0.95 * u) * L * tan * 0.5, ln = L * lerp(0.10, 0.17, u), wd = L * lerp(0.012, 0.022, u), f = 0.36 * arms * (1 - u) ** 0.9 + 0.04;
        const rows = [], nn = [2, 3, 5][lod]; for (let q = 0; q <= nn; q++) { const e = q / nn - 0.5, cx = s * (xx + e * ln * 0.55), cy = y - e * ln * 0.84; rows.push([-1, 0, 1].map((v) => [cx + s * v * wd * 0.84, cy + v * wd * 0.55, z])); }
        sheet(rows, (a, c2) => (c2 === 1 ? f * (1 - Math.abs(a / nn * 2 - 1) ** 2) : 0));
      }
    }
  };

  // ---- houses -------------------------------------------------------------
  /** windows on a wall; a -> e along the wall, n outward (unit), zc centre height */
  k.windows = (a, e, n, zc, { w = 0.8, h = 0.9, step = 2.4, round = false, frame = true, c = C.glass } = {}) => {
    const len = Math.hypot(e[0] - a[0], e[1] - a[1]), d = dir([a[0], a[1], 0], [e[0], e[1], 0]), cnt = Math.max(1, Math.floor(len / step));
    if (lod === 0) { const p = (u, z) => [a[0] + d[0] * u + n[0] * 0.05, a[1] + d[1] * u + n[1] * 0.05, z]; b.with({ c, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => b.quad(p(len * 0.05, zc - h * 0.3), p(len * 0.95, zc - h * 0.3), p(len * 0.95, zc + h * 0.3), p(len * 0.05, zc + h * 0.3))); return; }
    for (let i = 0; i < cnt; i++) {
      const u = (i + 0.5) / cnt * len, p = (du, dz, o) => [a[0] + d[0] * (u + du) + n[0] * o, a[1] + d[1] * (u + du) + n[1] * o, zc + dz];
      if (round && x2) { const ring = (r, o) => [0, 1, 2, 3, 4, 5, 6, 7].map((q) => p(Math.cos(q * 0.7854 + 0.39) * r, Math.sin(q * 0.7854 + 0.39) * r, o)); b.with({ c: C.steel, mat: MAT.MATTE, flags: FLAG.DECAL }, () => b.poly(ring(w * 0.62, 0.025))); b.with({ c, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => b.poly(ring(w * 0.48, 0.05))); continue; }
      if (frame && x2) b.with({ c: C.steel, mat: MAT.MATTE, flags: FLAG.DECAL }, () => b.quad(p(-w / 2 - 0.09, -h / 2 - 0.09, 0.025), p(w / 2 + 0.09, -h / 2 - 0.09, 0.025), p(w / 2 + 0.09, h / 2 + 0.09, 0.025), p(-w / 2 - 0.09, h / 2 + 0.09, 0.025)));
      b.with({ c, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => b.quad(p(-w / 2, -h / 2, 0.05), p(w / 2, -h / 2, 0.05), p(w / 2, h / 2, 0.05), p(-w / 2, h / 2, 0.05)));
    }
  };
  /** Deckhouse of several decks. setA/setF/setS: how far each deck steps in at
   *  the after end, the front and the sides. Returns the top. */
  k.house = ({ y0, y1, w, z, decks, dh = 2.8, c = C.white, setA = 0, setF = 0, setS = 0, over = 0.7, win = 2.6, winH = 0.8, winW = 0.7, roof = C.green, front = true, back = true, sides = true, rails = true, doors = true, round = false, x = 0 }) => {
    for (let i = 0; i < decks; i++) {
      const a = y0 + setA * i, e = y1 - setF * i, h = w / 2 - setS * i, z0 = z + dh * i, z1 = z0 + dh, zc = z0 + dh * 0.6, last = i === decks - 1;
      if (lod === 0 && !last && !setA && !setF && !setS) { if (i === 0) b.with({ c, ...HOUSE }, () => k.block(x - h, x + h, a, e, z0, z + dh * (decks - 1), false)); } else b.with({ c, ...HOUSE }, () => k.block(x - h, x + h, a, e, z0, z1, false));
      const po = { w: winW, h: winH, step: win, round };
      if (front) k.windows([x + h - 0.4, e], [x - h + 0.4, e], [0, 1], zc, po); if (sides) { k.windows([x + h, a + 0.5], [x + h, e - 0.5], [1, 0], zc, po); k.windows([x - h, e - 0.5], [x - h, a + 0.5], [-1, 0], zc, po); }
      if (back && hi) k.windows([x - h + 0.6, a], [x + h - 0.6, a], [0, -1], zc, { ...po, step: win * 1.6 });
      if (doors && x2) b.with({ c: C.galv, mat: MAT.MATTE, flags: FLAG.DECAL }, () => { for (const s of [1, -1]) { const X = x + s * (h + 0.03), yy = a + 1.4; const q = [[X, yy - 0.4, z0 + 0.15], [X, yy + 0.4, z0 + 0.15], [X, yy + 0.4, z0 + 2.05], [X, yy - 0.4, z0 + 2.05]]; b.poly(s > 0 ? q : q.reverse()); } });
      // the deck above, standing proud of the walls
      const o = over, th = 0.22;
      if (lod === 0) { if (last) b.with({ c: roof, mat: MAT.DECK }, () => b.quad([x - h, a, z1], [x + h, a, z1], [x + h, e, z1], [x - h, e, z1])); continue; }
      const X0 = x - h - o, X1 = x + h + o, Y0 = a - o * 1.6, Y1 = e + o * 0.35;
      b.with({ c, ...HOUSE }, () => { k.block(X0, X1, Y0, Y1, z1 - th, z1, false); b.quad([X1, Y0, z1 - th], [X0, Y0, z1 - th], [X0, Y1, z1 - th], [X1, Y1, z1 - th]); });
      b.with({ c: roof, mat: MAT.DECK }, () => b.quad([X0, Y0, z1], [X1, Y0, z1], [X1, Y1, z1], [X0, Y1, z1]));
      if (rails && o > 0.4) { const i0 = 0.1; k.rail([[X0 + i0, Y1 - i0, z1], [X0 + i0, Y0 + i0, z1], [X1 - i0, Y0 + i0, z1], [X1 - i0, Y1 - i0, z1]], { step: 1.8 }); if (!last && x2) k.stair([X1 - 0.7 - (i % 2 ? 2 * (h + o) - 1.4 : 0), Y0 + 0.9 + o, z0], [X1 - 0.7 - (i % 2 ? 2 * (h + o) - 1.4 : 0), Y0 + 0.9 + o + dh * 0.9, z1], 0.7); }
    }
    return z + dh * decks;
  };
  /** Wheelhouse with raked windows all round. wing = full width across the
   *  bridge wings; closed = the wings are glazed in too. Returns roof height. */
  k.bridge = ({ y0, y1, w, z, h = 2.9, wing = 0, wingL = 3, closed = false, c = C.white, roof = C.green, lean = 0.42, pane = 1.5, sill = 1.05, head = 2.35, back = true, x = 0, aftGlass = 0.65, curve = 0 }) => {
    const hw = w / 2, z0 = z + sill, z1 = z + head, L0 = lean;
    const ring = (grow) => { // plan of the glass line, front bowed forward a little
      const f = y1 + grow, a = y0 - (back ? 0 : grow), n = curve && hi ? (x2 ? 8 : 4) : 1, pts = [[hw + grow, a]];
      for (let i = 0; i <= n; i++) { const u = 1 - 2 * i / n; pts.push([u * (hw + grow), f + curve * (1 - u * u)]); }
      pts.push([-hw - grow, a]); return pts.map(([p, q]) => [x + p, q]);
    };
    const lo = ring(0), up = ring(L0);
    b.with({ c, ...HOUSE }, () => {
      for (let i = 0; i < lo.length - 1; i++) { b.quad([...lo[i], z], [...lo[i + 1], z], [...lo[i + 1], z0], [...lo[i], z0]); b.quad([...lo[i], z0], [...lo[i + 1], z0], [...up[i + 1], z1], [...up[i], z1]); b.quad([...up[i], z1], [...up[i + 1], z1], [...up[i + 1], z + h], [...up[i], z + h]); }
      const p = lo[lo.length - 1], q = lo[0]; b.quad([...p, z], [...q, z], [...q, z + h], [...p, z + h]);
    });
    for (let i = 0; i < lo.length - 1; i++) {
      const A = lo[i], E = lo[i + 1], A1 = up[i], E1 = up[i + 1], len = Math.hypot(E[0] - A[0], E[1] - A[1]), side = i === 0 || i === lo.length - 2, n = lod === 0 ? 1 : Math.max(1, Math.round(len / pane)), d = dir([...A, 0], [...E, 0]), nn = [d[1], -d[0]];
      const g = (u, v) => { const p = [lerp(A[0], E[0], u), lerp(A[1], E[1], u)], q = [lerp(A1[0], E1[0], u), lerp(A1[1], E1[1], u)]; return [lerp(p[0], q[0], v) + nn[0] * 0.05, lerp(p[1], q[1], v) + nn[1] * 0.05, lerp(z0, z1, v)]; };
      for (let j = 0; j < n; j++) { const m = lod ? 0.085 / pane : 0.02, u0 = (j + m) / n, u1 = (j + 1 - m) / n; if (side && (i === 0 ? u0 < 1 - aftGlass : u1 > aftGlass)) continue; b.with({ c: C.glass, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => b.quad(g(u0, 0.05), g(u1, 0.05), g(u1, 0.94), g(u0, 0.94))); }
    }
    const e = L0 + 0.35, zt = z + h; // roof with an eyebrow over the glass
    const rp = [[x - hw - e, y0 - 0.5], [x + hw + e, y0 - 0.5], ...ring(e).slice(1, -1)];
    b.with({ c, ...HOUSE }, () => { for (let i = 0; i < rp.length; i++) { const p = rp[i], q = rp[(i + 1) % rp.length]; b.quad([...p, zt - 0.05], [...q, zt - 0.05], [...q, zt + 0.22], [...p, zt + 0.22]); } if (hi) b.poly([...rp].reverse().map((p) => [...p, zt - 0.05])); });
    b.with({ c: roof, mat: MAT.DECK }, () => b.poly(rp.map((p) => [...p, zt + 0.22])));
    k.rail([...rp.slice(1), rp[0], rp[1]].map(([p, q]) => [x + (p - x) * 0.97, y0 + (q - y0) * 0.95, zt + 0.22]), { step: 1.6, bars: 2 });
    if (wing > w + 1) k.wingAt = [wing / 2, y1 - 0.6, z + 0.7];
    if (wing > w + 1) for (const s of [1, -1]) {
      const a = x + s * hw, t = x + s * wing / 2, f = y1 + 0.1, r = y1 - wingL, m = (p, q) => [Math.min(p, q), Math.max(p, q)], [X0, X1] = m(a, t);
      b.with({ c, ...HOUSE }, () => { k.block(X0, X1, r, f, z - 0.45, z, false); b.quad([X1, r, z - 0.45], [X0, r, z - 0.45], [X0, f, z - 0.45], [X1, f, z - 0.45]); if (closed) { k.block(X0, X1, r, f, z, z + h, false); } else { k.block(X0, X1, f - 0.12, f, z, z + 1.15); const [T0, T1] = m(t, t - s * 0.12); k.block(T0, T1, r, f, z, z + 1.15); } });
      b.with({ c: roof, mat: MAT.DECK }, () => b.quad([X0, r, z + 0.01], [X1, r, z + 0.01], [X1, f - 0.1, z + 0.01], [X0, f - 0.1, z + 0.01]));
      if (closed) {
        b.with({ c, ...HOUSE }, () => k.block(X0 - (s < 0 ? 0.3 : 0), X1 + (s > 0 ? 0.3 : 0), r - 0.3, f + 0.5, z + h - 0.05, z + h + 0.2)); const o = { w: pane * 0.86, h: 1.25, step: pane, frame: false };
        k.windows(s > 0 ? [t, f + 0.02] : [a, f + 0.02], s > 0 ? [a, f + 0.02] : [t, f + 0.02], [0, 1], z + 1.7, o); k.windows(s > 0 ? [t, r + 0.2] : [t, f - 0.2], s > 0 ? [t, f - 0.2] : [t, r + 0.2], [s, 0], z + 1.7, o); k.windows(s > 0 ? [a, r] : [t, r], s > 0 ? [t, r] : [a, r], [0, -1], z + 1.7, o);
      } else { k.rail([[a, r + 0.1, z], [t - s * 0.1, r + 0.1, z]]); if (x2) b.with({ c, ...HOUSE }, () => { b.box(t - s * 0.7, f - 0.8, z + 0.6, 0.7, 0.7, 1.2); bar([a, f - 1, z - 2.6], [lerp(a, t, 0.75), f - 1, z - 0.4], 0.25, true); }); }
    }
    return zt + 0.22;
  };

  /** radar mast on the wheelhouse roof */
  k.mast = (y, z, h, { x = 0, s = 1, dome = true, c = C.white, yard = 0.55, scanners = 2, lattice = false } = {}) => {
    b.with({ c, mat: MAT.PAINT }, () => {
      if (lod === 0) { bar([x, y, z], [x, y, z + h], 0.6 * s, true); b.box(x, y + 0.5 * s, z + h * 0.6, 3.6 * s, 0.4 * s, 0.4 * s); return; }
      if (lattice) { for (const [i, j] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) bar([x + i * 1.1 * s, y + j * 1.1 * s, z], [x + i * 0.35 * s, y + j * 0.35 * s, z + h * 0.8], 0.18 * s, x2); const n = x2 ? 6 : 3; for (let q = 0; q < n; q++) { const u = (q + 0.2) / n * 0.8, v = (q + 1) / n * 0.8, r = lerp(1.1, 0.35, u / 0.8) * s, r2 = lerp(1.1, 0.35, v / 0.8) * s; for (const [i, j, m, o] of [[1, 1, 1, -1], [1, -1, -1, -1], [-1, -1, -1, 1], [-1, 1, 1, 1]]) { bar([x + i * r, y + j * r, z + h * u], [x + m * r2, y + o * r2, z + h * v], 0.1 * s); } } bar([x, y, z + h * 0.78], [x, y, z + h], 0.2 * s, x2); }
      else { b.cyl([x, y, z], [x, y - h * 0.04, z + h], 0.42 * s, x2 ? 10 : 6, true, 0.16 * s); if (x2) for (const e of [1, -1]) bar([x + e * 1.2 * s, y - 1.4 * s, z], [x, y - h * 0.02, z + h * 0.62], 0.16 * s, true); }
      for (let i = 0; i < scanners; i++) { const zz = z + h * (0.46 + 0.22 * i), yy = y + (0.9 - i * 0.2) * s; b.box(x, yy - 0.2 * s, zz - 0.25 * s, 1.5 * s, 1.7 * s, 0.12 * s); b.cyl([x, yy + 0.2 * s, zz - 0.2 * s], [x, yy + 0.2 * s, zz + 0.25 * s], 0.24 * s, 6); b.box(x, yy + 0.2 * s, zz + 0.38 * s, (i ? 2.6 : 3.8) * s, 0.28 * s, 0.26 * s); if (x2) k.rail([[x - 0.75 * s, yy - 0.95 * s, zz - 0.2 * s], [x + 0.75 * s, yy - 0.95 * s, zz - 0.2 * s]], { h: 0.8 * s, bars: 2, step: 0.8 }); }
      bar([x - h * yard * 0.5, y - 0.1, z + h * 0.84], [x + h * yard * 0.5, y - 0.1, z + h * 0.84], 0.12 * s, x2);
      if (x2) { for (const e of [-1, -0.6, 0.6, 1]) bar([x + e * h * yard * 0.48, y - 0.1, z + h * 0.84], [x + e * h * yard * 0.48, y - 0.1, z + h * (0.98 + 0.12 * Math.abs(e))], 0.05); bar([x, y, z + h], [x, y, z + h * 1.22], 0.05); for (const e of [0.5, 0.66, 0.76, 0.9]) b.box(x, y + 0.42 * s, z + h * e, 0.26, 0.26, 0.34, C.dark); }
    });
    if (hi && dome) b.with({ c: C.white, mat: MAT.PAINT }, () => { for (const [i, r] of [[1, 0.75], [-1, 0.5]]) { const X = x + i * 2.6 * s; b.cyl([X, y - 1.5 * s, z], [X, y - 1.5 * s, z + 1.2 * s], 0.18 * s, 6); b.ball([X, y - 1.5 * s, z + (1.2 + r * 0.8) * s], r * s, x2 ? 14 : 6); } });
    if (x2) b.with({ c: C.white, mat: MAT.MATTE }, () => { for (const i of [-1, 1]) for (const j of [0, 1]) bar([x + i * (3.6 + j) * s, y - (0.4 + j * 2) * s, z], [x + i * (3.6 + j) * s, y - (0.4 + j * 2) * s, z + (4.5 - j) * s], 0.05); });
  };

  /** funnel casing: rounded box, colour band, louvres, uptakes */
  k.funnel = ({ x = 0, y, z, w, l, h, c = C.white, band = null, bandAt = [0.5, 0.82], top = C.soot, taper = 0.9, lean = -0.05, pipes = 3, louvres = true, sq = 4 }) => {
    const n = [6, 12, 24][lod], ring = (u) => { const q = lerp(1, taper, u); return Array.from({ length: n }, (_, i) => { const a = (i + 0.5) / n * Math.PI * 2, C1 = Math.cos(a), S1 = Math.sin(a), r = (Math.abs(C1) ** sq + Math.abs(S1) ** sq) ** (-1 / sq); return [x + C1 * r * w / 2 * q, y + S1 * r * l / 2 * q + lean * h * u, z + h * u]; }); };
    const lv = [[0, c]]; if (band) lv.push([bandAt[0], c], [bandAt[0], band], [bandAt[1], band], [bandAt[1], c]); lv.push([0.93, c], [0.93, top], [1, top]);
    b.with({ ...HOUSE }, () => b.grid(lv.map(([u]) => ring(u)), { wrapV: true, styleAt: (i) => ({ c: lv[i][1], ...HOUSE }) }));
    b.with({ c: C.black, mat: MAT.MATTE }, () => b.poly(ring(0.97)));
    if (!hi) return;
    b.with({ c: C.soot, mat: MAT.METAL }, () => { for (let i = 0; i < pipes; i++) { const u = pipes > 1 ? i / (pipes - 1) - 0.5 : 0, r = Math.min(w, l) * (i === 0 ? 0.13 : 0.085), X = x + (i % 2 ? 0.16 : -0.12) * w, Y = y + lean * h + u * l * 0.52, z0 = z + h * 0.97; b.cyl([X, Y, z0], [X, Y - 0.25 * r, z0 + h * 0.10 + 0.9], r, x2 ? 12 : 6, true); } });
    if (x2 && louvres) for (const s of [1, -1]) for (let q = 0; q < 2; q++) { const yy = y + (q ? 0.18 : -0.2) * l, X = x + s * (w / 2 * lerp(1, taper, 0.25) + 0.04), zz = z + h * 0.12, H1 = Math.min(h * 0.26, 3); b.with({ c: C.dark, mat: MAT.MATTE, flags: FLAG.DECAL }, () => b.quad([X, yy - l * 0.13, zz], [X, yy + l * 0.13, zz], [X, yy + l * 0.13, zz + H1], [X, yy - l * 0.13, zz + H1])); b.with({ c, mat: MAT.MATTE }, () => { for (let r = 0; r < 6; r++) b.quad([X, yy - l * 0.13, zz + H1 * (r + 0.1) / 6], [X, yy + l * 0.13, zz + H1 * (r + 0.1) / 6], [X + s * 0.14, yy + l * 0.13, zz + H1 * (r + 0.6) / 6], [X + s * 0.14, yy - l * 0.13, zz + H1 * (r + 0.6) / 6]); }); }
    if (x2) { const r = ring(1).filter((_, i) => i % 3 === 0); k.rail([...r, r[0]].map((p) => [x + (p[0] - x) * 0.96, y + lean * h + (p[1] - y - lean * h) * 0.96, p[2]]), { h: 0.9, bars: 2, step: 3 }); bar([x - w * 0.2, y - l / 2 * 0.96 + lean * h * 0.5, z], [x - w * 0.2, y - l / 2 * taper + lean * h, z + h], 0.4); }
  };

  // ---- boats, cranes, deck gear --------------------------------------------
  /** enclosed lifeboat lying along y, optionally under davits (inboard side s) */
  k.boat = (x, y, z, { l = 7, c = C.orange, low = c, davit = 0, open = false } = {}) => {
    if (!hi) return;
    const n = x2 ? 12 : 6, m = x2 ? 9 : 4, rows = [];
    for (let i = 0; i <= m; i++) { const u = i / m, f = Math.max(0.02, Math.sin(Math.PI * clamp(u, 0.02, 0.98)) ** 0.42), hw = l * 0.165 * f; rows.push(Array.from({ length: n }, (_, j) => { const a = j / n * Math.PI * 2 - Math.PI / 2, s = Math.sin(a), cc = Math.cos(a), up = s > 0 ? (open ? 0.05 : 0.17) : 0.16; return [x + cc * hw * (s > 0.5 ? 0.86 : 1), y - l / 2 + u * l, z + s * l * up * (s > 0 ? f ** 0.8 : f ** 0.6)]; })); }
    b.with({ c, mat: MAT.PAINT }, () => b.grid(rows, { wrapV: true, rev: true, capStart: true, capEnd: true, styleAt: (i, j) => ({ c: Math.sin(j / n * Math.PI * 2 - Math.PI / 2) > -0.1 ? c : low }) }));
    if (x2 && open) { b.with({ c: C.black, mat: MAT.TYRE }, () => { for (const s of [1, -1]) b.cyl([x + s * l * 0.14, y - l * 0.46, z + 0.04 * l], [x + s * l * 0.13, y + l * 0.3, z + 0.05 * l], l * 0.035, 10); }); b.with({ c: C.offwhite, mat: MAT.PAINT }, () => { b.box(x, y - l * 0.05, z + l * 0.1, l * 0.1, l * 0.1, l * 0.14); b.box(x, y - l * 0.2, z + l * 0.07, l * 0.1, l * 0.12, l * 0.08); }); b.with({ c: C.dark, mat: MAT.PAINT }, () => b.box(x, y - l * 0.48, z + l * 0.08, l * 0.07, l * 0.08, l * 0.15)); }
    if (x2 && !open) { b.with({ c: C.glass, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => { for (const s of [1, -1]) for (let i = -1; i <= 1; i++) { const X = x + s * l * 0.158; b.quad([X, y + i * l * 0.2 - 0.3, z + l * 0.05], [X, y + i * l * 0.2 + 0.3, z + l * 0.05], [X, y + i * l * 0.2 + 0.3, z + l * 0.095], [X, y + i * l * 0.2 - 0.3, z + l * 0.095]); } }); b.with({ c: C.black, mat: MAT.TYRE }, () => { for (const s of [1, -1]) ribbon([x + s * l * 0.168, y - l * 0.4, z + 0.05], [x + s * l * 0.168, y + l * 0.4, z + 0.05], 0.14, [0, 0, 1]); }); if (!open) b.with({ c, mat: MAT.PAINT }, () => b.box(x, y - l * 0.24, z + l * 0.2, l * 0.13, l * 0.16, l * 0.09)); }
    if (davit) b.with({ c: C.white, mat: MAT.PAINT }, () => { for (const e of [-0.32, 0.32]) { const yy = y + e * l, i = x - davit * l * 0.3, zt = z + l * 0.42; if (x2) { bar([i, yy, z - l * 0.25], [i, yy, zt - 0.2], 0.28, true); bar([i, yy, zt - 0.2], [x + davit * 0.2, yy, zt], 0.24, true); bar([x, yy, zt], [x, yy, z + l * 0.16], 0.06); bar([i, yy, z - l * 0.2], [x + davit * l * 0.12, yy, z - l * 0.17], 0.2, true); } else bar([i, yy, z - l * 0.25], [x, yy, zt], 0.25); } });
  };
  /** free-fall boat on its ramp over the stern */
  k.freefall = (y, z, { l = 7.5, x = 0, c = C.orange } = {}) => {
    if (!hi) { b.with({ c }, () => b.box(x, y, z + 1.5, 2.4, l, 2.2)); return; }
    b.at({ p: [x, y, z], y: [0, Math.cos(0.55), Math.sin(0.55)], z: [0, -Math.sin(0.55), Math.cos(0.55)] }, () => { k.boat(0, 0, 1.5, { l, c }); if (x2) b.with({ c: C.white, mat: MAT.PAINT }, () => { for (const s of [1, -1]) bar([s * 0.9, -l * 0.65, 0.2], [s * 0.9, l * 0.6, 0.2], 0.3, true); }); });
    if (x2) b.with({ c: C.white, mat: MAT.PAINT }, () => { for (const s of [1, -1]) { bar([x + s * 1.4, y + l * 0.45, z - 2.5], [x + s * 1.4, y + l * 0.45, z + 5.4], 0.32, true); bar([x + s * 1.4, y - l * 0.3, z - 2.5], [x + s * 1.4, y - l * 0.3, z - 0.6], 0.3, true); bar([x + s * 1.4, y + l * 0.45, z + 5.4], [x + s * 1.4, y - l * 0.6, z + 3.4], 0.28, true); } bar([x - 1.4, y - l * 0.6, z + 3.4], [x + 1.4, y - l * 0.6, z + 3.4], 0.28, true); });
  };
  /** cargo crane: pedestal, housing, cab, lattice or box jib, wires */
  k.crane = ({ x = 0, y, z, h, jib, az = 0, drop = 0.06, r = 1.2, c = C.buff, lattice = true, rest = true }) => {
    const f = [Math.sin(az), Math.cos(az)], s = [f[1], -f[0]], zh = z + h, P = (a, e, zz) => [x + f[0] * a + s[0] * e, y + f[1] * a + s[1] * e, zz], tip = zh + 1.4 - drop * jib;
    b.with({ c, mat: MAT.HULL, slot: SLOT.TAIL }, () => {
      b.cyl([x, y, z], [x, y, zh], r, [5, 8, 16][lod], false, r * 0.86);
      b.at({ p: [x, y, zh], x: [s[0], s[1], 0], y: [f[0], f[1], 0] }, () => { const q = r * 1.02, H = r * 2.9, P0 = [[q, -r * 1.35], [q, r * 1.0], [-q, r * 1.0], [-q, -r * 1.35]], P1 = [[q * 0.72, -r * 1.2], [q * 0.72, r * 0.1], [-q * 0.72, r * 0.1], [-q * 0.72, -r * 1.2]]; b.cyl([0, 0, -0.15], [0, 0, 0.12], r * 1.25, x2 ? 16 : 8);
        for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; b.quad([...P0[i], 0.1], [...P0[j], 0.1], [...P0[j], H * 0.55], [...P0[i], H * 0.55]); b.quad([...P0[i], H * 0.55], [...P0[j], H * 0.55], [...P1[j], H], [...P1[i], H]); } b.quad(...P1.map((p) => [...p, H]));
        if (x2) { b.box(q + r * 0.42, r * 0.75, r * 1.0, r * 0.84, r * 1.0, r * 1.25); b.with({ c: C.glass, mat: MAT.WINDOW, slot: 0, flags: FLAG.DECAL }, () => { const X = q + r * 0.86, y = r * 1.27; b.quad([X, r * 0.35, r * 0.75], [X, r * 1.15, r * 0.75], [X, r * 1.15, r * 1.5], [X, r * 0.35, r * 1.5]); b.quad([X - r * 0.06, y, r * 0.5], [q + r * 0.06, y, r * 0.5], [q + r * 0.06, y, r * 1.5], [X - r * 0.06, y, r * 1.5]); }); b.with({ c: C.dark, mat: MAT.MATTE, slot: 0, flags: FLAG.DECAL }, () => { b.quad([-q - 0.03, r * 0.3, r * 0.6], [-q - 0.03, -r * 0.9, r * 0.6], [-q - 0.03, -r * 0.9, r * 1.3], [-q - 0.03, r * 0.3, r * 1.3]); }); for (const e of [-0.4, 0.4]) bar([e * r, -r * 0.6, H], [e * r, -r * 0.4, r * 3.7], r * 0.22, true); bar([-0.5 * r, -r * 0.4, r * 3.65], [0.5 * r, -r * 0.4, r * 3.65], r * 0.26, true); } });
      if (!hi || !lattice) { b.with({}, () => { const w = r * 0.5; if (!hi) bar(P(r, 0, zh + r), P(jib, 0, tip), w, true); else for (const e of [-1, 1]) bar(P(r * 0.9, e * r * 0.6, zh + r), P(jib, e * r * 0.22, tip), w * 0.6, true); }); }
      else {
        const n = x2 ? Math.max(6, Math.round(jib / 2.4)) : 5, g = (u, e, v) => P(lerp(r, jib, u), e * lerp(r * 0.75, r * 0.3, u), lerp(zh + r * 0.8, tip, u) + v * lerp(r * 0.9, 0.35, Math.abs(u - 0.3)) * (u > 0.97 ? 0.4 : 1));
        for (const e of [-1, 1]) for (const v of [0, 1]) for (let i = 0; i < (x2 ? 4 : 1); i++) { const m = x2 ? 4 : 1; bar(g(i / m, e, v), g((i + 1) / m, e, v), 0.22, x2); }
        if (x2) for (let i = 0; i < n; i++) { const u = i / n, v = (i + 1) / n; for (const e of [-1, 1]) bar(g(u, e, i % 2), g(v, e, 1 - i % 2), 0.12); bar(g(u, -1, 1), g(v, 1, 1), 0.12); bar(g(v, -1, 0), g(v, 1, 0), 0.12); }
      }
    });
    if (x2) b.with({ c: C.soot, mat: MAT.MATTE }, () => { for (const e of [-0.35, 0.35]) bar(P(-r * 0.2, e, zh + r * 3.6), P(jib * 0.97, e * 0.6, tip + 0.4), 0.09); bar(P(jib, 0, tip), P(jib, 0, tip - Math.max(1.5, h * 0.22)), 0.09); b.box(...P(jib, 0, tip - Math.max(1.8, h * 0.24)), 0.6, 0.6, 0.9, C.yellow); });
  };
  /** knuckle or hose-handling crane, stowed */
  k.hose = ({ x = 0, y, z, h = 6, jib = 14, az = 0, c = C.white, r = 0.7 }) => {
    if (!hi) { b.with({ c }, () => bar([x, y, z], [x, y, z + h], r * 1.6, true)); return; }
    const f = [Math.sin(az), Math.cos(az)], P = (a, zz) => [x + f[0] * a, y + f[1] * a, zz];
    b.with({ c, ...HOUSE }, () => { b.cyl([x, y, z], [x, y, z + h], r, x2 ? 12 : 6, true, r * 0.8); b.box(x, y, z + h + 0.5, r * 2.2, r * 2.2, 1.2); bar(P(0, z + h + 0.9), P(jib * 0.55, z + h + 1.5), r * 0.9, true); bar(P(jib * 0.55, z + h + 1.5), P(jib, z + h * 0.96), r * 0.6, true); });
    if (x2) { b.with({ c: C.steel, mat: MAT.METAL }, () => bar(P(r, z + h * 0.7), P(jib * 0.34, z + h + 1.1), 0.22, true)); b.with({ c: C.soot, mat: MAT.MATTE }, () => { bar(P(jib, z + h * 0.96), P(jib, z + h * 0.6), 0.08); b.box(...P(jib, z + h * 0.56), 0.4, 0.4, 0.6); }); k.rail([0, 1, 2, 3, 4].map((i) => [x + Math.cos(i * 1.571 + 0.78) * r * 1.9, y + Math.sin(i * 1.571 + 0.78) * r * 1.9, z + h * 0.92]), { h: 0.9, bars: 2 }); }
  };
  /** upholstered seat or sunpad: base, cushions, back rest on side (dx, dy) */
  k.sofa = (x, y, z, sx, sy, h, { back = null, c = C.offwhite } = {}) => {
    if (!hi) return;
    b.with({ c: C.white, mat: MAT.PAINT }, () => b.box(x, y, z + h * 0.3, sx, sy, h * 0.6));
    const nx = x2 ? Math.max(1, Math.round(sx / 0.9)) : 1, ny = x2 ? Math.max(1, Math.round(sy / 0.9)) : 1, w = sx / nx, d = sy / ny;
    b.with({ c, mat: MAT.MATTE }, () => { for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) b.box(x - sx / 2 + (i + 0.5) * w, y - sy / 2 + (j + 0.5) * d, z + h * 0.8, w * 0.96, d * 0.96, h * 0.4); if (back) b.box(x + back[0] * (sx / 2 - 0.12), y + back[1] * (sy / 2 - 0.12), z + h * 1.35, back[0] ? 0.24 : sx, back[1] ? 0.24 : sy, h * 0.75); });
  };
  k.bollard = (x, y, z, s = 1, along = true) => { if (x2) b.with({ c: C.black, mat: MAT.MATTE }, () => { b.box(x, y, z + 0.06 * s, along ? 0.6 * s : 1.7 * s, along ? 1.7 * s : 0.6 * s, 0.12 * s); for (const e of [-0.5, 0.5]) { const p = [x + (along ? 0 : e * s), y + (along ? e * s : 0), z]; b.cyl(p, [p[0], p[1], z + 0.75 * s], 0.24 * s, 8); } }); };
  /** anchor windlass or mooring winch lying across the deck */
  k.winch = (x, y, z, s = 1, c = C.green) => {
    if (!hi) return;
    b.with({ c, mat: MAT.PAINT }, () => { b.box(x, y, z + 0.25 * s, 4.2 * s, 1.6 * s, 0.3 * s); b.cyl([x - 1.9 * s, y, z + 1.0 * s], [x + 1.9 * s, y, z + 1.0 * s], 0.3 * s, x2 ? 8 : 5); if (x2) for (const e of [-1.9, -0.55, 0.55, 1.9]) b.cyl([x + e * s, y, z + 1.0 * s], [x + (e + 0.12) * s, y, z + 1.0 * s], 0.85 * s, 14); b.box(x + 2.5 * s, y, z + 0.8 * s, 0.8 * s, 1.1 * s, 1.2 * s); });
    b.with({ c: C.rope, mat: MAT.WOOD }, () => { for (const e of x2 ? [-1.2, 1.25] : [0]) b.cyl([x + (e - 0.55) * s, y, z + 1.0 * s], [x + (e + 0.55) * s, y, z + 1.0 * s], 0.62 * s, x2 ? 12 : 6, false); });
  };
  k.vent = (x, y, z, h = 1.6, r = 0.35, c = C.white) => { if (x2) b.with({ c, mat: MAT.PAINT }, () => { b.cyl([x, y, z], [x, y, z + h], r * 0.6, 8, false); b.lathe([x, y, z + h - r * 0.3], [0, 0, 1], [[0, r * 0.7], [0.02, r], [r * 0.5, r], [r * 0.9, r * 0.5], [r, 0]], 10); }); };
  /** usual gear on a forecastle: windlasses, bollards, chocks, small mast */
  k.forecastle = (H, y, s = 1, { mastH = 8, c = C.green, wide = 0.42, mast = true } = {}) => {
    const z = H.zd(y), w = H.w(y);
    for (const e of [1, -1]) {
      k.winch(e * w * wide, y, z, s, c);
      if (x2) { b.with({ c: C.soot, mat: MAT.MATTE }, () => { bar([e * w * wide, y + 1 * s, z + 0.5 * s], [e * w * wide * 0.92, y + 5 * s, z + 0.12], 0.3 * s, true); b.cyl([e * w * wide * 0.92, y + 5.2 * s, z], [e * w * wide * 0.92, y + 5.2 * s, z + 0.4 * s], 0.7 * s, 10); });
        for (const q of [-5, 4, 9]) { const yy = y + q * s; if (yy < H.stem(z) - 2 * s) k.bollard(e * (H.w(yy) - 1.7 * s), yy, z, s); } k.vent(e * w * 0.2, y - 4 * s, z, 1.5 * s, 0.4 * s); k.vent(e * w * 0.7, y - 7 * s, z, 1.8 * s, 0.45 * s); }
    }
    if (x2) { b.with({ c, mat: MAT.PAINT }, () => b.box(0, y - 3.4 * s, z + 0.35 * s, 1.6 * s, 1.6 * s, 0.7 * s)); }
    if (mast) b.with({ c: C.white, mat: MAT.PAINT }, () => { const yy = y - 1 * s; if (!hi) { bar([0, yy, z], [0, yy, z + mastH], 0.5, true); return; } b.cyl([0, yy, z], [0, yy, z + mastH], 0.3 * s, x2 ? 10 : 5, true, 0.16 * s); if (x2) { b.box(0, yy, z + mastH * 0.72, 1.6, 1.2, 0.1); k.rail([[-0.8, yy + 0.6, z + mastH * 0.72], [0.8, yy + 0.6, z + mastH * 0.72]], { h: 0.9, bars: 2 }); b.box(0, yy + 0.3, z + mastH * 0.95, 0.35, 0.35, 0.45, C.dark); for (const e of [1, -1]) bar([e * 1.6 * s, yy - 1.6 * s, z], [0, yy, z + mastH * 0.6], 0.12 * s); } });
  };
  /** mooring deck at the stern */
  k.aftGear = (H, y0, s = 1, c = C.green) => { const y = Math.max(y0, H.stern(H.zd(y0)) + 4.4 * s), z = H.zd(y), w = H.w(y); for (const e of [1, -1]) { k.winch(e * w * 0.5, y, z, s * 0.9, c); k.bollard(e * (w - 1.6 * s), y - 2.5 * s, z, s); k.bollard(e * (w - 1.6 * s), y + 3 * s, z, s); k.bollard(e * w * 0.35, y - 3.2 * s, z, s, false); } };
  /** navigation lights: masthead white, green to starboard, red to port */
  k.lights = (y, z, hw, zs) => { const g = k.wingAt; const side = g ? [g[0] - 0.05, g[1], g[2]] : [hw, y - 1, zs]; b.with({ mat: MAT.LIGHT }, () => { const r = 0.045 + hw * 0.010; for (const [p, c] of [[[0, y, z], "#ffffff"], [side, "#2dff6a"], [[-side[0], side[1], side[2]], "#ff3b30"]]) b.with({ c: hex(c) }, () => b.ball(p, r, 4)); }); };
  /** tyre and rubber fendering along the deck edge */
  k.fender = (H, t0, t1, z, r = 0.3) => { if (!hi) return; b.with({ c: C.black, mat: MAT.TYRE }, () => { for (const s of [1, -1]) { const n = x2 ? 30 : 10, P = []; for (let i = 0; i <= n; i++) { const t = lerp(t0, t1, i / n), zz = z(t), p = H.pt(t, zz, s); P.push([[p[0], p[1], zz + r], [p[0] + s * r, p[1] + (t > 0.97 ? r * 0.7 : 0), zz], [p[0], p[1], zz - r]]); } b.grid(P); } }); };
  k.tyre = (x, y, z, r, s) => { if (!hi) return; b.with({ c: C.black, mat: MAT.TYRE }, () => { const n = x2 ? 14 : 7, q = x2 ? 6 : 4, P = []; for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2; P.push(Array.from({ length: q }, (_, j) => { const e = j / q * Math.PI * 2, R = r * (0.72 + 0.28 * Math.cos(e)); return [x + s * (0.28 * r * Math.sin(e) + 0.15), y + Math.cos(a) * R, z + Math.sin(a) * R]; })); } P.push(P[0]); b.grid(P, { wrapV: true, rev: s > 0 }); }); };

  // ---- cargo ---------------------------------------------------------------
  /** stacks of boxes: bays = [y0, y1, share of full height]; muted colours in the mix a real deck shows */
  k.containers = (H, bays, z0, tiers, { edge = 0.35, lash = true, seed = 7 } = {}) => {
    let sd = seed; const rnd = () => ((sd = (sd * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const PAL = ["#6b342d", "#6f372e", "#7a463a", "#2f4b68", "#2c4560", "#46637d", "#3d5a4c", "#a9aaa4", "#b9b7ae", "#8f7345", "#523445", "#5f7f8e", "#5a5e61", "#84503a", "#2c3946", "#6e797d", "#9c5a36", "#64403a"].map(hex), pick = () => PAL[Math.floor(rnd() * PAL.length)];
    const st = (c) => ({ c, mat: MAT.CORR });
    for (const [y0, y1, frac = 1] of bays) {
      const zb = z0, wd = Math.min(H.w(y0, zb), H.w(y1, zb)) * 2 - edge * 2, n = Math.max(2, Math.floor(wd / 2.52)), T = Math.max(1, Math.round(tiers * frac)), tops = [], split = [];
      for (let i = 0; i < n; i++) { const e = i === 0 || i === n - 1; tops.push(Math.max(1, T - (rnd() < (e ? 0.12 : 0.3) ? 1 : 0) - (rnd() < 0.08 ? 1 : 0))); split.push(rnd() < 0.16); }
      const bx = (i) => (i - (n - 1) / 2) * 2.52;
      if (!hi) { const m = 2; for (let q = 0; q < m; q++) { const i0 = Math.floor(n * q / m), i1 = Math.floor(n * (q + 1) / m) - 1; b.with(st(pick()), () => k.block(bx(i0) - 1.22, bx(i1) + 1.22, y0, y1, zb, zb + T * 2.62)); } continue; }
      for (let i = 0; i < n; i++) for (let t = 0; t < tops[i]; t++) {
        const x = bx(i), c = pick(), a = zb + t * 2.62 + 0.04, e = a + 2.55, top = t === tops[i] - 1, near = t >= tops[i] - (x2 ? 3 : 1), cut = split[i] && x2;
        b.with(st(c), () => {
          const parts = cut ? [[y0, (y0 + y1) / 2 - 0.05], [(y0 + y1) / 2 + 0.05, y1]] : [[y0, y1]];
          parts.forEach(([p, q], w) => b.with(w ? st(pick()) : {}, () => {
            if (top) b.quad([x - 1.22, p, e], [x + 1.22, p, e], [x + 1.22, q, e], [x - 1.22, q, e]);
            for (const s of [1, -1]) if (t >= (tops[i + s] ?? 0)) { const X = x + s * 1.22; s > 0 ? b.quad([X, p, a], [X, q, a], [X, q, e], [X, p, e]) : b.quad([X, q, a], [X, p, a], [X, p, e], [X, q, e]); }
          }));
          if (near || frac < 1 && x2) { b.quad([x + 1.22, y1, a], [x - 1.22, y1, a], [x - 1.22, y1, e], [x + 1.22, y1, e]); b.quad([x - 1.22, y0, a], [x + 1.22, y0, a], [x + 1.22, y0, e], [x - 1.22, y0, e]); }
        });
        if (x2 && top && rnd() < 0.5) b.with({ c: C.galv, mat: MAT.METAL }, () => { for (const u of [-0.75, -0.25, 0.25, 0.75]) ribbon([x + u, y0 - 0.05, a + 0.15], [x + u, y0 - 0.05, e - 0.15], 0.06, [1, 0, 0]); });
      }
      const hw = n * 1.26 + 0.2, zl = zb + Math.max(1, T * 0.42) * 2.62; // lashing bridge abaft the bay
      if (lash) b.with({ c: C.steel, mat: MAT.PAINT }, () => {
        const y = y0 - 0.85;
        if (!x2) { b.box(0, y, (zb + zl) / 2, hw * 2, 0.4, zl - zb, hex("#474c50")); return; }
        for (let i = 0; i <= n; i++) bar([bx(i) - 1.26, y, zb - 1.2], [bx(i) - 1.26, y, zl], 0.24, true);
        for (let z = zb + 2.62; z <= zl + 0.1; z += 2.62) { b.box(0, y, z, hw * 2, 0.9, 0.12); k.rail([[-hw, y - 0.42, z], [hw, y - 0.42, z]], { h: 1, bars: 2, step: 5, c: C.steel }); }
      });
      if (hi) b.with({ c: hex("#6e4a3d"), mat: MAT.DECK }, () => { k.block(-hw + 1, hw - 1, y0 + 0.2, y1 - 0.2, zb - 1.6, zb - 0.02, false); });
    }
  };
  /** folding or side-rolling hatch cover on its coaming */
  k.hatch = (y, z, w, l, { c = hex("#7b4437"), h = 1.7, cov = 0.9, split = true, arm = 0.22 } = {}) => {
    b.with({ c, ...HOUSE }, () => k.block(-w / 2 + 0.5, w / 2 - 0.5, y - l / 2 + 0.5, y + l / 2 - 0.5, z, z + h, false));
    b.with({ c, mat: MAT.DECK }, () => { for (const s of split && hi ? [1, -1] : [0]) { const x0 = s === 0 ? -w / 2 : s > 0 ? 0.12 : -w / 2, x1 = s === 0 ? w / 2 : s > 0 ? w / 2 : -0.12; k.block(x0, x1, y - l / 2, y + l / 2, z + h, z + h + cov); if (x2) for (let q = 1; q < Math.round(l / 2.6); q++) { const yy = y - l / 2 + q * l / Math.round(l / 2.6); b.quad([x0 + 0.2, yy - 0.09, z + h + cov + 0.12], [x1 - 0.2, yy - 0.09, z + h + cov + 0.12], [x1 - 0.2, yy + 0.09, z + h + cov + 0.12], [x0 + 0.2, yy + 0.09, z + h + cov + 0.12]); b.quad([x0 + 0.2, yy - 0.09, z + h + cov], [x1 - 0.2, yy - 0.09, z + h + cov], [x1 - 0.2, yy - 0.09, z + h + cov + 0.12], [x0 + 0.2, yy - 0.09, z + h + cov + 0.12]); } } });
    if (x2) b.with({ c, mat: MAT.PAINT }, () => { for (const s of [1, -1]) { for (let yy = y - l / 2 + 1.2; yy < y + l / 2 - 0.8; yy += 2.4) { const X = s * (w / 2 - 0.5); b.tri(b.vert([X, yy, z]), b.vert([X + s * 0.7, yy, z]), b.vert([X, yy, z + h])); } for (const e of [-1, 1]) bar([s * w * 0.28, y + e * (l / 2 + 0.2), z + h * 0.4], [s * (w / 2 + w * arm), y + e * (l / 2 + 0.2), z + h * 0.4], 0.25, true); } });
  };
  /** fore-and-aft pipe with supports */
  k.pipe = (p, q, r, c = C.galv, seg) => { b.with({ c, mat: MAT.PAINT }, () => (hi ? b.cyl(p, q, r, seg ?? (x2 ? 8 : 5), false) : bar(p, q, r * 2, true))); };
  return k;
}
