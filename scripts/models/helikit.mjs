// HELIKIT — builds one helicopter from a side-view layout. Stations s are
// metres aft of the nose, heights z are metres above the ground it stands on,
// both read off published side drawings and scaled to the maker's lengths.
// Every shape here is our own; the types are laid out in helis.mjs.
import { Builder, FLAG, MAT, SLOT, V3, curve, hex, lerp } from "./meshkit.mjs";

const { sub, add, mul, cross, norm, dot } = V3;
const RAD = Math.PI / 180, sg = Math.sign, rint = (n) => Array.from({ length: n }, (_, i) => i);
const GLASS = hex("#131b25"), SEAL = hex("#23272c"), SEAM = hex("#5d646c"), DARK = hex("#15171a"), STEEL = hex("#8b9299"), GUN = hex("#4a4f56"), BLADE = hex("#33373c"), BLADEROOT = hex("#585e65"), TIP = hex("#e8c53a"), ALU = hex("#b9bfc6"), HOT = hex("#6f655b"), SKID = hex("#4d5258");
const num = (q) => (typeof q === "number" ? () => q : curve(q));

/** a skin lofted along the craft. top/bot/wid: knots [s, value]; nu, nl: how
 *  boxy the upper and lower half are (1 round, 0.5 nearly square); mid: how far
 *  up the widest point sits; x: centre line offset */
function skinOf(q) {
  const T = num(q.top), B = num(q.bot), W = num(q.wid), U = num(q.nu ?? 0.8), D = num(q.nl ?? 0.72), M = num(q.mid ?? 0.48), X = num(q.x ?? 0);
  const pt = (s, th, off = 0) => {
    const zt = T(s), zb = B(s), zm = zb + (zt - zb) * M(s), c = Math.cos(th), n = Math.sin(th), e = c > 0 ? U(s) : D(s);
    return [X(s) + (W(s) + off) * sg(n) * Math.abs(n) ** e, s, zm + (c > 0 ? zt - zm + off : zm - zb + off) * sg(c) * Math.abs(c) ** e];
  };
  const thAt = (s, z) => { let a = 0.004, c = Math.PI - 0.004; for (let i = 0; i < 26; i++) { const m = (a + c) / 2; if (pt(s, m)[2] > z) a = m; else c = m; } return (a + c) / 2; };
  const memo = new Map();
  const arcs = (s) => { const k = Math.round(s * 1000); let r = memo.get(k); if (!r) { r = [0]; let p = pt(s, 0); for (let i = 1; i <= 90; i++) { const w = pt(s, i * Math.PI / 90); r.push(r[i - 1] + Math.hypot(w[0] - p[0], w[2] - p[2])); p = w; } memo.set(k, r); } return r; };
  const arcOf = (s, th) => { const r = arcs(s), q = Math.min(89.999, th * 90 / Math.PI), i = Math.floor(q); return lerp(r[i], r[i + 1], q - i); };
  const thOf = (s, a) => { if (a < 0) return -thOf(s, -a); const r = arcs(s); if (a === 0) return 0; for (let i = 0; i < 90; i++) if (r[i + 1] >= a) return (i + (a - r[i]) / (r[i + 1] - r[i] || 1)) * Math.PI / 90; return Math.PI; };
  const ks = [q.top, q.bot, q.wid].flatMap((k) => (Array.isArray(k) ? k.map((p) => p[0]) : []));
  return { pt, thAt, arcOf, thOf, s0: Math.min(...ks), s1: Math.max(...ks), ks: [...new Set(ks)].sort((a, b) => a - b), top: T, bot: B, wid: W };
}

/** round the corners of a polygon */
function rounded(P, r, n) {
  if (!r) return P;
  return P.flatMap((p, i) => {
    const a = P[(i + P.length - 1) % P.length], b = P[(i + 1) % P.length], la = Math.hypot(a[0] - p[0], a[1] - p[1]), lb = Math.hypot(b[0] - p[0], b[1] - p[1]);
    const k = Math.min(p[2] ?? r, la * 0.48, lb * 0.48); if (k < 1e-3) return [p];
    const A = [p[0] + (a[0] - p[0]) * k / la, p[1] + (a[1] - p[1]) * k / la], B = [p[0] + (b[0] - p[0]) * k / lb, p[1] + (b[1] - p[1]) * k / lb];
    return rint(n + 1).map((j) => { const t = j / n, u = 1 - t; return [A[0] * u * u + 2 * p[0] * u * t + B[0] * t * t, A[1] * u * u + 2 * p[1] * u * t + B[1] * t * t]; });
  });
}
/** no edge longer than d */
const split = (P, d, closed = true) => P.flatMap((p, i) => { if (!closed && i === P.length - 1) return [p]; const q = P[(i + 1) % P.length], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / d)); return rint(n).map((j) => [lerp(p[0], q[0], j / n), lerp(p[1], q[1], j / n)]); });
const centre = (P) => { let A = 0, x = 0, y = 0; P.forEach((p, i) => { const q = P[(i + 1) % P.length], c = p[0] * q[1] - q[0] * p[1]; A += c; x += (p[0] + q[0]) * c; y += (p[1] + q[1]) * c; }); return [x / (3 * A), y / (3 * A), A / 2]; };

export function heliCraft(o) {
  const main = o.rotors ?? [o.rotor], scale = o.k ?? 1, L = o.over / scale; // k: layouts read off a drawing whose scale was off
  const off = main[0].D / 2 - main[0].s; // the first rotor's front tip is the foremost point
  const Ys = (s) => L / 2 - (s + off), z0 = o.z0 ?? 1.3;
  const make = (hi) => {
    const b = new Builder(), xh = hi === 2, lvl = (x, h, l) => (xh ? x : hi ? h : l);
    const col = { body: hex("#eef0f2"), ...(o.col ?? {}) }, P3 = (p) => [p[0], Ys(p[1]), p[2] - z0];
    const cyl = (a, q, r, n = lvl(14, 8, 5), caps = true, r2 = r) => b.cyl(P3(a), P3(q), r, n, caps, r2);
    const lathe = (p, d, prof, n = lvl(28, 16, 8), opt) => b.lathe(P3(p), [d[0], -d[1], d[2]], prof, n, opt);
    const ball = (p, r, n = lvl(14, 8, 5)) => b.ball(P3(p), r, n);
    const box = (s0, s1, x0, x1, z1, z2) => b.box((x0 + x1) / 2, Ys((s0 + s1) / 2), (z1 + z2) / 2 - z0, x1 - x0, s1 - s0, z2 - z1);
    const metal = (fn, c = GUN) => b.with({ c, mat: c === GUN || c === SKID ? MAT.PAINT : MAT.METAL, slot: 0 }, fn), dark = (fn) => b.with({ c: DARK, mat: MAT.MATTE }, fn), paint = (fn, slot = SLOT.BODY) => b.with({ c: col.body, slot }, fn);
    const grid = (G, opt = {}) => b.grid(G.map((r) => r.map(P3)), opt);
    /** bent tube through points */
    const tube = (pts, r, { n = lvl(12, 7, 5), k = lvl(5, 3, 1), caps = true } = {}) => {
      const Q = []; for (let i = 0; i < pts.length - 1; i++) { const a = pts[Math.max(0, i - 1)], p = pts[i], q = pts[i + 1], c = pts[Math.min(pts.length - 1, i + 2)]; for (let j = 0; j < k; j++) { const t = j / k, h = (m) => 0.5 * (2 * p[m] + (q[m] - a[m]) * t + (2 * a[m] - 5 * p[m] + 4 * q[m] - c[m]) * t * t + (3 * p[m] - a[m] - 3 * q[m] + c[m]) * t ** 3); Q.push([h(0), h(1), h(2)]); } } Q.push(pts.at(-1));
      let u = null; const G = Q.map((p, i) => { const d = norm(sub(Q[Math.min(Q.length - 1, i + 1)], Q[Math.max(0, i - 1)])); u = norm(u ? sub(u, mul(d, dot(u, d))) : cross(Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], d)); const w = cross(d, u), R = typeof r === "function" ? r(i / (Q.length - 1)) : r; return rint(n).map((m) => { const t = m / n * 2 * Math.PI; return add(p, add(mul(u, Math.cos(t) * R), mul(w, Math.sin(t) * R))); }); });
      grid(G, { wrapV: true, capStart: caps, capEnd: caps, rev: false });
    };
    // ── skins ──
    const S = {};
    const skin = (q, name, slot) => {
      const k = S[name] = skinOf(q); if (q.hide) return; const seg = lvl(q.seg ?? 72, q.segH ?? 36, 12), N = lvl(q.N ?? 96, q.Nh ?? 40, 13), len = k.s1 - k.s0;
      let st = rint(N + 1).map((i) => k.s0 + len * (q.even ? i / N : (i / N) ** (xh ? 1.8 : hi ? 1.55 : 1.35))); if (hi) st.push(...k.ks); st = [...new Set(st.map((v) => +v.toFixed(4)))].sort((a, c) => a - c); st = st.filter((v, i) => !i || v - st[i - 1] > 0.004);
      const draw = () => b.with({ c: q.c ?? col.body, mat: q.mat ?? MAT.PAINT, slot: q.c ? 0 : slot }, () => grid(st.map((s) => rint(seg).map((i) => k.pt(s, i / seg * 2 * Math.PI))), { wrapV: true, capStart: k.wid(k.s0) > 0.02, capEnd: true }));
      if (q.pair) b.mirror(draw); else draw();
    };
    skin({ ...o.body, N: 150, Nh: 46 }, "body", SLOT.BODY);
    if (o.boom) skin({ N: 40, Nh: 18, seg: 40, segH: 20, even: true, ...o.boom }, "boom", SLOT.BODY);
    (o.cowls ?? []).forEach((q, i) => skin({ N: 64, Nh: 26, seg: 52, segH: 26, ...q }, q.id ?? `cowl${i}`, SLOT.BELLY)); // slot 3: painted as body, left out of the measured cabin height
    // ── things laid on a skin: outlines in side view [s, z], or [s, {a: metres down from the top centre line}] ──
    // or, with a dome centre, any mix of those and front-view points { x, z }: laid out as seen from inside a rounded nose
    const onto = (V, k, dome) => {
      if (dome) {
        const C = dome, inside = (p) => p[1] > k.s0 && p[2] < k.top(p[1]) && p[2] > k.bot(p[1]) && Math.abs(p[0]) < k.pt(p[1], k.thAt(p[1], p[2]))[0];
        const hit = (d) => { let a = 0, c = 6; for (let i = 0; i < 30; i++) { const m = (a + c) / 2; if (inside([d[0] * m, C[0] + d[1] * m, C[1] + d[2] * m])) a = m; else c = m; } return a; };
        const at = (v) => { if (Array.isArray(v)) return typeof v[1] === "number" ? k.pt(v[0], k.thAt(v[0], v[1])) : k.pt(v[0], k.thOf(v[0], v[1].a)); let a = k.s0, c = C[0]; for (let i = 0; i < 30; i++) { const m = (a + c) / 2; if (inside([v.x, m, v.z])) c = m; else a = m; } return [v.x, c, v.z]; };
        const P = V.map((v) => { const p = at(v), d = norm([p[0], p[1] - C[0], p[2] - C[1]]), q = Math.acos(Math.max(-1, Math.min(1, -d[1]))), l = Math.hypot(d[0], d[2]) || 1; return [q * d[0] / l, q * d[2] / l]; });
        return { P, put: (p, h) => { const q = Math.hypot(p[0], p[1]), l = q || 1, d = [Math.sin(q) * p[0] / l, -Math.cos(q), Math.sin(q) * p[1] / l], R = hit(d) + h * 1.15; return [d[0] * R, C[0] + d[1] * R, C[1] + d[2] * R]; } };
      }
      if (V.every((v) => typeof v[1] === "number")) return { P: V, put: (p, h) => k.pt(p[0], k.thAt(p[0], p[1]), h) };
      return { P: V.map((v) => [v[0], typeof v[1] === "number" ? k.arcOf(v[0], k.thAt(v[0], v[1])) : v[1].a]), put: (p, h) => k.pt(p[0], k.thOf(p[0], p[1]), h) };
    };
    const outward = (put, c, G) => { const a = put(c, 0), d = sub(put(c, 0.1), a), n = cross(sub(G[1], G[0]), sub(G[2], G[0])); return dot(n, d) < 0; };
    const strip = (P, w0, w1, put, h, closed) => {
      const n = P.length, G = P.map((p, i) => { const a = P[closed ? (i + n - 1) % n : Math.max(0, i - 1)], c = P[closed ? (i + 1) % n : Math.min(n - 1, i + 1)], l = Math.hypot(c[0] - a[0], c[1] - a[1]) || 1, N = [(c[1] - a[1]) / l, -(c[0] - a[0]) / l]; return [put([p[0] + N[0] * w0, p[1] + N[1] * w0], h), put([p[0] + N[0] * w1, p[1] + N[1] * w1], h)]; });
      if (closed) G.push(G[0]); grid(G, { rev: outward(put, P[0], [G[0][0], G[1][0], G[0][1]]) });
    };
    const gh = lvl(0.011, 0.017, 0.03), sh = lvl(0.0145, 0.022, 0.03); // how far glass and its seal stand off the skin: the coarser the skin, the further
    const patch = (V, k, { r = 0.07, h = gh, dome, d = dome ? lvl(0.05, 0.11, 0.4) : lvl(0.09, 0.2, 0.5) } = {}) => {
      const { P: Q, put } = onto(V, k, dome), P = split(rounded(Q, r, lvl(6, 3, 1)), d), c = centre(P), rings = dome ? lvl(14, 7, 2) : lvl(7, 4, 1);
      const G = rint(rings + 1).map((i) => P.map((p) => put([lerp(c[0], p[0], i / rings), lerp(c[1], p[1], i / rings)], h)));
      const e = Math.floor(P.length / 3); grid(G, { wrapV: true, rev: outward(put, c, [G[0][0], G.at(-1)[0], G.at(-1)[e]]) });
      return { P, put, dir: c[2] > 0 ? 1 : -1 };
    };
    const decal = (st, fn) => b.with({ flags: FLAG.DECAL, slot: 0, ...st }, fn);
    const both = (q, fn) => { if (q.side === 1) fn(); else if (q.side === -1) b.at({ x: [-1, 0, 0] }, fn); else b.mirror(fn); };
    for (const g of o.glass ?? []) both(g, () => {
      const k = S[g.on ?? "body"]; let q; decal({ c: g.c ?? GLASS, mat: MAT.GLASS }, () => { q = patch(g.p, k, { r: g.r ?? 0.08, dome: g.dome }); });
      if (hi) decal({ c: SEAL, mat: MAT.MATTE }, () => strip(q.P, -0.008 * q.dir, (g.seal ?? 0.022) * q.dir, q.put, sh, true));
      if (hi) for (const [p, w] of g.bars ?? []) decal({ c: col.body }, () => { const m = onto(p, k, g.dome); strip(split(m.P, 0.1, false), -w / 2, w / 2, m.put, sh + 0.002, false); });
    });
    if (hi) for (const g of o.seams ?? []) both(g, () => { const m = onto(g.p, S[g.on ?? "body"]), P = split(rounded(m.P, g.open ? 0 : g.r ?? 0.1, lvl(6, 3, 1)), lvl(0.09, 0.2, 1), !g.open), w = g.w ?? 0.011; decal({ c: g.c ?? SEAM, mat: MAT.MATTE }, () => strip(P, -w / 2, w / 2, m.put, 0.007, !g.open)); });
    if (hi) for (const g of o.panels ?? []) both(g, () => { decal({ c: g.c ?? DARK, mat: g.mat ?? MAT.MATTE }, () => patch(g.p, S[g.on ?? "body"], { r: g.r ?? 0.03, h: g.h ?? 0.006 })); });
    if (hi) for (const g of o.louvres ?? []) both(g, () => { // a row of dark slots inside a four-cornered area
      const [a, c, d, e] = g.p, n = g.n ?? 5, k = S[g.on ?? "body"], at = (u, v) => [lerp(lerp(a[0], c[0], u), lerp(e[0], d[0], u), v), lerp(lerp(a[1], c[1], u), lerp(e[1], d[1], u), v)];
      decal({ c: DARK, mat: MAT.MATTE }, () => rint(n).forEach((i) => { const u0 = (i + 0.14) / n, u1 = (i + 0.86) / n; patch(g.level ? [at(0, u0), at(1, u0), at(1, u1), at(0, u1)] : [at(u0, 0), at(u1, 0), at(u1, 1), at(u0, 1)], k, { r: 0.02 }); }));
    });
    if (hi) for (const [s, z, name = "body"] of o.handles ?? []) b.mirror(() => { const k = S[name], p = k.pt(s, k.thAt(s, z), 0.012); metal(() => box(s - 0.07, s + 0.07, p[0] - 0.02, p[0] + 0.012, z - 0.014, z + 0.014), STEEL); });
    // ── plates: outline in side view, thickest inside, rounded at the edge ──
    const plate = (V, x, t, { r = 0.06, slot = SLOT.TAIL, hub, R, lean = 0, toe = 0 } = {}) => {
      const P = split(rounded(V, r, lvl(5, 2, 1)), lvl(0.12, 0.3, 0.8)), c = hub ?? centre(P), ccw = centre(P)[2] > 0, zc = c[1];
      const prof = R ? [[1, 0], [1, 0.34], [0.93, 0.62], [0.75, 0.85], [0.4, 1], [0, 1.18]] : [[1, 0], [0.985, 0.42], [0.93, 0.72], [0.75, 0.95], [0.4, 1], [0, 1]];
      const at = (p, k, h) => { const d = R ? Math.hypot(p[0] - c[0], p[1] - c[1]) : 1, q = R ? (R + (d - R) * k) / d : k, z = c[1] + (p[1] - c[1]) * q; return [x + h * t / 2 + lean * (z - zc) + toe * (p[0] - c[0]) * q, c[0] + (p[0] - c[0]) * q, z]; };
      paint(() => { for (const m of [1, -1]) grid(prof.map(([k, h]) => P.map((p) => at(p, k, h * m))), { wrapV: true, rev: (m > 0) === ccw }); }, slot);
      return { P, c };
    };
    for (const p of o.plates ?? []) { const f = () => plate(p.p, p.x ?? 0, p.t ?? 0.06, { slot: SLOT.ENGINE, ...p }); if (p.x) b.mirror(f); else f(); }
    // fins and stabilisers with a wing section: [s of the leading edge, chord, z, x]
    const foil = (Q, t, up) => b.wing(Q.map(([s, c, z, x = 0]) => ({ p: P3([x, s, z]), chord: c, t, n: up ? [1, 0, 0] : [0, 0, 1] })), { pts: lvl(10, 6, 3), camber: 0 });
    for (const f of o.fins ?? []) paint(() => { const d = () => foil(f.q, f.t ?? 0.13, true); if (f.q[0][3]) b.mirror(d); else d(); }, f.slot ?? (f.q.at(-1)[2] < f.q[0][2] ? SLOT.ENGINE : SLOT.TAIL));
    for (const f of o.stabs ?? []) paint(() => { const d = () => foil(f.q, f.t ?? 0.12, false); if (f.side) d(); else b.mirror(d); }, SLOT.ENGINE);
    // ── pipes and exhausts ──
    const pipe = (a, q, r, r2 = r, c = HOT, sq) => { const d = sub(q, a), l = Math.hypot(...d), n = lvl(26, 14, 7), opt = sq ? { squash: sq } : {}; metal(() => lathe(a, d, [[0, r], [l * 0.6, lerp(r, r2, 0.6)], [l, r2], [l * 1.004, r2 * 0.95], [l * 0.96, r2 * 0.92]], n, opt), c); dark(() => lathe(a, d, [[l * 0.96, r2 * 0.92], [l * 0.55, r2 * 0.86], [l * 0.55, 0]], n, opt)); };
    for (const e of o.exhausts ?? []) { const f = () => pipe(e.a, e.b, e.r, e.r2, e.c, e.sq); if (e.a[0] && !e.one) b.mirror(f); else f(); }
    // ── main rotors ──
    for (const r of main) {
      const hub = [0, r.s, r.z], tilt = r.tilt ?? 0, sw = r.cw ? -1 : 1, D = r.D, c = r.c, R = D / 2, kind = r.hub ?? "arms";
      const put = r.x ? (f) => b.at({ p: [r.x, 0, 0] }, () => b.rot([0, 1, 0], r.lean ?? 0, P3(hub), f)) : (f) => f(); // a mast beside the middle, leaning out
      put(() => b.rot([1, 0, 0], -tilt, P3(hub), () => {
        const zb = r.base, mr = r.mr ?? D * 0.0085, H = r.z - zb;
        metal(() => { cyl([0, r.s, zb - 0.15], [0, r.s, r.z], mr, lvl(20, 12, 6)); }, ALU);
        if (hi) metal(() => { const zs = zb + H * (r.swash ?? 0.34), q = r.swr ?? D * 0.021; lathe([0, r.s, zs], [0, 0, 1], [[-0.05, mr], [-0.05, q * 0.9], [-0.02, q], [0.0, q], [0.012, q * 0.94], [0.03, q * 0.94], [0.055, q * 0.8], [0.055, mr]], lvl(32, 16, 8)); }, GUN);
        for (let i = 0; i < r.n; i++) {
          const a = (i / r.n) * 2 * Math.PI + (r.a ?? 0) + Math.PI / 2, d = [Math.cos(a), -Math.sin(a), 0], tn = [-Math.sin(a) * sw, -Math.cos(a) * sw, 0]; // tn: the way the blade moves
          const cone = r.cone ?? 0.022, droop = r.droop ?? 0.35, at = (k, u = 0, w = 0) => [d[0] * k + tn[0] * u, r.s + d[1] * k + tn[1] * u, r.z + cone * k - droop * D * 0.01 * (k / R) ** 2 * 0.6 + w];
          const root = r.root ?? D * 0.075, full = r.full ?? D * 0.115;
          // the blade: a real section with twist, square, swept or curved tip
          const sec = (k, ch, back = 0, dz = 0) => { const p = (9 - 9 * (k / R)) * RAD, f = 0.25; const A = [-tn[0] * Math.cos(p), -tn[1] * Math.cos(p), -Math.sin(p)], N = [-tn[0] * Math.sin(p) * 1, -tn[1] * Math.sin(p), Math.cos(p)]; const q = add(at(k, 0, dz), mul(A, back - ch * f)); return { p: P3(q), chord: ch, t: 0.115, aft: [A[0], -A[1], A[2]], n: [N[0], -N[1], N[2]] }; };
          const tip = r.tip ?? "square", T0 = tip === "square" ? 0.985 : tip === "berp" ? 0.86 : 0.93, mid = lvl(6, 3, 1), Q = [sec(root, c * 0.5), sec(lerp(root, full, 0.45), c * 0.62), sec(full, c)];
          for (let j = 1; j <= mid; j++) Q.push(sec(lerp(full, R * T0, j / mid), c));
          const tipSecs = tip === "square" ? [[0.985, 1, 0, 0], [1, 0.96, 0.02, 0]] : tip === "swept" ? [[0.93, 1, 0, 0], [0.945, 0.98, 0.06, 0], [1, 0.72, 0.62, -0.02]] : tip === "berp" ? [[0.86, 1, 0, 0], [0.875, 1.28, -0.17, 0], [0.925, 1.34, -0.15, 0], [0.97, 1.1, 0.09, 0], [1, 0.5, 0.68, -0.01]]: tip === "drop" ? [[0.93, 1, 0, 0], [0.95, 0.96, 0.1, -0.02], [1, 0.62, 0.7, -0.28]] : [[0.93, 1, 0, 0], [0.955, 0.92, 0.08, 0], [0.98, 0.72, 0.26, 0], [0.995, 0.44, 0.52, 0], [1, 0.2, 0.74, 0]];
          b.with({ c: r.blade ?? BLADE }, () => b.wing(Q, { pts: lvl(8, 4, 2) }));
          b.with({ c: r.tipc ?? r.blade ?? BLADE }, () => b.wing(tipSecs.map(([k, ch, bk, dz]) => sec(k * R, c * ch, bk * c, dz)), { pts: lvl(8, 4, 2) }));
          if (hi && r.band !== 0) b.with({ c: r.bandc ?? TIP }, () => b.wing([sec(R * (r.band ?? 0.955), c * 1.008), sec(R * (r.band ?? 0.955) + 0.12, c * 1.008)], { pts: lvl(8, 4, 2), tip: false }));
          // what holds it
          const rod = (k0, u0, w0, k1, u1, w1, q, n) => cyl(at(k0, u0, w0), at(k1, u1, w1), q, n ?? lvl(10, 6, 4));
          const slab = (k0, k1, w, h, w2 = w, dz = 0) => { const G = [[k0, w], [k1, w2]].map(([k, ww]) => [[-1, 1], [1, 1], [1, -1], [-1, -1]].map(([u, v]) => at(k, u * ww / 2, v * h / 2 + dz))); for (let j = 0; j < 4; j++) { const e = (j + 1) % 4, q = [G[0][j], G[0][e], G[1][e], G[1][j]].map(P3); b.poly(sw > 0 ? q.reverse() : q); } for (const [g, v] of [[G[0], 1], [G[1], 0]]) { const q = g.map(P3); b.poly((v ? sw > 0 : sw < 0) ? q : q.reverse()); } };
          if (kind === "teeter") { metal(() => { slab(0, root * 0.8, c * 0.42, 0.075, c * 0.5); rod(root * 0.42, 0, 0, root * 1.18, 0, 0, c * 0.2); if (hi) { rod(root * 1.02, -c * 0.3, 0, root * 1.7, -c * 0.62, 0, 0.016); rod(root * 1.02, c * 0.3, 0, root * 1.5, c * 0.1, 0, 0.016); } }); }
          else if (kind === "robin") { metal(() => { slab(0, root * 0.62, 0.09, 0.13); rod(root * 0.3, 0, 0, root * 1.12, 0, 0, 0.075); rod(root * 0.32, 0, 0, root * 0.42, 0, 0, 0.1); rod(root * 0.95, 0, 0, root * 1.06, 0, 0, 0.09); }); }
          else if (kind === "flex") { b.with({ c: BLADEROOT, mat: MAT.MATTE }, () => { slab(D * 0.012, root * 0.55, c * 0.3, 0.07, c * 0.36); slab(root * 0.5, root * 1.12, c * 0.52, 0.045, c * 0.5, 0.045); slab(root * 0.5, root * 1.12, c * 0.52, 0.045, c * 0.5, -0.045); }); metal(() => { rod(root * 0.62, 0, -0.08, root * 0.62, 0, 0.08, c * 0.13); if (hi) rod(root * 1.0, 0, -0.09, root * 1.0, 0, 0.09, 0.03); }); }
          else if (kind === "cuff") { b.with({ c: BLADEROOT, mat: MAT.MATTE }, () => { slab(D * 0.01, root * 0.7, c * 0.46, 0.09, c * 0.4); rod(root * 0.62, 0, 0, root * 1.35, 0, 0, c * 0.2, lvl(12, 8, 5)); }); if (hi) metal(() => rod(root * 0.72, 0, -0.1, root * 0.72, 0, 0.1, 0.05)); }
          else { metal(() => { slab(0, root * 0.42, c * 0.5, 0.17, c * 0.44); rod(root * 0.3, 0, 0, root * 0.86, 0, 0, c * 0.2, lvl(14, 8, 5)); rod(root * 0.42, 0, 0, root * 0.5, 0, 0, c * 0.27, lvl(14, 8, 5)); slab(root * 0.8, root * 1.12, c * 0.36, 0.13); if (hi) { rod(root * 0.14, -c * 0.55, 0.0, root * 0.72, -c * 0.4, 0.0, 0.045); rod(root * 0.72, -c * 0.42, 0, root * 0.8, 0, 0, 0.022); } }); if (hi) metal(() => { rod(root * 0.95, -c * 0.14, -0.08, root * 0.95, -c * 0.14, 0.08, 0.03); rod(root * 0.95, c * 0.14, -0.08, root * 0.95, c * 0.14, 0.08, 0.03); }, ALU); }
          // pitch link from the swashplate to the horn on the grip
          if (hi) { const zs = zb + H * (r.swash ?? 0.34), q = (r.swr ?? D * 0.021) * 0.92, h = r.horn ?? 0.6, u = Math.min(c * 0.55, 0.28), A = at(q * 0.88, u * 0.6), top = at(root * h, u); metal(() => { cyl([A[0], A[1], zs + 0.01], [top[0], top[1], top[2] - 0.03], 0.017 + D * 0.0004, lvl(8, 5, 4)); rod(root * h, u * 1.05, -0.03, root * h, 0, 0, 0.026); }, ALU); }
        }
        // hub centre
        const q = r.hr ?? D * 0.026;
        metal(() => lathe(hub, [0, 0, 1], [[-0.16, mr], [-0.15, q * 0.7], [-0.08, q], [0.08, q], [0.13, q * 0.72], [0.15, 0.03], [0.151, 0]], lvl(32, 16, 8)));
        if (r.cap) b.with({ c: r.cap[2] ?? BLADEROOT }, () => lathe([0, r.s, r.z + (r.cap[3] ?? 0.1)], [0, 0, 1], [[0, r.cap[0] * 0.97], [r.cap[1] * 0.12, r.cap[0]], [r.cap[1] * 0.5, r.cap[0] * 0.9], [r.cap[1] * 0.8, r.cap[0] * 0.62], [r.cap[1] * 0.96, r.cap[0] * 0.28], [r.cap[1], 0]], lvl(36, 18, 8), { capStart: true }));
        if (r.bar && hi) metal(() => { const a = (r.a ?? 0), d = [Math.cos(a), -Math.sin(a)], k = r.bar; cyl([-d[0] * k, r.s - d[1] * k, r.z + 0.18], [d[0] * k, r.s + d[1] * k, r.z + 0.18], 0.022); for (const m of [1, -1]) cyl([d[0] * k * m, r.s + d[1] * k * m, r.z + 0.18], [d[0] * (k + 0.24) * m, r.s + d[1] * (k + 0.24) * m, r.z + 0.18], 0.05); });
        if (hi) b.with({ c: hex("#aeb6c0"), mat: MAT.DISC }, () => lathe([0, r.s, r.z + 0.05], [0, 0, 1], [[0, 0.4], [(r.cone ?? 0.022) * R - (r.droop ?? 0.35) * D * 0.006, R]], 48));
      }));
    }
    // ── tail rotor or shrouded fan ──
    const t = o.tr, F = o.fan;
    if (F) {
      const h = [F.s, F.z]; plate(F.p, 0, F.t, { hub: h, R: F.R, r: F.r ?? 0.1 });
      const w = F.t * 0.59, n = lvl(48, 26, 12);
      b.with({ c: hex("#4b5158"), mat: MAT.MATTE }, () => lathe([-w, F.s, F.z], [1, 0, 0], [[0, F.R], [w, F.R * 0.965], [w * 2, F.R]], n, { rev: false }));
      paint(() => { for (const m of [1, -1]) b.at({ x: [m, 0, 0] }, () => lathe([w * 0.8, F.s, F.z], [1, 0, 0], [[0, F.R * 1.09], [w * 0.16, F.R * 1.07], [w * 0.27, F.R * 1.03], [w * 0.2, F.R * 0.995], [0, F.R * 0.985]], n)); }, SLOT.TAIL);
      metal(() => { lathe([-w * 0.8, F.s, F.z], [1, 0, 0], [[0, 0.01], [0.01, F.R * 0.2], [w * 0.5, F.R * 0.27], [w * 1.1, F.R * 0.27], [w * 1.5, F.R * 0.18], [w * 1.6, 0]], lvl(24, 14, 7)); }, GUN);
      for (let i = 0; i < F.n; i++) { const a = i / F.n * 2 * Math.PI + (i % 2) * 0.13, d = [0, Math.cos(a), Math.sin(a)], q = [0, -Math.sin(a), Math.cos(a)], c = F.c ?? F.R * 0.17, at = (k) => ({ p: P3([-w * 0.05, F.s + d[1] * k + q[1] * c / 2, F.z + d[2] * k + q[2] * c / 2]), chord: c, t: 0.13, aft: norm([0.45, q[1], -q[2]]), n: norm([1, -q[1] * 0.45, q[2] * 0.45]) }); b.with({ c: hex("#3c4249") }, () => b.wing([at(F.R * 0.2), at(F.R * 0.955)], { pts: lvl(5, 3, 2), camber: 0 })); }
      if (hi) metal(() => { const m = F.vanes ?? F.n; for (let i = 0; i < m; i++) { const a = (i + 0.5) / m * 2 * Math.PI; cyl([w * 0.55, F.s + Math.cos(a) * F.R * 0.2, F.z + Math.sin(a) * F.R * 0.2], [w * 0.55, F.s + Math.cos(a + 0.16) * F.R * 0.97, F.z + Math.sin(a + 0.16) * F.R * 0.97], 0.016, lvl(7, 5, 4), false); } }, STEEL);
    }
    if (t) {
      const R = t.D / 2, x = t.x, m = sg(x), can = t.cant ?? 0, C = [x, t.s, t.z];
      b.rot([0, 1, 0], can, P3(C), () => {
        metal(() => { cyl([t.x0 ?? 0, t.s, t.z], [x + m * 0.04, t.s, t.z], t.sr ?? 0.05); lathe([x - m * 0.06, t.s, t.z], [m, 0, 0], [[0, 0.03], [0.01, R * 0.13], [0.1, R * 0.13], [0.14, R * 0.07], [0.145, 0]], lvl(20, 12, 7)); });
        for (let i = 0; i < t.n; i++) {
          const a = (t.angles?.[i] ?? i / t.n * 2 * Math.PI) + (t.a ?? 0.6), d = [0, Math.cos(a), Math.sin(a)], q = [0, -Math.sin(a), Math.cos(a)], c = t.c, dx = (i % 2) * (t.gap ?? 0) * m;
          const at = (k, cc) => ({ p: P3([x + dx, t.s + d[1] * k + q[1] * cc * 0.3, t.z + d[2] * k + q[2] * cc * 0.3]), chord: cc, t: 0.12, aft: norm([0.14 * m, q[1], -q[2]]), n: norm([1, -q[1] * 0.14 * m, q[2] * 0.14 * m]) });
          metal(() => cyl([x + dx, t.s + d[1] * R * 0.06, t.z + d[2] * R * 0.06], [x + dx, t.s + d[1] * R * 0.3, t.z + d[2] * R * 0.3], c * 0.16, lvl(9, 6, 4)));
          const bands = t.stripes ?? [[0.2, 0.62, BLADE], [0.62, 0.72, hex("#e9ebed")], [0.72, 0.86, hex("#b9252b")], [0.86, 1, hex("#e9ebed")]];
          for (const [k0, k1, cc] of hi ? bands : [[0.2, 1, BLADE]]) b.with({ c: cc }, () => b.wing([at(R * k0, k0 === 0.2 ? c * 0.75 : c), ...(k0 === 0.2 ? [at(R * 0.3, c)] : []), at(R * k1, c)], { pts: lvl(5, 3, 2), camber: 0, tip: k1 === 1 }));
        }
      });
    }
    // ── landing gear ──
    if (o.skids) b.mirror(() => {
      const k = o.skids, r = k.r ?? 0.045;
      b.with({ c: k.c ?? SKID, mat: MAT.PAINT }, () => {
        tube([[k.x, k.s1, r], [k.x, lerp(k.s0, k.s1, 0.5), r], [k.x, k.s0 + 0.12, r], [k.x, k.s0 - 0.14, r + 0.035], [k.x, k.s0 - 0.32, r + 0.13], [k.x, k.s0 - 0.42, r + 0.24]], r);
        for (const g of k.legs) {
          const s = g.s ?? g, top = k.top?.(s) ?? S.body.bot(s) + 0.05, s2 = g.s2 ?? s, tr = g.r ?? r * 0.95, x1 = k.in ?? 0.38;
          if (k.kind === "strut") { const w = k.w ?? 0.17; b.with({ c: col.body, slot: SLOT.ENGINE, mat: MAT.PAINT }, () => b.wing([{ p: P3([x1, s2 - w / 2, top + 0.06]), chord: w, t: 0.36, n: norm([0.7, 0, 0.7]) }, { p: P3([k.x, s - w * 0.36, r * 1.2]), chord: w * 0.72, t: 0.36, n: norm([0.7, 0, 0.7]) }], { pts: lvl(8, 5, 3), camber: 0 })); }
          else tube([[k.x, s, r], [k.x - 0.02, lerp(s, s2, 0.15), r + (top - r) * 0.22], [lerp(k.x, x1, 0.32), lerp(s, s2, 0.55), r + (top - r) * 0.66], [lerp(k.x, x1, 0.68), s2, r + (top - r) * 0.93], [x1, s2, top], [0.0, s2, top + 0.03]], tr);
          if (hi) { cyl([k.x, s - 0.09, r], [k.x, s + 0.09, r], r * 1.32); }
        }
        if (k.step && hi) { const [a, c, z, x] = k.step; tube([[x, a, z], [x, c, z]], 0.032, { k: 1 }); for (const s of [a + 0.15, c - 0.15]) { const xi = Math.min(x - 0.12, S.body.wid(s) * 0.72); cyl([x, s, z], [xi, s, S.body.pt(s, Math.PI - Math.asin(Math.min(1, (xi / S.body.wid(s)) ** 2)))[2] + 0.1], 0.022); } }
      });
      if (hi) dark(() => cyl([k.x, k.s0 + 0.2, r * 0.62], [k.x, k.s1 - 0.15, r * 0.62], r * 0.78, lvl(8, 6, 4))); // wear shoes
    });
    for (const w of o.wheels ?? []) {
      const f = () => b.with({ flags: w.up ? FLAG.GEAR : 0 }, () => {
        const xs = w.twin ? [w.x - w.twin / 2, w.x + w.twin / 2] : [w.x], n = lvl(32, 16, 9), W = w.w / 2, r = w.r, ax = [w.x, w.s, r];
        for (const x of xs) {
          b.with({ c: hex("#1c1e21"), mat: MAT.TYRE }, () => lathe([x - W, w.s, r], [1, 0, 0], [[W * 0.16, r * 0.6], [0, r * 0.7], [W * 0.05, r * 0.86], [W * 0.35, r * 0.98], [W, r], [W * 1.65, r * 0.98], [W * 1.95, r * 0.86], [W * 2, r * 0.7], [W * 1.84, r * 0.6]], n));
          b.with({ c: w.c ?? hex("#c9ced4") }, () => lathe([x - W * 0.86, w.s, r], [1, 0, 0], [[0, 0], [0, r * 0.2], [W * 0.3, r * 0.26], [W * 0.34, r * 0.5], [0, r * 0.62], [W * 1.72, r * 0.62], [W * 1.38, r * 0.5], [W * 1.42, r * 0.26], [W * 1.72, r * 0.2], [W * 1.72, 0]], n));
        }
        const xi = w.xi ?? (w.twin ? w.x : w.x - W - 0.05), T = [w.tx ?? xi, w.ts ?? w.s, w.tz];
        b.with({ c: w.c ?? hex("#d5d9de") }, () => { const m = add(T, mul(sub([xi, w.s + (w.trail ?? 0), r], T), 0.52)); cyl(T, m, w.leg ?? 0.065); });
        metal(() => { cyl(T, [xi, w.s, r], (w.leg ?? 0.065) * 0.66); cyl([xi, w.s, r], [w.twin ? xs[1] : w.x, w.s, r], 0.04); if (w.twin) cyl([xs[0], w.s, r], [xs[1], w.s, r], 0.04); if (w.brace) cyl(w.brace, [lerp(T[0], xi, 0.75), lerp(T[1], w.s, 0.75), lerp(T[2], r, 0.75)], (w.leg ?? 0.065) * 0.55); }, ALU);
      });
      if (w.x) b.mirror(f); else f();
    }
    // ── small fittings ──
    if (hi) {
      for (const q of o.antennas ?? []) { // [s, z, height, lean aft, x]: blade aerials and whips
        const [s, z, h, l = 0.1, x = 0, whip] = q; if (whip) metal(() => cyl([x, s, z], [x, s + l, z + h], 0.012, 5), GUN); else b.with({ c: o.col ? col.body : hex("#dfe2e6") }, () => b.wing([{ p: P3([x, s, z]), chord: Math.abs(h) * 0.75, t: 0.14, n: [1, 0, 0] }, { p: P3([x, s + l, z + h]), chord: Math.abs(h) * 0.42, t: 0.14, n: [1, 0, 0] }], { pts: 5, camber: 0 }));
      }
      for (const q of o.tubes ?? []) { const f = () => b.with({ c: q.c ?? SKID, mat: q.mat ?? MAT.PAINT }, () => tube(q.p, q.r ?? 0.02)); if (q.pair) b.mirror(f); else f(); }
      for (const [s, z, c, x = 0, r = 0.034] of o.lights ?? []) { const f = (m) => b.with({ mat: MAT.LIGHT, c: c === "nav" ? (m > 0 ? hex("#2dff6a") : hex("#ff3b30")) : hex(c) }, () => ball([x, s, z], r, lvl(10, 6, 4))); if (x) b.mirror(f); else f(1); }
      for (const [s, z, r, x = 0] of o.lamps ?? []) { const f = () => { metal(() => lathe([x, s, z], [0, -1, -0.12], [[-r * 0.8, r * 0.5], [0, r], [r * 0.12, r]], lvl(18, 10, 6), { capStart: true }), GUN); b.with({ c: hex("#e9f1f6"), mat: MAT.GLASS }, () => lathe([x, s, z], [0, -1, -0.12], [[r * 0.06, r * 0.93], [r * 0.2, r * 0.6], [r * 0.24, 0]], lvl(18, 10, 6))); }; if (x) b.mirror(f); else f(); }
      if (o.pitot) for (const [s, z, x = 0] of [o.pitot]) metal(() => { cyl([x, s, z], [x, s - 0.32, z - 0.02], 0.014); }, ALU);
    }
    for (const f of o.more ?? []) f({ b, hi, xh, S, P3, Ys, z0, col, cyl, lathe, ball, box, tube, grid, pipe, plate, foil, paint, metal, dark, lvl, decal, patch, SLOT, MAT, FLAG, hex });
    if (scale !== 1) for (const v of b.v) { v.p = v.p.map((q) => q * scale); if (v.q) v.q = v.q.map((q) => q * scale); }
    return b;
  };
  return { id: o.id, name: o.name, L: o.over, ref: o.ref, general: o.general, make };
}
