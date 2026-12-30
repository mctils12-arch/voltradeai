// DEEP SPACE CRAFT that NASA offers no ready model for — our own, in metres.
// Axes: -z = toward what the craft faces (its planet, or Earth for a probe's
// dish), y = direction of flight or the body's long axis, x = along the wings.
// Drawn from published dimensions and the makers' drawings and photos (`ref`);
// fine detail is indicative. The others are converted by nasa.mjs.
import { MAT, FLAG, hex } from "./meshkit.mjs";
import { foil, metal, matte, wings } from "./sats.mjs";

const GOLD = hex("#cf9a35"), COPPER = hex("#c07a3a"), BLACK = hex("#1a1b1f"), SOFT = hex("#26272c"), WHITE = hex("#eceef0"), SILVER = hex("#c3c8ce"), DARK = hex("#3a3d42");
const S = {};
/** a slab with a many-sided outline [x,y], from z0 to z1 */
function slab(b, pts, z0, z1) {
  const n = pts.length, a = pts.reduce((s, p, i) => { const q = pts[(i + 1) % n]; return s + p[0] * q[1] - q[0] * p[1]; }, 0), P = a > 0 ? pts : [...pts].reverse();
  b.poly(P.map(([x, y]) => [x, y, z1])); b.poly([...P].reverse().map(([x, y]) => [x, y, z0]));
  for (let i = 0; i < n; i++) { const [p, q] = [P[i], P[(i + 1) % n]]; b.quad([...p, z0], [...q, z0], [...q, z1], [...p, z1]); }
}
const plate = (b, st, a, e, f, g) => b.with({ mat: MAT.METAL, flags: FLAG.DECAL, ...st }, () => b.quad(a, e, f, g));
/** short tube with an open, dark mouth */
function tube(b, hi, p, d, L, r, skin) {
  const s = hi ? 20 : 8;
  b.with(skin, () => b.lathe(p, d, [[0, r * 0.9], [0.001, r], [L, r], [L + 0.001, r * 0.88]], s));
  b.with(matte(BLACK), () => b.lathe(p, d, [[L, r * 0.88], [L * 0.45, r * 0.86], [L * 0.44, 0.001]], s));
}
/** thruster pair */
const jets = (b, list, r = 0.03) => b.with(metal(DARK), () => { for (const [p, d] of list) b.lathe(p, d, [[0, r * 0.45], [r * 2.6, r]], 8); });

// ── New Horizons ────────────────────────────────────────────────────────────
S.newhorizons = {
  name: "New Horizons", faces: "-z: its dish, toward Earth; -y: the power source",
  ref: "outline measured from NASA's own print files of the craft (NASA 3D Resources: New Horizons); 2.1 m dish and 0.76 m body depth as published; colours from launch-site photographs",
  make(b, hi) {
    const cy = 0.13, seg = hi ? 48 : 14; // dish axis: 1.15 m behind the straight front edge
    b.with(foil(GOLD), () => {
      slab(b, [[-1.08, cy + 1.15], [1.08, cy + 1.15], [1.08, cy + 0.53], [0.41, cy - 0.43], [-0.41, cy - 0.43], [-1.08, cy + 0.53]], -0.4, 0.4);
      const f = [[-0.41, -0.4], [0.41, -0.4], [0.41, 0.4], [-0.41, 0.4]], g = [[-0.17, -0.2], [0.17, -0.2], [0.17, 0.2], [-0.17, 0.2]]; // power source bracket
      for (let i = 0; i < 4; i++) { const j = (i + 1) % 4, p = (q, y) => [q[0], y, q[1]]; b.quad(p(f[j], cy - 0.43), p(f[i], cy - 0.43), p(g[i], cy - 0.84), p(g[j], cy - 0.84)); }
      b.quad([-0.17, cy - 0.84, -0.2], [0.17, cy - 0.84, -0.2], [0.17, cy - 0.84, 0.2], [-0.17, cy - 0.84, 0.2]);
    });
    // launch adapter ring on the far side, dish stand on the Earth side
    b.with(metal(SILVER), () => b.lathe([0, cy, 0.4], [0, 0, 1], [[0, 0.47], [0.1, 0.45], [0.1, 0.41], [0, 0.41]], seg));
    b.with(matte(BLACK), () => b.lathe([0, cy, -0.4], [0, 0, -1], [[0, 0.44], [0.17, 0.44]], seg));
    b.with(foil(GOLD), () => b.lathe([0, cy, -0.52], [0, 0, -1], [[0, 0.4], [0.03, 0.46], [0.1, 0.66], [0.2, 0.86], [0.33, 1.05]], seg));
    b.with({ c: hex("#dcdad3"), mat: MAT.PAINT }, () => { b.dish([0, cy, -0.56], [0, 0, -1], 1.04, 0.3, { seg, rings: hi ? 7 : 3, feed: false }); });
    b.with(metal(hex("#b9bdc2")), () => b.lathe([0, cy, -0.845], [0, 0, -1], [[0, 1.05], [0.02, 1.065], [0.035, 1.05], [0.02, 1.035]], seg));
    // second mirror on its gold legs, small dish and low-gain antenna above
    for (let k = 0; k < 3; k++) { const a = k * 2.0944 + 1.5708, c = Math.cos(a), s = Math.sin(a); b.with(metal(GOLD), () => { b.cyl([c * 0.4, cy + s * 0.4, -0.61], [c * 0.19, cy + s * 0.19, -1.14], 0.022, hi ? 8 : 4); b.cyl([c * 0.19, cy + s * 0.19, -1.15], [c * 0.045, cy + s * 0.045, -1.42], 0.016, hi ? 8 : 4); }); }
    b.with({ c: WHITE }, () => { b.lathe([0, cy, -1.1], [0, 0, -1], [[0, 0.001], [0.02, 0.1], [0.06, 0.2], [0.075, 0.2]], hi ? 28 : 9); b.dish([0, cy, -1.15], [0, 0, -1], 0.17, 0.04, { seg: hi ? 24 : 8, rings: 3, feed: false }); });
    b.with(metal(SILVER), () => b.cyl([0, cy, -1.4], [0, cy, -1.66], 0.03, hi ? 12 : 5)); b.with({ c: WHITE }, () => b.lathe([0, cy, -1.62], [0, 0, -1], [[0, 0.036], [0.06, 0.04], [0.1, 0.02], [0.105, 0.001]], hi ? 12 : 6));
    // plutonium power source: black, eight fins in two bays
    b.with(metal(SILVER), () => b.lathe([0, cy - 0.84, 0], [0, -1, 0], [[0, 0.1], [0.04, 0.17], [0.12, 0.17], [0.13, 0.12]], hi ? 20 : 8));
    b.with({ c: BLACK, mat: MAT.PAINT }, () => { b.cyl([0, cy - 0.95, 0], [0, cy - 2.08, 0], 0.115, hi ? 20 : 8); for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4 + 0.39, u = [Math.cos(a), Math.sin(a)], t = [-u[1] * 0.006, u[0] * 0.006]; for (const [p, q] of [[0.98, 1.5], [1.55, 2.06]]) { const P = (r, y, s) => [u[0] * r + t[0] * s, cy - y, u[1] * r + t[1] * s]; for (const s of [1, -1]) { const w = [P(0.1, p, s), P(0.215, p, s), P(0.215, q, s), P(0.1, q, s)]; b.poly(s > 0 ? w : [...w].reverse()); } b.quad(P(0.215, p, 1), P(0.215, p, -1), P(0.215, q, -1), P(0.215, q, 1)); } } });
    b.with(metal(hex("#9a9ea4")), () => b.lathe([0, cy - 2.08, 0], [0, -1, 0], [[0, 0.13], [0.03, 0.13], [0.05, 0.05], [0.051, 0.001]], hi ? 20 : 8));
    if (!hi) return;
    // white radiators, louvres, instruments
    plate(b, { c: WHITE, mat: MAT.PAINT }, [-0.95, cy + 1.155, -0.2], [-0.5, cy + 1.155, -0.2], [-0.5, cy + 1.155, 0.25], [-0.95, cy + 1.155, 0.25]);
    for (const x of [0.25, 0.62]) { plate(b, { c: DARK }, [x, cy + 1.155, -0.16], [x + 0.3, cy + 1.155, -0.16], [x + 0.3, cy + 1.155, 0.14], [x, cy + 1.155, 0.14]); for (let i = 0; i < 6; i++) plate(b, { c: SILVER }, [x + 0.02, cy + 1.159, -0.14 + i * 0.046], [x + 0.28, cy + 1.159, -0.14 + i * 0.046], [x + 0.28, cy + 1.159, -0.11 + i * 0.046], [x + 0.02, cy + 1.159, -0.11 + i * 0.046]); }
    b.with({ c: hex("#d9dbdd") }, () => b.box(1.17, cy + 0.88, 0.02, 0.18, 0.42, 0.4)); tube(b, hi, [1.26, cy + 0.88, 0.02], [1, 0, 0], 0.16, 0.2, { c: WHITE, mat: MAT.PAINT }); // telescope camera with its cover open
    b.with(foil(GOLD), () => b.box(1.16, cy + 0.88, -0.3, 0.16, 0.3, 0.2)); tube(b, hi, [1.24, cy + 0.88, -0.3], [1, 0, 0], 0.07, 0.075, metal());
    tube(b, hi, [-1.08, cy + 0.95, 0.16], [-1, 0, 0], 0.3, 0.085, { c: hex("#dfe1e3") }); b.with(metal(), () => b.lathe([-1.26, cy + 0.95, 0.16], [-1, 0, 0], [[0, 0.09], [0.01, 0.13], [0.02, 0.13], [0.03, 0.09]], 20)); // star tracker
    b.with(foil(COPPER), () => { b.box(-1.13, cy + 0.72, -0.12, 0.12, 0.26, 0.28); b.box(-0.86, cy + 1.2, 0.33, 0.2, 0.12, 0.16); b.box(0.82, cy + 1.2, 0.33, 0.2, 0.12, 0.14); });
    tube(b, hi, [-1.0, cy + 0.98, -0.42], [-0.5, 0.2, -1], 0.16, 0.06, metal());
    for (const s of [1, -1]) { b.with(metal(DARK), () => { for (let i = 0; i < 4; i++) b.box(s * 0.86, cy + 0.12 + i * 0.05, 0.12, 0.16, 0.012, 0.16); }); jets(b, [[[s * 0.8, cy + 1.16, -0.33], [0, 1, 0]], [[s * 0.8, cy + 1.16, 0.33], [0, 1, 0]], [[s * 0.55, cy - 0.24, 0.36], [s, -0.4, 0]], [[s * 0.55, cy - 0.24, -0.3], [s, -0.4, 0]]], 0.026); }
    for (const [x, y, z] of [[-0.3, 0.62, 0.41], [0.3, 0.7, 0.41]]) plate(b, { c: SILVER }, [x - 0.12, cy + y - 0.08, z], [x + 0.12, cy + y - 0.08, z], [x + 0.12, cy + y + 0.08, z], [x - 0.12, cy + y + 0.08, z]);
  },
};

// ── Mars Express ────────────────────────────────────────────────────────────
S.marsexpress = {
  name: "Mars Express", frameM: 12.5, faces: "-z: its instruments, toward Mars; +y: its dish",
  ref: "ESA's published dimensions (1.5 x 1.8 x 1.4 m body, 1.6 m dish, 11.42 square metres of cells, two 20 m and one 7 m radar booms) and ESA's published views; black insulation as described in the mission's 2024 paper; the Beagle 2 lander left in 2003 and is not drawn",
  make(b, hi) {
    b.with(foil(SOFT), () => b.box(0, 0, 0, 1.5, 1.8, 1.4));
    // Mars face: silver covers, camera, spectrometers, ring that held the lander
    b.with(metal(hex("#cfcbc2")), () => { b.box(-0.38, -0.5, -0.76, 0.5, 0.62, 0.12); b.box(-0.45, 0.1, -0.74, 0.36, 0.42, 0.08); });
    b.with(metal(DARK), () => b.lathe([0.12, 0.38, -0.7], [0, 0, -1], [[0, 0.44], [0.07, 0.42], [0.07, 0.36], [0, 0.36]], hi ? 40 : 12));
    if (hi) {
      tube(b, hi, [0.2, -0.55, -0.7], [0, 0, -1], 0.2, 0.12, matte(SOFT)); tube(b, hi, [0.46, -0.55, -0.7], [0, 0, -1], 0.14, 0.08, matte(SOFT)); tube(b, hi, [0.1, -0.24, -0.7], [0, 0, -1], 0.12, 0.09, metal());
      b.with(foil(GOLD), () => { b.box(0.5, -0.18, -0.77, 0.2, 0.22, 0.14); b.box(-0.6, 0.55, -0.77, 0.18, 0.2, 0.14); });
      b.with({ c: hex("#c9b47e"), mat: MAT.METAL }, () => b.box(-0.66, 0.9, -0.62, 0.2, 0.24, 0.24)); tube(b, hi, [-0.66, 1.02, -0.62], [0, 1, -0.2], 0.12, 0.08, metal()); // particle analyser
      for (const [x, y, w, h] of [[0.752, -0.3, 0.5, 0.5], [0.752, 0.45, 0.45, 0.6]]) for (const s of [1, -1]) plate(b, { c: hex("#d7d9d6") }, [s * x, y - w / 2, 0.1 - h / 2], [s * x, y + w / 2, 0.1 - h / 2], [s * x, y + w / 2, 0.1 + h / 2], [s * x, y - w / 2, 0.1 + h / 2]);
      for (const x of [-0.42, 0.1]) plate(b, { c: hex("#d7d9d6") }, [x, -0.904, -0.42], [x + 0.36, -0.904, -0.42], [x + 0.36, -0.904, 0.3], [x, -0.904, 0.3]);
      for (const y of [-0.12, 0.12]) tube(b, hi, [0.6 * Math.sign(y), -0.9, 0.5], [0.3 * Math.sign(y), -1, 0.4], 0.26, 0.085, matte(SOFT)); // star trackers
      jets(b, [[[0.7, 0.85, 0.7], [1, 1, 0.6]], [[-0.7, 0.85, 0.7], [-1, 1, 0.6]], [[0.7, -0.85, 0.7], [1, -1, 0.6]], [[-0.7, -0.85, 0.7], [-1, -1, 0.6]]], 0.045);
    }
    // engine and launch ring on the side away from Mars
    b.with(metal(SILVER), () => b.lathe([0, 0, 0.7], [0, 0, 1], [[0, 0.49], [0.09, 0.47], [0.09, 0.43], [0, 0.43]], hi ? 40 : 12)); b.with(metal(hex("#6d655c")), () => b.lathe([0, 0, 0.66], [0, 0, 1], [[0, 0.05], [0.1, 0.05], [0.18, 0.09], [0.42, 0.17]], hi ? 24 : 8));
    // fixed dish on the front face
    const d = [0, 1, 0]; b.with(matte(SOFT), () => b.lathe([0, 0.9, 0.05], d, [[0, 0.34], [0.14, 0.26]], hi ? 28 : 9));
    b.with({ c: hex("#d3d2cc") }, () => b.dish([0, 1.02, 0.05], d, 0.82, 0.3, { seg: hi ? 48 : 14, rings: hi ? 6 : 3, back: hex("#b9b8b2") }));
    // wings: open yoke frame, then four panels each side
    b.mirror(() => {
      b.with(matte(hex("#4a4650")), () => { b.cyl([0.75, 0, 0], [1.12, 0, 0], 0.07, hi ? 12 : 5); const o = [[1.1, -0.28], [1.62, -0.84], [1.98, -0.84], [1.98, 0.84], [1.62, 0.84], [1.1, 0.28]], n = [[1.3, -0.3], [1.66, -0.62], [1.8, -0.62], [1.8, 0.62], [1.66, 0.62], [1.3, 0.3]]; for (let i = 0; i < 6; i++) { const j = (i + 1) % 6; for (const z of [0.012, -0.012]) { const q = [[...o[i], z], [...o[j], z], [...n[j], z], [...n[i], z]]; b.poly(z > 0 ? q : [...q].reverse()); } } });
      b.array([3.99, 0, 0], 3.98, 1.7, { axis: "x", panels: 4, cols: hi ? 8 : 1, rows: hi ? 7 : 1, cell: hex("#1d3266"), cell2: hi ? hex("#182a5a") : null, back: SOFT, frame: hex("#3b3f4a"), gap: 0.05, thick: 0.025 });
    });
    // radar sounder: two folded boxes on one edge, 20 m booms out of each and a 7 m one toward Mars
    b.with(matte(hex("#4b463e")), () => { for (const s of [1, -1]) b.box(0.82, s * 0.45, -0.62, 0.14, 0.8, 0.2); });
    b.with(metal(hex("#c9c2ae")), () => { for (const s of [1, -1]) b.cyl([0.82, s * 0.8, -0.72], [0.82, s * 20, -0.72], 0.019, hi ? 6 : 3); b.cyl([0.82, 0, -0.72], [0.82, 0, -7.7], 0.012, hi ? 6 : 3); });
  },
};

// ── ExoMars Trace Gas Orbiter ───────────────────────────────────────────────
S.tracegasorbiter = {
  name: "ExoMars Trace Gas Orbiter", faces: "-z: its instruments, toward Mars; -y: its engine",
  ref: "ESA's published dimensions (3.2 x 2 x 2 m body, 17.5 m across the wings, 2.2 m dish) and ESA's published views; the Schiaparelli lander left in 2016 and is not drawn",
  make(b, hi) {
    const sg = hi ? 40 : 12;
    b.with(foil(SOFT), () => { slab(b, [[-0.95, -1.6], [0.95, -1.6], [1.0, -0.5], [1.0, 0.9], [0.7, 1.6], [-0.7, 1.6], [-1.0, 0.9], [-1.0, -0.5]], -0.8, 0.62); b.box(0, -1.2, 0.72, 1.5, 0.7, 0.22); });
    b.with(foil(SOFT), () => { for (const s of [1, -1]) b.lathe([s * 0.42, -0.75, 0.72], [0, 1, 0], [[0, 0.1], [0.08, 0.24], [0.2, 0.28], [1.75, 0.28], [1.87, 0.24], [1.95, 0.1]], hi ? 24 : 8, { capStart: true, capEnd: true }); }); // helium tanks under their blankets
    // engine end
    b.with(metal(hex("#c9a13c")), () => b.lathe([0, -1.6, -0.05], [0, -1, 0], [[0, 0.62], [0.05, 0.62], [0.05, 0.56], [0, 0.56]], sg)); b.with(foil(hex("#5b5e63")), () => b.lathe([0, -1.6, -0.05], [0, -1, 0], [[0.02, 0.56], [0.1, 0.2], [0.101, 0.001]], sg));
    b.with(metal(hex("#8d8478")), () => b.lathe([0, -1.62, -0.05], [0, -1, 0], [[0, 0.07], [0.14, 0.07], [0.22, 0.12], [0.5, 0.23]], hi ? 28 : 9)); b.with(matte(BLACK), () => b.lathe([0, -1.62, -0.05], [0, -1, 0], [[0.495, 0.22], [0.2, 0.09], [0.19, 0.001]], hi ? 28 : 9));
    // old lander seat at the front end
    b.with(metal(SILVER), () => b.lathe([0, 1.6, -0.05], [0, 1, 0], [[0, 0.42], [0.18, 0.38], [0.18, 0.33], [0, 0.33]], sg));
    // steerable dish on its stand
    const d = [0, -0.5, 1], p = [0, -1.28, 1.42];
    b.with(foil(SOFT), () => { for (const s of [1, -1]) b.quad([s * 0.42, -1.5, 0.8], [s * 0.42, -0.95, 0.8], [s * 0.1, -1.18, 1.42], [s * 0.1, -1.32, 1.42]); b.quad([-0.42, -1.5, 0.8], [0.42, -1.5, 0.8], [0.1, -1.32, 1.42], [-0.1, -1.32, 1.42]); b.quad([0.42, -0.95, 0.8], [-0.42, -0.95, 0.8], [-0.1, -1.18, 1.42], [0.1, -1.18, 1.42]); });
    b.with({ c: hex("#55585e"), mat: MAT.PAINT }, () => b.dish(p, d, 1.1, 0.34, { seg: hi ? 52 : 14, rings: hi ? 7 : 3, back: hex("#33353a"), feed: false }));
    { const L = Math.hypot(...d), u = d.map((v) => v / L), q = p.map((v, k) => v + u[k] * 0.86), w = [0, u[2], -u[1]]; b.with({ c: WHITE }, () => { b.lathe(p.map((v, k) => v + u[k] * 0.02), d, [[0, 0.2], [0.1, 0.14], [0.2, 0.05], [0.201, 0.001]], hi ? 24 : 8); for (let k = 0; k < 3; k++) { const a = k * 2.0944, c = Math.cos(a) * 0.72, s = Math.sin(a) * 0.72, r = (m, h) => p.map((v, t) => v + u[t] * h + w[t] * s * m + (t === 0 ? c * m : 0)); for (const e of [0.05, -0.05]) b.rod(r(1, 0.16), q.map((v, t) => v + (t === 0 ? e : 0)), 0.012); } }); b.with(matte(DARK), () => b.lathe(q, d, [[0, 0.001], [0.01, 0.14], [0.05, 0.14], [0.1, 0.05], [0.101, 0.001]], hi ? 24 : 8)); }
    // wings: blank dark yoke panel, then two long panels each side
    b.mirror(() => {
      b.with(metal(hex("#a08a5a")), () => b.box(1.06, 0.25, -0.05, 0.16, 0.2, 0.16));
      b.with(matte(hex("#3d3733")), () => slab(b, [[1.12, 0.1], [1.12, 0.4], [1.9, 1.16], [2.5, 1.16], [2.5, -0.66], [1.9, -0.66]], -0.065, -0.035));
      b.with({ c: WHITE, mat: MAT.METAL }, () => b.box(2.53, 0.25, -0.05, 0.05, 1.8, 0.035));
      b.array([5.655, 0.25, -0.034], 6.19, 1.82, { axis: "x", panels: 2, cols: hi ? 8 : 1, rows: hi ? 16 : 1, cell: hex("#1f2c66"), cell2: hi ? hex("#19255a") : null, back: hex("#1d1e22"), frame: hex("#8a7440"), gap: 0.02, thick: 0.03 });
    });
    if (!hi) return;
    // Mars side: the four instruments and relay antennas
    b.with(foil(hex("#d8a92c")), () => { b.box(-0.55, 1.05, -0.93, 0.55, 0.6, 0.28); b.box(-0.62, 0.15, -0.9, 0.34, 0.36, 0.22); });
    b.with(metal(hex("#b4b8bd")), () => b.box(0.5, 1.05, -0.92, 0.55, 0.6, 0.26)); b.with(matte(BLACK), () => { for (const [x, y] of [[0.35, 0.95], [0.6, 0.95], [0.42, 1.2]]) b.cyl([x, y, -1.05], [x, y, -1.13], 0.06, 12); });
    b.with(matte(SOFT), () => b.cyl([0.55, 0.2, -0.8], [0.55, 0.2, -0.98], 0.24, 24)); tube(b, hi, [0.55, 0.2, -0.98], [0.15, 0, -1], 0.34, 0.12, matte(SOFT)); b.with(metal(), () => b.box(0.36, 0.2, -1.1, 0.12, 0.2, 0.24)); // stereo camera on its turntable
    b.with({ c: WHITE }, () => { for (const s of [1, -1]) b.lathe([s * 0.55, -1.1, -0.8], [0, 0, -1], [[0, 0.17], [0.04, 0.17], [0.3, 0.05], [0.301, 0.001]], 24); });
    b.with(foil(SOFT), () => { b.box(0, 0.75, -0.88, 0.4, 1.2, 0.16); b.box(0, -0.35, -0.85, 1.2, 0.5, 0.1); });
    for (const s of [1, -1]) { for (let i = 0; i < 3; i++) plate(b, { c: hex("#c99a52") }, [s * 0.972, -1.25 + i * 0.01, -0.55 + i * 0.34], [s * 0.99, -0.75, -0.55 + i * 0.34], [s * 0.99, -0.75, -0.3 + i * 0.34], [s * 0.972, -1.25, -0.3 + i * 0.34]); jets(b, [[[s * 0.95, -1.62, 0.5], [s * 0.4, -1, 0.3]], [[s * 0.95, -1.62, -0.7], [s * 0.4, -1, -0.3]], [[s * 0.7, 1.55, 0.55], [s, 0.5, 0.5]], [[s * 0.7, 1.55, -0.72], [s, 0.5, -0.5]]], 0.045); }
    tube(b, hi, [0.72, 0.9, 0.62], [0.5, 0.3, 1], 0.26, 0.08, matte(SOFT)); tube(b, hi, [0.5, 1.2, 0.62], [0.1, 0.5, 1], 0.26, 0.08, matte(SOFT));
  },
};
export const DEEP = Object.entries(S).map(([id, v]) => ({ id, ...v }));
