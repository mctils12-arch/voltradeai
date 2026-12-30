// LANDERS AND ROVERS ON MARS that NASA offers no model of — our own, metres. x = right, y = the craft's front, z = up,
// ground at z = 0. Sizes are the published ones named in `ref`; the rest is laid out from the missions' own photographs.
// Curiosity, Perseverance, Ingenuity, Spirit and Opportunity, InSight and Viking are NASA's models, see nasa.json.
import { MAT, FLAG, hex, lerp } from "./meshkit.mjs";
import { kit } from "./landers.mjs";

const { foil, metal, matte, paint, seg, pol, prism, tube, pad, wheel, cells, box, nozzle } = kit;
const PI = Math.PI, D = PI / 180, WHITE = hex("#e4e2dc"), GOLD = hex("#c8962f"), GREY = hex("#8b9097"), DARK = hex("#33363b"), CELLD = hex("#191d30"), CELLB = hex("#22305c"), TAN = hex("#c6a880"), RED = hex("#b3261e");
const L = {};

/** a round fan of solar cells: `n` gores on thin ribs, facing up at height z */
function fan(b, hi, c, r, n, { cell = CELLD, rib = hex("#a8794a"), a0 = 0, back = hex("#b8a98c") } = {}) {
  const p = (k, q, z) => [c[0] + Math.cos(a0 + (k / n) * 2 * PI) * q, c[1] + Math.sin(a0 + (k / n) * 2 * PI) * q, c[2] + z];
  b.with(matte(back), () => b.poly(Array.from({ length: n }, (_, k) => p(n - k, r, -0.012))));
  for (let k = 0; k < n; k++) {
    b.with({ c: k % 2 && hi ? cell.map((v) => v * 1.18) : cell, mat: MAT.CELL }, () => b.poly([p(k, 0.05, 0), p(k, r, 0), p(k + 1, r, 0)]));
    b.with(matte(rib), () => { b.rod(p(k, 0.05, 0.004), p(k, r, 0.004), 0.008); b.rod(p(k, r, 0.0), p(k + 1, r, 0.0), 0.008); });
    if (hi) b.with(matte(rib), () => { for (const q of [0.38, 0.62, 0.84]) b.rod(p(k, r * q, 0.004), p(k + 1, r * q, 0.004), 0.004); });
  }
  b.with(metal(GREY), () => b.cyl([c[0], c[1], c[2] - 0.03], [c[0], c[1], c[2] + 0.02], 0.06, seg(hi, 14, 6)));
}

L.phoenix = { name: "Phoenix lander", ref: "NASA press kit: arrays 5.52 m from tip to tip, deck 1.5 m across, 2.2 m to the top of the mast, arm 2.35 m; the rest from NASA's photographs", make(b, hi) {
  const z = 0.98, s = seg(hi, 36, 14);
  // the body under the deck, tanks and jets, three legs
  b.with(foil(hex("#9c8a5a")), () => prism(b, 6, 0.6, 0.66, z - 0.42, z - 0.04, 0)); b.with(metal(hex("#d6d4cd")), () => b.lathe([0, 0, z - 0.04], [0, 0, 1], [[0, 0.72], [0.0, 0.75], [0.04, 0.75], [0.045, 0.001]], s, { capStart: true }));
  for (const x of [1, -1]) b.with(foil(hex("#b9b4a4")), () => b.ball([x * 0.42, -0.1, z - 0.36], 0.22, seg(hi, 20, 8)));
  for (let k = 0; k < 6; k++) nozzle(b, hi, pol(0.56, k * PI / 3 + PI / 6, z - 0.4), 0.05, 0.12);
  for (const a of [PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3]) {
    const f = pol(1.02, a, 0.05); b.with(metal(hex("#cfcfca")), () => { tube(b, hi, f, pol(0.64, a, z - 0.1), 0.032); for (const q of [0.42, -0.42]) tube(b, hi, pol(0.96, a, 0.13), pol(0.6, a + q, z - 0.36), 0.018); }); b.with(metal(GREY), () => pad(b, hi, pol(1.02, a, 0), 0.14, 0.05));
  }
  // the two arrays, east and west
  for (const x of [1, -1]) { fan(b, hi, [x * 1.84, 0, z + 0.02], 0.92, 10, { a0: PI / 10 }); b.with(metal(), () => tube(b, hi, [x * 0.7, 0, z - 0.02], [x * 0.95, 0, z], 0.025)); }
  // on the deck: ovens, chemistry box, computer covers
  box(b, foil(GOLD), -0.34, 0.3, z + 0.13, 0.34, 0.26, 0.24); if (hi) for (let i = 0; i < 4; i++) for (const q of [1, -1]) box(b, metal(), -0.46 + i * 0.08, 0.3 + q * 0.07, z + 0.26, 0.06, 0.1, 0.02);
  box(b, paint(WHITE), 0.02, 0.4, z + 0.09, 0.28, 0.22, 0.17); box(b, foil(hex("#cfcabb")), 0.26, -0.3, z + 0.1, 0.36, 0.3, 0.18); box(b, paint(WHITE), -0.3, -0.34, z + 0.07, 0.3, 0.24, 0.12);
  b.with(paint(WHITE), () => { b.cyl([-0.1, -0.46, z], [-0.1, -0.46, z + 0.3], 0.07, seg(hi, 18, 8)); }); b.with({ c: DARK, mat: MAT.GLASS }, () => b.lathe([-0.1, -0.46, z + 0.301], [0, 0, 1], [[0, 0.055], [0.002, 0.001]], seg(hi, 16, 8)));
  // camera mast, weather mast with its wind vane
  b.with(metal(hex("#d7d8d6")), () => tube(b, hi, [0.34, 0.12, z], [0.34, 0.12, z + 0.86], 0.03)); box(b, paint(WHITE), 0.34, 0.12, z + 0.92, 0.26, 0.1, 0.12); b.with(matte(DARK), () => { for (const x of [0.25, 0.43]) b.cyl([x, 0.16, z + 0.92], [x, 0.2, z + 0.92], 0.032, seg(hi, 14, 6)); });
  b.with(metal(hex("#c9cac8")), () => { tube(b, hi, [-0.55, -0.1, z], [-0.55, -0.1, 2.05], 0.012); b.rod([-0.62, -0.1, 2.05], [-0.48, -0.1, 2.05], 0.006); b.rod([-0.55, -0.1, 2.05], [-0.55, -0.1, 2.2], 0.005); });
  b.with(paint(WHITE), () => { for (const [x, y] of [[0.52, 0.32], [0.55, -0.1]]) b.cyl([x, y, z], [x, y, z + 0.28], 0.028, seg(hi, 12, 6)); });
  // the arm over the front edge, its scoop in the trench it dug
  const j = [0.3, 0.6, z + 0.14], e = [0.12, 1.42, z + 0.62], w = [0.02, 2.1, 0.26];
  b.with(metal(hex("#d0d0cb")), () => { b.cyl([0.3, 0.6, z], j, 0.07, seg(hi, 16, 8)); tube(b, hi, j, e, 0.034); tube(b, hi, e, w, 0.028); }); b.with(metal(DARK), () => { for (const p of [j, e, w]) b.ball(p, 0.055, seg(hi, 14, 6)); });
  box(b, metal(hex("#b9bab6")), 0.0, 2.16, 0.13, 0.11, 0.13, 0.18); if (hi) box(b, metal(DARK), 0.0, 2.21, 0.045, 0.1, 0.03, 0.05);
} };

// ── Pathfinder: a pyramid that landed in airbags and opened its three sides ──
L.pathfinder = { name: "Mars Pathfinder lander", ref: "NASA: 2.75 m across when open, camera about 1.5 m over the ground; the petals, bags and ramps from NASA's photographs. On it the Sojourner rover, 65 cm long and 48 cm wide", make(b, hi) {
  const a = 1.2, h = a * Math.sqrt(3) / 2, z = 0.3, r = h / 3;                     // base triangle, one side to the front
  const side = [90, 210, 330].map((q) => q * D);
  const tri = (k, inset, q) => { const c = side[k], n = [Math.cos(c), Math.sin(c)], t = [-n[1], n[0]], w = a / 2 - inset * 1.7, y0 = r + inset, y1 = r + h - inset * 2; return [[n[0] * y0 - t[0] * w, n[1] * y0 - t[1] * w, z + q], [n[0] * y0 + t[0] * w, n[1] * y0 + t[1] * w, z + q], [n[0] * y1, n[1] * y1, z + q]]; };
  // the let-down airbags, pulled in under the petals
  b.with(matte(hex("#cbb491")), () => { const n = hi ? 27 : 9; for (let i = 0; i < n; i++) { const q = (i / n) * 2 * PI, k = Math.cos(1.5 * ((q - PI / 2 + 4 * PI) % (2 * PI / 3)) - PI / 2) , out = lerp(1.02, 0.86, Math.abs(k)) + 0.07 * Math.sin(i * 2.4), rr = 0.17 + 0.05 * Math.sin(i * 1.7); b.at({ p: [Math.cos(q) * out, Math.sin(q) * out, rr * 0.55], x: [-Math.sin(q), Math.cos(q), 0], y: [Math.cos(q), Math.sin(q), 0], z: [0, 0, 1] }, () => b.at({ x: [1.35, 0, 0], y: [0, 1, 0], z: [0, 0, 0.72] }, () => b.ball([0, 0, 0], rr, seg(hi, 12, 6)))); } });
  const base = side.map((c) => pol(2 * r, c + PI, z));
  b.with(metal(hex("#c4c2ba")), () => { b.poly(base); b.poly([...base].reverse().map((p) => [p[0], p[1], z - 0.05])); });
  for (let k = 0; k < 3; k++) {
    const u = tri(k, 0, 0), d = tri(k, 0, -0.045), c = tri(k, 0.05, 0.006);
    b.with(metal(hex("#c4c2ba")), () => { const f = [u[1], u[0], u[2]]; b.poly(f); b.poly([d[0], d[1], d[2]]); for (let i = 0; i < 3; i++) { const j = (i + 1) % 3; b.quad(d[j], d[i], u[i], u[j]); } });
    b.with({ c: CELLB, mat: MAT.CELL }, () => b.poly([c[1], c[0], c[2]]));
    if (hi) b.with({ ...metal(hex("#9fa3a8")), flags: FLAG.DECAL }, () => { for (let i = 1; i < 9; i++) { const t = i / 9, p = c[0].map((v, q) => lerp(v, c[2][q], t)), q2 = c[1].map((v, q) => lerp(v, c[2][q], t)); b.rod([p[0], p[1], z + 0.009], [q2[0], q2[1], z + 0.009], 0.005); } for (let i = 1; i < 6; i++) { const t = i / 6, p = c[0].map((v, q) => lerp(v, c[1][q], t)); b.rod([p[0], p[1], z + 0.009], [lerp(p[0], c[2][0], 0.9), lerp(p[1], c[2][1], 0.9), z + 0.009], 0.004); } });
  }
  // the box of electronics, its disc antenna, the camera on its lattice mast
  b.with(foil(GOLD), () => prism(b, 3, 0.42, 0.36, z, z + 0.3, -PI / 2)); b.with(metal(hex("#d5d6d4")), () => prism(b, 3, 0.36, 0.36, z + 0.3, z + 0.32, -PI / 2));
  b.with(paint(WHITE), () => b.lathe([-0.12, -0.02, z + 0.42], [-0.35, 0.2, 1], [[-0.02, 0.05], [0, 0.145], [0.03, 0.145], [0.032, 0.001]], seg(hi, 26, 10))); b.with(metal(), () => tube(b, hi, [-0.1, -0.03, z + 0.3], [-0.12, -0.02, z + 0.42], 0.02));
  b.with(metal(hex("#cdcfcd")), () => { const T = [0, 1, 2].map((q) => pol(0.055, q * 2 * PI / 3, 0)); for (const t of T) b.rod([0.14 + t[0], -0.06 + t[1], z + 0.3], [0.14 + t[0], -0.06 + t[1], 1.36], 0.007); if (hi) for (let i = 0; i < 12; i++) for (let k = 0; k < 3; k++) { const p = T[k], q = T[(k + 1) % 3], y0 = lerp(z + 0.3, 1.36, i / 12), y1 = lerp(z + 0.3, 1.36, (i + 1) / 12); b.rod([0.14 + p[0], -0.06 + p[1], y0], [0.14 + q[0], -0.06 + q[1], y1], 0.004); } });
  b.with(paint(WHITE), () => { b.cyl([0.05, -0.06, 1.43], [0.23, -0.06, 1.43], 0.06, seg(hi, 18, 8)); b.cyl([0.14, -0.06, 1.35], [0.14, -0.06, 1.5], 0.045, seg(hi, 16, 8)); }); b.with(matte(DARK), () => { for (const x of [0.075, 0.205]) b.cyl([x, 0.0, 1.43], [x, 0.012, 1.43], 0.022, seg(hi, 12, 6)); });
  // weather mast at a petal's tip, the wind socks on it
  { const t = pol(r + h - 0.16, side[1], z); b.with(metal(), () => tube(b, hi, t, [t[0], t[1], z + 0.95], 0.009)); if (hi) b.with(paint(WHITE), () => { for (const q of [0.4, 0.65, 0.92]) b.cyl([t[0] + 0.02, t[1], z + q], [t[0] + 0.09, t[1], z + q - 0.02], 0.012, 8); }); }
  // Sojourner on its petal, as before it drove off: where it stopped for good was never published
  b.at({ p: [0, r + h * 0.42, z + 0.008], x: [0, -1, 0], y: [1, 0, 0], z: [0, 0, 1] }, () => SOJOURNER.make(b, hi));
  // the two ramps off the rover's petal: the back one down to the ground, the front one sticking out
  const y = r + h * 0.42;
  for (const [x, drop] of [[-1, z - 0.02], [1, 0.02]]) b.with(metal(hex("#b9bab8")), () => { const p0 = [x * 0.42, y, z + 0.02], p1 = [x * 1.42, y + 0.05, z + 0.02 - drop], n = hi ? 15 : 5; for (const q of [0.17, -0.17]) tube(b, hi, [p0[0], p0[1] + q, p0[2]], [p1[0], p1[1] + q, p1[2]], 0.014); for (let i = 0; i <= n; i++) { const p = p0.map((v, k) => lerp(v, p1[k], i / n)); b.rod([p[0], p[1] - 0.17, p[2]], [p[0], p[1] + 0.17, p[2]], 0.005); } });
} };

const SOJOURNER = { name: "Sojourner rover", ref: "NASA: 65 cm long, 48 cm wide, 30 cm high without its antenna, six wheels 13 cm across; the rest from NASA's photographs", make(b, hi) {
  const R = 0.065;
  for (const x of [0.2, -0.2]) for (const y of [0.245, 0.02, -0.215]) wheel(b, hi, [x, y, R], R, 0.079, { rim: metal(hex("#a9adb0")), tread: metal(hex("#8d9093")), cleats: 16, spokes: 0 });
  b.with(metal(hex("#b9bcbd")), () => { for (const x of [0.135, -0.135]) { tube(b, hi, [x, 0.245, 0.08], [x, 0.16, 0.17], 0.011); tube(b, hi, [x, 0.16, 0.17], [x, 0.0, 0.15], 0.011); tube(b, hi, [x, 0.02, 0.08], [x, 0.0, 0.15], 0.011); tube(b, hi, [x, 0.0, 0.15], [x, -0.215, 0.14], 0.011); tube(b, hi, [x, -0.215, 0.14], [x, -0.215, 0.07], 0.011); } });
  box(b, foil(hex("#cfa23c")), 0, 0.0, 0.18, 0.24, 0.42, 0.13); box(b, paint(WHITE), 0, 0.216, 0.18, 0.22, 0.012, 0.12); b.with(matte(DARK), () => { for (const x of [0.07, -0.07]) b.cyl([x, 0.22, 0.19], [x, 0.236, 0.19], 0.014, seg(hi, 12, 6)); });
  cells(b, hi, [0, -0.02, 0.285], 0.46, 0.55, { cols: hi ? 13 : 1, rows: hi ? 16 : 1, thick: 0.016, cell: CELLB, back: hex("#c9a24a"), frame: hex("#b9b5a6") });
  b.with(metal(), () => { b.rod([0.2, 0.2, 0.29], [0.2, 0.2, 0.83], 0.0035); b.cyl([0.2, 0.2, 0.28], [0.2, 0.2, 0.32], 0.01, 8); });
  b.with(metal(DARK), () => { b.cyl([0, -0.29, 0.13], [0, -0.35, 0.11], 0.03, seg(hi, 14, 6)); });
} };

L.zhurong = { name: "Zhurong rover", ref: "published in Nature Geoscience: 2.6 m long, 3.0 m wide, 1.85 m high with its panels out; the rest from China's space agency's photographs", make(b, hi) {
  const R = 0.15;
  for (const x of [0.62, -0.62]) for (const y of [0.72, 0.0, -0.66]) wheel(b, hi, [x, y, R], R, 0.2, { rim: metal(hex("#c3c7ca")), tread: metal(hex("#a2a6a9")), cleats: 20, spokes: 8, open: true });
  b.with(metal(hex("#d2d5d6")), () => { for (const x of [0.44, -0.44]) { tube(b, hi, [x, 0.72, R + 0.02], [x, 0.72, 0.4], 0.022); tube(b, hi, [x, 0.72, 0.4], [x, 0.1, 0.52], 0.026); tube(b, hi, [x, 0.0, R + 0.02], [x, 0.0, 0.34], 0.022); tube(b, hi, [x, 0.0, 0.34], [x, -0.36, 0.42], 0.024); tube(b, hi, [x, -0.66, R + 0.02], [x, -0.66, 0.38], 0.022); tube(b, hi, [x, -0.66, 0.38], [x, -0.36, 0.42], 0.024); tube(b, hi, [x, -0.36, 0.42], [x, 0.1, 0.52], 0.024); } });
  box(b, foil(hex("#cfa64a")), 0, 0.0, 0.62, 0.74, 1.36, 0.42); box(b, paint(WHITE), 0, 0.0, 0.85, 0.82, 1.42, 0.04); box(b, { c: RED }, 0, 0.684, 0.64, 0.24, 0.01, 0.16);
  // the two round windows that kept it warm
  for (const y of [0.28, -0.3]) { b.with({ c: hex("#20242c"), mat: MAT.GLASS }, () => b.lathe([0, y, 0.872], [0, 0, 1], [[0, 0.22], [0.012, 0.001]], seg(hi, 30, 12))); b.with(metal(), () => b.lathe([0, y, 0.868], [0, 0, 1], [[0, 0.25], [0.02, 0.25], [0.022, 0.215], [0.0, 0.215]], seg(hi, 30, 12))); }
  // four panels like a butterfly's wings: two to the sides, two back
  const wing = (p, x, y, z, w, h) => b.at({ p, x, y, z }, () => cells(b, hi, [w / 2, 0, 0], w, h, { cols: hi ? 9 : 1, rows: hi ? 10 : 1, cell: CELLB, cell2: hi ? CELLB.map((v) => v * 1.15) : undefined, back: hex("#cbb27a"), frame: hex("#d5d3c9"), thick: 0.025 }));
  const c = Math.cos(14 * D), s = Math.sin(14 * D);
  for (const q of [1, -1]) {
    wing([q * 0.42, 0.18, 0.88], [q * c, 0, s], [0, q, 0], [-q * s, 0, c], 1.1, 0.96);
    wing([q * 0.34, -0.66, 0.88], [q * 0.62 * c, -0.785 * c, s], [q * 0.785 * q, 0.62 * q, 0].map((v) => v), [-q * 0.62 * s, 0.785 * s, c], 1.0, 0.86);
  }
  // mast with its cameras, the dish behind it
  b.with(paint(WHITE), () => { tube(b, hi, [0, 0.6, 0.87], [0, 0.6, 1.62], 0.045); b.box(0, 0.6, 1.72, 0.42, 0.12, 0.2); }); b.with(matte(DARK), () => { for (const x of [0.14, -0.14]) b.cyl([x, 0.66, 1.73], [x, 0.7, 1.73], 0.045, seg(hi, 16, 6)); b.cyl([0, 0.66, 1.69], [0, 0.68, 1.69], 0.03, seg(hi, 12, 6)); }); box(b, paint(WHITE), 0, 0.6, 1.835, 0.12, 0.1, 0.03);
  b.with(paint(WHITE), () => b.dish([-0.26, 0.45, 1.12], [-0.3, -0.25, 1], 0.2, 0.06, { seg: seg(hi, 24, 8), rings: 3 })); b.with(metal(), () => { tube(b, hi, [-0.26, 0.45, 0.87], [-0.26, 0.45, 1.12], 0.02); b.rod([0.34, 0.5, 0.87], [0.36, 0.52, 1.5], 0.007); });
  b.with(metal(), () => { b.rod([0.18, 0.7, 0.42], [0.2, 1.02, 0.4], 0.01); b.rod([-0.18, 0.7, 0.42], [-0.2, 1.02, 0.4], 0.01); });
} };

L.beagle2 = { name: "Beagle 2 lander", ref: "published by the team that found it: base 66 cm across, four round panels of 57 cm, 1.7 m across when open; drawn with one panel still shut, as the pictures from orbit suggest; the rest from photographs of the test model", make(b, hi) {
  const s = seg(hi, 36, 14), y0 = -0.36, y1 = 0.3;
  b.with(metal(hex("#c9c6bb")), () => b.lathe([0, y0, 0.0], [0, 0, 1], [[0, 0.24], [0.02, 0.31], [0.08, 0.33], [0.085, 0.31]], s, { capStart: true })); b.with(foil(hex("#c79a3c")), () => b.lathe([0, y0, 0.05], [0, 0, 1], [[0, 0.31], [0.001, 0.001]], s));
  // the folded arm with its tools, the electronics
  box(b, paint(WHITE), 0.09, y0 - 0.05, 0.1, 0.2, 0.22, 0.1); box(b, foil(GOLD), -0.13, y0 + 0.05, 0.09, 0.16, 0.2, 0.08); b.with(metal(), () => { tube(b, hi, [-0.2, y0 - 0.12, 0.12], [0.18, y0 + 0.16, 0.15], 0.018); tube(b, hi, [0.18, y0 + 0.16, 0.15], [0.02, y0 - 0.1, 0.18], 0.018); }); b.with(metal(DARK), () => b.cyl([0.02, y0 - 0.1, 0.13], [0.02, y0 - 0.1, 0.2], 0.05, seg(hi, 16, 6)));
  b.with(metal(), () => { for (const x of [0.12, -0.12]) b.cyl([x - 0.03, -0.03, 0.05], [x + 0.03, -0.03, 0.05], 0.03, seg(hi, 12, 6)); });
  b.with(metal(hex("#c9c6bb")), () => b.lathe([0, y1, 0.02], [0, 0, 1], [[0, 0.31], [0.03, 0.33], [0.032, 0.001]], s, { capStart: true }));
  // the panel that stayed shut lies on the lid, over the radio; the others hang from its rim
  const disc = (p, tiltA, tilt, up) => { const n = [Math.cos(tiltA) * Math.sin(tilt), Math.sin(tiltA) * Math.sin(tilt), Math.cos(tilt)], x = [-Math.sin(tiltA), Math.cos(tiltA), 0], y = [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]]; b.at({ p, x, y, z: n }, () => { b.with(up ? { c: CELLB, mat: MAT.CELL } : matte(hex("#b9a37c")), () => b.lathe([0, 0, 0.012], [0, 0, 1], [[0, 0.285], [0.001, 0.001]], s)); b.with(matte(hex("#b9a37c")), () => b.lathe([0, 0, 0], [0, 0, -1], [[-0.012, 0.285], [0, 0.285], [0.001, 0.001]], s)); if (hi && up) b.with({ ...metal(hex("#9a9d9f")), flags: FLAG.DECAL }, () => { for (let i = -4; i <= 4; i++) { const h = Math.sqrt(1 - (i / 5) ** 2) * 0.28; b.rod([i * 0.056, -h, 0.0135], [i * 0.056, h, 0.0135], 0.0025); b.rod([-h, i * 0.056, 0.0135], [h, i * 0.056, 0.0135], 0.0025); } }); }); };
  disc([0, y1, 0.066], 0, 0, false);
  for (const a of [0, 90, 180]) { const q = a * D, k = 0.61; disc([Math.cos(q) * k, y1 + Math.sin(q) * k, 0.1], q + PI, 14 * D, true); }
} };

export const MARS_LANDERS = Object.entries(L).map(([id, s]) => ({ id, ...s }));
