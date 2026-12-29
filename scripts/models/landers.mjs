// LANDERS AND ROVERS ON THE MOON — our own models, metres. x = right, y = the craft's front, z = up, ground at z = 0.
// Sizes are the published ones named in `ref`; where a source gives only some of them, the rest is laid out from the
// missions' own photographs and `ref` says so. Fine detail is indicative. NASA's own Apollo Lunar Module is converted by
// nasa.mjs instead. Craft that crashed have no model: nobody knows the shape of what is left.
import { Builder, MAT, FLAG, hex, lerp } from "./meshkit.mjs";

const GOLD = hex("#c8962f"), AMBER = hex("#a96f22"), SILVER = hex("#c3c8ce"), WHITE = hex("#e4e5e3"), BLACK = hex("#1a1b1e"), GREY = hex("#8b9097"), DARK = hex("#3b3e43"),
  CELL = hex("#1c2c5e"), CELLD = hex("#15192b"), MIRROR = hex("#aeb9c6"), RED = hex("#b3261e"), TAN = hex("#c9b48a"), ORANGE = hex("#94602f"), OLIVE = hex("#8d8f86");
const foil = (c = GOLD) => ({ c, mat: MAT.FOIL }), metal = (c = SILVER) => ({ c, mat: MAT.METAL }), matte = (c = BLACK) => ({ c, mat: MAT.MATTE }), paint = (c = WHITE) => ({ c, mat: MAT.PAINT });
const PI = Math.PI, D = PI / 180;
const seg = (hi, a, b = 6) => (hi ? a : b);
const pol = (r, a, z = 0) => [Math.cos(a) * r, Math.sin(a) * r, z];
/** upright prism: n sides, corner radius r0 at z0 and r1 at z1, first corner at angle a0 */
function prism(b, n, r0, r1, z0, z1, a0 = 0, { top = true, bottom = true, c = [0, 0] } = {}) {
  const P = (r, z) => Array.from({ length: n }, (_, i) => { const p = pol(r, a0 + (i / n) * 2 * PI, z); return [p[0] + c[0], p[1] + c[1], z]; }), lo = P(r0, z0), up = P(r1, z1);
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; b.quad(lo[i], lo[j], up[j], up[i]); }
  if (top) b.poly(up);
  if (bottom) b.poly([...lo].reverse());
}
const tube = (b, hi, a, q, r) => b.cyl(a, q, r, seg(hi, 8, 4), hi);
const pad = (b, hi, p, r, h) => b.lathe(p, [0, 0, 1], [[0, r * 0.55], [h * 0.25, r * 0.86], [h, r], [h * 1.02, r * 0.93], [h * 0.4, r * 0.5], [h * 0.35, 0.001]], seg(hi, 20, 8));
/** a landing leg: main strut, two braces, a footpad on the ground */
function leg(b, hi, { a, top, foot, brace, r = 0.05, padR = 0.2, padH = 0.08, skin = metal(), padSkin = metal(), spread = 0.35 }) {
  const f = pol(foot, a, padH * 0.6), t = pol(top[0], a, top[1]);
  b.with(skin, () => { tube(b, hi, f, t, r); if (hi) { const m = f.map((v, k) => lerp(v, t[k], 0.45)); tube(b, hi, m, t, r * 1.45); } });
  b.with(metal(GREY), () => { const m = f.map((v, k) => lerp(v, t[k], 0.38)); for (const s of [1, -1]) tube(b, hi, m, pol(brace[0], a + s * spread, brace[1]), r * 0.6); });
  b.with(padSkin, () => pad(b, hi, pol(foot, a, 0), padR, padH));
}
/** wheel: axle along x at p */
function wheel(b, hi, p, r, w, { rim = metal(GREY), tread = matte(DARK), cleats = 0, spokes = 0, open = false } = {}) {
  const a = [p[0] - w / 2, p[1], p[2]], s = seg(hi, 28, 10);
  b.with(tread, () => b.lathe(a, [1, 0, 0], [[0, r * 0.9], [w * 0.12, r], [w * 0.88, r], [w, r * 0.9]], s));
  b.with(rim, () => {
    if (!open) for (const [x, k] of [[0, -1], [w, 1]]) b.lathe([a[0] + x, p[1], p[2]], [k, 0, 0], [[0, r * 0.9], [-w * 0.1, r * 0.72], [-w * 0.06, r * 0.26], [w * 0.02, r * 0.2], [w * 0.03, 0.001]], s);
    else { b.lathe(a, [1, 0, 0], [[w, r * 0.86], [0, r * 0.86]], s); b.cyl([a[0], p[1], p[2]], [a[0] + w, p[1], p[2]], r * 0.2, seg(hi, 12, 6)); }
    if (hi) for (let i = 0; i < spokes; i++) { const t = (i / spokes) * 2 * PI; for (const x of [0.15, 0.85]) b.rod([a[0] + w * x, p[1], p[2]], [a[0] + w * x, p[1] + Math.cos(t) * r * 0.9, p[2] + Math.sin(t) * r * 0.9], r * 0.022); }
    if (hi) for (let i = 0; i < cleats; i++) { const t = (i / cleats) * 2 * PI, c = Math.cos(t), q = Math.sin(t); b.at({ p: [p[0], p[1] + c * r, p[2] + q * r], y: [0, c, q], z: [0, -q, c] }, () => b.box(0, 0.004, 0, w, 0.018, r * 0.05)); }
  });
}
const cells = (b, hi, c, w, h, o = {}) => b.array(c, w, h, { cols: hi ? 8 : 1, rows: hi ? 6 : 1, thick: 0.02, cell: CELL, cell2: hi ? CELL.map((v) => v * 0.8) : undefined, ...o });
const box = (b, st, ...a) => b.with(st, () => b.box(...a));
const nozzle = (b, hi, p, r, h, dir = [0, 0, -1]) => b.with(metal(DARK), () => { b.lathe(p, dir, [[0, r * 0.3], [h * 0.3, r * 0.62], [h, r]], seg(hi, 20, 8)); b.lathe(p, dir, [[h, r * 0.96], [h * 0.3, r * 0.56], [0, 0.001]], seg(hi, 20, 8)); });
const L = {};

// ── Apollo: the car ─────────────────────────────────────────────────────────
L.lrv = { name: "Lunar Roving Vehicle", ref: "NASA NSSDC: 3.1 m long, wheelbase 2.3 m, 1.14 m high without the antennas, wheels 81.8 cm across and 23 cm wide; the rest from NASA's photographs", make(b, hi) {
  const R = 0.409;
  for (const y of [1.145, -1.145]) for (const x of [0.915, -0.915]) {
    wheel(b, hi, [x, y, R], R, 0.23, { rim: metal(SILVER), tread: metal(hex("#8d8a80")), cleats: 26, spokes: 0, open: true });
    b.with(metal(SILVER), () => { b.lathe([x - Math.sign(x) * 0.09, y, R], [Math.sign(x), 0, 0], [[0, 0.324], [0.06, 0.3], [0.1, 0.1], [0.14, 0.001]], seg(hi, 24, 8)); for (const z of [0.36, 0.5]) tube(b, hi, [x * 0.5, y * 0.96, z], [x * 0.92, y, z], 0.022); });
    // fender: a quarter hoop over the wheel, in the orange-brown of the real ones
    b.with(paint(ORANGE), () => { const n = hi ? 12 : 5, g = []; for (let i = 0; i <= n; i++) { const t = lerp(25, 155, i / n) * D; g.push([-0.15, 0.15].map((q) => [x + q, y + Math.cos(t) * 0.47, R + Math.sin(t) * 0.47])); } b.grid(g); b.grid([...g].reverse().map((q) => q.map((p) => [p[0], p[1], p[2] - 0.008]))); });
  }
  b.with(metal(SILVER), () => { for (const x of [0.42, -0.42]) tube(b, hi, [x, -1.45, 0.43], [x, 1.5, 0.43], 0.032); for (const y of [-1.45, -0.7, 0.05, 0.75, 1.5]) tube(b, hi, [-0.42, y, 0.43], [0.42, y, 0.43], 0.028); });
  box(b, metal(hex("#b8bcc0")), 0, 0, 0.46, 1.5, 1.42, 0.03);
  for (const x of [0.38, -0.38]) { // two lawn chairs
    b.with(paint(hex("#d8d3c4")), () => { b.box(x, -0.12, 0.74, 0.5, 0.46, 0.025); b.at({ p: [x, -0.36, 0.74], y: [0, -0.22, 0.975], z: [0, 0.975, 0.22] }, () => b.box(0, 0.2, 0, 0.5, 0.42, 0.025)); });
    b.with(metal(), () => { for (const q of [0.25, -0.25]) { tube(b, hi, [x + q, 0.12, 0.47], [x + q, 0.1, 0.75], 0.013); tube(b, hi, [x + q, -0.33, 0.47], [x + q, -0.46, 1.14], 0.013); } });
    b.with(metal(), () => b.box(x, 0.66, 0.56, 0.42, 0.22, 0.02));
  }
  box(b, matte(DARK), 0, 0.42, 0.86, 0.36, 0.1, 0.24); b.with(metal(), () => { tube(b, hi, [0, 0.42, 0.47], [0, 0.42, 0.78], 0.03); tube(b, hi, [0, 0.1, 0.62], [0, 0.1, 0.84], 0.016); tube(b, hi, [-0.06, 0.1, 0.84], [0.06, 0.1, 0.84], 0.016); });
  // front: batteries under their covers, the radio box, camera, the dish
  box(b, foil(hex("#cfd2d4")), 0, 1.12, 0.55, 0.78, 0.5, 0.2); box(b, foil(GOLD), 0.05, 1.46, 0.62, 0.46, 0.2, 0.3); box(b, metal(MIRROR), 0.05, 1.46, 0.775, 0.42, 0.17, 0.01);
  b.with(metal(), () => { tube(b, hi, [-0.42, 1.42, 0.45], [-0.42, 1.42, 1.95], 0.02); tube(b, hi, [0.44, 1.42, 0.45], [0.44, 1.42, 1.06], 0.016); });
  box(b, foil(hex("#d9dadb")), 0.44, 1.46, 1.13, 0.12, 0.3, 0.13); b.with(matte(), () => b.lathe([0.44, 1.61, 1.13], [0, 1, 0], [[0, 0.045], [0.08, 0.05], [0.081, 0.001]], seg(hi, 14, 6)));
  b.with(metal(GOLD), () => b.dish([-0.42, 1.42, 1.95], [0.3, -0.35, 1], 0.48, 0.13, { seg: seg(hi, 28, 10), rings: 4, back: hex("#a98f55"), face: hex("#b9a067") }));
  // back: the tool pallet
  box(b, metal(), 0, -1.32, 0.6, 0.86, 0.36, 0.3); box(b, paint(WHITE), 0.24, -1.28, 0.86, 0.34, 0.26, 0.24); box(b, paint(TAN), -0.2, -1.3, 0.83, 0.3, 0.24, 0.16);
  if (hi) b.with(metal(), () => { for (let i = 0; i < 4; i++) tube(b, hi, [-0.36 + i * 0.09, -1.5, 0.6], [-0.38 + i * 0.09, -1.54, 1.22 - i * 0.05], 0.01); });
} };

// ── Luna 9 and 13: the ball that opened its petals ──────────────────────────
const ball9 = (arms) => (b, hi) => {
  const R = 0.29, s = seg(hi, 32, 12);
  b.with(paint(hex("#cfd0cb")), () => b.lathe([0, 0, 0.0], [0, 0, 1], [[-0.02, 0.1], [0.03, 0.2], [0.12, 0.275], [0.22, R], [0.27, R * 0.98], [0.28, 0.22], [0.3, 0.2]], s));
  b.with(metal(GREY), () => b.lathe([0, 0, 0.3], [0, 0, 1], [[0, 0.2], [0.03, 0.17], [0.1, 0.12], [0.11, 0.001]], s));
  // the camera turret: 60 cm over the ground
  b.with(metal(), () => { b.cyl([0, 0, 0.38], [0, 0, 0.55], 0.04, seg(hi, 16, 6)); b.cyl([0, 0, 0.55], [0, 0, 0.61], 0.048, seg(hi, 16, 6)); });
  box(b, matte(), 0, 0.044, 0.575, 0.03, 0.02, 0.04);
  for (let k = 0; k < 4; k++) { const a = k * PI / 2 + PI / 4; // petals: quarter shells laid open
    b.with(paint(hex("#dadbd6")), () => { const n = hi ? 9 : 4, m = hi ? 9 : 4, shell = (d) => Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => { const u = i / n, v = (j / m - 0.5) * 2, out = R * 0.95 + u * 0.36, half = (0.21 * Math.sqrt(Math.max(0, 1 - (u * 0.98) ** 2)) + 0.012), z = 0.26 - Math.sin(u * PI * 0.62) * 0.2 - u * 0.05 + 0.05 * v * v * (1 - u) + d, q = v * half; return [Math.cos(a) * out - Math.sin(a) * q, Math.sin(a) * out + Math.cos(a) * q, Math.max(0.004 + d, z)]; })); b.grid(shell(0.012)); b.grid(shell(0).map((r) => [...r].reverse())); });
    const e = k * PI / 2; b.with(metal(), () => { const p = pol(0.21, e, 0.29); b.rod(p, pol(0.5, e, 0.98), 0.006); });
  }
  if (arms) for (const s2 of [1, -1]) { b.with(metal(), () => { for (const q of [0.05, -0.05]) b.rod([s2 * 0.24, q, 0.26], [s2 * 1.0, q * 0.6, 0.34], 0.008); for (const q of [0.05, -0.05]) b.rod([s2 * 1.0, q * 0.6, 0.34], [s2 * 1.74, q * 0.4, 0.06], 0.008); if (hi) for (let i = 1; i < 6; i++) b.rod([s2 * lerp(0.24, 1, i / 6), 0.045, lerp(0.26, 0.34, i / 6)], [s2 * lerp(0.24, 1, (i + 0.8) / 6), -0.04, lerp(0.26, 0.34, i / 6)], 0.004); }); b.with(metal(GREY), () => b.cyl([s2 * 1.74, 0, 0.0], [s2 * 1.74, 0, 0.13], 0.05, seg(hi, 14, 6))); }
};
L.luna9 = { name: "Luna 9 landing capsule", ref: "published: capsule 58 cm across, four petals, four whip antennas; the rest from photographs of the flight spare", make: ball9(false) };
L.luna13 = { name: "Luna 13 landing capsule", ref: "published: capsule 58 cm across, four petals, two folding arms 1.5 m long; the rest from photographs of the flight spare", make: ball9(true) };

// ── the heavy Luna landing stage: tanks, four legs ──────────────────────────
function kt(b, hi) {
  for (let k = 0; k < 4; k++) { const a = k * PI / 2 + PI / 4;
    b.with(foil(OLIVE), () => { b.ball(pol(0.93, a, 1.06), 0.46, seg(hi, 24, 10)); });
    b.with(foil(hex("#777a72")), () => { const e = k * PI / 2; b.cyl(pol(0.93, e, 0.72), pol(0.93, e, 1.38), 0.27, seg(hi, 20, 8)); });
    b.with(metal(GREY), () => { const p = pol(0.95, a, 1.06), q = pol(0.95, a + PI / 2, 1.06); tube(b, hi, p, q, 0.06); });
    leg(b, hi, { a, top: [1.3, 1.25], foot: 1.86, brace: [1.05, 0.7], r: 0.045, padR: 0.3, padH: 0.1, skin: metal(SILVER), padSkin: metal(hex("#a9adb0")), spread: 0.55 });
  }
  b.with(foil(hex("#8a8c84")), () => b.cyl([0, 0, 0.75], [0, 0, 1.4], 0.52, seg(hi, 24, 10)));
  nozzle(b, hi, [0, 0, 0.8], 0.22, 0.42); for (const s of [1, -1]) nozzle(b, hi, [s * 0.4, 0, 0.72], 0.09, 0.2);
  box(b, metal(GREY), 0, 0, 1.5, 1.5, 1.5, 0.06);
  if (hi) b.with(metal(DARK), () => { for (let k = 0; k < 8; k++) tube(b, hi, pol(0.52, k * PI / 4, 1.38), pol(0.98, k * PI / 4 + 0.2, 1.48), 0.02); });
}
L.luna16 = { name: "Luna 16, 20 and 24 sample lander", ref: "published: 3.96 m high, 4 m across the feet, return capsule 50 cm; shown as it landed, laid out from photographs of the flight spare", make(b, hi) {
  kt(b, hi); const s = seg(hi, 28, 10);
  b.with(foil(hex("#9b9d96")), () => b.lathe([0, 0, 1.53], [0, 0, 1], [[0, 0.62], [0.08, 0.7], [0.3, 0.7], [0.38, 0.6], [0.4, 0.3]], s));
  for (let k = 0; k < 3; k++) { const a = k * 2 * PI / 3; b.with(foil(OLIVE), () => b.ball(pol(0.36, a, 2.2), 0.33, seg(hi, 22, 8))); if (hi) b.with(metal(GREY), () => { tube(b, hi, pol(0.62, a + 1, 1.9), pol(0.2, a + 1, 2.7), 0.02); }); }
  b.with(metal(hex("#a7aaa6")), () => b.lathe([0, 0, 2.45], [0, 0, 1], [[0, 0.3], [0.08, 0.34], [0.72, 0.31], [0.82, 0.24]], s));
  b.with(paint(hex("#b9a888")), () => b.ball([0, 0, 3.56], 0.25, seg(hi, 28, 10))); b.with(metal(DARK), () => b.lathe([0, 0, 3.53], [0, 0, 1], [[0, 0.254], [0.05, 0.254]], s));
  if (hi) b.with(metal(), () => { for (let k = 0; k < 4; k++) b.rod(pol(0.15, k * PI / 2, 3.72), pol(0.42, k * PI / 2, 3.95), 0.006); });
  // the drill: an arm over the side with the drill head standing on the ground
  b.with(metal(SILVER), () => { for (const q of [0.24, -0.24]) tube(b, hi, [q, 0.85, 1.4], [q * 0.6, 1.72, 0.75], 0.03); }); b.with(paint(hex("#b8bab4")), () => b.cyl([0, 1.78, 0.08], [0, 1.78, 0.98], 0.1, seg(hi, 18, 8)));
  b.with(metal(), () => { b.rod([0.8, -0.8, 1.5], [0.95, -0.95, 2.3], 0.01); b.lathe([0.95, -0.95, 2.3], [0, 0, 1], [[0, 0.02], [0.22, 0.12]], seg(hi, 14, 6)); });
} };
L.luna17 = { name: "Luna 17 and 21 landing stage", ref: "published: about 4 m across the feet, ramps front and back for the rover; laid out from photographs by the rover and of the flight spare", make(b, hi) {
  kt(b, hi);
  for (const f of [1, -1]) for (const x of [0.62, -0.62]) b.with(metal(hex("#a3a7aa")), () => { // two rails each way, folded out to the ground
    const a = [x, f * 0.75, 1.55], q = [x, f * 3.15, 0.04], w = 0.13, n = [0, f * 1.51, 2.4].map((v) => v / Math.hypot(1.51, 2.4));
    b.poly((f > 0 ? [[a[0] - w, a[1], a[2]], [a[0] + w, a[1], a[2]], [q[0] + w, q[1], q[2]], [q[0] - w, q[1], q[2]]] : [[a[0] + w, a[1], a[2]], [a[0] - w, a[1], a[2]], [q[0] - w, q[1], q[2]], [q[0] + w, q[1], q[2]]]).map((p) => [...p]).reverse());
    for (const e of [w, -w]) tube(b, hi, [a[0] + e, a[1], a[2] + 0.02], [q[0] + e, q[1], q[2] + 0.02], 0.025);
    if (hi) for (let i = 1; i < 14; i++) { const p = a.map((v, k) => lerp(v, q[k], i / 14) + n[k] * 0.01); b.rod([p[0] - w, p[1], p[2]], [p[0] + w, p[1], p[2]], 0.009); }
  });
  b.with(metal(GREY), () => { for (const x of [0.62, -0.62]) tube(b, hi, [x, -0.75, 1.56], [x, 0.75, 1.56], 0.05); });
} };
L.lunokhod = { name: "Lunokhod rover", ref: "published: 2.2 m long, 1.35 m high, eight wheels 51 cm across; the rest from photographs of the flight spare. The lid is drawn open, as it drove", make(b, hi) {
  const R = 0.255, s = seg(hi, 40, 14);
  for (const x of [0.7, -0.7]) for (const y of [0.85, 0.28, -0.28, -0.85]) { wheel(b, hi, [x, y, R], R, 0.2, { rim: metal(hex("#9a9ea2")), tread: metal(hex("#6f7276")), cleats: 18, spokes: 16, open: true }); b.with(metal(GREY), () => { tube(b, hi, [x * 0.55, y * 0.9, 0.46], [x * 0.88, y, R], 0.03); tube(b, hi, [x * 0.55, y * 0.9, 0.34], [x * 0.88, y, R], 0.022); }); }
  b.with(metal(GREY), () => { for (const x of [0.38, -0.38]) tube(b, hi, [x, -0.95, 0.42], [x, 0.95, 0.42], 0.035); });
  // the tub: a round pan, wider at the top
  b.at({ p: [0, 0, 0.42], x: [0.9, 0, 0] }, () => { b.with(metal(hex("#c9cbc8")), () => b.lathe([0, 0, 0], [0, 0, 1], [[0, 0.62], [0.05, 0.78], [0.5, 1.02], [0.56, 1.05], [0.6, 1.05]], s, { capStart: true })); b.with(metal(MIRROR), () => b.lathe([0, 0, 0.6], [0, 0, 1], [[0, 1.05], [0.02, 0.98], [0.03, 0.001]], s)); });
  // the lid, hinged at the back, its cells to the sky
  b.at({ p: [0, -1.02, 1.03], x: [0.9, 0, 0], y: [0, -0.94, 0.34], z: [0, 0.34, 0.94] }, () => { b.with({ c: CELL, mat: MAT.CELL }, () => b.lathe([0, 1.02, 0.0], [0, 0, 1], [[0, 1.0], [0.015, 0.001]], s)); b.with(metal(hex("#c9cbc8")), () => b.lathe([0, 1.02, 0], [0, 0, -1], [[-0.02, 1.04], [0.03, 1.04], [0.14, 0.85], [0.18, 0.001]], s)); if (hi) b.with({ ...metal(GREY), flags: FLAG.DECAL }, () => { for (let i = -4; i <= 4; i++) { const h = Math.sqrt(1 - (i / 5) ** 2) * 0.97; b.box(i * 0.2, 1.02, 0.018, 0.012, h * 2, 0.004); b.box(0, 1.02 + i * 0.2, 0.018, h * 2, 0.012, 0.004); } }); });
  // eyes, antennas, the French reflector
  b.with(metal(DARK), () => { for (const x of [0.17, -0.17]) { b.cyl([x, 0.86, 0.86], [x, 1.08, 0.83], 0.085, seg(hi, 18, 8)); } }); b.with({ c: BLACK, mat: MAT.GLASS }, () => { for (const x of [0.17, -0.17]) b.lathe([x, 1.085, 0.829], [0, 1, -0.13], [[0, 0.07], [0.004, 0.001]], seg(hi, 18, 8)); });
  box(b, paint(hex("#dfe3e6")), 0, 1.07, 1.0, 0.44, 0.09, 0.19); if (hi) for (let i = 0; i < 7; i++) for (let j = 0; j < 2; j++) box(b, { c: hex("#5d7fa5"), mat: MAT.GLASS }, -0.18 + i * 0.06, 1.118, 0.96 + j * 0.08, 0.05, 0.006, 0.06);
  b.with(metal(), () => { tube(b, hi, [-0.55, 0.6, 0.98], [-0.55, 0.6, 1.22], 0.02); b.lathe([-0.55, 0.6, 1.22], [0, 0, 1], [[0, 0.02], [0.13, 0.075], [0.135, 0.001]], seg(hi, 16, 6)); tube(b, hi, [0.5, 0.62, 0.98], [0.5, 0.62, 1.12], 0.025); b.cyl([0.5, 0.62, 1.12], [0.56, 0.74, 1.35], 0.03, seg(hi, 12, 6)); });
  if (hi) b.with(metal(GOLD), () => { const a = [0.5, 0.62, 1.12], q = [0.06, 0.12, 0.23]; for (let i = 0; i < 9; i++) b.lathe(a.map((v, k) => v + q[k] * i / 9), q, [[0, 0.05], [0.01, 0.055], [0.02, 0.05]], 14); });
  b.with(metal(GREY), () => tube(b, hi, [0, -0.9, 0.5], [0, -1.12, 0.12], 0.02)); wheel(b, hi, [0, -1.13, 0.1], 0.1, 0.04, {});
} };

// ── Surveyor ────────────────────────────────────────────────────────────────
const surveyor = (scoop) => (b, hi) => {
  const r = 0.028, T = (k, q = 0) => PI / 2 + k * 2 * PI / 3 + q, up = [0, 1, 2].map((k) => pol(0.5, T(k), 1.45)), lo = [0, 1, 2].map((k) => pol(1.0, T(k), 0.62));
  b.with(paint(WHITE), () => { for (let k = 0; k < 3; k++) { const n = (k + 1) % 3; tube(b, hi, lo[k], lo[n], r); tube(b, hi, up[k], up[n], r); tube(b, hi, lo[k], up[k], r); tube(b, hi, lo[k], up[n], r * 0.8); tube(b, hi, lo[n], up[k], r * 0.8); const m = lo[k].map((v, i) => (v + lo[n][i]) / 2); for (const j of [k, n]) tube(b, hi, m, up[j], r * 0.7); } });
  for (let k = 0; k < 3; k++) {
    b.with(paint(WHITE), () => { const f = pol(2.02, T(k), 0.16); tube(b, hi, f, pol(1.02, T(k), 0.62), 0.045); tube(b, hi, f, pol(0.78, T(k), 1.25), 0.032); for (const s of [1, -1]) tube(b, hi, pol(1.5, T(k), 0.4), pol(1.0, T(k, s * 0.35), 0.62), 0.024); });
    b.with(paint(hex("#d6d6d2")), () => b.lathe(pol(2.02, T(k), 0), [0, 0, 1], [[0, 0.1], [0.02, 0.13], [0.09, 0.152], [0.13, 0.15], [0.17, 0.08], [0.175, 0.001]], seg(hi, 22, 8))); b.with(paint(hex("#b9b9b4")), () => b.cyl(pol(0.98, T(k), 0.02), pol(0.98, T(k), 0.4), 0.1, seg(hi, 16, 6)));
    nozzle(b, hi, pol(0.86, T(k, 0.5), 0.6), 0.07, 0.17); b.with(foil(hex("#a9acae")), () => { b.ball(pol(0.78, T(k, 0.32), 0.78), 0.14, seg(hi, 18, 8)); b.ball(pol(0.78, T(k, -0.32), 0.78), 0.14, seg(hi, 18, 8)); });
  }
  // the two electronics boxes with mirror tops
  for (const [a, w] of [[T(0, PI / 3), 0.56], [T(1, PI / 3), 0.46]]) b.at({ p: pol(0.62, a, 1.0), x: [-Math.sin(a), Math.cos(a), 0], y: [-Math.cos(a), -Math.sin(a), 0] }, () => { box(b, foil(hex("#d2d4d6")), 0, 0, 0, w, 0.36, 0.5); if (hi) for (let i = 0; i < 5; i++) for (let j = 0; j < 3; j++) box(b, metal(MIRROR), (i - 2) * w / 5, (j - 1) * 0.115, 0.256, w / 5 - 0.012, 0.105, 0.008); else box(b, metal(MIRROR), 0, 0, 0.256, w, 0.34, 0.008); });
  // mast, solar panel, flat antenna
  b.with(paint(WHITE), () => { tube(b, hi, [0, 0, 1.4], [0, 0, 2.62], 0.04); for (const p of up) tube(b, hi, p, [0, 0, 1.85], 0.02); tube(b, hi, [-0.55, 0, 2.6], [0.62, 0, 2.6], 0.03); });
  b.at({ p: [-0.62, 0.05, 2.62], y: [0, 0.8, 0.6], z: [0, -0.6, 0.8] }, () => cells(b, hi, [0, 0, 0], 0.76, 1.12, { cols: hi ? 11 : 1, rows: hi ? 14 : 1, cell: CELLD, frame: WHITE, back: WHITE }));
  b.at({ p: [0.62, 0.05, 2.62], y: [0, 0.75, 0.66], z: [0, -0.66, 0.75] }, () => { box(b, paint(hex("#dcdcd8")), 0, 0, 0, 0.97, 0.97, 0.05); if (hi) b.with({ ...matte(DARK), flags: FLAG.DECAL }, () => { for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) b.box(-0.44 + i * 0.08, -0.44 + j * 0.08 + (i % 2) * 0.02, 0.027, 0.008, 0.04, 0.004); }); });
  for (const s of [1, -1]) { const e = pol(1.55, T(s > 0 ? 1 : 2, s * 0.15), 1.5); b.with(paint(WHITE), () => tube(b, hi, pol(0.7, T(s > 0 ? 1 : 2), 1.1), e, 0.016)); b.with(paint(WHITE), () => b.lathe(e, [0, 0, 1], [[0, 0.02], [0.22, 0.1], [0.225, 0.001]], seg(hi, 18, 6))); }
  // the camera: a tube with a mirror hood
  b.with(paint(WHITE), () => b.cyl([0.42, 0.62, 0.95], [0.48, 0.74, 1.42], 0.11, seg(hi, 20, 8))); b.with(metal(DARK), () => b.cyl([0.48, 0.74, 1.42], [0.505, 0.79, 1.62], 0.12, seg(hi, 20, 8))); box(b, { c: MIRROR, mat: MAT.GLASS }, 0.52, 0.91, 1.53, 0.12, 0.02, 0.12);
  if (scoop) { b.with(metal(), () => { for (const q of [0.04, -0.04]) { b.rod([-0.45 + q, 0.8, 0.7], [-0.6 + q, 1.5, 0.75], 0.01); b.rod([-0.6 + q, 1.5, 0.75], [-0.7 + q, 2.05, 0.2], 0.01); } }); box(b, metal(GREY), -0.71, 2.1, 0.12, 0.07, 0.13, 0.06); }
};
L.surveyor = { name: "Surveyor lander", ref: "NASA's 1966 press kit: about 3 m (10 ft) high, 4.3 m (14 ft) across the feet, solar panel about 0.85 square metres; the rest from NASA's photographs", make: surveyor(false) };
L.surveyor3 = { name: "Surveyor 3 lander", ref: "NASA's 1966 press kit: about 3 m (10 ft) high, 4.3 m (14 ft) across the feet; the rest, digging arm included, from the Apollo 12 crew's photographs", make: surveyor(true) };

// ── China ───────────────────────────────────────────────────────────────────
function changeBase(b, hi, { top }) {
  b.with(foil(GOLD), () => prism(b, 8, 1.24, 1.24, 0.83, top, PI / 8));
  if (hi) b.with(foil(AMBER), () => { for (let k = 0; k < 8; k++) { const a = k * PI / 4; b.at({ p: pol(1.15, a, (0.83 + top) / 2), x: [-Math.sin(a), Math.cos(a), 0], y: [Math.cos(a), Math.sin(a), 0] }, () => b.box(0, 0.006, 0, 0.62, 0.012, (top - 0.83) * 0.7)); } });
  for (let k = 0; k < 4; k++) leg(b, hi, { a: k * PI / 2 + PI / 4, top: [1.26, top - 0.1], foot: 2.17, brace: [1.2, 0.92], r: 0.055, padR: 0.24, padH: 0.1, skin: metal(hex("#d5d7d8")), padSkin: metal(hex("#b9bcbf")), spread: 0.3 });
  nozzle(b, hi, [0, 0, 0.86], 0.36, 0.46);
  b.with(foil(hex("#bfa15a")), () => { for (let k = 0; k < 4; k++) b.ball(pol(0.72, k * PI / 2, 0.83), 0.24, seg(hi, 18, 8)); });
}
const wingsOut = (b, hi, z, { w = 1.25, h = 1.5, tilt = 26 } = {}) => { for (const s of [1, -1]) b.at({ p: [s * 1.18, 0, z], x: [s * Math.cos(tilt * D), 0, Math.sin(tilt * D)], y: [0, s, 0], z: [-s * Math.sin(tilt * D), 0, Math.cos(tilt * D)] }, () => cells(b, hi, [w / 2 + 0.06, 0, 0], w, h, { axis: "x", panels: 1, cols: hi ? 10 : 1, rows: hi ? 9 : 1, cell: CELLD, back: hex("#c9a24a") })); };
L.change3 = { name: "Chang'e 3 and 4 lander", ref: "published: 4.76 m across the feet, eight-sided body 0.83 m over the ground; the rest from the rovers' photographs", make(b, hi) {
  changeBase(b, hi, { top: 1.86 }); wingsOut(b, hi, 1.86);
  box(b, metal(hex("#d9dcde")), 0, 0, 1.88, 1.5, 1.5, 0.04);
  for (const x of [0.36, -0.36]) b.with(metal(hex("#c6cacd")), () => { const a = [x, 1.1, 1.8], q = [x, 2.75, 0.05]; for (const e of [0.1, -0.1]) tube(b, hi, [a[0] + e, a[1], a[2]], [q[0] + e, q[1], q[2]], 0.02); for (let i = 0; i <= (hi ? 14 : 4); i++) { const t = i / (hi ? 14 : 4), p = a.map((v, k) => lerp(v, q[k], t)); b.rod([p[0] - 0.1, p[1], p[2]], [p[0] + 0.1, p[1], p[2]], 0.01); } });
  box(b, foil(hex("#d8d9da")), 0.5, -0.5, 2.05, 0.4, 0.4, 0.3); b.with(paint(WHITE), () => { b.cyl([-0.5, -0.45, 1.9], [-0.5, -0.45, 2.45], 0.05, seg(hi, 12, 6)); b.dish([-0.5, -0.45, 2.5], [0.5, 0.3, 1], 0.26, 0.09, { seg: seg(hi, 22, 8), rings: 3 }); });
  box(b, metal(DARK), -0.2, 0.5, 2.0, 0.22, 0.2, 0.2); box(b, { c: RED }, 1.146, 0, 1.5, 0.01, 0.36, 0.24); b.with(metal(), () => b.rod([0.5, 0.5, 1.9], [0.62, 0.62, 2.9], 0.01));
} };
L.change5 = { name: "Chang'e 5 and 6 lander", ref: "no size is published that we could find: the leg span is taken from Chang'e 3, whose landing gear it shares, and the rest from the missions' photographs; shown as it landed, with the climb stage on top", make(b, hi) {
  changeBase(b, hi, { top: 1.8 }); wingsOut(b, hi, 1.7, { w: 1.3, h: 1.3, tilt: 0 });
  box(b, metal(hex("#cfd2d4")), 0, 0, 1.84, 1.5, 1.5, 0.08);
  b.with(foil(hex("#c9cdd0")), () => prism(b, 8, 0.5, 0.86, 1.9, 2.3, PI / 8)); b.with(foil(GOLD), () => prism(b, 8, 0.86, 0.86, 2.3, 2.95, PI / 8)); b.with(metal(hex("#d6d9db")), () => prism(b, 8, 0.8, 0.62, 2.95, 3.05, PI / 8));
  for (let k = 0; k < 4; k++) b.with(foil(hex("#d8d4c4")), () => b.ball(pol(0.72, k * PI / 2 + PI / 4, 2.35), 0.27, seg(hi, 20, 8)));
  for (const s of [1, -1]) b.at({ p: [s * 0.82, 0, 2.62], x: [0, 1, 0], y: [0, 0, 1], z: [s, 0, 0] }, () => cells(b, hi, [0, 0, 0.03], 0.62, 0.6, { cell: CELLD }));
  b.with(metal(DARK), () => b.lathe([0, 0, 3.05], [0, 0, 1], [[0, 0.3], [0.05, 0.3], [0.06, 0.22], [0.02, 0.2]], seg(hi, 24, 8))); if (hi) b.with(metal(), () => { for (let k = 0; k < 3; k++) { const a = k * 2 * PI / 3; tube(b, hi, pol(0.24, a, 3.06), pol(0.3, a, 3.24), 0.025); } });
  // drill mast down the side, scoop arm, flag
  box(b, metal(hex("#c9ccce")), 0.35, 1.22, 1.7, 0.16, 0.14, 2.3); b.with(metal(), () => { tube(b, hi, [-0.7, 1.05, 1.95], [-0.5, 2.1, 1.6], 0.045); tube(b, hi, [-0.5, 2.1, 1.6], [-0.35, 2.9, 0.35], 0.04); }); box(b, metal(GREY), -0.34, 2.95, 0.25, 0.12, 0.14, 0.18);
  b.with(metal(), () => b.rod([-1.0, 0.75, 1.85], [-1.35, 1.0, 2.75], 0.012)); b.at({ p: [-1.35, 1.0, 2.6] }, () => { box(b, { c: RED, mat: MAT.MATTE }, 0.24, 0.0, 0, 0.46, 0.006, 0.3); });
} };
L.yutu = { name: "Yutu rover", ref: "published: 1.5 m long, 1 m wide, mast 1.5 m, six wheels; the rest from the landers' photographs", make(b, hi) {
  const R = 0.15;
  for (const x of [0.43, -0.43]) for (const y of [0.52, 0.0, -0.52]) { wheel(b, hi, [x, y, R], R, 0.15, { rim: metal(SILVER), tread: metal(hex("#8f9498")), cleats: 20, spokes: 10, open: true }); b.with(metal(), () => tube(b, hi, [x * 0.8, y, R], [x * 0.8, y * 0.6, 0.42], 0.018)); }
  b.with(metal(), () => { for (const x of [0.34, -0.34]) tube(b, hi, [x, -0.35, 0.42], [x, 0.35, 0.42], 0.022); });
  box(b, foil(GOLD), 0, -0.02, 0.6, 0.62, 1.0, 0.42); box(b, metal(hex("#d2d5d7")), 0, -0.02, 0.82, 0.68, 1.06, 0.02); box(b, { c: RED }, 0, 0.485, 0.62, 0.22, 0.008, 0.15);
  for (const s of [1, -1]) b.at({ p: [s * 0.34, -0.02, 0.83], x: [s * 0.9, 0, 0.43], y: [0, s, 0], z: [-0.43 * s, 0, 0.9] }, () => cells(b, hi, [0.42, 0, 0], 0.8, 0.96, { cell: CELLD, back: hex("#cda94f") }));
  b.with(paint(WHITE), () => { tube(b, hi, [0, 0.36, 0.83], [0, 0.36, 1.36], 0.03); b.box(0, 0.36, 1.4, 0.44, 0.07, 0.06); }); b.with(matte(), () => { for (const x of [0.18, 0.07, -0.07, -0.18]) b.cyl([x, 0.38, 1.44], [x, 0.47, 1.44], 0.032, seg(hi, 12, 6)); });
  b.with(paint(WHITE), () => b.dish([0, 0.26, 1.42], [0.2, -0.7, 0.6], 0.17, 0.05, { seg: seg(hi, 20, 8), rings: 3 })); b.with(metal(), () => b.rod([0.25, -0.45, 0.83], [0.26, -0.48, 1.25], 0.007));
  b.with(metal(), () => { b.rod([0.1, 0.5, 0.5], [0.1, 0.72, 0.42], 0.014); }); box(b, metal(GREY), 0.1, 0.74, 0.38, 0.09, 0.07, 0.07);
} };

// ── India, Japan ────────────────────────────────────────────────────────────
L.vikram = { name: "Vikram lander", ref: "ISRO brochure: 2.0 x 2.0 x 1.166 m body; the legs, ramp and the rest from ISRO's photographs", make(b, hi) {
  const z0 = 0.62, z1 = z0 + 1.166, w0 = 1.0, w1 = 0.78, P = (w, z) => [[w, -w, z], [w, w, z], [-w, w, z], [-w, -w, z]], lo = P(w0, z0 + 0.12), up = P(w1, z1), bt = P(w0 * 0.92, z0);
  b.with(foil(GOLD), () => { for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; b.quad(bt[i], bt[j], lo[j], lo[i]); b.quad(lo[i], lo[j], up[j], up[i]); } b.poly([...bt].reverse()); }); b.with(metal(hex("#cfd3d6")), () => b.poly(up));
  for (let k = 0; k < 4; k++) { const a = k * PI / 2; if (k === 1) continue; const n = [Math.cos(a), Math.sin(a), 0], t = [-n[1], n[0], 0], s = Math.hypot(w0 - w1, 1.046), u = [-n[0] * (w0 - w1) / s, -n[1] * (w0 - w1) / s, 1.046 / s], m = (w0 + w1) / 2; b.at({ p: [n[0] * m, n[1] * m, z0 + 0.643], x: t, y: u, z: [n[0] * u[2], n[1] * u[2], (w0 - w1) / s] }, () => cells(b, hi, [0, 0, 0.03], 1.42, 0.92, { cols: hi ? 12 : 1, rows: hi ? 8 : 1 })); }
  for (let k = 0; k < 4; k++) leg(b, hi, { a: k * PI / 2 + PI / 4, top: [1.2, 1.35], foot: 2.05, brace: [1.25, 0.72], r: 0.05, padR: 0.23, padH: 0.09, skin: foil(GOLD), padSkin: metal(hex("#b5b9bc")), spread: 0.32 });
  for (const x of [0.45, -0.45]) for (const y of [0.45, -0.45]) nozzle(b, hi, [x, y, z0], 0.13, 0.27);
  b.with(metal(hex("#c0c5c9")), () => { const a = [0, 0.98, 0.75], q = [0, 2.75, 0.03], w = 0.42; b.poly([[a[0] + w, a[1], a[2]], [a[0] - w, a[1], a[2]], [q[0] - w, q[1], q[2]], [q[0] + w, q[1], q[2]]]); b.poly([[a[0] - w, a[1], a[2] - 0.03], [a[0] + w, a[1], a[2] - 0.03], [q[0] + w, q[1], q[2] - 0.02], [q[0] - w, q[1], q[2] - 0.02]]); if (hi) for (let i = 1; i < 16; i++) { const p = a.map((v, k) => lerp(v, q[k], i / 16)); b.rod([-w, p[1], p[2] + 0.01], [w, p[1], p[2] + 0.01], 0.008); } });
  box(b, matte(DARK), 0, 0.93, 1.05, 0.8, 0.12, 0.5);
  b.with(paint(WHITE), () => { b.dish([0.35, -0.3, 2.0], [0.2, 0.3, 1], 0.2, 0.07, { seg: seg(hi, 20, 8), rings: 3 }); tube(b, hi, [0.35, -0.3, z1], [0.35, -0.3, 2.0], 0.025); }); box(b, foil(hex("#d8d9da")), -0.35, 0.2, z1 + 0.12, 0.3, 0.3, 0.24); b.with(metal(), () => { b.rod([-0.5, -0.5, z1], [-0.55, -0.55, 2.5], 0.008); });
} };
L.pragyan = { name: "Pragyan rover", ref: "ISRO brochure: 917 x 750 x 397 mm; the rest from the lander's photographs", make(b, hi) {
  const R = 0.085;
  for (const x of [0.32, -0.32]) for (const y of [0.35, 0, -0.35]) { wheel(b, hi, [x, y, R], R, 0.1, { rim: metal(SILVER), tread: metal(hex("#9ba0a4")), cleats: 16, spokes: 8, open: true }); b.with(metal(), () => tube(b, hi, [x * 0.76, y, R], [x * 0.76, y * 0.5, 0.2], 0.011)); }
  box(b, foil(GOLD), 0, 0, 0.25, 0.42, 0.62, 0.17); box(b, metal(hex("#d0d4d7")), 0, 0, 0.34, 0.46, 0.66, 0.012);
  b.at({ p: [-0.24, 0, 0.345], x: [0, 1, 0], y: [-0.34, 0, 0.94], z: [0.94, 0, 0.34] }, () => cells(b, hi, [0, 0.24, 0], 0.72, 0.46, { cell: CELL }));
  b.with(metal(DARK), () => { for (const x of [0.12, -0.12]) b.cyl([x, 0.3, 0.375], [x, 0.36, 0.37], 0.025, seg(hi, 12, 6)); }); b.with(metal(), () => { b.rod([0.18, -0.25, 0.34], [0.18, -0.25, 0.6], 0.005); });
} };
L.slim = { name: "SLIM lander", ref: "JAXA: 2.4 m high, 1.7 m long, 2.7 m wide; drawn as its small rover photographed it, standing on its nose with the engines up; the rest from JAXA's pictures", make(b, hi) {
  // built upright (engines down, solar side +y), then stood on its nose, solar side to the west (+y is turned there by the site)
  const up = () => {
    const prof = [[0, 0.98, 0.62], [0.18, 1.3, 0.78], [1.2, 1.35, 0.85], [1.75, 1.15, 0.78], [2.05, 0.72, 0.52]], n = seg(hi, 36, 14), ring = ([z, w, d]) => Array.from({ length: n }, (_, i) => { const t = (i / n) * 2 * PI, c = Math.cos(t), s = Math.sin(t), e = 0.62; return [Math.sign(c) * Math.abs(c) ** e * w, Math.sign(s) * Math.abs(s) ** e * d, z + 0.2]; });
    b.grid(prof.map(ring), { wrapV: true, capStart: true, capEnd: true, rev: true, styleAt: (i, j) => { const s = Math.sin((j / n) * 2 * PI); return s > 0.25 && i > 0 ? { c: CELLD, mat: MAT.CELL } : foil(hex("#c9a04a")); } });
    if (hi) b.with({ ...metal(GREY), flags: FLAG.DECAL }, () => { for (let i = -5; i <= 5; i++) b.box(i * 0.2, 0.865, 0.95, 0.012, 0.02, 0.95); });
    nozzle(b, hi, [0.42, 0, 0.24], 0.16, 0.36); // the second nozzle was lost on the way down
    b.with(metal(DARK), () => b.lathe([-0.42, 0, 0.22], [0, 0, -1], [[0, 0.09], [0.05, 0.07], [0.06, 0.001]], seg(hi, 16, 6)));
    for (const [x, y] of [[0.85, 0.45], [-0.85, 0.45], [0.85, -0.45], [-0.85, -0.45], [0, -0.7]]) b.with(metal(hex("#a9adb0")), () => { tube(b, hi, [x, y, 0.3], [x * 1.12, y * 1.12, 0.05], 0.03); b.ball([x * 1.12, y * 1.12, 0.05], 0.1, seg(hi, 16, 6)); });
    b.with(paint(WHITE), () => { b.dish([0.5, -0.8, 1.6], [0, -1, 0.35], 0.16, 0.05, { seg: seg(hi, 18, 8), rings: 3 }); });
    box(b, metal(DARK), -0.4, -0.86, 1.2, 0.3, 0.12, 0.3);
  };
  b.rot([1, 0, 0], 172, [0, 0, 1.2], up);
} };

// ── the commercial landers ──────────────────────────────────────────────────
function novac(b, hi, gone = []) { // upright, feet at 0
  const z0 = 0.95, z1 = 3.75, r = 0.785;
  b.with(paint(hex("#d9dad8")), () => prism(b, 6, r, r, z0, z1, 0)); b.with(foil(hex("#cfd2d4")), () => prism(b, 6, r * 1.03, r * 1.03, z0 + 0.02, z0 + 0.5, 0)); b.with(matte(DARK), () => prism(b, 6, r * 1.02, r * 1.02, z1 - 0.28, z1 - 0.1, 0));
  b.with(paint(WHITE), () => { b.ball([0, 0, z0 + 0.1], 0.6, seg(hi, 30, 10)); });
  nozzle(b, hi, [0, 0, 0.75], 0.24, 0.5);
  for (let k = 0; k < 6; k++) { if (gone.includes(k)) continue; const a = k * PI / 3; b.with(metal(DARK), () => { const f = pol(1.95, a, 0.05); tube(b, hi, f, pol(r, a, 1.95), 0.035); for (const s of [1, -1]) tube(b, hi, pol(1.72, a, 0.42), pol(r, a + s * 0.42, 1.02), 0.024); }); b.with(metal(), () => pad(b, hi, pol(1.95, a, 0), 0.15, 0.06)); }
  for (const a of [PI / 6, PI / 6 + 2 * PI / 3]) b.at({ p: pol(r * 0.866 + 0.05, a, 2.55), x: [-Math.sin(a), Math.cos(a), 0], y: [0, 0, 1], z: [Math.cos(a), Math.sin(a), 0] }, () => cells(b, hi, [0, 0, 0], 0.8, 1.5, { cell: CELLD, cols: hi ? 6 : 1, rows: hi ? 11 : 1 }));
  cells(b, hi, [0, 0, z1 + 0.12], 1.1, 1.1, { cell: CELLD }); b.with(metal(), () => { for (const x of [0.4, -0.4]) tube(b, hi, [x, 0, z1], [x, 0, z1 + 0.1], 0.02); });
  for (const a of [PI / 2, PI / 2 + 2 * PI / 3]) { b.with(paint(WHITE), () => b.ball(pol(r + 0.2, a, 1.75), 0.23, seg(hi, 20, 8))); box(b, foil(hex("#caa045")), ...pol(r + 0.12, a, 2.5), 0.34, 0.34, 0.5); }
  b.with(paint(WHITE), () => { b.dish(pol(r + 0.18, -PI / 3, 3.4), [0.5, -0.86, 0.5], 0.17, 0.05, { seg: seg(hi, 18, 8), rings: 3 }); tube(b, hi, [0, 0.5, z1], [0, 0.6, z1 + 0.55], 0.015); });
}
L.im1 = { name: "Odysseus (Nova-C) lander", ref: "published: 4.3 m high, body 1.57 m across, six legs; drawn leaning at 30 degrees to the ground on its side tank, as Intuitive Machines described it, without the legs crushed or lost under it; the rest from its photographs", make(b, hi) { b.at({ p: [0, 0, 0], y: [0, 0.5, -0.866], z: [0, 0.866, 0.5] }, () => b.at({ p: [0, 0, -1.4] }, () => novac(b, hi, [1, 2]))); } };
L.im2 = { name: "Athena (Nova-C) lander", ref: "published: 4.3 m high, body 1.57 m across, six legs; drawn lying on its side, as its own pictures and NASA's from orbit show it; the rest from its photographs", make(b, hi) { b.at({ p: [0, 0, 0], y: [0, -0.25, -0.968], z: [0, 0.968, -0.25] }, () => b.at({ p: [0, 0, -2] }, () => novac(b, hi))); } };
L.blueghost = { name: "Blue Ghost lander", ref: "Firefly: 2 m high, 3.5 m across; the rest from Firefly's photographs", make(b, hi) {
  b.with(foil(GOLD), () => prism(b, 8, 1.05, 1.05, 0.62, 1.22, PI / 8)); b.with(paint(hex("#d8d9d7")), () => prism(b, 8, 1.12, 1.12, 1.22, 1.3, PI / 8)); b.with(paint(hex("#e6e6e3")), () => prism(b, 8, 1.12, 1.12, 1.74, 1.8, PI / 8));
  for (let k = 0; k < 4; k++) { const a = k * PI / 2; b.with(foil(k % 2 ? AMBER : hex("#cfc6a8")), () => b.ball(pol(0.56, a, 1.42), 0.4, seg(hi, 26, 10))); }
  if (hi) b.with(metal(DARK), () => { for (let k = 0; k < 8; k++) tube(b, hi, pol(1.02, PI / 8 + k * PI / 4, 1.28), pol(1.02, PI / 8 + ((k + (k % 2 ? 1 : 0)) % 8) * PI / 4, 1.76), 0.025); });
  for (let k = 0; k < 4; k++) leg(b, hi, { a: k * PI / 2 + PI / 4, top: [1.14, 1.25], foot: 1.58, brace: [1.0, 0.64], r: 0.05, padR: 0.2, padH: 0.09, skin: matte(BLACK), padSkin: metal(hex("#c2a24c")), spread: 0.4 });
  nozzle(b, hi, [0, 0, 0.66], 0.22, 0.4); for (let k = 0; k < 8; k++) nozzle(b, hi, pol(0.72, k * PI / 4, 0.62), 0.045, 0.1);
  for (const a of [0, PI, -PI / 2]) b.at({ p: pol(1.16, a, 1.5), x: [-Math.sin(a), Math.cos(a), 0], y: [0, 0, 1], z: [Math.cos(a), Math.sin(a), 0] }, () => cells(b, hi, [0, 0.04, 0], 1.15, 0.82, { cell: CELLD, cols: hi ? 10 : 1, rows: hi ? 7 : 1 }));
  box(b, foil(hex("#d8d9da")), 0.4, 0.35, 1.95, 0.42, 0.36, 0.3); b.with(paint(WHITE), () => b.dish([-0.45, 0.2, 2.05], [0.3, 0.4, 1], 0.22, 0.07, { seg: seg(hi, 22, 8), rings: 3 })); b.with(metal(), () => { tube(b, hi, [-0.45, 0.2, 1.8], [-0.45, 0.2, 2.04], 0.025); b.rod([0.1, -0.6, 1.8], [0.1, -0.6, 2.35], 0.01); }); box(b, matte(DARK), -0.2, -0.45, 1.9, 0.3, 0.24, 0.2);
} };

export const LANDERS = Object.entries(L).map(([id, s]) => ({ id, ...s }));
export function buildLander(s, hi) { const b = new Builder(); s.make(b, hi); return b; }
