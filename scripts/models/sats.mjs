// SATELLITES — our own models of published designs, metres.
// Axes: z = away from Earth, -z = toward Earth, y = direction of flight,
// x = along the solar wings. NASA's own public-domain models are converted by
// nasa.mjs instead. `general: true` marks a shape that stands for a class and
// must be labelled as one. Proportions come from published dimensions and the
// makers' own pictures (named in `ref`); fine detail is indicative.
import { Builder, MAT, FLAG, hex, lerp } from "./meshkit.mjs";

const GOLD = hex("#d2a03a"), AMBER = hex("#b9802a"), SILVER = hex("#c3c8ce"), WHITE = hex("#eceef0"), BLACK = hex("#17181b"), GREY = hex("#8b9097"), DARK = hex("#3a3d42"),
  CELL = hex("#22366f"), CELLD = hex("#2b3c70"), CELLB = hex("#2b55a8"), OSR = hex("#d9dde2"), BLUE = hex("#2f55b8"), COPPER = hex("#a5673a");
const foil = (c = GOLD) => ({ c, mat: MAT.FOIL }), metal = (c = SILVER) => ({ c, mat: MAT.METAL }), matte = (c = BLACK) => ({ c, mat: MAT.MATTE });
/** solar wings both sides (or one): yoke arms, then panels along x */
function wings(b, hi, { x0, len, chord, panels = 1, yoke = 0.6, z = 0, y = 0, cols = 8, rows = 8, cell = CELL, back = hex("#c9ccd2"), one = false, tilt = 0, gap = 0.04, spread = 0.36, frame, strut = "v" }) {
  const side = () => b.rot([1, 0, 0], tilt, [0, y, z], () => {
    b.with(metal(), () => {
      const r = Math.max(0.015, chord * 0.012);
      if (strut === "v") for (const s of [1, -1]) b.rod([x0, y, z], [x0 + yoke, y + s * chord * spread, z], r);
      else if (strut === "diamond") for (const s of [1, -1]) { b.rod([x0, y, z], [x0 + yoke * 0.5, y + s * chord * 0.16, z], r); b.rod([x0 + yoke * 0.5, y + s * chord * 0.16, z], [x0 + yoke, y, z], r); }
      else if (yoke > 0) b.rod([x0, y, z], [x0 + yoke, y, z], r * 1.6);
      if (yoke > 0 && strut === "v") b.rod([x0 + yoke, y - chord * 0.42, z], [x0 + yoke, y + chord * 0.42, z], r);
    });
    b.array([x0 + yoke + len / 2, y, z], len, chord, { axis: "x", panels, cols: hi ? cols : 1, rows: hi ? rows : 1, cell, cell2: hi ? cell.map((v) => v * 0.88) : null, back, gap, thick: Math.max(0.02, chord * 0.012), ...(frame ? { frame } : {}) });
  });
  if (one) side(); else b.mirror(side);
}
const thrusters = (b, hi, w, l, h, r = 0.04) => hi && b.with(metal(DARK), () => { for (const x of [1, -1]) for (const y of [1, -1]) b.lathe([x * w * 0.42, y * l * 0.42, h / 2], [0, 0, 1], [[0, r * 0.5], [r * 2.4, r]], 8); });
/** body box with radiator plates on the +-x faces and a slim edge trim */
function bus(b, hi, w, l, h, { skin = foil(), rad = OSR, radK = 0.72, z = 0 } = {}) {
  b.with(skin, () => b.box(0, 0, z, w, l, h));
  if (rad) b.with({ c: rad, mat: MAT.METAL, flags: FLAG.DECAL }, () => { for (const s of [1, -1]) { const x = s * (w / 2 + 0.004), a = l * radK / 2, e = h * radK / 2; b.quad([x, -a, z - e], [x, a, z - e], [x, a, z + e], [x, -a, z + e]); } });
  if (hi) b.with(matte(DARK), () => { for (const s of [1, -1]) for (const k of [1, -1]) b.box(s * w / 2, k * l / 2, z, w * 0.025, w * 0.025, h * 1.005); });
}
const helix = (b, hi, x, y, z, h, r = 0.05, c = SILVER) => b.with(metal(c), () => { b.cyl([x, y, z], [x, y, z - h], r * 0.35, hi ? 6 : 4); if (hi) for (let i = 1; i < 6; i++) b.lathe([x, y, z - (h * i) / 6], [0, 0, 1], [[0, r], [r * 0.25, r]], 8); });
const disc = (b, x, y, z, r, seg, dir = [0, 0, -1], t = 0.05) => b.lathe([x, y, z], dir, [[0, 0.001], [0.001, r], [t, r], [t + 0.001, 0.001]], seg);
const rect = (b, x0, x1, y0, y1, z, st) => b.with({ flags: FLAG.DECAL, ...st }, () => b.quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]));
const S = {};

// ── Starlink ────────────────────────────────────────────────────────────────
const slBody = (b, hi, w, l, t, split) => {
  b.with({ c: hex("#aeb6c0"), mat: MAT.METAL }, () => { if (split) { for (const s of [1, -1]) b.box(0, s * l * 0.26, 0, w, l * 0.46, t); b.with(matte(DARK), () => b.box(0, 0, -t * 0.1, w * 0.98, l * 0.1, t * 0.7)); } else b.box(0, 0, 0, w, l, t); });
  if (!hi) return;
  const nx = split ? 6 : 6, ny = split ? 3 : 4;
  for (const s of split ? [1, -1] : [0]) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const lw = split ? l * 0.44 : l * 0.95, cy = split ? s * l * 0.26 : 0, x = lerp(-w * 0.48, w * 0.48, (i + 0.5) / nx), y = cy + lerp(-lw / 2, lw / 2, (j + 0.5) / ny);
    b.with({ c: (i * 5 + j * 3) % 4 ? hex("#c2c9d2") : hex("#98a2ae"), mat: MAT.METAL }, () => b.box(x, y, t / 2 + 0.012, w * 0.94 / nx, lw * 0.92 / ny, 0.025));
  }
  // Earth face: dark phased arrays
  for (let i = 0; i < 4; i++) rect(b, lerp(-w * 0.44, w * 0.44, i / 4) + 0.03, lerp(-w * 0.44, w * 0.44, (i + 1) / 4) - 0.03, -l * 0.4, l * 0.4, -t / 2 - 0.006, { c: hex("#23262b"), mat: MAT.CELL });
};
const slDish = (b, hi, x, y, z, r) => { b.with(metal(GREY), () => b.rod([x * 0.86, y * 0.86, z + 0.1], [x, y, z], 0.03)); b.with(metal(hex("#d6dade")), () => b.dish([x, y, z], [x * 0.25, y * 0.25, -1], r, r * 0.35, { seg: hi ? 16 : 8, rings: hi ? 4 : 2, feed: hi })); };
const v2 = (d2c) => (b, hi) => {
  slBody(b, hi, 4.1, 2.7, 0.28, true);
  b.at({ x: [0, 1, 0], y: [-1, 0, 0] }, () => wings(b, hi, { x0: 1.35, len: 10.4, chord: 4.1, panels: 1, yoke: 2.2, strut: "diamond", cols: 10, rows: 4, cell: CELLD, back: hex("#454a53"), frame: hex("#59606c") }));
  for (const [x, y] of [[2.25, 1.15], [-2.25, 1.15], [2.25, -1.15], [-2.25, -1.15]]) slDish(b, hi, x, y, -0.25, 0.3);
  if (hi) b.with(matte(), () => { b.box(1.6, 1.42, -0.1, 0.35, 0.18, 0.3); b.box(-1.2, -1.42, -0.1, 0.4, 0.18, 0.3); });
  if (d2c) { b.with(matte(hex("#2a2d33")), () => b.box(0, 0, -0.45, 2.7, 2.3, 0.1)); if (hi) for (let i = 0; i < 6; i++) for (let j = 0; j < 5; j++) rect(b, -1.35 + i * 0.45 + 0.03, -1.35 + i * 0.45 + 0.42, -1.15 + j * 0.46 + 0.03, -1.15 + j * 0.46 + 0.43, -0.506, { c: hex("#b9bec6"), mat: MAT.PAINT }); }
};
const SLREF = "SpaceX's own picture of the v1.5 and v2 designs side by side; published body and array sizes";
S.starlink_v2 = { name: "Starlink v2 Mini", ref: SLREF, make: v2(false) };
S.starlink_d2c = { name: "Starlink v2 Mini, direct to cell", ref: SLREF + "; phone antenna panel size as published", make: v2(true) };
S.starlink_v1 = { name: "Starlink v1.0 / v1.5", ref: SLREF, make: (b, hi) => {
  slBody(b, hi, 2.8, 1.4, 0.2, false);
  b.at({ p: [0, 0.75, 0], x: [0, 1, 0], y: [-1, 0, 0] }, () => { b.with(metal(), () => b.box(0.05, 0, 0, 0.2, 0.7, 0.08)); wings(b, hi, { x0: 0, len: 8.1, chord: 2.8, panels: 12, gap: 0.03, yoke: 0.12, one: true, strut: "bar", cols: 2, rows: 1, cell: hex("#30437c"), back: hex("#50565f") }); });
  for (const x of [1.5, -1.5]) slDish(b, hi, x, -0.4, -0.2, 0.17);
} };

// ── other constellations ───────────────────────────────────────────────────
S.oneweb = { name: "OneWeb", ref: "Airbus OneWeb Satellites picture; published 150 kg, about 1 x 1 x 1.3 m body", make(b, hi) {
  b.with(foil(AMBER), () => { const t = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], k = 0.78; b.grid([t.map(([x, y]) => [x * k, y * k, -0.62]), t.map(([x, y]) => [x, y, 0.1]), t.map(([x, y]) => [x, y, 0.55])], { wrapV: true, rev: true, capStart: true, capEnd: true }); });
  rect(b, -0.4, 0.4, -0.34, 0.34, 0.556, { c: WHITE }); for (const x of [1, -1]) for (const y of [1, -1]) b.with({ c: WHITE }, () => b.box(x * 0.38, y * 0.42, 0.57, 0.16, 0.1, 0.04));
  b.with({ ...matte(), flags: FLAG.DECAL }, () => { for (const s of [1, -1]) b.quad([s * 0.505, -0.38, 0], [s * 0.505, 0.38, 0], [s * 0.505, 0.38, 0.46], [s * 0.505, -0.38, 0.46]); });
  wings(b, hi, { x0: 0.5, len: 1.0, chord: 1.55, yoke: 0.95, strut: "bar", cols: 14, rows: 9, cell: hex("#39406e") });
  for (const x of [0.42, -0.42]) { b.with(metal(), () => b.rod([x * 0.6, 0.3, -0.6], [x * 1.5, 0.72, -0.85], 0.025)); b.with(metal(WHITE), () => b.dish([x * 1.5, 0.74, -0.86], [x, 0.5, -1.6], 0.25, 0.08, { seg: hi ? 18 : 8, rings: hi ? 4 : 2, feed: hi })); }
  if (hi) { b.with({ c: SILVER }, () => b.box(0, 0.46, -0.2, 0.34, 0.12, 0.3)); for (let i = 0; i < 8; i++) b.with(matte(DARK), () => b.box(-0.3 + i * 0.085, -0.02, -0.65, 0.06, 0.5, 0.06)); }
} };
S.iridium_next = { name: "Iridium NEXT", ref: "Iridium and Thales Alenia Space picture; published 860 kg, 3.1 x 2.4 x 1.5 m body, 9.4 m span", make(b, hi) {
  const P = [[-0.75, -0.55], [0.75, -0.55], [1.2, -0.15], [0.5, 0.75], [-0.5, 0.75], [-1.2, -0.15]];
  b.with(foil(), () => b.grid([-1.55, 1.55].map((y) => P.map(([x, z]) => [x, y, z])).map((r) => r.flatMap((p, i) => [p, p])).map((r) => r.map((p) => [...p])), { wrapV: true }));
  b.with(matte(), () => { b.poly(P.map(([x, z]) => [x, 1.55, z])); b.poly(P.map(([x, z]) => [x, -1.55, z]).reverse()); b.box(0, 0, -0.6, 1.5, 3.1, 0.14); });
  if (hi) b.with(matte(DARK), () => { for (const s of [1, -1]) b.quad([s * 0.76, -1.5, -0.56], [s * 0.76, 1.5, -0.56], [s * 1.205, 1.5, -0.16], [s * 1.205, -1.5, -0.16]); });
  b.with(matte(hex("#1c2f7a")), () => b.box(0, -0.35, -0.7, 1.35, 1.9, 0.08)); // main mission antenna: gold tiles on blue
  if (hi) { for (let i = 0; i < 12; i++) for (let j = 0; j < 14; j++) { const x = (i - 5.5) * 0.095, y = -0.35 + (j - 6.5) * 0.11; if ((x / 0.6) ** 2 + ((y + 0.35) / 0.86) ** 2 < 1.02) rect(b, x - 0.04, x + 0.04, y - 0.047, y + 0.047, -0.745, { c: GOLD, mat: MAT.METAL }); } }
  else rect(b, -0.5, 0.5, -1.1, 0.4, -0.745, { c: GOLD, mat: MAT.METAL });
  b.with({ c: hex("#e6d9b6") }, () => b.rot([1, 0, 0], -30, [0, 1.15, -0.62], () => { b.box(0, 1.15, -0.8, 0.55, 0.5, 0.34); if (hi) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) rect(b, -0.23 + i * 0.16, -0.1 + i * 0.16, 0.95 + j * 0.15, 1.08 + j * 0.15, -0.974, { c: AMBER, mat: MAT.METAL }); }));
  wings(b, hi, { x0: 1.1, len: 3.0, chord: 1.7, panels: 2, yoke: 0.65, strut: "bar", cols: 8, rows: 8, cell: hex("#24487e") });
  b.with(matte(), () => { for (const x of [0.6, -0.6]) { b.cyl([x, -1.55, -0.45], [x, -1.75, -0.75], 0.1, 8); b.ball([x, -1.78, -0.8], 0.14, 8); } });
} };
S.globalstar2 = { name: "Globalstar second generation", ref: "Globalstar and Thales Alenia Space pictures; published 700 kg", make(b, hi) {
  const P = [[-0.75, -0.6], [0.75, -0.6], [0.35, 0.75], [-0.35, 0.75]];
  b.with(foil(), () => { b.grid([-1.5, 1.5].map((y) => P.flatMap(([x, z]) => [[x, y, z], [x, y, z]])), { wrapV: true }); b.poly(P.map(([x, z]) => [x, 1.5, z])); b.poly(P.map(([x, z]) => [x, -1.5, z]).reverse()); });
  b.with({ c: WHITE }, () => b.box(0, 0, -0.63, 1.5, 3.0, 0.07));
  b.with(foil(), () => { disc(b, 0, 0.72, -0.66, 0.68, hi ? 24 : 10, [0, 0, -1], 0.1); disc(b, 0, -0.32, -0.66, 0.34, hi ? 18 : 8); }); b.with(foil(COPPER), () => disc(b, -0.25, -0.98, -0.66, 0.42, 6, [0, 0, -1], 0.12));
  b.with(matte(), () => { b.lathe([0, 0.72, -0.77], [0, 0, -1], [[0, 0.62], [0.12, 0.18]], hi ? 12 : 6); disc(b, 0, -0.32, -0.71, 0.3, hi ? 12 : 6); }); b.with({ c: WHITE }, () => { b.lathe([0, 0.72, -0.89], [0, 0, -1], [[0, 0.18], [0.06, 0.001]], 10); for (const y of [-1.05, -1.3]) disc(b, 0.45, y, -0.66, 0.11, 10); });
  wings(b, hi, { x0: 0.6, len: 4.0, chord: 1.35, panels: 3, gap: 0.12, yoke: 0.7, strut: "bar", cols: 8, rows: 8, cell: hex("#3a3f7e") });
} };
S.superdove = { name: "Planet Dove / SuperDove", ref: "Planet's own render; published 3U size, 10 x 10 x 30 cm stowed", make(b, hi) {
  b.with({ c: hex("#4b4a8f") }, () => b.box(0, 0, 0, 0.1, 0.1, 0.3)); b.with({ c: hex("#d9dbdd") }, () => { for (const s of [1, -1]) b.box(s * 0.0505, 0, 0.01, 0.002, 0.075, 0.26); });
  b.with({ c: hex("#a9a49e") }, () => b.box(0, 0, -0.17, 0.104, 0.104, 0.045)); b.with({ c: BLACK, mat: MAT.GLASS }, () => disc(b, 0, 0, -0.193, 0.043, hi ? 20 : 8, [0, 0, -1], 0.001));
  b.at({ y: [0, 0, 1], z: [0, -1, 0] }, () => wings(b, hi, { x0: 0.05, len: 0.25, chord: 0.32, yoke: 0.004, z: 0.03, strut: "bar", cols: 3, rows: 7, cell: CELL, back: WHITE, panels: 1 }));
  b.with({ c: BLUE }, () => b.rot([1, 0, 0], 100, [0, 0.05, -0.15], () => b.box(0, 0.1, -0.15, 0.095, 0.1, 0.006))); b.with({ c: BLUE }, () => b.box(0.03, 0.17, -0.13, 0.02, 0.16, 0.004));
} };
S.lemur2 = { name: "Spire Lemur-2", ref: "Spire's published 3U layout, 10 x 10 x 34 cm", make(b, hi) {
  b.with(matte(DARK), () => b.box(0, 0, 0, 0.1, 0.34, 0.1)); wings(b, hi, { x0: 0.05, len: 0.2, chord: 0.33, panels: 2, yoke: 0.003, z: 0.045, strut: "bar", cols: 1, rows: 7, cell: CELL });
  b.with(metal(), () => { for (const s of [1, -1]) { b.rod([0, s * 0.17, -0.03], [0, s * 0.35, -0.17], 0.0015); b.rod([0, s * 0.17, -0.03], [s * 0.18, s * 0.2, -0.17], 0.0015); } });
} };
S.skysat = { name: "Planet SkySat", ref: "published 60 x 60 x 95 cm body, 110 kg, Maxar and Planet pictures", make(b, hi) {
  bus(b, hi, 0.6, 0.6, 0.8, { skin: { c: hex("#24262b"), mat: MAT.FOIL }, rad: hex("#c8ccd1") }); b.with(matte(), () => b.lathe([0, 0, -0.4], [0, 0, -1], [[0, 0.2], [0.22, 0.22], [0.221, 0.19], [0.05, 0.18]], hi ? 20 : 9));
  b.mirror(() => b.rot([0, 1, 0], 40, [0.3, 0, 0.38], () => b.array([0.62, 0, 0.38], 0.62, 0.6, { cols: hi ? 8 : 1, rows: hi ? 8 : 1, cell: CELL })));
  b.rot([1, 0, 0], -40, [0, 0.3, 0.38], () => b.array([0, 0.62, 0.38], 0.6, 0.6, { cols: hi ? 8 : 1, rows: hi ? 8 : 1, cell: CELL }));
} };

// ── navigation ──────────────────────────────────────────────────────────────
const helixFarm = (b, hi, z, r, h, n1 = 4, n2 = 8, c = SILVER) => { if (!hi) return b.with(metal(c), () => b.cyl([0, 0, z], [0, 0, z - h], r * 0.8, 8)); for (let i = 0; i < n1; i++) { const a = (i / n1) * 6.283 + 0.4; helix(b, hi, Math.cos(a) * r * 0.38, Math.sin(a) * r * 0.38, z, h, r * 0.09, c); } for (let i = 0; i < n2; i++) { const a = (i / n2) * 6.283; helix(b, hi, Math.cos(a) * r, Math.sin(a) * r, z, h, r * 0.09, c); } };
S.gps_iir = { name: "GPS Block IIR / IIR-M", ref: "gps.gov pictures; published 1.9 x 1.5 x 1.9 m body, 11.4 m span", make(b, hi) {
  bus(b, hi, 1.55, 1.9, 1.9, { skin: foil(hex("#cfa552")), rad: hex("#d5d8dc") }); b.with(matte(hex("#26282c")), () => disc(b, 0, 0, -0.96, 0.72, hi ? 20 : 8, [0, 0, -1], 0.14)); helixFarm(b, hi, -1.1, 0.55, 0.5);
  if (hi) { b.with(metal(), () => b.rod([0.75, -0.9, -0.9], [1.5, -1.6, -1.6], 0.02)); helix(b, hi, 1.5, -1.6, -1.4, 0.9, 0.05); }
  wings(b, hi, { x0: 0.78, len: 3.9, chord: 1.95, panels: 2, gap: 0.05, yoke: 1.0, cols: 14, rows: 14, cell: CELL }); thrusters(b, hi, 1.5, 1.9, 1.9);
} };
S.gps_iif = { name: "GPS Block IIF", ref: "Boeing and gps.gov picture; published 2.5 x 2.0 x 2.2 m body, 17.5 m span", make(b, hi) {
  bus(b, hi, 2.0, 2.5, 2.2, { skin: foil(hex("#dcb566")), rad: hex("#9a9da2"), radK: 0.8 }); b.with(matte(), () => { disc(b, 0, 0.15, -1.1, 0.82, 8, [0, 0, -1], 0.22); b.cyl([-0.55, -0.95, -1.1], [-0.55, -0.95, -1.5], 0.22, 10); for (const x of [1, -1]) for (const y of [1, -1]) b.box(x * 0.85, y * 1.08, 1.12, 0.32, 0.36, 0.3); });
  helixFarm(b, hi, -1.3, 0.55, 0.5, 4, 8, hex("#5b5f66"));
  b.with(matte(), () => { b.rod([0.9, -1.2, -1.1], [1.4, -2.0, -1.9], 0.025); b.cyl([1.4, -2.0, -1.8], [1.4, -2.0, -2.15], 0.16, 8); });
  wings(b, hi, { x0: 1.0, len: 6.3, chord: 2.0, panels: 3, gap: 0.05, yoke: 1.1, cols: 18, rows: 20, cell: CELLB, frame: hex("#23262c") });
  if (hi) b.with(foil(), () => b.lathe([0, 0, 1.1], [0, 0, 1], [[0, 0.42], [0.1, 0.42], [0.1, 0.36], [0.04, 0.001]], 18));
} };
S.gps_iii = { name: "GPS III", ref: "Lockheed Martin and gps.gov picture; published 2.5 x 1.8 x 3.4 m body, 15 m span", make(b, hi) {
  b.with({ c: hex("#5d5f66"), mat: MAT.METAL }, () => { for (const s of [1, -1]) b.box(s * 0.72, 0, 0, 0.36, 2.4, 3.4); b.box(0, 0, 1.6, 1.1, 2.4, 0.2); b.box(0, 0, -1.55, 1.1, 2.4, 0.3); b.box(0, -0.4, 0, 1.1, 0.9, 3.2); });
  b.with({ c: SILVER, mat: MAT.METAL }, () => { b.lathe([0, 0.7, -1.0], [0, 0, 1], [[0, 0.1], [0.15, 0.36], [1.9, 0.36], [2.05, 0.1]], hi ? 16 : 7); });
  b.with({ c: WHITE }, () => b.box(0, 0, -1.76, 1.7, 2.3, 0.12)); helixFarm(b, hi, -1.8, 0.62, 0.55, 4, 8, WHITE); if (hi) helix(b, hi, 0, 0, -1.8, 1.1, 0.05, COPPER);
  b.with(metal(WHITE), () => { b.rod([0.85, 1.1, -1.7], [2.2, 2.0, -2.2], 0.012); b.rod([2.2, 2.0, -2.2], [3.2, 2.6, -2.8], 0.012); }); if (hi) helix(b, hi, 3.2, 2.6, -2.8, 0.7, 0.05, WHITE);
  wings(b, hi, { x0: 0.9, len: 4.6, chord: 3.0, panels: 2, gap: 0.05, yoke: 1.6, spread: 0.4, cols: 14, rows: 20, cell: hex("#3a52a0") });
} };
S.galileo = { name: "Galileo", ref: "ESA picture of the operational satellites; published 2.7 x 1.2 x 1.1 m body, 14.67 m span", make(b, hi) {
  b.with(foil(hex("#dcaa45")), () => { const P = [[-0.55, -0.5], [0.55, -0.5], [0.55, 0.5], [-0.55, 0.5]]; b.box(0, 0, 0, 1.1, 2.5, 1.1); });
  if (hi) { b.with({ c: OSR, mat: MAT.CELL, flags: FLAG.DECAL }, () => { for (const s of [1, -1]) for (let i = 0; i < 4; i++) for (let j = 0; j < 6; j++) { const y = -0.95 + i * 0.13, z = -0.4 + j * 0.14; b.quad([s * 0.555, y, z], [s * 0.555, y + 0.12, z], [s * 0.555, y + 0.12, z + 0.13], [s * 0.555, y, z + 0.13]); } }); b.with(metal(DARK), () => { for (const x of [0.4, -0.4]) for (const y of [-1.1, 0, 1.1]) b.cyl([x, y, 0.55], [x, y, 0.62], 0.05, 8); }); }
  b.with(metal(COPPER), () => disc(b, 0, 0.35, -0.55, 0.62, 6, [0, 0, -1], 0.1)); if (hi) for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) { const x = (i + (j & 1) * 0.5) * 0.125, y = 0.35 + j * 0.11; if (Math.hypot(x, y - 0.35) < 0.54) b.with(metal(hex("#c98a50")), () => b.lathe([x, y, -0.65], [0, 0, -1], [[0, 0.055], [0.05, 0.055], [0.051, 0.001]], 6)); }
  for (const [x, y] of [[0.3, -0.75], [-0.3, -0.75], [0, -0.55], [0.3, -1.05], [-0.3, -1.05], [0, -1.2]]) helix(b, hi, x, y, -0.55, 0.42, 0.055, COPPER);
  wings(b, hi, { x0: 0.55, len: 5.4, chord: 1.15, panels: 2, gap: 0.05, yoke: 1.25, cols: 16, rows: 10, cell: hex("#1f63c4") }); if (hi) b.mirror(() => rect(b, 1.8, 7.2, -0.022, 0.022, 0.012, { c: hex("#c4c8cd"), mat: MAT.METAL }));
} };
S.glonass = { name: "GLONASS-M", ref: "ISS Reshetnev layout; published 1,415 kg, 2.4 x 3.7 m, 7.2 m span", make(b, hi) {
  const sg = hi ? 28 : 10; b.with(metal(hex("#c8ccd2")), () => b.lathe([0, 0, -0.9], [0, 0, 1], [[-0.35, 0.45], [0, 0.66], [2.1, 0.66]], sg)); b.with(foil(), () => b.lathe([0, 0, 1.2], [0, 0, 1], [[0, 0.665], [0.42, 0.665], [0.44, 0.001]], sg)); if (hi) b.with(metal(WHITE), () => { for (const z of [-0.88, -0.2, 0.5, 1.18]) b.lathe([0, 0, z], [0, 0, 1], [[0, 0.67], [0.03, 0.69], [0.06, 0.67]], sg); });
  b.with({ c: hex("#2747b5") }, () => b.box(0, 0, -1.42, 2.0, 1.5, 0.3)); if (hi) b.with(matte(hex("#13235e")), () => { for (let i = -3; i <= 3; i++) for (const s of [1, -1]) b.box(i * 0.29, s * 0.752, -1.42, 0.03, 0.02, 0.31); }); b.with(metal(WHITE), () => b.box(0, 0, -1.6, 2.02, 1.52, 0.06)); helixFarm(b, hi, -1.63, 0.42, 0.45, 4, 8);
  b.with(metal(), () => { b.rod([-3.0, 0, 1.3], [3.0, 0, 1.3], 0.045); });
  b.mirror(() => { for (const y of [0.62, -0.62]) b.array([2.15, y, 1.3], 2.7, 1.1, { axis: "x", panels: 2, gap: 0.05, cols: hi ? 8 : 1, rows: hi ? 8 : 1, cell: hex("#1b2036") }); });
  if (hi) for (const s of [1, -1]) b.with({ c: hex("#1c2550"), mat: MAT.CELL }, () => { b.box(0, s * 0.92, 0.1, 0.04, 0.5, 1.5); });
} };
S.beidou3 = { name: "BeiDou-3 medium orbit", ref: "published layout of the CAST design: box body, two three-panel wings; body size approximate", make(b, hi) {
  bus(b, hi, 1.25, 1.9, 2.25, { skin: foil(hex("#cf9f3e")), rad: OSR, radK: 0.86 }); b.with({ c: WHITE }, () => disc(b, 0, 0.2, -1.13, 0.72, hi ? 24 : 10, [0, 0, -1], 0.12)); helixFarm(b, hi, -1.25, 0.5, 0.34, 4, 8); b.with({ c: WHITE }, () => disc(b, 0, -0.75, -1.13, 0.2, 10, [0, 0, -1], 0.25));
  wings(b, hi, { x0: 0.63, len: 6.6, chord: 1.9, panels: 3, yoke: 1.1, cols: 12, rows: 12, cell: CELL });
} };

// ── Earth observation and weather ───────────────────────────────────────────
S.sentinel1 = { name: "Sentinel-1", ref: "ESA published 3.4 x 1.3 x 1.3 m body, 12.3 m radar antenna, two 10 m wings", make(b, hi) {
  b.with(foil(), () => b.box(0, 0, 0.5, 1.3, 1.6, 2.4)); b.with({ c: hex("#d8c9a0") }, () => b.rot([0, 1, 0], 32, [0, 0, -0.9], () => { for (let i = 0; i < 5; i++) { b.box(0, (i - 2) * 2.46, -0.9, 0.9, 2.4, 0.16); if (hi) for (let k = 0; k < 6; k++) rect(b, -0.42, 0.42, (i - 2) * 2.46 - 1.15 + k * 0.39, (i - 2) * 2.46 - 1.15 + k * 0.39 + 0.34, -0.985, { c: k % 2 ? hex("#cbb98a") : hex("#bba673") }); } }));
  wings(b, hi, { x0: 0.65, len: 8.4, chord: 1.9, panels: 5, yoke: 1.0, z: 1.2, cols: 10, rows: 10, cell: CELL });
  if (hi) b.with({ c: WHITE }, () => { b.cyl([0.3, 0.6, 1.7], [0.3, 0.6, 2.0], 0.12, 10); b.cyl([-0.3, -0.6, 1.7], [-0.3, -0.6, 2.0], 0.12, 10); });
} };
S.sentinel2 = { name: "Sentinel-2", ref: "ESA and Airbus published 3.4 x 1.8 x 2.4 m body, single wing", make(b, hi) {
  b.with(foil(), () => { b.box(0, 0, 0, 1.75, 3.0, 1.9); b.box(0, 1.2, -1.15, 1.4, 0.7, 0.6); }); b.with(matte(), () => { b.box(0, -0.3, -1.1, 1.2, 1.5, 0.32); }); b.with({ c: BLACK, mat: MAT.GLASS }, () => b.box(0, -0.3, -1.27, 0.9, 0.35, 0.02));
  b.with({ c: OSR, mat: MAT.METAL }, () => { b.box(-0.9, 0.1, 0.1, 0.04, 2.4, 1.4); }); wings(b, hi, { x0: 0.88, len: 5.6, chord: 2.0, panels: 3, yoke: 1.0, one: true, cols: 10, rows: 10, cell: CELL });
  if (hi) b.with({ c: WHITE }, () => { b.cyl([0.5, 1.7, 0.6], [0.5, 1.95, 0.8], 0.09, 8); b.cyl([-0.5, 1.7, 0.6], [-0.5, 1.95, 0.8], 0.09, 8); b.box(0, 1.5, -1.5, 0.5, 0.4, 0.12); });
} };
S.sentinel3 = { name: "Sentinel-3", ref: "ESA and Thales Alenia Space published 3.7 x 2.2 x 2.2 m body, single wing", make(b, hi) {
  b.with(foil(), () => { b.box(0, -0.3, 0, 1.8, 3.0, 1.7); b.box(0.2, 1.35, 0.1, 1.3, 0.7, 1.4); b.box(0, -0.6, -1.05, 1.1, 1.1, 0.5); }); b.with({ c: WHITE }, () => { b.dish([-0.45, 1.75, -0.9], [0, 0.1, -1], 0.6, 0.16, { seg: hi ? 24 : 9 }); b.box(0.9, 0.5, -0.9, 0.3, 0.8, 0.35); });
  wings(b, hi, { x0: 0.9, len: 5.4, chord: 1.95, panels: 3, yoke: 0.9, one: true, cols: 10, rows: 10, cell: CELL }); if (hi) b.with(matte(), () => { b.cyl([0.3, -0.6, -1.3], [0.3, -0.6, -1.55], 0.2, 12); b.cyl([-0.25, -0.6, -1.3], [-0.25, -0.6, -1.5], 0.2, 12); });
} };
S.goesr = { name: "GOES-R series", ref: "NOAA, NASA and Lockheed Martin published 6.1 x 5.6 x 3.9 m, single five-panel wing", make(b, hi) {
  b.with(foil(hex("#b98f45")), () => b.box(0, 0, 0.2, 2.2, 2.3, 3.3)); b.with({ c: hex("#e4e6e8") }, () => { b.box(0, 1.17, 0.4, 1.9, 0.05, 2.3); b.box(0, -1.17, 0.4, 1.9, 0.05, 2.3); });
  b.with({ c: WHITE }, () => { b.box(-0.45, 0.35, -1.85, 1.0, 1.1, 0.9); b.box(0.65, -0.35, -1.75, 0.6, 0.8, 0.7); }); b.with(matte(), () => { b.lathe([-0.45, 0.35, -2.3], [0, -0.2, -1], [[0, 0.36], [0.45, 0.42]], hi ? 18 : 8); b.cyl([0.65, -0.35, -2.1], [0.65, -0.35, -2.4], 0.2, 10); });
  b.with({ c: WHITE }, () => { b.dish([0.4, 1.7, -1.7], [0, 0.1, -1], 0.6, 0.18, { seg: hi ? 24 : 9 }); b.dish([-0.5, -1.55, -1.6], [0, 0, -1], 0.4, 0.12, { seg: hi ? 18 : 8 }); });
  b.with(metal(), () => { b.rod([-0.8, -1.1, 1.8], [-1.6, -8.0, 3.2], 0.045); b.box(-1.6, -8, 3.2, 0.3, 0.3, 0.3); });
  wings(b, hi, { x0: 1.1, len: 6.7, chord: 3.9, panels: 5, yoke: 1.4, one: true, y: 0, z: 0.4, cols: 14, rows: 8, cell: CELL }); if (hi) b.with(metal(DARK), () => b.lathe([0, 0, 1.85], [0, 0, 1], [[0, 0.12], [0.5, 0.3]], 14));
} };
S.metop = { name: "MetOp", ref: "ESA and EUMETSAT published 6.2 x 3.4 x 3.4 m, single eight-panel wing", make(b, hi) {
  b.with(foil(), () => { b.box(0, -1.6, 0, 2.0, 2.6, 2.4); b.box(0, 1.3, 0, 1.9, 3.2, 2.2); }); b.with({ c: WHITE }, () => { b.box(0.4, 2.0, -1.3, 0.8, 1.1, 0.6); b.box(-0.5, 0.6, -1.3, 0.7, 0.9, 0.5); b.box(0.4, 0.3, -1.25, 0.6, 0.6, 0.4); });
  b.with({ c: hex("#d6cba9") }, () => { b.box(1.15, 1.6, -0.9, 0.12, 2.6, 0.45); b.box(-1.15, 1.6, -0.9, 0.12, 2.6, 0.45); b.box(0, 3.1, -0.8, 1.6, 0.12, 0.45); });
  wings(b, hi, { x0: 1.0, len: 9.4, chord: 2.4, panels: 8, gap: 0.03, yoke: 1.4, y: -1.6, z: 0.8, one: true, cols: 10, rows: 6, cell: CELL });
} };
S.worldview = { name: "WorldView-2 / WorldView-3", ref: "Maxar and Ball published 5.7 m tall, 2.5 m across, 7.1 m span", make(b, hi) {
  b.with(metal(hex("#dfe2e5")), () => b.lathe([0, 0, 0.7], [0, 0, 1], [[0, 1.2], [1.6, 1.2], [1.61, 0.001]], 6)); b.with(foil(hex("#2a2b30")), () => b.lathe([0, 0, 0.7], [0, 0, -1], [[0, 0.95], [0.5, 0.75], [3.2, 0.75], [3.21, 0.68], [2.6, 0.66], [2.59, 0.001]], hi ? 28 : 10));
  b.with({ c: BLACK, mat: MAT.GLASS }, () => disc(b, 0, 0, -1.85, 0.64, hi ? 24 : 9)); wings(b, hi, { x0: 1.1, len: 2.1, chord: 2.3, panels: 2, yoke: 0.3, z: 1.5, strut: "bar", cols: 8, rows: 14, cell: CELL }); b.with({ c: WHITE }, () => b.dish([0, 1.35, 0.4], [0, 0.5, -1], 0.32, 0.1, { seg: hi ? 18 : 8 }));
} };
S.iceye = { name: "ICEYE", ref: "ICEYE published 100 kg class, 3.2 m radar antenna", make(b, hi) {
  b.with(foil(hex("#c9a04a")), () => b.box(0, 0, 0.2, 0.6, 0.8, 0.5)); b.with({ c: hex("#e5e7ea") }, () => b.box(0, 0, -0.12, 0.42, 3.2, 0.05)); if (hi) for (let i = 0; i < 10; i++) rect(b, -0.2, 0.2, -1.58 + i * 0.316, -1.58 + i * 0.316 + 0.3, -0.148, { c: i % 2 ? hex("#c9b98f") : hex("#d6c8a2") });
  wings(b, hi, { x0: 0.3, len: 1.2, chord: 0.8, panels: 2, yoke: 0.1, z: 0.4, strut: "bar", cols: 4, rows: 8, cell: CELL });
} };
S.capella = { name: "Capella", ref: "Capella Space published pictures: 3.5 m mesh dish on a boom", make(b, hi) {
  b.with(foil(hex("#caa24d")), () => b.box(0, 0, 0.6, 0.7, 0.7, 0.9)); b.with({ c: hex("#a9adb3"), mat: MAT.METAL }, () => b.dish([0, 0.2, -1.6], [0, 0.25, 1], 1.75, 0.55, { seg: hi ? 30 : 10, rings: hi ? 6 : 2, feed: false })); b.with(metal(DARK), () => { b.rod([0, -0.3, 0.2], [0, -1.6, -1.1], 0.03); if (hi) for (let i = 0; i < 12; i++) { const a = i * 0.5236; b.rod([0, 0.2, -1.62], [Math.cos(a) * 1.75, 0.2 + Math.sin(a) * 1.68, -1.1 - Math.sin(a) * 0.4], 0.012); } });
  wings(b, hi, { x0: 0.35, len: 1.4, chord: 0.8, panels: 2, yoke: 0.15, z: 0.9, strut: "bar", cols: 5, rows: 8, cell: CELL });
} };

// ── crewed craft and stations ───────────────────────────────────────────────
const docking = (b, hi, p, d, r = 0.6) => b.with(metal(DARK), () => b.lathe(p, d, [[0, r], [0.28, r], [0.281, r * 0.7], [0.1, r * 0.66], [0.099, 0.001]], hi ? 18 : 8));
S.tiangong = { name: "Tiangong space station", ref: "CMSA published module sizes: 16.6 m core, two 17.9 m lab modules in a T, 55 m wings", make(b, hi) {
  const sg = hi ? 28 : 9, mod = (pts, d, p = [0, 0, 0]) => b.with({ c: WHITE }, () => b.lathe(p, d, pts, sg)), rings = (p, d, r, at) => hi && b.with({ c: hex("#a9aeb5") }, () => at.forEach((t) => b.lathe(p.map((v, k) => v + d[k] * t), d, [[0, r], [0.04, r + 0.03], [0.16, r + 0.03], [0.2, r]], sg)));
  mod([[0, 0.5], [0.2, 1.0], [1.2, 1.4], [6.0, 1.4], [6.8, 2.1], [14.6, 2.1], [15.2, 1.5], [15.4, 0.6]], [0, -1, 0], [0, 1.4, 0]); b.with({ c: WHITE }, () => b.ball([0, 1.4, 0], 1.45, hi ? 22 : 9)); rings([0, 1.4, 0], [0, -1, 0], 2.1, [7.2, 9.4, 11.6, 14]);
  b.mirror(() => { mod([[1.1, 0.7], [1.5, 1.2], [2.3, 2.1], [10.6, 2.1], [11.4, 1.4], [15.4, 1.4], [16.2, 0.9], [16.21, 0.001]], [1, 0, 0], [0, 1.4, 0]); rings([0, 1.4, 0], [1, 0, 0], 2.1, [3, 5.2, 7.4, 9.8]);
    b.with(metal(), () => { b.cyl([16.2, 1.4, 0], [18.4, 1.4, 0], 0.55, 8); });
    for (const s of [1, -1]) b.at({ p: [17.6, 1.4, 0], x: [0, s, 0], y: [-s, 0, 0] }, () => wings(b, hi, { x0: 0.5, len: 24, chord: 4.3, panels: hi ? 12 : 4, gap: 0.03, yoke: 1.6, one: true, cols: 2, rows: 8, cell: hex("#5a3d2c"), back: hex("#b18a5e") })); });
  b.at({ p: [0, -6.2, 0] }, () => wings(b, hi, { x0: 1.4, len: 11.5, chord: 3.4, panels: hi ? 8 : 3, gap: 0.03, yoke: 1.4, cols: 2, rows: 6, cell: hex("#5a3d2c"), back: hex("#b18a5e") }));
  docking(b, hi, [0, 2.7, 0], [0, 1, 0]); docking(b, hi, [0, 1.4, -1.35], [0, 0, -1]); if (hi) b.with({ c: WHITE }, () => { b.rod([1.2, -1, 1.5], [3.4, 2.6, 2.6], 0.14); b.rod([3.4, 2.6, 2.6], [1.0, 5.2, 2.4], 0.14); b.dish([0, -9, 2.7], [0, 0, 1], 0.6, 0.2, { seg: 18 }); });
} };
const dragon = (crew) => (b, hi) => { const sg = hi ? 32 : 10;
  b.with({ c: WHITE }, () => b.lathe([0, 0, 0], [0, 1, 0], [[0, 1.95], [0.5, 1.98], [2.9, 1.15], [3.25, 0.95]], sg)); b.with({ c: WHITE }, () => { b.lathe([0, 0, 0], [0, -1, 0], [[0, 1.85], [3.6, 1.85], [3.61, 1.6]], sg); b.lathe([0, 0, 0], [0, -1, 0], [[3.6, 1.6], [0.4, 1.6], [0.39, 0.001]], sg); });
  b.with(matte(BLACK), () => { b.lathe([0, 0, 0], [0, 1, 0], [[-0.02, 1.87], [0.12, 1.97], [0.14, 1.96]], sg); }); b.with({ c: hex("#15161a"), mat: MAT.CELL }, () => { const n = hi ? 16 : 6, G = []; for (let i = 0; i <= n; i++) { const a = -Math.PI / 2 + (i / n) * Math.PI; G.push([[Math.cos(a) * 1.865, -0.15, Math.sin(a) * 1.865], [Math.cos(a) * 1.865, -3.5, Math.sin(a) * 1.865]]); } b.grid(G); });
  docking(b, hi, [0, 3.2, 0], [0, 1, 0], 0.68); b.with({ c: WHITE }, () => b.rot([1, 0, 0], 115, [0, 3.0, 0.95], () => b.lathe([0, 3.0, 0.95], [0, 1, 0], [[0, 0.95], [0.35, 0.85], [0.8, 0.4], [0.95, 0.02]], hi ? 18 : 8, { squash: [1, 0.55] })));
  b.with({ c: WHITE }, () => { for (let i = 0; i < 4; i++) { const a = 0.785 + i * 1.571; b.with(i % 2 ? { c: hex("#e2e4e6") } : { c: WHITE }, () => b.rot([0, 1, 0], (i * 90) + 45, null, () => { b.lathe([1.72, 0.5, 0], [0.22, 1, 0].map((v, k) => (k === 0 ? -0.35 : v)), [[0, 0.05], [0.2, 0.42], [1.4, 0.34], [1.9, 0.05]], hi ? 12 : 6, { squash: [1, 0.6] }); b.box(2.15, -2.9, 0, 0.7, 1.1, 0.05); })); } });
  if (crew && hi) b.with({ c: GLASSY, mat: MAT.GLASS, flags: FLAG.DECAL }, () => { for (const d of [70, 110, -70, -110]) { const a = d * Math.PI / 180; /* two each side, clear of the four engine pods */ b.at({ p: [Math.cos(a) * 1.5, 1.95, Math.sin(a) * 1.5], z: [Math.cos(a) * 0.94, 0.33, Math.sin(a) * 0.94], x: [-Math.sin(a), 0, Math.cos(a)], y: [-Math.cos(a) * 0.33, 0.94, -Math.sin(a) * 0.33] }, () => disc(b, 0, 0, 0.02, 0.17, 14, [0, 0, 1], 0.01)); } });
};
const GLASSY = hex("#101820");
S.dragon_crew = { name: "Crew Dragon", ref: "SpaceX and NASA published 8.1 m tall, 4 m across", make: dragon(true) };
S.dragon_cargo = { name: "Cargo Dragon", ref: "SpaceX and NASA published 8.1 m tall, 4 m across", make: dragon(false) };
const soyuz = (col, cargo, big) => (b, hi) => { const sg = hi ? 26 : 9, k = big ? 1.04 : 1;
  b.at({ s: k }, () => {
    b.with({ c: col, mat: MAT.MATTE }, () => { if (cargo) b.lathe([0, 1.0, 0], [0, 1, 0], [[0, 1.05], [0.3, 1.1], [2.2, 1.1], [2.7, 0.6]], sg); else if (big) b.lathe([0, 1.0, 0], [0, 1, 0], [[0, 0.7], [0.3, 1.1], [2.1, 1.1], [2.5, 0.6]], sg); else b.lathe([0, 1.0, 0], [0, 1, 0], [[0, 0.6], [0.35, 1.0], [1.05, 1.12], [1.75, 0.95], [2.2, 0.5]], sg); b.lathe([0, -1.05, 0], [0, 1, 0], [[0, 1.08], [0.35, 1.08], [1.4, 0.95], [2.05, 0.55]], sg); });
    b.with({ c: cargo || big ? hex("#d9dcd8") : hex("#cdd0cc") }, () => b.lathe([0, -1.05, 0], [0, -1, 0], [[0, 1.05], [1.6, 1.08], [2.3, 1.32], [2.55, 1.32], [2.56, 0.001]], sg)); b.with(metal(DARK), () => b.lathe([0, -3.6, 0], [0, -1, 0], [[0, 0.25], [0.45, 0.4]], hi ? 14 : 7));
    wings(b, hi, { x0: 1.05, len: big ? 6.4 : 3.8, chord: big ? 1.8 : 1.35, panels: big ? 4 : 4, gap: 0.03, yoke: big ? 0.6 : 0.35, y: -2.2, strut: "bar", cols: 4, rows: 6, cell: CELL });
    docking(b, hi, [0, cargo ? 3.65 : big ? 3.45 : 3.15, 0], [0, 1, 0], 0.62); if (hi) b.with(metal(), () => { b.rod([0, 2.6, 1.0], [0, 3.6, 1.7], 0.03); b.dish([0, 3.6, 1.7], [0, 1, 0], 0.22, 0.07, { seg: 12, feed: false }); b.rod([0, -3.2, 1.2], [0, -4.0, 2.0], 0.025); });
  });
};
S.soyuz = { name: "Soyuz MS", ref: "Roscosmos and NASA published 7.5 m long, 2.7 m across, 10.7 m span", make: soyuz(hex("#6f7a68"), false, false) };
S.progress = { name: "Progress MS", ref: "Roscosmos and NASA published 7.4 m long, 2.7 m across, 10.7 m span", make: soyuz(hex("#6f7a68"), true, false) };
S.shenzhou = { name: "Shenzhou", ref: "CMSA published 9 m long, 2.8 m across, about 17 m span", make: soyuz(hex("#d3d2c8"), false, true) };
S.tianzhou = { name: "Tianzhou", ref: "CMSA published 10.6 m long, 3.35 m across, 14.9 m span", make(b, hi) { const sg = hi ? 28 : 9; b.with({ c: WHITE }, () => b.lathe([0, -5.0, 0], [0, 1, 0], [[0, 1.3], [0.4, 1.4], [3.2, 1.4], [3.8, 1.67], [9.2, 1.67], [10.2, 0.7]], sg)); if (hi) b.with({ c: hex("#a9aeb5") }, () => { for (const y of [-1.0, 0.9, 2.8]) b.lathe([0, y, 0], [0, 1, 0], [[0, 1.67], [0.04, 1.7], [0.14, 1.7], [0.18, 1.67]], sg); }); docking(b, hi, [0, 5.1, 0], [0, 1, 0], 0.62); wings(b, hi, { x0: 1.4, len: 5.4, chord: 2.0, panels: 3, yoke: 0.6, y: -3.4, strut: "bar", cols: 5, rows: 6, cell: CELL }); b.with(metal(DARK), () => { for (const x of [0.5, -0.5]) for (const z of [0.5, -0.5]) b.lathe([x, -5.0, z], [0, -1, 0], [[0, 0.1], [0.35, 0.25]], 10); }); } };
S.cygnus = { name: "Cygnus", ref: "Northrop Grumman and NASA published 6.4 m long, 3.07 m across, round fan arrays", make(b, hi) { const sg = hi ? 28 : 9; b.with({ c: hex("#d9d6cd"), mat: MAT.MATTE }, () => b.lathe([0, -0.6, 0], [0, 1, 0], [[0, 1.45], [0.15, 1.535], [4.6, 1.535], [5.1, 1.1]], sg)); docking(b, hi, [0, 4.4, 0], [0, 1, 0], 1.0); b.with(foil(hex("#c0b290")), () => b.lathe([0, -0.6, 0], [0, -1, 0], [[0, 1.4], [1.3, 1.4], [1.31, 0.001]], 10)); b.with(metal(DARK), () => b.lathe([0, -1.9, 0], [0, -1, 0], [[0, 0.15], [0.6, 0.4]], 12));
  b.mirror(() => { b.with(metal(), () => b.rod([1.4, -1.3, 0], [2.2, -1.3, 0], 0.05)); const n = hi ? 20 : 10, c = [3.95, -1.3, 0]; for (let i = 0; i < n; i++) { const a = (i / n) * 6.2832, e = ((i + 1) / n) * 6.2832; b.with({ c: i % 2 ? CELL : hex("#2b4182"), mat: MAT.CELL }, () => b.poly([c, [c[0] + Math.cos(a) * 1.8, c[1] + Math.sin(a) * 1.8, 0], [c[0] + Math.cos(e) * 1.8, c[1] + Math.sin(e) * 1.8, 0]])); b.with(matte(hex("#b9bcc4")), () => b.poly([[c[0], c[1], -0.02], [c[0] + Math.cos(e) * 1.8, c[1] + Math.sin(e) * 1.8, -0.02], [c[0] + Math.cos(a) * 1.8, c[1] + Math.sin(a) * 1.8, -0.02]])); } }); } };

// ── spent rocket stages ─────────────────────────────────────────────────────
const stage = (o) => (b, hi) => { const sg = hi ? 28 : 9, r = o.D / 2, L = o.L;
  b.with({ c: o.c ?? WHITE, mat: o.mat ?? 0 }, () => b.lathe([0, -L / 2, 0], [0, 1, 0], [[0, r * 0.9], [L * 0.02, r], ...(o.prof ?? [[L * 0.93, r], [L, r * (o.top ?? 0.8)]])], sg, { capEnd: true })); b.with(matte(DARK), () => b.lathe([0, -L / 2, 0], [0, -1, 0], [[0, r * 0.9], [0.05, 0.001]], sg));
  if (o.band) b.with({ c: o.band }, () => b.lathe([0, -L / 2 + L * 0.62, 0], [0, 1, 0], [[0, r * 1.004], [L * 0.12, r * 1.004]], sg)); if (hi) b.with({ c: hex("#9a9ea5") }, () => { for (const t of o.rings ?? [0.2, 0.5, 0.8]) b.lathe([0, -L / 2 + L * t, 0], [0, 1, 0], [[0, r], [0.02, r * 1.015], [0.1, r * 1.015], [0.12, r]], sg); });
  for (const [x, z] of o.eng ?? [[0, 0]]) b.with({ c: o.nozC ?? hex("#4b4e54"), mat: MAT.METAL }, () => b.lathe([x, -L / 2, z], [0, -1, 0], [[0, o.nr * 0.22], [o.nl * 0.18, o.nr * 0.3], [o.nl * 0.5, o.nr * 0.75], [o.nl, o.nr]], hi ? 22 : 8)); };
const RREF = "published length and diameter of the stage";
S.rb_falcon9 = { name: "Falcon 9 second stage", ref: RREF, make: stage({ D: 3.66, L: 10.2, nr: 1.5, nl: 3.1, c: WHITE, band: BLACK, top: 0.72 }) };
S.rb_sl8 = { name: "Kosmos-3M second stage (SL-8)", ref: RREF, make: stage({ D: 2.4, L: 6.0, nr: 0.45, nl: 1.0, c: hex("#c9ccc6"), top: 0.7 }) };
S.rb_sl16 = { name: "Zenit second stage (SL-16)", ref: RREF, make: stage({ D: 3.9, L: 9.6, nr: 0.85, nl: 1.7, c: hex("#d4d6d2"), top: 0.92, eng: [[0, 0]] }) };
S.rb_centaur = { name: "Centaur upper stage", ref: RREF, make: stage({ D: 3.05, L: 10.5, nr: 1.05, nl: 2.2, c: hex("#c7cbd0"), mat: MAT.METAL, top: 0.55 }) };
S.rb_ariane5 = { name: "Ariane 5 upper stage", ref: RREF, make: stage({ D: 5.4, L: 4.7, nr: 0.5, nl: 1.6, c: WHITE, top: 0.5, rings: [0.3, 0.7] }) };
S.rb_cz = { name: "Long March upper stage", ref: RREF + "; stands for the 3.35 m Long March stages", general: true, make: stage({ D: 3.35, L: 8.2, nr: 0.6, nl: 1.3, c: hex("#dcdedf"), top: 0.88, eng: [[0, 0], [1.05, 0], [-1.05, 0], [0, 1.05], [0, -1.05]].slice(0, 1) }) };
S.rb_delta2 = { name: "Delta second stage", ref: RREF, make: stage({ D: 2.44, L: 5.9, nr: 0.8, nl: 1.9, c: hex("#4f8a86"), top: 0.6 }) };
S.rb_fregat = { name: "Fregat upper stage", ref: RREF, make(b, hi) { b.with(foil(hex("#c7a04f")), () => { for (let i = 0; i < 6; i++) { const a = i * 1.0472; b.ball([Math.cos(a) * 1.05, 0, Math.sin(a) * 1.05], 0.62, hi ? 16 : 7); } }); b.with({ c: SILVER, mat: MAT.METAL }, () => b.lathe([0, -0.5, 0], [0, 1, 0], [[0, 0.7], [1.0, 1.4], [1.25, 1.4]], hi ? 24 : 9)); b.with(metal(DARK), () => b.lathe([0, -0.45, 0], [0, -1, 0], [[0, 0.12], [0.75, 0.42]], hi ? 18 : 8)); } };
S.rb_breezem = { name: "Breeze-M upper stage", ref: RREF, make(b, hi) { const sg = hi ? 26 : 9; b.with({ c: hex("#8f8a74"), mat: MAT.MATTE }, () => { b.lathe([0, -0.3, 0], [0, 1, 0], [[-0.85, 1.4], [-0.8, 2.0], [0.75, 2.0], [0.9, 1.4]], sg); b.lathe([0, -0.5, 0], [0, 1, 0], [[0, 1.2], [2.1, 1.2], [2.3, 0.9]], sg, { capEnd: true }); }); b.with(metal(DARK), () => b.lathe([0, -1.1, 0], [0, -1, 0], [[0, 0.12], [0.6, 0.36]], hi ? 16 : 8)); } };

// ── general shapes: stand for a class, always labelled so ───────────────────
S.gen_cubesat = { name: "Small CubeSat", general: true, ref: "the CubeSat standard's 3U size", make(b, hi) { b.with({ c: hex("#a9aeb5"), mat: MAT.METAL }, () => b.box(0, 0, 0, 0.1, 0.34, 0.1)); if (hi) { b.with({ c: CELL, mat: MAT.CELL, flags: FLAG.DECAL }, () => { for (let i = 0; i < 6; i++) { const y = -0.155 + i * 0.052; for (const s of [1, -1]) { b.quad([-0.042, y, s * 0.051], [0.042, y, s * 0.051], [0.042, y + 0.046, s * 0.051], [-0.042, y + 0.046, s * 0.051]); } } }); } wings(b, hi, { x0: 0.05, len: 0.2, chord: 0.32, panels: 2, yoke: 0.004, z: 0.045, strut: "bar", cols: 1, rows: 6, cell: CELL }); b.with(metal(), () => { b.rod([0, 0.17, -0.04], [0.12, 0.24, -0.16], 0.0014); b.rod([0, 0.17, -0.04], [-0.12, 0.24, -0.16], 0.0014); }); } };
S.gen_smallsat = { name: "Small satellite", general: true, ref: "a typical 100 to 500 kg layout", make(b, hi) { bus(b, hi, 0.9, 1.0, 1.0); b.with(matte(), () => b.lathe([0, 0, -0.5], [0, 0, -1], [[0, 0.24], [0.28, 0.26], [0.281, 0.22], [0.06, 0.2]], hi ? 18 : 8)); b.with({ c: WHITE }, () => b.dish([0, 0.62, -0.42], [0, 0.3, -1], 0.2, 0.06, { seg: hi ? 16 : 7 })); wings(b, hi, { x0: 0.45, len: 1.9, chord: 0.95, panels: 2, yoke: 0.35, cols: 7, rows: 7, cell: CELL }); thrusters(b, hi, 0.9, 1.0, 1.0, 0.03); } };
S.gen_bus = { name: "Large satellite", general: true, ref: "a typical layout above 1,000 kg", make(b, hi) { bus(b, hi, 1.8, 2.4, 2.6); b.with({ c: WHITE }, () => { b.box(0, 0.2, -1.45, 1.3, 1.5, 0.3); b.dish([0, 1.45, -1.2], [0, 0.35, -1], 0.6, 0.18, { seg: hi ? 24 : 9 }); }); b.with(matte(), () => b.cyl([0.2, -0.1, -1.6], [0.2, -0.1, -2.0], 0.36, hi ? 18 : 8)); wings(b, hi, { x0: 0.9, len: 6.2, chord: 2.1, panels: 3, yoke: 0.9, cols: 10, rows: 10, cell: CELL }); thrusters(b, hi, 1.8, 2.4, 2.6, 0.07); } };
S.gen_geo = { name: "Communications satellite", general: true, ref: "a typical geostationary layout: long wings, folding dishes", make(b, hi) { bus(b, hi, 2.2, 2.4, 3.6, { radK: 0.86 }); b.with({ c: WHITE }, () => { for (const s of [1, -1]) { b.dish([0, s * 2.35, -1.4], [0, -s * 0.28, -1], 1.15, 0.26, { seg: hi ? 30 : 10, feed: false, back: hex("#3a3d42") }); b.with(metal(DARK), () => b.rod([0, s * 1.2, -1.5], [0, s * 2.35, -1.38], 0.05)); } b.dish([0, 0, -2.2], [0, 0, -1], 0.55, 0.14, { seg: hi ? 24 : 9 }); }); if (hi) b.with(metal(), () => { for (const s of [1, -1]) for (const x of [-0.3, 0, 0.3]) b.lathe([x, s * 0.85, -1.8], [0, s * 0.5, -1], [[0, 0.04], [0.22, 0.12]], 10); }); wings(b, hi, { x0: 1.1, len: 13.2, chord: 2.4, panels: 5, gap: 0.03, yoke: 1.6, cols: 10, rows: 8, cell: CELL }); b.with(metal(DARK), () => b.lathe([0, 0, 1.8], [0, 0, 1], [[0, 0.1], [0.5, 0.28]], 12)); } };
S.gen_flat = { name: "Flat-panel internet satellite", general: true, ref: "a typical stacked flat design; the maker has not published this one's exact shape", make(b, hi) { slBody(b, hi, 2.6, 1.7, 0.3, false); wings(b, hi, { x0: 1.3, len: 6.0, chord: 1.7, panels: 4, gap: 0.03, yoke: 0.5, strut: "bar", cols: 4, rows: 5, cell: hex("#30437c") }); } };
S.gen_rocket = { name: "Spent rocket stage", general: true, ref: "a typical upper stage", make: stage({ D: 2.8, L: 7.8, nr: 0.7, nl: 1.5, c: hex("#d5d8da"), top: 0.7 }) };
export const SATS = Object.entries(S).map(([id, v]) => ({ id, ...v }));
export function buildSat(s, hi) { const b = new Builder(); s.make(b, hi); return b; }
