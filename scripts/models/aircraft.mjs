// AIRCRAFT TABLE — measured from published three-view drawings and maker
// dimensions (metres; `s` = distance aft of the nose). `ref` names the drawing
// or figures each entry was measured from. Run: node scripts/models/build.mjs
import { HELI_GENERAL } from "./helis.mjs";
import { hex, SLOT, MAT, FLAG } from "./meshkit.mjs";

const C = { grey: hex("#aeb4bb") };

// ── the three owner aircraft, measured station by station ─────────────────
const FA7X = {
  id: "fa7x", name: "Dassault Falcon 7X", L: 23.19, ref: "Dassault Aviation 3-view drawing; length 23.19 m, span 26.21 m",
  fus: {
    W: 2.5, H: 2.5, end: 21.62,
    top: [[0, -0.617], [0.04, -0.515], [0.14, -0.41], [0.37, -0.262], [0.73, -0.088], [1.08, 0.05], [1.37, 0.153], [1.75, 0.262], [1.86, 0.312], [2.13, 0.547], [2.36, 0.74], [2.65, 0.915], [2.89, 1.003], [3.24, 1.102], [3.71, 1.184], [4.18, 1.231], [4.7, 1.25], [17, 1.25], [19, 1.2], [20.8, 1.1], [21.62, 1.03]],
    bot: [[0, -0.617], [0.04, -0.74], [0.14, -0.804], [0.37, -0.886], [0.73, -0.98], [1.08, -1.044], [1.43, -1.097], [1.78, -1.137], [2.42, -1.196], [2.89, -1.225], [3.71, -1.25], [14.6, -1.25], [16.2, -1.04], [18.2, -0.75], [19.6, -0.42], [20.8, 0.05], [21.62, 0.3]],
    wid: [[0, 0], [0.04, 0.1], [0.14, 0.2], [0.37, 0.35], [0.73, 0.525], [1.08, 0.66], [1.43, 0.775], [1.85, 0.885], [2.6, 1.05], [3.4, 1.175], [4.2, 1.235], [4.9, 1.25], [14.5, 1.25], [16.2, 1.12], [18.2, 0.9], [20.2, 0.62], [21.62, 0.37]],
    exhaust: 0.05, belly: 122, win: { m: 1, panes: [[[null, 0.32], [2.46, 0.312], [2.65, 0.7], [null, 0.705]], [[2.655, 0.319], [3.35, 0.336], [3.31, 0.7], [2.85, 0.693]]] },
  },
  windows: { s0: 6.21, s1: 13.0, n: 14, z: 0.31, w: 0.31, h: 0.43, pitch: 0.54 },
  doors: [{ s: 4.27, w: 0.86, z0: -0.95, z1: 0.92, side: -1 }],
  stripe: [{ s0: 2.6, s1: 21.6, z0: -0.52, z1: -0.02, w: 0.13, taper: true }, { s0: 3.0, s1: 21.6, z0: -0.67, z1: -0.14, w: 0.045, taper: true }],
  fairing: { s0: 7.6, s1: 16.4, zTop: -0.45, zBot: -1.55, w: 2.72 },
  wing: {
    secs: [{ x: 0, s: 8.05, c: 5.35, z: -1.0, t: 0.13 }, { x: 1.46, s: 8.8, c: 4.45, z: -0.97, t: 0.125 }, { x: 4.66, s: 11.65, c: 2.3, z: -0.84, t: 0.115 }, { x: 8.6, s: 14.05, c: 1.75, z: -0.68, t: 0.105 }, { x: 12.3, s: 16.35, c: 1.12, z: -0.52, t: 0.1 }],
    tip: [{ x: 12.62, s: 16.62, c: 1.02, z: -0.42, t: 0.09, n: [-0.55, 0, 0.83] }, { x: 12.8, s: 16.95, c: 0.86, z: -0.12, t: 0.08, n: [-0.93, 0, 0.36] }, { x: 13.1, s: 17.72, c: 0.42, z: 0.66, t: 0.08, n: [-0.95, 0, 0.3] }],
    tipSlot: SLOT.TAIL, slats: [1.6, 12.1], slatC: 0.12, flaps: [{ x0: 1.5, x1: 4.55, c: 0.8, c1: 0.7 }, { x0: 4.7, x1: 8.6, c: 0.7 }, { x0: 8.75, x1: 11.9, c: 0.7 }],
  },
  htail: { secs: [{ x: 0.1, s: 18.3, c: 3.3, z: 2.4, t: 0.1 }, { x: 0.5, s: 18.65, c: 3.1, z: 2.37, t: 0.1 }, { x: 4.3, s: 21.95, c: 1.2, z: 2.08, t: 0.09 }, { x: 4.48, s: 22.25, c: 0.85, z: 2.05, t: 0.07 }] },
  fin: { secs: [{ s: 16.4, c: 4.15, z: 0.95, t: 0.11 }, { s: 16.95, c: 3.83, z: 1.9, t: 0.1 }, { s: 17.8, c: 3.16, z: 2.7, t: 0.1 }, { s: 18.4, c: 2.74, z: 3.4, t: 0.1 }, { s: 19.86, c: 1.69, z: 5.12, t: 0.09 }, { s: 19.98, c: 1.57, z: 5.26, t: 0.08 }] }, bullet: { s0: 19.75, s1: 21.6, z: 5.25, r: 0.1 },
  engines: [{ x: 1.87, s0: 15.15, s1: 18.45, z: 0.55, D: 1.2, tailR: 0.72, pylon: { x0: 1.0, s: 15.95, z: 0.5, c: 2.2 } }],
  // centre engine: oval intake above the cabin feeding an S-duct into the tail
  extra: [({ b, Y, hi, col }) => {
    const n = hi === 2 ? 44 : hi ? 20 : 8, oval = (s, w, h, z, k = 1) => Array.from({ length: n }, (_, i) => { const t = (i / n) * 2 * Math.PI; return [Math.cos(t) * w * k, Y(s), z + Math.sin(t) * h * k]; });
    b.with({ c: col.body, slot: SLOT.BODY }, () => b.grid([oval(14.2, 0.6, 0.6, 1.86), oval(14.5, 0.645, 0.645, 1.845), oval(15.4, 0.67, 0.67, 1.82), oval(17.0, 0.6, 0.68, 1.78), oval(18.4, 0.42, 0.62, 1.68), oval(19.8, 0.24, 0.45, 1.36), oval(21.2, 0.08, 0.18, 0.95)], { wrapV: true }));
    b.with({ c: hex("#c9ccd1"), mat: MAT.METAL }, () => b.lathe([0, Y(14.13), 1.86], [0, -1, 0], [[0.25, 0.5], [0.12, 0.505], [0.05, 0.52], [0.012, 0.545], [0, 0.57], [0.015, 0.595], [0.08, 0.622], [0.2, 0.645]], n));
    b.with({ c: hex("#15171a"), mat: MAT.MATTE }, () => { b.grid([oval(14.38, 0.5, 0.5, 1.86), oval(15.1, 0.44, 0.42, 1.68)], { wrapV: true }); b.poly(oval(15.1, 0.44, 0.42, 1.68)); });
    b.with({ c: hex("#5d5650"), mat: MAT.METAL }, () => b.lathe([0, Y(21.6), 0.665], [0, -1, 0], [[0, 0.37], [0.1, 0.345], [-0.2, 0.33]], hi ? 18 : 8));
    b.with({ c: hex("#2a2725"), mat: MAT.MATTE }, () => b.lathe([0, Y(21.45), 0.665], [0, -1, 0], [[0, 0.335], [0, 0]], hi ? 18 : 8));
  }],
  gear: { z: -2.44, nose: [3.25, 0.26, 2], main: [[12.97, 2.16, 0.42, 2]] },
};

const GA6C = {
  id: "ga6c", name: "Gulfstream G600", L: 29.29, ref: "three-view line drawing (doc8643.com GA6C); Gulfstream figures: length 96 ft 1 in, span 94 ft 1 in, height 25 ft 3 in",
  fus: {
    W: 2.55, H: 2.55, end: 25.05,
    top: [[0, -0.595], [0.053, -0.516], [0.137, -0.442], [0.268, -0.353], [0.479, -0.226], [0.742, -0.074], [1.005, 0.063], [1.268, 0.179], [1.532, 0.258], [1.732, 0.3], [1.9, 0.453], [2.058, 0.584], [2.216, 0.705], [2.426, 0.847], [2.637, 0.968], [2.9, 1.074], [3.163, 1.147], [3.426, 1.2], [3.742, 1.237], [4.163, 1.263], [4.532, 1.275], [17.5, 1.275], [20.5, 1.2], [23.2, 0.98], [25.05, 0.72]],
    bot: [[0, -0.595], [0.042, -0.647], [0.137, -0.7], [0.321, -0.779], [0.584, -0.874], [0.9, -0.963], [1.268, -1.053], [1.637, -1.121], [2.058, -1.179], [2.479, -1.221], [3.005, -1.255], [3.637, -1.275], [4.4, -1.275], [15.0, -1.275], [17.2, -1.08], [20.2, -0.62], [23.2, -0.12], [25.05, 0.3]],
    wid: [[0, 0], [0.05, 0.09], [0.14, 0.17], [0.27, 0.26], [0.5, 0.39], [0.8, 0.52], [1.2, 0.68], [1.73, 0.86], [2.4, 1.03], [3.1, 1.16], [3.9, 1.25], [4.6, 1.275], [16.2, 1.275], [18.7, 1.12], [21.7, 0.74], [24.2, 0.3], [25.05, 0.14]],
    win: { m: 1, mask: "#c2c7cd", panes: [[[null, 0.363], [2.32, 0.363], [2.7, 0.735], [null, 0.725]], [[2.52, 0.375], [3.31, 0.39], [3.505, 0.72], [2.86, 0.737]]] }, belly: 125,
  },
  windows: { s0: 7.26, s1: 15.09, n: 7, z: 0.28, w: 0.71, h: 0.53, pitch: 1.305 },
  doors: [{ s: 5.4, w: 0.95, z0: -0.95, z1: 0.95, side: -1 }],
  stripe: [{ s0: 2.6, s1: 24.5, z0: -0.45, z1: 0.32, w: 0.12, taper: true }, { s0: 3.0, s1: 24.5, z0: -0.6, z1: 0.2, w: 0.045, taper: true }],
  fairing: { s0: 9.0, s1: 19.4, zTop: -0.6, zBot: -1.66, w: 2.75 },
  wing: {
    secs: [{ x: 0, s: 10.35, c: 6.9, z: -1.2, t: 0.12 }, { x: 1.2, s: 11.06, c: 5.9, z: -1.16, t: 0.12 }, { x: 5.2, s: 13.4, c: 4.35, z: -0.98, t: 0.11 }, { x: 13.3, s: 18.15, c: 1.55, z: -0.6, t: 0.1 }],
    tip: [{ x: 13.72, s: 18.55, c: 1.32, z: -0.42, t: 0.09, n: [-0.6, 0, 0.8] }, { x: 13.95, s: 18.95, c: 1.12, z: 0.0, t: 0.08, n: [-0.95, 0, 0.3] }, { x: 14.3, s: 20.15, c: 0.55, z: 1.22, t: 0.08, n: [-0.97, 0, 0.24] }],
    tipSlot: SLOT.TAIL, bareLE: true, slatC: 0.1, slats: [1.4, 13], flaps: [{ x0: 1.5, x1: 5.1, c: 0.8, c1: 0.78 }, { x0: 5.2, x1: 9.0, c: 0.78, c1: 0.75 }, { x0: 9.2, x1: 12.9, c: 0.75, c1: 0.72 }],
  },
  htail: { slot: SLOT.TAIL, secs: [{ x: 0.05, s: 23.75, c: 3.1, z: 4.1, t: 0.1 }, { x: 5.2, s: 27.85, c: 1.35, z: 4.22, t: 0.09 }, { x: 5.37, s: 28.2, c: 1.05, z: 4.23, t: 0.06 }] },
  bullet: { s0: 23.2, s1: 27.5, z: 4.2, r: 0.3 },
  fin: { secs: [{ s: 19.75, c: 5.15, z: 0.62, t: 0.09 }, { s: 21.2, c: 4.1, z: 1.75, t: 0.1 }, { s: 23.12, c: 3.07, z: 4.0, t: 0.1 }, { s: 23.36, c: 3.2, z: 4.34, t: 0.1 }, { s: 23.45, c: 2.85, z: 4.48, t: 0.1 }, { s: 23.56, c: 2.3, z: 4.6, t: 0.1 }, { s: 23.74, c: 1.6, z: 4.69, t: 0.09 }, { s: 23.95, c: 0.95, z: 4.73, t: 0.07 }], hinge: 0.72 },
  engines: [{ x: 2.26, s0: 17.4, s1: 22.1, z: 0.84, D: 1.8, tailR: 0.72, pylon: { x0: 0.95, s: 18.6, z: 0.62, c: 3.1 } }],
  // the night-vision camera's fairing ahead of the windshield
  extra: [({ b, Y, P, hi, col }) => { const n = hi === 2 ? 20 : 6, m = hi === 2 ? 14 : 6; if (hi) b.with({ c: col.body, slot: SLOT.BODY }, () => b.grid(Array.from({ length: n + 1 }, (_, i) => { const t = Math.PI * (0.02 + 0.96 * i / n), e = Math.sin(t) ** 0.8, s = 1.47 - 0.3 * Math.cos(t); return Array.from({ length: m + 1 }, (_, j) => { const a = -Math.PI / 2 + (j / m) * Math.PI; return [Math.sin(a) * 0.16 * e, Y(s), P.top(s) - 0.035 + Math.cos(a) * 0.125 * e]; }); }))); }],
  gear: { z: -2.62, nose: [2.6, 0.27, 2], main: [[16.0, 2.2, 0.45, 2]] },
};

/** strake under the tail: a thin plate rooted on the skin along (s0, z0) to (s1, z1), deepest at st, standing out by `out` to 1 down */
function strake(b, skin, thAt, col, hi, q) {
  const n = hi ? 14 : 4, L = Math.hypot(q.out, 1), dir = [q.out / L, 0, -1 / L], nr = [1 / L, 0, q.out / L];
  const at = (u, k, off) => { const s = q.s0 + (q.s1 - q.s0) * u, z = q.z0 + (q.z1 - q.z0) * u, r = skin(s, thAt(s, z), -0.03), e = q.s0 + (q.st - q.s0) * u, d = q.d * u * k; return [r[0] + dir[0] * d + nr[0] * off, r[1] + (s - e) * k, r[2] + dir[2] * d + nr[2] * off]; };
  b.with({ c: col.body, slot: SLOT.BODY }, () => b.mirror(() => {
    const G = Array.from({ length: n + 1 }, (_, i) => { const u = i / n; return [at(u, 0, 0.018), at(u, 0.5, 0.014), at(u, 1, 0.006), at(u, 1, -0.006), at(u, 0.5, -0.014), at(u, 0, -0.018)]; });
    b.grid(G); b.poly(G[n]); b.poly([...G[n]].reverse());
  }));
}
const PC12 = {
  id: "pc12", name: "Pilatus PC-12", L: 14.4, ref: "side elevation on Pilatus' own technical data page; Pilatus figures: length 14.40 m, span 16.28 m, height 4.26 m; photographs of early and NG aircraft for the flight deck glass, tail and strakes",
  fus: {
    W: 1.72, H: 1.8, start: 0.6, end: 12.72,
    top: [[0.6, 0.07], [0.95, 0.125], [1.3, 0.175], [1.67, 0.225], [2.1, 0.28], [2.53, 0.325], [2.8, 0.37], [2.9, 0.42], [3.1, 0.53], [3.35, 0.66], [3.55, 0.758], [3.75, 0.845], [4.0, 0.9], [4.35, 0.92], [6, 0.92], [8.63, 0.92], [9.8, 0.845], [10.95, 0.745], [12.0, 0.6], [12.72, 0.5]],
    bot: [[0.6, -0.33], [0.68, -0.44], [0.84, -0.565], [1.02, -0.64], [1.35, -0.73], [1.66, -0.79], [2.24, -0.85], [2.9, -0.865], [4, -0.87], [7.4, -0.87], [8.0, -0.85], [8.57, -0.79], [9.38, -0.62], [10.2, -0.42], [11.2, -0.2], [12.0, -0.07], [12.72, 0.0]],
    wid: [[0.6, 0.29], [0.75, 0.36], [1.1, 0.46], [1.7, 0.56], [2.5, 0.68], [3.2, 0.79], [4.2, 0.855], [7.9, 0.86], [8.8, 0.8], [9.8, 0.64], [10.9, 0.4], [11.8, 0.2], [12.3, 0.1], [12.72, 0.03]],
    win: { m: 1, panes: [[[null, 0.43], [2.99, 0.39], [3.5, 0.665], [null, 0.725]], [[3.07, 0.29], [3.39, 0.265], [3.37, 0.44], [3.26, 0.42]], [[3.47, 0.27], [3.86, 0.285], [3.88, 0.66], [3.62, 0.67]]] }, belly: 120, n: 0.88,
  },
  windows: [
    { s0: 5.14, s1: 5.14, n: 1, z: 0.37, w: 0.31, h: 0.41, e: 0.72 }, { s0: 5.76, s1: 5.76, n: 1, z: 0.37, w: 0.31, h: 0.41, e: 0.72 }, { s0: 6.54, s1: 6.54, n: 1, z: 0.37, w: 0.31, h: 0.41, e: 0.72 },
    { s0: 7.54, s1: 7.54, n: 1, z: 0.37, w: 0.31, h: 0.41, e: 0.72, side: -1 }, { s0: 7.3, s1: 8.06, n: 2, z: 0.37, w: 0.31, h: 0.41, e: 0.72, side: 1 },
  ],
  doors: [{ s: 4.5, w: 0.64, z0: -0.56, z1: 0.8, side: -1 }, { s: 7.83, w: 1.42, z0: -0.66, z1: 0.8, side: -1 }],
  stripe: [{ s0: 1.2, s1: 11.8, z0: -0.36, z1: 0.2, w: 0.12, taper: true }],
  fairing: { s0: 4.3, s1: 8.4, zTop: -0.55, zBot: -0.98, w: 1.75 },
  wing: {
    secs: [{ x: 0, s: 4.93, c: 2.1, z: -0.93, t: 0.16 }, { x: 0.97, s: 4.97, c: 2.02, z: -0.85, t: 0.16 }, { x: 7.75, s: 5.2, c: 1.08, z: -0.05, t: 0.13 }],
    tip: [{ x: 7.95, s: 5.4, c: 0.88, z: 0.11, t: 0.1, n: [-0.7, 0, 0.7] }, { x: 8.14, s: 6.0, c: 0.36, z: 0.63, t: 0.09, n: [-0.92, 0, 0.38] }],
    tipSlot: SLOT.TAIL, bareLE: false, flaps: [{ x0: 1.0, x1: 5.5, c: 0.72, c1: 0.7 }, { x0: 5.6, x1: 7.6, c: 0.7 }],
  },
  htail: { slot: SLOT.TAIL, secs: [{ x: 0.02, s: 12.62, c: 1.38, z: 2.3, t: 0.1 }, { x: 2.4, s: 13.36, c: 0.86, z: 2.34, t: 0.1 }, { x: 2.57, s: 13.55, c: 0.66, z: 2.34, t: 0.07 }] },
  bullet: { s0: 12.16, s1: 14.4, z: 2.285, r: 0.165 },
  dorsal: { s0: 8.5, s1: 11.95, z0: 0.9, z1: 1.43, w: 0.09, flat: true },
  fin: { secs: [{ s: 11.35, c: 1.73, z: 0.03, t: 0.075 }, { s: 11.4, c: 1.9, z: 0.55, t: 0.08 }, { s: 11.72, c: 1.93, z: 1.35, t: 0.09 }, { s: 12.1, c: 1.6, z: 1.52, t: 0.1 }, { s: 12.53, c: 1.4, z: 2.1, t: 0.1 }, { s: 12.6, c: 1.36, z: 2.24, t: 0.1 }], hinge: 0.62 },
  engines: [{ prop: true, s: 0.6, fwd: 0.13, z: -0.155, D: 2.67, blades: 5, spin: { r: 0.21, len: 0.6 }, bladeC: hex("#2a2d32") }],
  extra: [({ b, Y, hi, col, thAt, skin }) => { // exhaust stubs lying back along the cowl, chin intake, ventral strakes
    const n = hi ? 20 : 6;
    b.with({ c: hex("#c4c8cc"), mat: MAT.METAL }, () => b.mirror(() => b.grid([[0.33, 0.93, -0.13, 0.08], [0.43, 1.0, -0.13, 0.105], [0.53, 1.12, -0.128, 0.11], [0.6, 1.28, -0.122, 0.105], [0.63, 1.46, -0.115, 0.095]].map(([x, s, z, r]) => Array.from({ length: n }, (_, i) => { const a = (i / n) * 2 * Math.PI; return [x + Math.cos(a) * r * 0.72, Y(s), z + Math.sin(a) * r]; })).reverse(), { wrapV: true })));
    b.with({ c: hex("#17140f"), mat: MAT.MATTE }, () => b.mirror(() => b.poly(Array.from({ length: n }, (_, i) => { const a = -(i / n) * 2 * Math.PI; return [0.63 + Math.cos(a) * 0.062, Y(1.455), -0.115 + Math.sin(a) * 0.087]; }))));
    const lip = (s, w, h) => Array.from({ length: n }, (_, i) => { const a = (i / n) * 2 * Math.PI; return [Math.cos(a) * w, Y(s), -0.37 + Math.sin(a) * h]; });
    b.with({ c: hex("#c9ccd1"), mat: MAT.METAL }, () => b.grid([lip(0.74, 0.18, 0.08), lip(0.62, 0.195, 0.088), lip(0.585, 0.212, 0.103), lip(0.63, 0.228, 0.117), lip(0.86, 0.24, 0.128)], { wrapV: true }));
    b.with({ c: hex("#101215"), mat: MAT.MATTE }, () => b.poly(lip(0.72, 0.185, 0.083).reverse()));
    strake(b, skin, thAt, col, hi, { s0: 9.4, z0: -0.47, s1: 11.77, z1: 0.12, st: 11.49, d: 0.5, out: 0.62 });
  }],
  gear: { z: -1.95, nose: [2.49, 0.225, 1], main: [[5.87, 2.26, 0.33, 1]] },
};

// ── airliners ─────────────────────────────────────────────────────────────
const A320 = {
  id: "a320", name: "Airbus A320", L: 37.57, ref: "dimensioned three-view (dimensions.com A320): length 37.57 m, span 35.8 m, height 11.76 m",
  fus: { W: 3.95, H: 4.14, nose: "airbus", end: 37.3, tail: 12.2, endZ: [1.55, 0.72, 0.2] },
  windows: { s0: 6.6, s1: 28.2, pitch: 0.533, z: 0.55, w: 0.25, h: 0.36, frame: false, skip: [[14.6, 15.9]] },
  doors: [{ s: 5.0, w: 0.85, z0: -0.72, z1: 1.2 }, { s: 29.4, w: 0.85, z0: -0.72, z1: 1.2 }],
  fairing: { s0: 11.0, s1: 21.2, zTop: -1.1, zBot: -2.55, w: 4.25 },
  wing: {
    secs: [{ x: 0, s: 11.85, c: 7.2, z: -1.35, t: 0.15 }, { x: 2.0, s: 12.85, c: 6.05, z: -1.2, t: 0.15 }, { x: 6.35, s: 14.95, c: 3.95, z: -0.72, t: 0.12 }, { x: 16.4, s: 20.05, c: 1.62, z: 0.36, t: 0.11 }],
    tip: [{ x: 17.1, s: 20.65, c: 1.35, z: 0.62, t: 0.1, n: [-0.6, 0, 0.8] }, { x: 17.5, s: 21.35, c: 1.12, z: 1.25, t: 0.09, n: [-0.95, 0, 0.3] }, { x: 17.86, s: 22.6, c: 0.62, z: 2.75, t: 0.09, n: [-0.97, 0, 0.22] }],
    tipSlot: SLOT.TAIL, slats: [2.2, 16], flaps: [{ x0: 2.1, x1: 6.2, c: 0.84, c1: 0.74 }, { x0: 6.5, x1: 12.7, c: 0.74, c1: 0.74 }, { x0: 12.9, x1: 15.9, c: 0.74 }], fences: [7.9, 11.6],
  },
  htail: { secs: [{ x: 0.35, s: 31.7, c: 3.85, z: 0.95, t: 0.1 }, { x: 6.1, s: 35.05, c: 1.42, z: 1.6, t: 0.1 }, { x: 6.22, s: 35.3, c: 1.1, z: 1.62, t: 0.07 }] },
  fin: { secs: [{ s: 28.4, c: 7.2, z: 1.7, t: 0.09 }, { s: 29.75, c: 5.75, z: 2.45, t: 0.1 }, { s: 34.55, c: 2.15, z: 7.75, t: 0.1 }, { s: 34.85, c: 1.85, z: 7.9, t: 0.07 }] },
  engines: [{ kind: "wing", x: 5.7, s0: 11.35, s1: 14.75, z: -2.35, D: 2.35, pylon: { s: 15.3, z: -0.95, c: 3.2 } }],
  gear: { z: -3.95, nose: [5.07, 0.38, 2], main: [[17.7, 3.8, 0.58, 2]] },
};
sideFit(A320, { x0: 270, y0: 342.2, k: 23.93, ref: "A320 side elevation by Norebbo, traced for fin, windows and doors; " + A320.ref, le: [[968, 310], [968, 295], [990, 289], [1007, 277], [1020, 263], [1103, 160], [1110, 156]], te: [[1114, 310], [1151, 156]], win: [[415.5, 596, 15, 329.5, 5.8, 8.2], [651, 935, 23, 329.5, 5.8, 8.2]], doors: [[377, 399, 310, 353], [972, 994, 310, 353], [610, 621, 321, 344], [630.5, 641.5, 321, 344]] });
const B738 = {
  id: "b738", name: "Boeing 737-800", L: 39.47, ref: "dimensioned three-view (dimensions.com 737-800): length 39.47 m, height 12.55 m; span with winglets 35.79 m",
  fus: { W: 3.76, H: 4.01, nose: "boeing", end: 38.1, tail: 14.5, endZ: [1.75, 0.62, 0.14] },
  windows: { s0: 6.2, s1: 30.6, pitch: 0.508, z: 0.62, w: 0.26, h: 0.37, frame: false },
  doors: [{ s: 5.0, w: 0.86, z0: -0.68, z1: 1.16 }, { s: 31.9, w: 0.76, z0: -0.6, z1: 1.16 }],
  fairing: { s0: 12.2, s1: 23.6, zTop: -1.0, zBot: -2.4, w: 4.05 },
  wing: {
    secs: [{ x: 0, s: 12.6, c: 8.6, z: -1.3, t: 0.14 }, { x: 1.9, s: 14.3, c: 6.85, z: -1.12, t: 0.14 }, { x: 4.95, s: 16.75, c: 4.35, z: -0.82, t: 0.12 }, { x: 16.6, s: 22.1, c: 1.62, z: 0.36, t: 0.11 }],
    tip: [{ x: 17.2, s: 22.6, c: 1.35, z: 0.6, t: 0.1, n: [-0.6, 0, 0.8] }, { x: 17.55, s: 23.15, c: 1.15, z: 1.15, t: 0.09, n: [-0.95, 0, 0.3] }, { x: 17.89, s: 24.55, c: 0.58, z: 2.95, t: 0.09, n: [-0.97, 0, 0.22] }],
    tipSlot: SLOT.TAIL, slats: [5.4, 16.3], flaps: [{ x0: 2.0, x1: 4.6, c: 0.82, c1: 0.75 }, { x0: 5.3, x1: 11.9, c: 0.74 }, { x0: 12.1, x1: 16.0, c: 0.74 }], fences: [5.0, 6.6, 9.4],
  },
  htail: { secs: [{ x: 0.3, s: 33.7, c: 4.3, z: 1.25, t: 0.1 }, { x: 7.0, s: 38.15, c: 1.3, z: 2.05, t: 0.1 }, { x: 7.17, s: 38.45, c: 1.0, z: 2.07, t: 0.07 }] },
  dorsal: { s0: 28.4, s1: 32.8, z0: 2.0, z1: 3.35, w: 0.2 },
  fin: { secs: [{ s: 31.7, c: 6.6, z: 1.6, t: 0.09 }, { s: 32.8, c: 5.4, z: 3.35, t: 0.1 }, { s: 37.75, c: 1.9, z: 9.1, t: 0.1 }, { s: 38.0, c: 1.65, z: 9.22, t: 0.07 }] },
  engines: [{ kind: "wing", x: 4.83, s0: 13.15, s1: 16.7, z: -1.95, D: 2.08, squash: [1.04, 0.95], pylon: { s: 16.2, z: -0.95, c: 3.6 } }],
  gear: { z: -3.3, nose: [4.25, 0.35, 2], main: [[19.4, 2.86, 0.56, 2]] },
};
sideFit(B738, { eng: [[553, 652, 388]], wing: [0, 0.6], x0: 251, y0: 349.9, k: 24, ref: "737-800 side elevation by Norebbo, traced for fin, windows and doors; " + B738.ref, le: [[996, 312], [996, 283], [1024, 267], [1134, 143], [1141, 138]], te: [[1129, 312], [1173, 138]], dorsal: [[932, 300], [999, 281]], win: [[392, 555, 14, 335, 5.4, 8.4], [580, 580, 1, 335, 5.4, 8.4], [604, 932, 30, 335, 5.4, 8.4]], doors: [[358, 379, 311, 357], [970, 991, 311, 357], [632.5, 647.5, 326, 352], [655.5, 670.5, 326, 352]] });
const B77W = {
  id: "b77w", name: "Boeing 777-300ER", L: 73.86, ref: "dimensioned three-view (dimensions.com 777-300ER): length 73.86 m, span 64.8 m, height 18.5 m",
  fus: { W: 6.2, H: 6.2, nose: "wide", end: 72.6, tail: 21, endZ: [2.1, 0.75, 0.06] },
  windows: { s0: 9.5, s1: 59.5, pitch: 0.56, z: 0.85, w: 0.3, h: 0.44, frame: false, skip: [[17.5, 19.1], [32.6, 34.2], [45.5, 47]] },
  doors: [6.9, 18.3, 33.4, 46.2, 60.4].map((s) => ({ s, w: 1.07, z0: -0.65, z1: 1.35 })),
  fairing: { s0: 23.5, s1: 45, zTop: -1.5, zBot: -3.75, w: 6.9 },
  wing: {
    secs: [{ x: 0, s: 24.5, c: 15.6, z: -2.0, t: 0.14 }, { x: 3.1, s: 26.8, c: 13.2, z: -1.75, t: 0.14 }, { x: 9.6, s: 31.4, c: 8.7, z: -0.95, t: 0.12 }, { x: 29.6, s: 45.0, c: 2.6, z: 1.6, t: 0.1 }],
    tip: [{ x: 31.2, s: 46.6, c: 1.75, z: 1.85, t: 0.09 }, { x: 32.4, s: 48.6, c: 0.5, z: 2.05, t: 0.08 }],
    slats: [3.4, 29], flaps: [{ x0: 3.3, x1: 8.8, c: 0.85, c1: 0.78 }, { x0: 10.2, x1: 20.5, c: 0.76 }, { x0: 21, x1: 28.8, c: 0.76 }], fences: [8, 13.5, 19],
  },
  htail: { secs: [{ x: 0.5, s: 63.6, c: 7.2, z: 1.2, t: 0.1 }, { x: 10.5, s: 71.15, c: 2.55, z: 2.3, t: 0.1 }, { x: 10.77, s: 71.7, c: 2.1, z: 2.33, t: 0.07 }] },
  fin: { secs: [{ s: 59.6, c: 12.2, z: 2.4, t: 0.09 }, { s: 61.3, c: 9.9, z: 3.6, t: 0.1 }, { s: 70.1, c: 3.05, z: 12.3, t: 0.1 }, { s: 70.5, c: 2.6, z: 12.5, t: 0.07 }] },
  engines: [{ kind: "wing", x: 9.6, s0: 25.1, s1: 31.3, z: -3.3, D: 3.95, pylon: { s: 32.0, z: -1.3, c: 6.2 } }],
  gear: { z: -5.6, nose: [5.9, 0.55, 2], main: [[37.3, 5.49, 0.67, 2, 3]] },
};


// ── derived families ──────────────────────────────────────────────────────
/** stretch or shrink: plug `fwd` metres ahead of the wing and `aft` behind it */
function stretch(base, id, name, L, fwd, aft, over = {}) {
  const w0 = base.wing.secs[0].s, cut = base.wing.secs[0].s + base.wing.secs[0].c * 0.95;
  const sh = (s) => (s < w0 - 0.5 ? s : s < cut + 6 && s < base.htail.secs[0].s - 4 ? s + fwd : s + fwd + aft);
  const secs = (a, d) => a.map((q) => ({ ...q, s: q.s + d }));
  const o = structuredClone({ ...base, extra: undefined });
  Object.assign(o, { id, name, L, extra: base.extra });
  o.fus = { ...o.fus, end: base.fus.end + fwd + aft };
  for (const k of ["top", "bot", "wid"]) if (o.fus[k]) o.fus[k] = o.fus[k].map(([s, v]) => [sh(s), v]);
  const win = [].concat(o.windows);
  if (win.length > 1) { // several rows between doors: move each with its piece of cabin, then close up or fill where the plugs went
    const W = win.map((q) => ({ ...q, s0: sh(q.s0), s1: sh(q.s1) })), low = (a, b) => Math.abs(a.z - b.z) < 0.3;
    W.forEach((q, i) => { const n = W[i + 1]; if (!n || !low(q, n) || !q.pitch) return; const g = win[i + 1].s0 - win[i].s1; if (n.s0 - q.s1 < g - 0.01) { const e = n.s0 - g; if (e < q.s1) q.s1 = Math.max(q.s0, e); } else if (n.s0 - q.s1 > g + 0.5) q.s1 = n.s0 - g; });
    for (let i = 1; i < W.length; i++) if (low(W[i], W[i - 1]) && W[i].s0 <= W[i - 1].s1) W[i].s0 = W[i - 1].s1 + (W[i].pitch ?? 0.5);
    o.windows = W.filter((q) => q.s1 >= q.s0);
  }
  else o.windows = win.map((q) => ({ ...q, s1: q.s1 + fwd + aft, skip: q.skip?.map(([a, c]) => [a + fwd, c + fwd]) }));
  o.doors = o.doors.map((d) => ({ ...d, s: sh(d.s) }));
  o.fairing = { ...o.fairing, s0: o.fairing.s0 + fwd, s1: o.fairing.s1 + fwd };
  o.wing.secs = secs(o.wing.secs, fwd); if (o.wing.tip) o.wing.tip = secs(o.wing.tip, fwd);
  o.htail.secs = secs(o.htail.secs, fwd + aft); o.fin.secs = secs(o.fin.secs, fwd + aft);
  if (o.dorsal) { o.dorsal.s0 += fwd + aft; o.dorsal.s1 += fwd + aft; }
  o.engines = o.engines.map((e) => { const d = e.kind === "wing" ? fwd : e.prop ? null : fwd + aft; return d === null ? e : { ...e, s0: e.s0 + d, s1: e.s1 + d, ...(e.pylon ? { pylon: { ...e.pylon, s: e.pylon.s + d } } : {}) }; });
  if (o.bullet) o.bullet = { ...o.bullet, s0: o.bullet.s0 + fwd + aft, s1: o.bullet.s1 + fwd + aft };
  o.gear.main = o.gear.main.map(([s, ...r]) => [s + fwd, ...r]);
  o.ref = `${base.name} geometry with the published fuselage plugs; length ${L} m`;
  for (const [k, v] of Object.entries(over)) o[k] = typeof v === "function" ? v(o) : v;
  return o;
}
/** pull a jet built from headline figures onto its side elevation. x0 = nose tip, y0 = height zero (both in the
 *  drawing's pixels), k = pixels a metre; le, te = fin edges bottom to top; dorsal = its two ends; the rest in pixels too. */
function sideFit(o, { x0, y0, k, le, te, dorsal, win, doors, ref, top, bot, panes, H, end, stab, bullet, eng, wheels, wing, ...over }) {
  const S = (x) => +((x - x0) / k).toFixed(3), Z = (y) => +((y0 - y) / k).toFixed(3), M = (a) => a.map(([x, y]) => [S(x), Z(y)]);
  const at = (L, z) => { let i = 0; while (i < L.length - 2 && z > L[i + 1][1]) i++; const [a, b] = [L[i], L[i + 1]]; return a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]); };
  if (le) { const A = M(le), B = M(te), z0 = Math.max(A[0][1], B[0][1]), z1 = Math.min(A.at(-1)[1], B.at(-1)[1]), zs = [...new Set([z0, ...A.map((q) => q[1]), ...B.map((q) => q[1]), z1])].filter((z) => z >= z0 && z <= z1).sort((a, b) => a - b).filter((z, i, a) => !i || z - a[i - 1] > 0.04); o.fin = { ...o.fin, secs: zs.map((z) => { const s = at(A, z), c = at(B, z) - s; return { s, c, z, t: 0.095 }; }) }; }
  if (dorsal) { const [[a, za], [b, zb]] = M(dorsal); o.dorsal = { s0: a, s1: b, z0: za, z1: zb, w: 0.05 * o.fus.H, flat: true }; }
  if (win) o.windows = win.map(([a, b, n, y, w, h, extra]) => ({ s0: S(a), s1: S(b), ...(n > 1 && !extra?.wo ? { pitch: (S(b) - S(a)) / (n - 1) } : { n }), z: Z(y), w: w / k, h: h / k, ...(extra?.wo ? {} : { frame: false }) }));
  if (doors) o.doors = doors.map(([a, b, y1, y0_, side]) => ({ s: S((a + b) / 2), w: (b - a) / k, z0: Z(y0_), z1: Z(y1), ...(side ? { side } : {}) }));
  if (H) o.fus.H = H;
  if (top) { o.fus.top = M(top); o.fus.bot = M(bot); o.fus.end = Math.min(o.fus.top.at(-1)[0], o.fus.bot.at(-1)[0]); const e = o.fus.end; for (const K of [o.fus.top, o.fus.bot]) K.at(-1)[0] = e; }
  if (panes) o.fus.win = { ...(o.fus.win?.mask ? { mask: o.fus.win.mask } : {}), m: 1, panes: panes.map((p) => p.map(([x, y]) => [x == null ? null : S(x), Z(y)])) };
  if (stab) { const [a, b, c, d, y0r, y1] = stab, q = o.htail.secs, X = q.at(-1).x, xi = q[0].x, tz = Z(y0r), z1 = Z(y1), s1 = S(c), c1 = (d - c) / k; o.htail = { ...o.htail, secs: [{ x: xi, s: S(a), c: (b - a) / k, z: tz, t: 0.1 }, { x: X * 0.965, s: s1 - (s1 - S(a)) * 0.035, c: c1, z: z1, t: 0.09 }, { x: X, s: s1 + c1 * 0.18, c: c1 * 0.72, z: z1, t: 0.06 }] }; }
  if (bullet) o.bullet = { s0: S(bullet[0]), s1: S(bullet[1]), z: Z(bullet[2]), r: bullet[3] / k };
  if (le && o.bullet) { // the cap of a T-tail slopes down to the end of its fairing instead of ending square
    const F = o.fin.secs, q = F.at(-1), d = q.z - o.bullet.z; if (d > 0.12 && d < 0.9) { const p = F.at(-2), z = q.z - Math.min(0.55 * d, 0.3), u = Math.min(1, Math.max(0, (z - p.z) / (q.z - p.z))), m = { ...q, z, s: p.s + (q.s - p.s) * u, c: p.c + (q.c - p.c) * u, t: 0.1 }, h = q.z - z; o.fin.secs = [...F.filter((k) => k.z < z - 0.02), m, { s: m.s + (q.s - m.s) * 0.5, c: m.c * 0.8, z: z + h * 0.55, t: 0.1 }, { s: q.s - 0.02 * q.c, c: q.c * 0.52, z: z + h * 0.88, t: 0.09 }, { s: q.s + 0.05 * q.c, c: q.c * 0.3, z: q.z, t: 0.07 }]; }
  }
  if (wing) { // slide the wing: metres at the root and at the tip
    const [d0, d1] = wing, hw = o.fus.W / 2, X = o.wing.secs.at(-1).x, D = (x) => d0 + (d1 - d0) * Math.min(1, Math.max(0, (x - hw) / (X - hw))), mv = (q) => ({ ...q, s: q.s + D(q.x) });
    o.wing = { ...o.wing, secs: o.wing.secs.map(mv), ...(o.wing.tip ? { tip: o.wing.tip.map(mv) } : {}) }; o.fairing = { ...o.fairing, s0: o.fairing.s0 + d0, s1: o.fairing.s1 + d0 };
    o.engines = o.engines.map((e) => (e.kind === "wing" ? { ...e, pylon: { ...e.pylon, s: e.pylon.s + D(e.x) } } : e));
  }
  if (eng) o.engines = o.engines.map((e, i) => { const [a, b, y, D] = eng[i] ?? eng[0], d = S(a) - e.s0; return { ...e, s0: S(a), s1: S(b), z: Z(y), D: D ?? e.D, pylon: e.kind === "wing" ? e.pylon : { ...e.pylon, s: e.pylon.s + d, z: Z(y) - 0.1, c: (b - a) / k * 0.62 } }; });
  if (wheels) { o.gear.nose[0] = S(wheels[0]); o.gear.main.forEach((m, i) => { if (wheels[1][i] != null) m[0] = S(wheels[1][i]); }); o.gear.z = Z(wheels[2]); }
  if (ref) o.ref = ref;
  return Object.assign(o, over);
}
const T = (d) => Math.tan((d * Math.PI) / 180);
const PUB = "published length, span, height and cabin width; stations placed from the type's layout";

/** winglet / tip shapes continuing from the last wing section */
const TIPS = {
  none: () => [],
  blended: (q, h = 2.4, out = 0.75, k = Math.min(1.2, q.c / 1.5, h / 2.2)) => [{ x: q.x + out * 0.45, s: q.s + 0.45 * k, c: q.c * 0.84, z: q.z + h * 0.08, t: 0.1, n: [-0.6, 0, 0.8] }, { x: q.x + out * 0.75, s: q.s + 0.95 * k, c: q.c * 0.7, z: q.z + h * 0.3, t: 0.09, n: [-0.95, 0, 0.3] }, { x: q.x + out, s: q.s + 2.1 * k, c: q.c * 0.36, z: q.z + h, t: 0.09, n: [-0.97, 0, 0.22] }],
  raked: (q, l = 2.4) => [{ x: q.x + l * 0.55, s: q.s + l * 0.62, c: q.c * 0.62, z: q.z + 0.16, t: 0.09 }, { x: q.x + l, s: q.s + l * 1.5, c: q.c * 0.18, z: q.z + 0.32, t: 0.08 }],
  curl: (q, h = 1.9, out = 1.7) => [{ x: q.x + out * 0.45, s: q.s + 0.75, c: q.c * 0.78, z: q.z + h * 0.16, t: 0.09, n: [-0.35, 0, 0.93] }, { x: q.x + out * 0.82, s: q.s + 1.8, c: q.c * 0.5, z: q.z + h * 0.52, t: 0.08, n: [-0.75, 0, 0.66] }, { x: q.x + out, s: q.s + 3.0, c: q.c * 0.16, z: q.z + h, t: 0.08, n: [-0.93, 0, 0.36] }],
};

/** jet transport from headline dimensions */
function jet(o) {
  const hw = o.W / 2, R = o.H / 2, half = o.span / 2, zr = o.zr ?? -0.55 * R, dz = T(o.dih ?? 5.5);
  const LE = (x) => o.wx + T(o.sweep) * Math.max(0, x - hw), tipOut = o.tipOut ?? { none: 0, blended: 0.75, raked: 2.4, curl: 1.7 }[o.tip ?? "none"];
  const xt = half - tipOut, k = o.kink, t = o.tail, f = o.fin;
  const sec = (x, c, tc) => ({ x, s: LE(x), c, z: zr + dz * (x - hw), t: tc });
  const secs = [{ x: 0, s: o.wx - (o.glove ?? 0.55) * hw, c: o.cr + (o.glove ?? 0.55) * hw + 0.1, z: zr - 0.12, t: 0.14 }, sec(hw, o.cr, 0.14), ...(k ? [sec(k.x, k.c, 0.12)] : []), sec(xt, o.ct, 0.105)];
  const tip = TIPS[o.tip ?? "none"](secs.at(-1), o.tipH, tipOut || undefined);
  const th = t.span / 2, tz = t.z ?? 0.42 * R, xi = t.high ? 0.05 : t.x0 ?? hw * 0.2;
  const end = o.end ?? o.L * 0.985, fl = o.span * 0.02;
  return {
    id: o.id, name: o.name, L: o.L, ref: o.ref ?? PUB, col: o.col,
    fus: { W: o.W, H: o.H, nose: o.nose ?? "airbus", end, tail: o.tailcone ?? 3.4 * o.H, endZ: o.endZ ?? [0.8 * R, 0.32 * R, 0.07 * o.W], belly: 126, ...(o.fus || {}) },
    windows: o.windows, doors: o.doors ?? [],
    stripe: o.stripe,
    fairing: { s0: o.wx - 1.6 * hw, s1: o.wx + o.cr + 1.8 * hw, zTop: -0.5 * R, zBot: -R * (o.bulge ?? 1.2), w: o.W * 1.09 },
    wing: { secs, tip, tipSlot: o.tip && o.tip !== "raked" ? SLOT.TAIL : 0, bareLE: o.bareLE, slats: [hw + fl, xt - fl], flaps: k ? [{ x0: hw + 0.1, x1: k.x - fl * 0.3, c: 0.83, c1: 0.75 }, { x0: k.x + fl * 0.3, x1: xt * 0.72, c: 0.74 }, { x0: xt * 0.735, x1: xt - fl, c: 0.74 }] : [{ x0: hw + 0.1, x1: xt * 0.62, c: 0.76, c1: 0.73 }, { x0: xt * 0.64, x1: xt - fl, c: 0.73 }], fences: o.fences },
    htail: { slot: t.high ? SLOT.TAIL : 0, secs: [{ x: xi, s: t.s, c: t.cr, z: tz, t: 0.1 }, { x: th * 0.965, s: t.s + T(t.sweep) * (th * 0.965 - xi), c: t.ct, z: tz + T(t.dih ?? 6) * th, t: 0.09 }, { x: th, s: t.s + T(t.sweep) * th + t.ct * 0.18, c: t.ct * 0.72, z: tz + T(t.dih ?? 6) * th, t: 0.06 }] },
    fin: { hinge: f.hinge, secs: [{ s: f.s - (f.fillet ?? 0.22) * f.cr, c: f.cr * (1 + (f.fillet ?? 0.22)), z: (f.z0 ?? 0.82) * R, t: 0.09 }, { s: f.s + T(f.sweep) * 0.12 * (f.top - R), c: f.cr * 0.93, z: R + 0.12 * (f.top - R), t: 0.1 }, { s: f.s + T(f.sweep) * 0.97 * (f.top - R), c: f.ct, z: R + 0.97 * (f.top - R), t: 0.1 }, { s: f.s + T(f.sweep) * (f.top - R) + f.ct * 0.1, c: f.ct * 0.86, z: f.top, t: 0.06 }] },
    bullet: t.high ? { s0: t.s - t.cr * 0.32, s1: t.s + t.cr * 1.28, z: tz + 0.02, r: o.W * 0.085 } : undefined,
    engines: o.engines.map((e) => e.kind === "body"
      ? { kind: "body", x: e.x, s0: e.s0, s1: e.s0 + e.len, z: e.z, D: e.D, tailR: e.tailR ?? 0.7, pylon: { slot: SLOT.BODY, x0: hw * 0.72, s: e.s0 + e.len * 0.26, z: e.z - 0.1, c: e.len * 0.62 } }
      : { kind: "wing", x: e.x, s0: e.s0, s1: e.s0 + e.len, z: e.z, D: e.D, squash: e.squash, pylon: { s: LE(e.x) + 0.25, z: zr + dz * (e.x - hw) - 0.12, c: e.len * 0.9 } }),
    gear: o.gear, extra: o.extra, dorsal: o.dorsal,
  };
}
const W1 = (s0, s1, z, pitch = 0.5, w = 0.25, h = 0.36, skip) => ({ s0, s1, pitch, z, w, h, frame: false, skip });
const DR = (z0, z1, w, ...s) => s.map((q) => ({ s: q, w, z0, z1 }));
const neo = (D, ds, len) => (o) => o.engines.map((e) => ({ ...e, D, s0: e.s0 - ds, s1: e.s0 - ds + len, z: e.z + 0.02 }));

sideFit(B77W, { x0: 352, y0: 346.5, k: 9.94, le: [[950, 325], [950, 314], [960, 306], [1040, 227], [1046, 223]], te: [[1033, 324], [1072.5, 223]], win: [[433, 508, 15, 341.5, 2.9, 4.3], [532, 666, 26, 341.5, 2.9, 4.3], [689, 795, 20, 341.5, 2.9, 4.3], [822, 927, 21, 341.5, 2.9, 4.3]], doors: [[415, 426, 332, 352], [514, 525, 332, 352], [671, 682, 332, 352], [802, 813, 332, 352], [933, 944, 332, 352]] });
const A319 = stretch(A320, "a319", "Airbus A319", 33.84, -1.6, -2.13);
const A321 = stretch(A320, "a321", "Airbus A321", 44.51, 4.27, 2.67, { doors: (o) => [o.doors[0], ...DR(-0.72, 1.2, 0.85, 14.6, 27.3), o.doors[1]] });
const A20N = stretch(A320, "a20n", "Airbus A320neo", 37.57, 0, 0, { engines: neo(2.62, 0.35, 3.75) });
const A21N = stretch(A321, "a21n", "Airbus A321neo", 44.51, 0, 0, { engines: neo(2.62, 0.35, 3.75) });
const B737 = stretch(B738, "b737", "Boeing 737-700", 33.63, -3.02, -2.82);
const B739 = stretch(B738, "b739", "Boeing 737-900ER", 42.11, 1.57, 1.07);
const split = (o) => { const w = structuredClone(o.wing), q = w.secs.at(-1); w.tip = [{ x: 17.2, s: q.s + 0.5, c: 1.4, z: q.z + 0.24, t: 0.1, n: [-0.6, 0, 0.8] }, { x: 17.5, s: q.s + 1.1, c: 1.05, z: q.z + 0.8, t: 0.09, n: [-0.95, 0, 0.3] }, { x: 17.9, s: q.s + 2.35, c: 0.5, z: q.z + 2.45, t: 0.09, n: [-0.95, 0, 0.3] }]; return w; };
const lowTip = [({ b, Y, hi, col }) => b.mirror(() => b.with({ c: col.tail, slot: SLOT.TAIL }, () => b.wing([{ p: [17.05, Y(22.95 + (col.ds || 0)), 0.5], chord: 0.95, t: 0.09, n: [0.7, 0, 0.7] }, { p: [17.75, Y(23.9 + (col.ds || 0)), -0.35], chord: 0.42, t: 0.09, n: [0.85, 0, 0.5] }], { pts: hi ? 6 : 3 })))];
const B38M = stretch(B738, "b38m", "Boeing 737 MAX 8", 39.52, 0, 0, { engines: neo(2.28, 0.75, 3.85), wing: split, extra: lowTip });
const B39M = stretch(B739, "b39m", "Boeing 737 MAX 9", 42.16, 0, 0, { engines: neo(2.28, 0.75, 3.85), wing: split, extra: lowTip, col: { ds: 1.57 } });
const B772 = stretch(B77W, "b772", "Boeing 777-200", 63.73, -5.33, -4.8, { wing: (o) => ({ ...o.wing, tip: [{ x: 30.46, s: o.wing.secs.at(-1).s + 0.95, c: 1.8, z: 1.7, t: 0.08 }] }), engines: (o) => o.engines.map((e) => ({ ...e, D: 3.6 })) });

const B752 = jet({ id: "b752", name: "Boeing 757-200", L: 47.32, W: 3.76, H: 4.01, nose: "airbus", span: 41.1, wx: 16.9, cr: 7.9, kink: { x: 6.6, c: 4.95 }, ct: 1.75, sweep: 27.5, dih: 5, tip: "blended", tipH: 2.45, tipOut: 1.3, windows: W1(7.4, 38.8, 0.62, 0.508, 0.26, 0.37, [[14.3, 15.6]]), doors: DR(-0.68, 1.16, 0.86, 5.6, 14.9, 27.6, 40.1), engines: [{ x: 6.5, s0: 15.6, len: 4.9, z: -2.0, D: 2.7 }], tail: { s: 40.3, cr: 4.6, ct: 1.6, span: 15.2, sweep: 32 }, fin: { s: 37.3, cr: 6.9, ct: 2.6, top: 9.6, sweep: 41 }, gear: { z: -4.2, nose: [5.7, 0.4, 2], main: [[24.0, 3.66, 0.5, 2, 2]] } });
sideFit(B752, { wing: [0, 0.85], x0: 238, y0: 323, k: 20.09, ref: "757-200 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + B752.ref,
  top: [[238, 342], [244, 331], [250, 327], [262, 318], [268, 312], [280, 302], [292, 296], [306, 291], [322, 286.5], [345, 284], [370, 283], [960, 283], [1030, 288], [1100, 294], [1140, 299], [1178, 306]],
  bot: [[238, 342], [244, 351], [256, 356], [274, 359], [298, 362], [330, 363], [780, 364], [830, 367.5], [880, 367.5], [938, 365], [998, 358], [1058, 347], [1118, 334], [1150, 326], [1178, 315]],
  le: [[1000, 296], [1000, 275], [1018, 264], [1135, 145], [1140, 140.5]], te: [[1129, 296], [1188, 140.5]], dorsal: [[960, 283], [1005, 272]], stab: [1057, 1132, 1142, 1172, 320, 304],
  eng: [[576, 686, 367, 2.5]], win: [[364, 487, 13, 314, 5, 8], [540, 642, 11, 314, 5, 8], [682, 978, 30, 314, 5, 8]], doors: [[331, 348, 296, 336], [998, 1015, 296, 336], [510, 527, 296, 336], [648, 657, 306, 325], [666, 675, 306, 325]], wheels: [356, [723.5], 413.5] });
const B763 = jet({ id: "b763", name: "Boeing 767-300", L: 54.94, W: 5.03, H: 5.41, nose: "airbus", span: 47.57, wx: 18.6, cr: 10.4, kink: { x: 8.0, c: 6.35 }, ct: 2.3, sweep: 34, dih: 5.5, windows: W1(8.8, 44.4, 0.75, 0.56, 0.27, 0.4, [[17, 18.4], [31.3, 32.7]]), doors: DR(-0.7, 1.25, 1.07, 6.4, 17.7, 32, 46.2), engines: [{ x: 7.9, s0: 17.6, len: 5.4, z: -2.75, D: 2.85 }], tail: { s: 46.2, cr: 6.0, ct: 1.9, span: 18.62, sweep: 36 }, fin: { s: 42.8, cr: 8.6, ct: 2.9, top: 11.5, sweep: 43 }, gear: { z: -4.7, nose: [5.6, 0.47, 2], main: [[28.2, 4.65, 0.57, 2, 2]] } });
sideFit(B763, { x0: 260, y0: 337.5, k: 16.87, H: 5.22, ref: "767-300 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + B763.ref,
  top: [[260, 344.5], [266, 334], [272, 330], [284, 322], [290, 316], [296, 311], [302, 308], [314, 302], [326, 297.5], [345, 294.5], [370, 293.5], [965, 293.5], [1020, 295.5], [1080, 301], [1128, 306], [1165, 314]],
  bot: [[260, 344.5], [266, 355], [278, 363], [290, 369], [308, 374], [330, 378.5], [360, 381.3], [890, 381.5], [930, 378.5], [980, 371], [1040, 358], [1100, 343], [1140, 333], [1165, 324]],
  panes: [[[null, 326], [289, 325], [294, 317], [null, 317]], [[292, 325], [299, 328], [301, 317], [297, 317]], [[302, 328], [310, 324], [310, 317], [303, 317]]],
  le: [[1000, 306], [1000, 283], [1016, 273], [1030, 260], [1140, 147], [1147, 141.5]], te: [[1127, 306], [1187, 141.5]], dorsal: [[966, 293.5], [1004, 281]], stab: [1035, 1120, 1146, 1176, 327, 307],
  eng: [[563, 660, 376.5, 2.85]], win: [[377, 633, 29, 325, 4.8, 8], [676, 931, 29, 325, 4.8, 8]], doors: [[343, 360, 315, 345], [958, 975, 315, 345], [640, 649, 319, 335], [659, 668, 319, 335]], wheels: [336, [717], 413] });
const B789 = jet({ id: "b789", name: "Boeing 787-9", L: 62.81, W: 5.77, H: 5.97, nose: "wide", span: 60.12, wx: 21.4, cr: 11.6, kink: { x: 9.9, c: 7.1 }, ct: 2.15, sweep: 35, dih: 7.5, tip: "raked", tipOut: 2.6, windows: W1(8.8, 50.5, 1.3, 0.61, 0.3, 0.49, [[17.4, 18.9], [35.8, 37.3]]), doors: DR(0.2, 2.15, 1.07, 5.9, 18.2, 36.6, 52), engines: [{ x: 9.85, s0: 19.4, len: 5.7, z: -3.0, D: 3.45 }], tail: { s: 53.1, cr: 6.7, ct: 1.8, span: 19.8, sweep: 38 }, fin: { s: 49.2, cr: 9.7, ct: 2.7, top: 12.1, sweep: 45 }, gear: { z: -5.0, nose: [5.9, 0.5, 2], main: [[32.2, 4.9, 0.69, 2, 2]] } });
const B788 = stretch(B789, "b788", "Boeing 787-8", 56.72, -3.05, -3.04), B78X = stretch(B789, "b78x", "Boeing 787-10", 68.28, 3.05, 2.42);
const HUMP = (L, x) => [[0, -0.95], [0.25, -0.3], [0.9, 0.55], [2.0, 1.5], [3.1, 2.6], [4.2, 3.9], [5.6, 4.72], [7.5, 5.0], [15 + x, 5.0], [20 + x, 4.25], [25 + x, 3.35], [28 + x, 3.25], [L - 14, 3.25], [L - 4, 3.0], [L - 1.2, 2.5]];
const B744 = jet({ id: "b744", name: "Boeing 747-400", L: 70.66, W: 6.5, H: 6.5, nose: "wide", span: 64.44, wx: 20.3, cr: 15.2, kink: { x: 11.8, c: 9.9 }, ct: 4.0, sweep: 41, dih: 7, tip: "blended", tipH: 1.8, tipOut: 1.0, fus: { top: HUMP(70.66, 0), waist: 0, win: { m: 1, z: [3.55, 4.35], posts: [[0, 0.75], [0.75, 1.7, 0.02, 0], [1.7, 2.5, 0.05, -0.05]] } }, windows: [W1(4.6, 58, 0.8, 0.51, 0.28, 0.4, [[10.6, 12], [24, 25.4], [38, 39.4], [50, 51.4]]), W1(8.2, 18.6, 3.65, 0.51, 0.26, 0.36)], doors: DR(-0.75, 1.3, 1.07, 11.3, 24.7, 38.7, 50.7, 59.6), engines: [{ x: 11.7, s0: 24.2, len: 5.6, z: -3.1, D: 2.75 }, { x: 20.8, s0: 32.6, len: 5.6, z: -2.0, D: 2.75 }], tail: { s: 59.6, cr: 9.2, ct: 2.6, span: 22.17, sweep: 42 }, fin: { s: 55.2, cr: 12, ct: 4.0, top: 13.6, sweep: 49 }, gear: { z: -5.7, nose: [7.6, 0.62, 2], main: [[31.7, 5.5, 0.62, 2, 2], [34.9, 1.9, 0.62, 2, 2]] } });
sideFit(B744, { x0: 235, y0: 335.6, k: 13.72, ref: "747-400 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + B744.ref,
  top: [[235, 335.5], [241, 325], [247, 320], [259, 313], [271, 307], [289, 297.5], [300, 290], [310, 283], [320, 279], [340, 276.3], [380, 275], [500, 275], [530, 277], [560, 280], [600, 285], [640, 290], [670, 291.3], [980, 291.5], [1060, 289.5], [1168, 289.5], [1180, 300]],
  bot: [[235, 335.5], [241, 345], [253, 353], [271, 361], [295, 368], [330, 374], [375, 379], [435, 383], [480, 384], [840, 382], [880, 378], [935, 367], [1000, 354], [1060, 341], [1120, 329], [1160, 320], [1180, 312]],
  panes: [[[null, 298], [297, 298], [305, 290.6], [null, 290.6]], [[299.2, 298], [309, 298], [313, 290.6], [306.9, 290.6]], [[311, 298], [322, 298], [320, 290.6], [314.9, 290.6]]],
  le: [[1005, 300], [1005, 280], [1140, 160], [1150, 154]], te: [[1150, 292], [1204, 154]], dorsal: [[978, 291.5], [1010, 276]], stab: [1037, 1135, 1165, 1202, 312, 292],
  eng: [[547, 640, 381, 2.9], [673, 766, 371, 2.9]], win: [[365, 428, 10, 295.5, 4, 6], [457, 527, 11, 295.5, 4, 6], [253, 344, 14, 330.5, 4.4, 6.4], [380, 471, 14, 330.5, 4.4, 6.4], [506, 632, 19, 330.5, 4.4, 6.4], [677, 768, 14, 330.5, 4.4, 6.4], [806, 971, 25, 330.5, 4.4, 6.4]],
  doors: [[356, 372, 316, 347], [481, 498, 316, 347], [645, 661, 316, 347], [779, 796, 316, 347], [982, 999, 316, 347], [434, 450, 281, 308]], wheels: [344, [674, 719], 415] });
const B742 = jet({ id: "b742", name: "Boeing 747-200", L: 70.66, W: 6.5, H: 6.5, nose: "wide", span: 59.64, wx: 20.3, cr: 15.2, kink: { x: 11.8, c: 9.9 }, ct: 4.0, sweep: 41, dih: 7, fus: { top: HUMP(70.66, -7), waist: 0, win: { m: 1, z: [3.55, 4.35], posts: [[0, 0.75], [0.75, 1.7, 0.02, 0], [1.7, 2.5, 0.05, -0.05]] } }, windows: [W1(4.6, 58, 0.8, 0.51, 0.28, 0.4, [[10.6, 12], [24, 25.4], [38, 39.4], [50, 51.4]]), W1(7.8, 12.4, 2.95, 0.51, 0.26, 0.36)], doors: DR(-0.75, 1.3, 1.07, 11.3, 24.7, 38.7, 50.7, 59.6), engines: [{ x: 11.7, s0: 24.4, len: 5.5, z: -3.1, D: 2.6 }, { x: 20.8, s0: 32.8, len: 5.5, z: -2.0, D: 2.6 }], tail: { s: 59.6, cr: 9.2, ct: 2.6, span: 22.17, sweep: 42 }, fin: { s: 55.2, cr: 12, ct: 4.0, top: 13.6, sweep: 49 }, gear: { z: -5.7, nose: [7.6, 0.62, 2], main: [[31.7, 5.5, 0.62, 2, 2], [34.9, 1.9, 0.62, 2, 2]] }, ref: "the 747-400 with the classic's short upper deck and plain wing tips; Boeing figures: length 70.66 m, span 59.64 m" });
const B748 = jet({ id: "b748", name: "Boeing 747-8", L: 76.25, W: 6.5, H: 6.5, nose: "wide", span: 68.4, wx: 24.3, cr: 15.2, kink: { x: 11.8, c: 9.9 }, ct: 3.6, sweep: 40, dih: 7, tip: "raked", tipOut: 2.6, fus: { top: HUMP(76.25, 4), win: { m: 1, z: [3.55, 4.35], posts: [[0, 0.75], [0.75, 1.7, 0.02, 0], [1.7, 2.5, 0.05, -0.05]] } }, windows: [W1(8.2, 21, 2.95, 0.51, 0.26, 0.36)], doors: DR(-0.75, 1.3, 1.07, 11.3, 64.8), engines: [{ x: 11.7, s0: 27.2, len: 5.9, z: -3.0, D: 3.2 }, { x: 20.8, s0: 35.6, len: 5.9, z: -1.9, D: 3.2 }], tail: { s: 65.2, cr: 9.2, ct: 2.6, span: 22.17, sweep: 42 }, fin: { s: 60.8, cr: 12, ct: 4.0, top: 13.6, sweep: 49 }, gear: { z: -5.7, nose: [7.6, 0.62, 2], main: [[35.7, 5.5, 0.62, 2, 2], [38.9, 1.9, 0.62, 2, 2]] } });
// the classic and the -8 wear the traced -400's nose, cockpit windows and hump, the hump ending `d` metres further aft and the tail `dl`
for (const [o, d, dl] of [[B742, -7, 0], [B748, 4.1, 5.59]]) {
  const mv = (K, d) => K.map(([s, z]) => [+(s + (s > 40 ? dl : s > 15 ? d : 0)).toFixed(3), z]);
  o.fus = { ...o.fus, top: mv(B744.fus.top, d), bot: mv(B744.fus.bot, 0), end: B744.fus.end + dl, win: B744.fus.win };
}
const A333 = jet({ id: "a333", name: "Airbus A330-300", L: 63.66, W: 5.64, H: 5.64, nose: "airbus", span: 60.3, wx: 21.4, cr: 10.8, kink: { x: 9.4, c: 7.2 }, ct: 2.4, sweep: 32.5, dih: 5.6, tip: "blended", tipH: 1.75, tipOut: 1.1, windows: W1(9, 51.5, 0.75, 0.53, 0.26, 0.38, [[18.3, 19.7], [36.5, 38]]), doors: DR(-0.7, 1.25, 1.07, 6.6, 19, 37.3, 53.4), engines: [{ x: 9.37, s0: 19.6, len: 6.0, z: -2.9, D: 3.05 }], tail: { s: 54.2, cr: 6.6, ct: 2.1, span: 19.4, sweep: 33 }, fin: { s: 50.2, cr: 9.0, ct: 3.0, top: 11.7, sweep: 43 }, gear: { z: -5.1, nose: [6.7, 0.52, 2], main: [[32.0, 5.34, 0.7, 2, 2]] } });
const A332 = stretch(A333, "a332", "Airbus A330-200", 58.82, -2.66, -2.18, { fin: (o) => ({ ...o.fin, secs: o.fin.secs.map((q, i) => (i > 1 ? { ...q, z: q.z + 0.8, s: q.s + 0.5 } : q)) }) });
const A339 = stretch(A333, "a339", "Airbus A330-900", 63.66, 0, 0, { engines: neo(3.55, 0.7, 6.4), wing: (o) => { const w = structuredClone(o.wing); w.tip = TIPS.curl(w.secs.at(-1), 2.6, 2.9); return w; } });
const A359 = jet({ id: "a359", name: "Airbus A350-900", L: 66.8, W: 5.96, H: 6.09, nose: "airbus", span: 64.75, wx: 22.1, cr: 12.3, kink: { x: 10.6, c: 7.9 }, ct: 2.3, sweep: 35, dih: 6.2, tip: "curl", tipH: 2.6, tipOut: 2.3, col: undefined, windows: W1(9.2, 54, 0.85, 0.57, 0.28, 0.42, [[18.4, 20], [38, 39.6]]), doors: DR(-0.65, 1.35, 1.07, 6.9, 19.2, 38.8, 55.8), engines: [{ x: 10.5, s0: 20.2, len: 6.3, z: -3.1, D: 3.6 }], tail: { s: 57.2, cr: 7.0, ct: 1.9, span: 18.8, sweep: 37 }, fin: { s: 53.2, cr: 9.6, ct: 2.9, top: 12.0, sweep: 43 }, gear: { z: -5.1, nose: [5.7, 0.53, 2], main: [[34.4, 5.3, 0.7, 2, 2]] } });
const A35K = stretch(A359, "a35k", "Airbus A350-1000", 73.79, 3.81, 3.18, { engines: neo(3.85, 0.2, 6.6) });
const A388 = jet({ id: "a388", name: "Airbus A380-800", L: 72.72, W: 7.14, H: 8.41, nose: "airbus", span: 79.75, wx: 21.2, cr: 17.6, kink: { x: 14.6, c: 11.6 }, ct: 4.0, sweep: 36.5, dih: 6.5, zr: -2.6, tip: "blended", tipH: 1.2, tipOut: 0.5, fus: { win: { m: 1, panes: [[[null, 0.12], [3.1, 0.05], [3.75, 0.95], [null, 1.0]], [[3.25, 0.05], [4.35, 0.05], [4.45, 0.92], [3.9, 0.95]], [[4.5, 0.05], [5.2, 0.2], [5.25, 0.72], [4.6, 0.91]]] } }, windows: [W1(9.5, 58, -0.35, 0.56, 0.26, 0.36, [[17.5, 19]]), W1(12.5, 54, 2.35, 0.56, 0.24, 0.34)], doors: [...DR(-1.8, 0.2, 1.07, 8, 18.2, 30, 45, 56.5), ...DR(1.2, 2.9, 1.0, 21, 36, 52)], engines: [{ x: 14.9, s0: 24.3, len: 6.4, z: -4.0, D: 3.6 }, { x: 25.7, s0: 32.3, len: 6.4, z: -2.7, D: 3.6 }], tail: { s: 57.4, cr: 12.4, ct: 4.2, span: 30.37, sweep: 38 }, fin: { s: 53.6, cr: 14.4, ct: 5.4, top: 17.0, sweep: 44 }, gear: { z: -6.9, nose: [6.2, 0.62, 2], main: [[34.3, 6.2, 0.7, 2, 2], [36.8, 2.6, 0.7, 2, 3]] } });
const E75L = jet({ id: "e75l", name: "Embraer E175", L: 31.68, W: 3.01, H: 3.35, nose: "airbus", span: 28.65, wx: 11.0, cr: 5.0, kink: { x: 4.4, c: 3.45 }, ct: 1.25, sweep: 26.5, dih: 5, tip: "blended", tipH: 2.0, tipOut: 1.05, windows: W1(7.6, 24.0, 0.62, 0.8, 0.28, 0.41), doors: DR(-0.45, 1.4, 0.8, 5.4, 25.2), engines: [{ x: 4.05, s0: 9.7, len: 3.35, z: -1.72, D: 1.72 }], tail: { s: 26.6, cr: 3.2, ct: 1.25, span: 10.0, sweep: 31, dih: 7 }, fin: { s: 24.6, cr: 5.1, ct: 2.0, top: 6.9, sweep: 38 }, gear: { z: -2.9, nose: [3.6, 0.3, 2], main: [[15.1, 2.6, 0.48, 2]] } });
sideFit(E75L, { eng: [[565, 665, 394]], wing: [0, 1.2], x0: 262, y0: 343.9, k: 29.4, ref: "E175 side elevation by Norebbo, traced for fin, windows and doors; " + E75L.ref, le: [[1008, 308], [1008, 265], [1026, 257], [1128, 137], [1134, 132]], te: [[1135, 308], [1138, 298], [1177, 132]], dorsal: [[948, 290], [1011, 263.5]], win: [[492, 913, 18, 320, 8.4, 9.4]], doors: [[408, 438, 297, 355], [936, 961, 297, 355]] });
const E190 = stretch(E75L, "e190", "Embraer E190", 36.24, 2.55, 2.01, { engines: neo(1.85, 0.05, 3.6) });
const E195 = stretch(E190, "e195", "Embraer E195", 38.65, 1.35, 1.06);
const BCS3 = jet({ id: "bcs3", name: "Airbus A220-300", L: 38.71, W: 3.5, H: 3.7, nose: "boeing", span: 35.1, wx: 13.9, cr: 6.2, kink: { x: 5.7, c: 4.0 }, ct: 1.5, sweep: 28, dih: 5.5, tip: "curl", tipH: 1.7, tipOut: 1.6, windows: W1(6.4, 30, 0.55, 0.81, 0.28, 0.41), doors: DR(-0.75, 1.1, 0.81, 4.9, 31.3), engines: [{ x: 5.35, s0: 12.0, len: 3.7, z: -1.75, D: 2.3 }], tail: { s: 32.4, cr: 3.8, ct: 1.4, span: 12.2, sweep: 32 }, fin: { s: 30.0, cr: 6.0, ct: 2.4, top: 8.0, sweep: 40 }, gear: { z: -3.4, nose: [4.3, 0.35, 2], main: [[18.8, 3.36, 0.55, 2]] } });
sideFit(BCS3, { wing: [0, 0.8], x0: 223, y0: 329.5, k: 25.68, ref: "CS300, now the A220-300, side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + BCS3.ref,
  top: [[223, 351], [229, 340], [241, 330], [253, 320], [265, 314], [283, 303], [303, 294], [323, 288], [343, 284.3], [370, 282], [1000, 282], [1060, 283], [1120, 285], [1170, 289], [1207, 294.5]],
  bot: [[223, 351], [229, 360], [241, 366], [259, 370], [283, 374], [313, 376.5], [345, 377.5], [905, 377.5], [943, 374], [983, 368], [1043, 354], [1103, 340], [1163, 326], [1207, 314]],
  panes: [[[null, 322], [274, 320], [284, 309], [null, 309]], [[277, 319], [299, 323], [301, 309], [287, 308]]],
  le: [[1030, 290], [1030, 262], [1038, 254], [1140, 132], [1147, 127]], te: [[1149, 288], [1194, 125.5]], dorsal: [[972, 282], [1034, 259]], stab: [1067, 1140, 1188, 1217, 311, 288],
  eng: [[529, 634, 378, 2.4]], win: [[389.5, 597.5, 16, 312.5, 7.4, 11.4], [622, 646, 2, 312.5, 7.4, 11.4], [670.5, 963, 22, 312.5, 7.4, 11.4]], doors: [[344, 368, 293, 343], [981, 1005, 293, 343], [614, 630, 302, 329]], wheels: [309, [702.5], 423] });
const BCS1 = stretch(BCS3, "bcs1", "Airbus A220-100", 35.0, -1.9, -1.81);

const rear = (o) => jet({ nose: "jet", dih: 3, bareLE: true, glove: 0.7, ...o });
const CRJ9 = rear({ id: "crj9", name: "Bombardier CRJ900", L: 36.24, W: 2.69, H: 2.69, end: 33.4, tailcone: 9.6, span: 24.85, wx: 16.3, cr: 4.9, kink: { x: 3.9, c: 3.25 }, ct: 1.15, sweep: 29, tip: "blended", tipH: 1.15, tipOut: 0.55, windows: W1(5.3, 24.4, 0.42, 0.79, 0.26, 0.4), doors: DR(-0.85, 0.85, 0.75, 4.0), engines: [{ kind: "body", x: 2.18, s0: 25.6, len: 3.5, z: 0.62, D: 1.42 }], tail: { high: true, s: 32.3, cr: 2.6, ct: 1.25, span: 8.54, z: 4.35, sweep: 32, dih: 0 }, fin: { s: 29.4, cr: 4.0, ct: 2.9, top: 4.45, sweep: 42, z0: 0.6 }, gear: { z: -2.5, nose: [3.4, 0.23, 2], main: [[19.8, 2.05, 0.46, 2]] } });
sideFit(CRJ9, { wing: [-0.5, -0.2], x0: 351, y0: 351.2, k: 20.64, 
  top: [[351, 365.5], [355, 361.5], [359, 359], [364, 356], [372, 351.5], [380, 347], [385, 343], [392, 339.5], [400, 335], [408, 330.5], [416, 327], [424, 325], [434, 324], [946, 324], [1000, 327], [1041, 332]],
  bot: [[351, 365.5], [360, 370], [375, 374], [395, 376.7], [420, 378.3], [445, 379], [895, 379], [923, 374.5], [954, 366], [1000, 357], [1036, 349], [1041, 338]],
  panes: [[[null, 344], [396.5, 344], [404.5, 336], [null, 336]], [[399, 344], [421, 344], [421, 336], [407, 336]]], ref: "CRJ900 side elevation by Norebbo, traced for tail, windows and doors; " + CRJ9.ref, le: [[946, 345], [946, 322], [966, 317], [976, 311], [1002, 281], [1012, 268]], te: [[1020, 345], [1053, 282], [1060, 268]], win: [[480, 857, 24, 343, 5.4, 8]], doors: [[438, 457, 327, 366], [704.5, 714.5, 335, 356], [724, 734, 335, 356]] });
Object.assign(CRJ9, { htail: { slot: SLOT.TAIL, secs: [{ x: 0.05, s: 32.1, c: 2.55, z: 3.72, t: 0.1 }, { x: 4.12, s: 34.55, c: 1.3, z: 3.72, t: 0.09 }, { x: 4.27, s: 34.8, c: 0.95, z: 3.72, t: 0.06 }] }, bullet: { s0: 31.9, s1: 35.1, z: 3.86, r: 0.26 } });
const CRJ7 = stretch(CRJ9, "crj7", "Bombardier CRJ700", 32.33, -2.29, -1.62);
const CRJ2 = rear({ id: "crj2", name: "Bombardier CRJ200", L: 26.77, W: 2.69, H: 2.69, end: 24.2, tailcone: 8.8, span: 21.21, wx: 11.0, cr: 4.8, kink: { x: 3.3, c: 3.1 }, ct: 1.15, sweep: 27, tip: "blended", tipH: 1.05, tipOut: 0.5, windows: W1(5.2, 15.7, 0.42, 0.79, 0.26, 0.4), doors: DR(-0.85, 0.85, 0.75, 4.0), engines: [{ kind: "body", x: 2.12, s0: 16.5, len: 3.2, z: 0.55, D: 1.28 }], tail: { high: true, s: 23.1, cr: 2.35, ct: 1.2, span: 6.25, z: 3.95, sweep: 32, dih: 0 }, fin: { s: 20.3, cr: 3.7, ct: 2.65, top: 4.05, sweep: 42, z0: 0.6 }, gear: { z: -2.3, nose: [3.3, 0.23, 2], main: [[14.5, 1.6, 0.37, 2]] } });
sideFit(CRJ2, { x0: 215, y0: 320.5, k: 38.6, H: 2.67, ref: "CRJ-200 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + CRJ2.ref,
  top: [[215, 346], [221, 339], [227, 334], [239, 327], [251, 320], [269, 309], [275, 304.5], [295, 294], [315, 283], [335, 275], [355, 270.5], [375, 269], [870, 269], [935, 271], [975, 274], [1030, 279], [1080, 285], [1153, 296]],
  bot: [[215, 346], [221, 352], [233, 357], [251, 362], [275, 366], [315, 370], [355, 371.7], [395, 372.2], [850, 373], [895, 371], [935, 369], [995, 361], [1055, 349], [1115, 335], [1138, 324], [1153, 300]],
  panes: [[[null, 304.5], [301, 305], [316, 291.5], [null, 291.5]], [[304.5, 305.3], [345, 306.5], [345, 291.5], [319, 291.5]]],
  le: [[1005, 292], [1005, 268.5], [1032, 268], [1040, 263], [1118, 183], [1126, 176]], te: [[1147, 294], [1211, 189], [1219, 176]], dorsal: [[990, 270], [1010, 268.2]],
  stab: [1137, 1213, 1207, 1248, 184, 180], bullet: [1131, 1228, 180, 10.5], eng: [[869, 1012, 297, 1.38]], win: [[437, 799, 13, 309, 8.6, 13]], doors: [[376, 413, 273, 348, -1]], wheels: [299, [737], 410.5] });
const E145 = rear({ id: "e145", name: "Embraer ERJ145", L: 29.87, W: 2.28, H: 2.28, end: 27.0, tailcone: 8.0, span: 20.04, wx: 14.4, cr: 4.0, kink: { x: 3.1, c: 2.95 }, ct: 1.0, sweep: 24, windows: W1(5.6, 18.8, 0.36, 0.8, 0.26, 0.38), doors: DR(-0.75, 0.75, 0.7, 4.0), engines: [{ kind: "body", x: 1.95, s0: 19.8, len: 3.6, z: 0.5, D: 1.35 }], tail: { high: true, s: 26.4, cr: 2.3, ct: 1.2, span: 7.55, z: 4.45, sweep: 20, dih: 0 }, fin: { s: 23.6, cr: 3.8, ct: 2.6, top: 4.55, sweep: 38, z0: 0.6 }, gear: { z: -2.1, nose: [2.4, 0.22, 2], main: [[16.9, 2.05, 0.39, 2]] } });
sideFit(E145, { wing: [-0.9, -0.8], x0: 263, y0: 326, k: 31.34, H: 2.23, ref: "ERJ-145 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + E145.ref,
  top: [[263, 350], [269, 343], [281, 337], [299, 330], [323, 321], [335, 317], [343, 311.5], [363, 299], [378, 293.2], [395, 291.5], [412, 291], [960, 291.3], [1000, 293], [1060, 297], [1100, 302], [1141, 307.5]],
  bot: [[263, 350], [269, 355], [281, 357], [299, 358.5], [330, 360], [380, 361], [950, 361], [985, 358.5], [1023, 353], [1063, 341], [1103, 327], [1141, 315]],
  panes: [[[null, 317], [355, 317.5], [368.5, 303.5], [null, 303.5]], [[358, 318], [382, 320], [382, 303.5], [371.5, 303.5]]],
  le: [[1040, 312], [1040, 273], [1051, 270], [1060, 262], [1102, 209], [1108, 203]], te: [[1130, 312], [1166, 222], [1173, 203]], dorsal: [[955, 291.5], [1046, 271]],
  stab: [1108, 1174, 1160, 1198, 206, 204], bullet: [1105, 1176, 211, 7], eng: [[899, 1037, 310.5, 1.48]], win: [[446.5, 875, 18, 316, 9.4, 9.6]], doors: [[401, 426, 296, 361, -1]], wheels: [331, [780], 405.5] });
E145.fairing = { s0: 10.27, s1: 20.05, zTop: -0.45, zBot: -1.6, w: 2.5 };
const MD80 = rear({ id: "md80", name: "McDonnell Douglas MD-80", nose: "airbus", L: 45.06, W: 3.35, H: 3.6, end: 41.5, tailcone: 9.5, span: 32.87, wx: 20.7, cr: 6.7, kink: { x: 5.2, c: 4.6 }, ct: 1.35, sweep: 27, windows: W1(6.2, 33.5, 0.5, 0.48, 0.24, 0.34), doors: DR(-0.8, 1.05, 0.86, 4.7), engines: [{ kind: "body", x: 2.75, s0: 33.7, len: 6.1, z: 0.55, D: 1.6, tailR: 0.75 }], tail: { high: true, s: 40.6, cr: 3.7, ct: 1.4, span: 12.24, z: 6.15, sweep: 33, dih: 0 }, fin: { s: 35.9, cr: 5.9, ct: 4.5, top: 6.25, sweep: 43, z0: 0.6 }, gear: { z: -3.1, nose: [2.4, 0.33, 2], main: [[24.6, 2.54, 0.52, 2]] } });

// ── business jets ─────────────────────────────────────────────────────────
const biz = (o) => {
  const m = rear({ end: o.L * (o.endK ?? 0.89), tailcone: o.tailcone ?? o.L * 0.36, bareLE: true, stripe: [{ s0: o.H * 1.1, s1: o.L * 0.85, z0: -0.17 * o.H, z1: 0.1 * o.H, w: 0.05 * o.H, taper: true }], ...o });
  return m;
};
const WO = (s0, s1, n, z, w, h) => ({ s0, s1, n, z, w, h });
const GLF6 = biz({ id: "glf6", name: "Gulfstream G650", L: 30.41, W: 2.72, H: 2.72, span: 30.36, wx: 11.6, cr: 6.4, ct: 1.5, sweep: 36, tip: "blended", tipH: 1.5, tipOut: 0.95, windows: WO(7.4, 16.6, 8, 0.24, 0.71, 0.52), doors: [{ s: 5.4, w: 0.95, z0: -1, z1: 1, side: -1 }], engines: [{ kind: "body", x: 2.4, s0: 18.6, len: 5.2, z: 0.9, D: 1.8 }], tail: { high: true, s: 25.6, cr: 3.1, ct: 1.3, span: 11.4, z: 4.5, sweep: 33, dih: 0 }, fin: { s: 21.9, cr: 4.9, ct: 3.1, top: 4.6, sweep: 37, z0: 0.5 }, gear: { z: -2.75, nose: [2.7, 0.27, 2], main: [[16.6, 2.2, 0.46, 2]] } });
sideFit(GLF6, { wing: [-1.7, 0.7], x0: 382, y0: 356.5, k: 23.3, H: 2.5, ref: "G650ER side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + GLF6.ref,
  top: [[382, 370], [388, 364.5], [400, 358], [412, 353], [424, 348], [430, 344], [442, 336.5], [455, 331.5], [470, 328.7], [490, 327.5], [820, 327.5], [900, 331], [960, 340], [995, 346.5]],
  bot: [[382, 370], [388, 375.5], [406, 379], [424, 381.5], [450, 384.5], [520, 385.5], [545, 387], [602, 393], [642, 398], [690, 399.5], [760, 397.5], [800, 392.5], [862, 382.5], [930, 370], [995, 354.5]],
  panes: [[[null, 349], [440, 349], [447.5, 338.5], [null, 338.5]], [[443, 349], [461, 349], [468, 338.5], [451, 338.5]]],
  le: [[912, 352], [912, 318], [922, 310], [948, 275], [953, 258], [958, 251]], te: [[991, 352], [1023, 272], [1031, 251]], dorsal: [[880, 328], [914, 317]], stab: [959, 1031, 1062, 1090.5, 264.5, 260], bullet: [954, 1053, 256.5, 5],
  eng: [[810, 942, 340, 1.76]], win: [[533, 747, 8, 351, 17, 11, { wo: 1 }]], doors: [[486, 505, 334, 378, -1]], wheels: [437, [754], 422.5] });
const GLF5 = biz({ id: "glf5", name: "Gulfstream V / G550", L: 29.39, W: 2.39, H: 2.39, span: 28.5, wx: 11.5, cr: 5.4, ct: 1.55, sweep: 30, tip: "blended", tipH: 1.55, tipOut: 0.75, windows: WO(7.0, 15.6, 7, 0.24, 0.66, 0.48), doors: [{ s: 4.9, w: 0.9, z0: -0.85, z1: 0.9, side: -1 }], engines: [{ kind: "body", x: 2.2, s0: 18.3, len: 5.0, z: 0.78, D: 1.65 }], tail: { high: true, s: 24.9, cr: 2.9, ct: 1.15, span: 10.7, z: 4.25, sweep: 31, dih: 0 }, fin: { s: 21.4, cr: 4.6, ct: 2.9, top: 4.35, sweep: 36, z0: 0.5 }, gear: { z: -2.4, nose: [2.6, 0.27, 2], main: [[16.2, 2.18, 0.45, 2]] } });
sideFit(GLF5, { wing: [-0.4, 0.9], x0: 283, y0: 328.9, k: 30.8, H: 2.31,
  top: [[283, 345], [291, 338], [299, 334], [307, 330], [315, 326], [331, 320], [339, 316.5], [347, 310.5], [355, 305], [363, 300], [371, 296.3], [379, 294], [395, 292.3], [420, 291.7], [900, 292.5], [960, 297], [1020, 302], [1085, 309]],
  bot: [[283, 345], [291, 351], [299, 354.5], [315, 358.5], [331, 361], [347, 362.3], [380, 363], [830, 363], [880, 362.5], [903, 361], [928, 357], [953, 353], [1003, 343], [1053, 330], [1085, 316]],
  panes: [[[null, 316.6], [354, 316.3], [368, 304.4], [null, 304.4]], [[358.5, 317.4], [379.4, 317.4], [379.4, 304.4], [373, 304.4]]],
  ref: "G550 side elevation by Norebbo, traced for tail, windows and door; " + GLF5.ref, le: [[957, 306], [957, 277], [979, 264], [1018, 217], [1026, 196]], te: [[1080, 306], [1120, 210], [1126, 196]], win: [[478, 706, 7, 324, 20.3, 15.4, { wo: 1 }]], doors: [[419, 446, 303, 353, -1]] });
Object.assign(GLF5, { htail: { slot: SLOT.TAIL, secs: [{ x: 0.05, s: 24.3, c: 3.1, z: 4.1, t: 0.1 }, { x: 5.15, s: 27.6, c: 1.3, z: 4.1, t: 0.09 }, { x: 5.35, s: 27.9, c: 0.95, z: 4.1, t: 0.06 }] }, bullet: { s0: 24.05, s1: 28.5, z: 4.25, r: 0.2 } }); GLF5.engines = GLF5.engines.map((e) => ({ ...e, s0: 17.8, s1: 22.85, z: 0.63, pylon: { ...e.pylon, s: e.pylon.s - 0.5 } }));
const GLF4 = biz({ id: "glf4", name: "Gulfstream IV / G450", L: 26.92, W: 2.39, H: 2.39, span: 23.72, wx: 10.7, cr: 5.3, ct: 1.6, sweep: 30, tip: "blended", tipH: 1.5, tipOut: 0.7, windows: WO(7.0, 13.3, 6, 0.24, 0.66, 0.48), doors: [{ s: 4.9, w: 0.9, z0: -0.85, z1: 0.9, side: -1 }], engines: [{ kind: "body", x: 2.1, s0: 16.4, len: 4.9, z: 0.75, D: 1.55 }], tail: { high: true, s: 22.7, cr: 2.8, ct: 1.15, span: 9.75, z: 4.1, sweep: 30, dih: 0 }, fin: { s: 19.4, cr: 4.4, ct: 2.8, top: 4.2, sweep: 36, z0: 0.5 }, gear: { z: -2.35, nose: [2.6, 0.27, 2], main: [[14.7, 2.08, 0.43, 2]] } });
{ // same nose, tail and engines as the G550, on a shorter cabin
  const c = stretch(GLF5, "glf4", "", 26.92, -0.9, -1.57); for (const k of ["fus", "fin", "dorsal", "htail", "bullet", "doors"]) GLF4[k] = c[k];
  GLF4.engines = c.engines.map((e) => ({ ...e, D: 1.55 })); GLF4.windows = { ...[].concat(c.windows)[0], pitch: undefined, s0: 6.33, s1: 12.5, n: 6 }; GLF4.ref = "G550 outline on the published shorter fuselage; " + GLF4.ref;
}
const GA5C = stretch({ ...GA6C, doors: GA6C.doors }, "ga5c", "Gulfstream G500", 27.78, -1.0, -0.51, { stripe: (o) => o.stripe.map((q) => ({ ...q, s1: q.s1 - 1.51 })), windows: (o) => o.windows.map((q) => ({ ...q, pitch: 1.0 })) });
const FA8X = { ...FA7X, id: "fa8x", name: "Dassault Falcon 8X", L: 24.46, ref: "Falcon 7X geometry with the published 1.1 m fuselage stretch; length 24.46 m", fus: { ...FA7X.fus, end: 22.89, ...Object.fromEntries(["top", "bot", "wid"].map((k) => [k, FA7X.fus[k].map(([s, v]) => [s < 6 ? s : s + 1.27, v])])) } };
for (const k of ["fairing"]) FA8X[k] = { ...FA7X[k], s0: FA7X[k].s0 + 0.7, s1: FA7X[k].s1 + 0.7 };
FA8X.windows = { ...FA7X.windows, s1: 13.98, n: 16 };
FA8X.wing = { ...FA7X.wing, secs: FA7X.wing.secs.map((q) => ({ ...q, s: q.s + 0.7 })), tip: FA7X.wing.tip.map((q) => ({ ...q, s: q.s + 0.7 })) };
FA8X.htail = { ...FA7X.htail, secs: FA7X.htail.secs.map((q) => ({ ...q, s: q.s + 1.27 })) }; FA8X.fin = { ...FA7X.fin, secs: FA7X.fin.secs.map((q) => ({ ...q, s: q.s + 1.27 })) };
FA8X.engines = FA7X.engines.map((e) => ({ ...e, s0: e.s0 + 1.27, s1: e.s1 + 1.27, pylon: { ...e.pylon, s: e.pylon.s + 1.27 } }));
FA8X.extra = [(a) => FA7X.extra[0]({ ...a, Y: (s) => a.Y(s + 1.27) })]; FA8X.gear = { ...FA7X.gear, main: [[13.7, 2.16, 0.42, 2]] };
const F2TH = biz({ id: "f2th", name: "Dassault Falcon 2000", L: 20.23, W: 2.5, H: 2.5, span: 21.38, wx: 7.7, cr: 4.4, kink: { x: 4.1, c: 2.55 }, ct: 1.15, sweep: 31, tip: "blended", tipH: 1.2, tipOut: 0.55, tailcone: 7.4, windows: WO(6.0, 10.8, 9, 0.27, 0.31, 0.43), doors: [{ s: 4.2, w: 0.85, z0: -0.95, z1: 0.92, side: -1 }], engines: [{ kind: "body", x: 1.95, s0: 12.3, len: 3.4, z: 0.5, D: 1.3 }], tail: { s: 16.4, cr: 2.8, ct: 1.0, span: 7.8, z: 1.7, sweep: 33, dih: -8 }, fin: { s: 14.9, cr: 4.0, ct: 1.5, top: 4.8, sweep: 46, z0: 0.5 }, gear: { z: -2.4, nose: [3.1, 0.25, 2], main: [[10.9, 2.2, 0.4, 2]] } });
sideFit(F2TH, { wing: [0, -0.8], x0: 15, y0: 390, k: 68.7, H: 2.47, ref: "Dassault Aviation 3-view drawing of the Falcon 2000EX, traced; " + F2TH.ref,
  top: [[15, 434], [25, 420], [45, 408], [75, 396], [110, 384], [142, 373], [160, 358], [180, 342], [200, 329], [225, 318], [260, 311], [380, 306], [920, 307], [1010, 311], [1100, 318], [1200, 326], [1310, 333], [1364, 350]],
  bot: [[15, 434], [25, 446], [60, 457], [110, 466], [180, 471], [280, 475], [430, 479], [560, 490], [650, 493], [750, 487], [880, 476], [1000, 458], [1100, 437], [1200, 411], [1300, 378], [1345, 362], [1364, 352]],
  panes: [[[null, 371], [174, 371], [193, 343], [null, 343]], [[178, 371], [198, 371], [214, 343], [197, 343]], [[202, 371], [244, 371], [240, 351], [219, 343]]],
  le: [[1000, 350], [1000, 315], [1025, 302], [1060, 288], [1090, 270], [1255, 90], [1275, 74]], te: [[1312, 350], [1296, 300], [1298, 275], [1310, 235], [1352, 85], [1357, 74]], stab: [1134, 1296, 1328, 1404, 262, 276],
  eng: [[912, 1155, 355, 1.31]], win: [[420, 705, 9, 375, 21, 29, { wo: 1 }]], doors: [[276, 341, 336, 463, -1]], wheels: [241, [751], 553] });
const F900 = biz({ id: "f900", name: "Dassault Falcon 900", L: 20.21, W: 2.5, H: 2.5, span: 21.37, wx: 7.6, cr: 4.5, kink: { x: 4.1, c: 2.6 }, ct: 1.15, sweep: 31, tip: "blended", tipH: 1.2, tipOut: 0.55, tailcone: 6.8, endK: 0.95, windows: WO(5.6, 11.6, 12, 0.27, 0.31, 0.43), doors: [{ s: 4.0, w: 0.85, z0: -0.95, z1: 0.92, side: -1 }], engines: [{ kind: "body", x: 1.85, s0: 12.6, len: 2.9, z: 0.5, D: 1.15 }], extra: [(a) => FA7X.extra[0]({ ...a, Y: (s) => a.Y(12.1 + (s - 14.5) * 0.92) })], tail: { s: 16.2, cr: 2.7, ct: 1.0, span: 7.74, z: 2.2, sweep: 33, dih: -8 }, fin: { s: 15.2, cr: 3.7, ct: 1.4, top: 4.95, sweep: 46, z0: 0.9 }, gear: { z: -2.4, nose: [3.0, 0.25, 2], main: [[10.8, 2.2, 0.4, 2]] } });
sideFit(F900, { wing: [0.5, -0.2], x0: 15, y0: 412, k: 67.9, H: 2.58, ref: "Dassault Aviation 3-view drawing of the Falcon 900EX, traced; " + F900.ref,
  top: [[15, 456], [25, 442], [45, 430], [75, 417], [110, 403], [140, 394], [160, 378], [180, 362], [205, 348], [235, 336], [270, 328], [310, 325], [860, 326], [930, 333], [1000, 338], [1180, 332], [1310, 346], [1352, 358]],
  bot: [[15, 456], [25, 470], [60, 482], [110, 491], [180, 497], [280, 501], [450, 506], [560, 515], [650, 519], [750, 515], [880, 504], [990, 486], [1100, 462], [1200, 437], [1310, 408], [1352, 400]],
  panes: [[[null, 392], [172, 392], [191, 361], [null, 361]], [[176, 392], [197, 392], [214, 361], [195, 361]], [[201, 392], [244, 392], [239, 362], [218, 362]]],
  le: [[1060, 340], [1060, 262], [1088, 250], [1262, 68], [1268, 64]], te: [[1262, 340], [1282, 275], [1340, 80], [1345, 64]], stab: [1134, 1290, 1318, 1389, 257, 273],
  eng: [[902, 1118, 380, 1.12]], win: [[414, 806, 12, 397, 21, 30, { wo: 1 }]], doors: [[276, 338, 361, 486, -1]], wheels: [242, [780], 578],
  extra: [(a) => FA7X.extra[0]({ ...a, Y: (s) => a.Y(12.7 + (s - 14.13) * 0.934) })] });
const GL50 = biz({ id: "gl5t", name: "Bombardier Global 5000", L: 29.5, W: 2.69, H: 2.69, span: 28.65, wx: 11.6, cr: 6.3, kink: { x: 4.2, c: 4.0 }, ct: 1.3, sweep: 37, tip: "blended", tipH: 1.45, tipOut: 0.7, windows: WO(7.0, 17.4, 13, 0.3, 0.28, 0.42), doors: [{ s: 5.0, w: 0.9, z0: -0.95, z1: 0.95, side: -1 }], engines: [{ kind: "body", x: 2.4, s0: 18.6, len: 4.6, z: 0.75, D: 1.65 }], tail: { high: true, s: 26.0, cr: 2.9, ct: 1.25, span: 9.8, z: 4.4, sweep: 35, dih: -2 }, fin: { s: 22.3, cr: 4.7, ct: 3.0, top: 4.5, sweep: 40, z0: 0.5 }, gear: { z: -2.7, nose: [2.6, 0.27, 2], main: [[16.4, 2.05, 0.48, 2]] } });
sideFit(GL50, { wing: [-1.7, -1.5], x0: 254, y0: 339, k: 32.35, H: 2.6, ref: "Global 5000 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + GL50.ref,
  top: [[254, 360], [260, 353], [272, 345], [284, 336], [296, 331], [308, 324], [320, 317.5], [334, 308], [345, 302.5], [358, 298.5], [375, 297], [900, 299], [960, 307], [1000, 313], [1045, 319.5], [1070, 323], [1080, 329]],
  bot: [[254, 360], [260, 365], [272, 370], [284, 373], [302, 376], [330, 379], [365, 381], [860, 381], [880, 377], [920, 369], [960, 361], [1014, 351], [1060, 340], [1080, 331]],
  panes: [[[null, 326], [323, 327], [337, 315.5], [null, 315.5]], [[327, 327], [362, 327], [359, 315.5], [341, 315.5]]],
  le: [[935, 324], [935, 277], [948, 266], [1023, 196], [1030, 190]], te: [[1042, 324], [1117, 210], [1131, 190]], dorsal: [[878, 294], [940, 273]], stab: [1028, 1116, 1168, 1208, 206, 199], bullet: [1026, 1140, 196, 12],
  eng: [[821, 990, 325.5, 1.72]], win: [[463.5, 729, 11, 330, 10, 14, { wo: 1 }]], doors: [[387, 416, 306, 372, -1]], wheels: [338, [729], 432] });
GL50.fairing = { s0: 7.7, s1: 19.6, zTop: -0.4, zBot: -1.93, w: 2.95 };
const GLEX = stretch(GL50, "glex", "Bombardier Global 6000", 30.3, 0.81, 0, { windows: (o) => [].concat(o.windows).map((w) => ({ ...w, n: 12 })), ref: "Global 5000 outline with the 6000's extra 0.81 m ahead of the wing; length 30.3 m, span 28.65 m" });
const GL7T = biz({ id: "gl7t", name: "Bombardier Global 7500", L: 33.88, W: 2.69, H: 2.69, span: 31.7, wx: 13.2, cr: 6.4, kink: { x: 4.6, c: 4.1 }, ct: 1.3, sweep: 37, tip: "blended", tipH: 1.6, tipOut: 0.9, windows: WO(7.0, 20.4, 14, 0.28, 0.38, 0.52), doors: [{ s: 5.0, w: 0.9, z0: -0.95, z1: 0.95, side: -1 }], engines: [{ kind: "body", x: 2.45, s0: 21.8, len: 4.9, z: 0.75, D: 1.75 }], tail: { high: true, s: 29.5, cr: 3.0, ct: 1.25, span: 10.0, z: 4.6, sweep: 35, dih: -2 }, fin: { s: 25.6, cr: 4.9, ct: 3.1, top: 4.7, sweep: 40, z0: 0.5 }, gear: { z: -2.7, nose: [2.7, 0.27, 2], main: [[18.4, 2.1, 0.48, 2]] } });
{ // the same nose and tail as the Global 6000, on a longer cabin
  const c = stretch(GLEX, "gl7t", "", 33.88, 1.6, 1.98); for (const k of ["fus", "fin", "dorsal", "htail", "bullet", "doors", "fairing"]) GL7T[k] = c[k];
  GL7T.engines = c.engines.map((e) => ({ ...e, D: 1.85 })); GL7T.windows = { ...GL7T.windows, s0: 6.5, z: 0.28 }; GL7T.ref = "Global 6000 outline on the published longer fuselage; " + GL7T.ref;
}
const CL35 = biz({ id: "cl35", name: "Bombardier Challenger 350", L: 20.92, W: 2.34, H: 2.34, span: 21.0, wx: 8.4, cr: 4.2, ct: 1.15, sweep: 28, tip: "blended", tipH: 1.4, tipOut: 0.65, windows: WO(5.43, 9.65, 6, 0.5, 0.3, 0.42), doors: [{ s: 4.06, w: 0.76, z0: -0.8, z1: 1.03, side: -1 }], engines: [{ kind: "body", x: 1.95, s0: 12.6, len: 3.3, z: 0.6, D: 1.25 }], tail: { high: true, s: 17.6, cr: 2.0, ct: 0.95, span: 7.0, z: 3.7, sweep: 28, dih: 0 }, fin: { s: 15.0, cr: 3.5, ct: 2.2, top: 3.8, sweep: 40, z0: 0.5 }, gear: { z: -2.1, nose: [2.6, 0.22, 2], main: [[11.4, 1.6, 0.33, 2]] } });
sideFit(CL35, { wing: [-0.5, -0.5], x0: 187, y0: 443, k: 50.96, H: 2.35, ref: "Challenger 350 side elevation, traced; " + CL35.ref,
  top: [[187, 488], [192, 480], [205, 470], [225, 459], [243, 448], [262, 430], [280, 417], [300, 404], [315, 396.5], [335, 388], [355, 384], [400, 383], [760, 383], [850, 386], [930, 392], [1020, 402], [1117, 412], [1135, 418]],
  bot: [[187, 488], [193, 494], [210, 500], [240, 504], [310, 503], [485, 505], [540, 516], [590, 524], [680, 527], [790, 527], [830, 516], [880, 500], [940, 488], [1030, 467], [1100, 452], [1130, 444], [1135, 438]],
  panes: [[[null, 428], [300, 425], [319, 403.5], [null, 403.5]], [[306, 423], [351, 422], [351, 405], [323, 403.5]]],
  le: [[960, 418], [960, 373], [985, 368], [1060, 304], [1075, 280], [1090, 268], [1105, 262]], te: [[1112, 418], [1192, 306], [1225, 262]], dorsal: [[912, 390], [965, 373]], stab: [1087, 1195, 1206, 1252, 285, 299], bullet: [1083, 1241, 281, 12],
  eng: [[817, 1003, 425, 1.34]], win: [[471.5, 682.5, 6, 432, 18, 26, { wo: 1 }]], doors: [[382, 420, 397, 493, -1]], wheels: [290, [683], 556] });
const CL60 = biz({ id: "cl60", name: "Bombardier Challenger 600", L: 20.85, W: 2.69, H: 2.69, span: 19.61, wx: 8.0, cr: 4.7, kink: { x: 3.0, c: 3.2 }, ct: 1.2, sweep: 27, tip: "blended", tipH: 1.05, tipOut: 0.5, windows: WO(5.8, 10.4, 6, 0.36, 0.34, 0.44), doors: [{ s: 4.4, w: 0.9, z0: -0.9, z1: 0.9, side: -1 }], engines: [{ kind: "body", x: 2.15, s0: 11.6, len: 3.4, z: 0.55, D: 1.32 }], tail: { high: true, s: 17.3, cr: 2.35, ct: 1.2, span: 6.2, z: 3.95, sweep: 31, dih: 0 }, fin: { s: 14.6, cr: 3.7, ct: 2.6, top: 4.05, sweep: 41, z0: 0.6 }, gear: { z: -2.3, nose: [2.8, 0.23, 2], main: [[10.8, 1.6, 0.35, 2]] } });
{ // the CRJ200 is a Challenger with 3.25 m let in ahead of the wing and 2.67 m behind it, so its outline shrinks back
  const c = stretch(CRJ2, "cl60", "", 20.85, -3.25, -2.67); for (const k of ["fus", "fin", "dorsal", "htail", "bullet", "doors"]) CL60[k] = c[k];
  CL60.engines = c.engines; CL60.windows = { ...CL60.windows, z: 0.3 }; CL60.gear.nose[0] = c.gear.nose[0]; CL60.ref = "CRJ200 outline with the published 3.25 m and 2.67 m plugs taken out; " + CL60.ref;
}
const C68A = biz({ id: "c68a", name: "Cessna Citation Latitude", L: 18.97, W: 2.2, H: 2.3, span: 22.05, wx: 7.9, cr: 3.7, ct: 1.15, sweep: 16, tip: "none", windows: WO(6.04, 8.33, 5, 0.27, 0.29, 0.43), doors: [{ s: 4.98, w: 0.8, z0: -0.9, z1: 0.9, side: -1 }], engines: [{ kind: "body", x: 1.75, s0: 11.0, len: 3.2, z: 0.55, D: 1.15 }], tail: { high: true, s: 15.9, cr: 1.9, ct: 0.9, span: 7.1, z: 3.75, sweep: 20, dih: 0 }, fin: { s: 13.2, cr: 3.4, ct: 2.0, top: 3.85, sweep: 40, z0: 0.5 }, gear: { z: -1.95, nose: [2.2, 0.2, 2], main: [[10.0, 1.75, 0.32, 2]] } });
const C56X = biz({ id: "c56x", name: "Cessna Citation Excel", L: 16.0, W: 1.85, H: 1.85, span: 17.17, wx: 6.7, cr: 3.3, ct: 1.0, sweep: 6, tip: "none", windows: WO(4.6, 8.0, 6, 0.24, 0.3, 0.38), doors: [{ s: 3.9, w: 0.62, z0: -0.7, z1: 0.65, side: -1 }], engines: [{ kind: "body", x: 1.45, s0: 9.0, len: 2.5, z: 0.45, D: 0.95 }], tail: { s: 13.3, cr: 1.8, ct: 0.8, span: 6.5, z: 1.5, sweep: 12, dih: 8 }, fin: { s: 11.6, cr: 3.1, ct: 1.3, top: 3.6, sweep: 44, z0: 0.5 }, gear: { z: -1.6, nose: [1.9, 0.2, 1], main: [[8.3, 2.3, 0.28, 1]] } });
sideFit(C56X, { x0: 2, y0: 484, k: 89.6, H: 2, ref: "Citation XLS+ side elevation, traced; " + C56X.ref,
  top: [[2, 545], [8, 534], [20, 524], [40, 515], [80, 502], [140, 482], [162, 473], [185, 454], [210, 438], [235, 426], [265, 414], [295, 407], [330, 404], [600, 396], [980, 383], [1040, 393], [1200, 401], [1345, 407], [1382, 415]],
  bot: [[2, 545], [8, 556], [25, 565], [55, 570], [262, 573], [450, 581], [620, 586], [780, 590], [900, 583], [1000, 561], [1100, 531], [1200, 498], [1300, 460], [1350, 438], [1382, 422]],
  panes: [[[null, 470], [218, 470], [249, 430], [null, 429]], [[232, 475], [266, 475], [286, 432], [262, 432]], [[277, 475], [302, 475], [302, 434], [294, 435]]],
  le: [[1180, 420], [1180, 347], [1207, 337], [1340, 158], [1350, 153]], te: [[1375, 420], [1436, 162], [1438, 153]], dorsal: [[980, 385], [1195, 344]], stab: [1208, 1352, 1258, 1335, 368, 316],
  eng: [[804, 1090, 430, 1.1]], win: [[481, 766, 5, 444, 28, 35, { wo: 1 }]], doors: [[382, 446, 420, 558, -1]], wheels: [151, [748], 660] });
const C25B = biz({ id: "c25b", name: "Cessna Citation CJ3", L: 15.59, W: 1.6, H: 1.6, span: 16.26, wx: 6.5, cr: 2.5, ct: 0.85, sweep: 4, tip: "none", windows: WO(4.4, 7.9, 6, 0.2, 0.28, 0.34), doors: [{ s: 3.8, w: 0.6, z0: -0.6, z1: 0.6, side: -1 }], engines: [{ kind: "body", x: 1.25, s0: 8.7, len: 2.1, z: 0.42, D: 0.75 }], tail: { high: true, s: 13.5, cr: 1.3, ct: 0.75, span: 6.3, z: 2.8, sweep: 8, dih: 0 }, fin: { s: 11.4, cr: 2.6, ct: 1.5, top: 2.88, sweep: 45, z0: 0.5 }, gear: { z: -1.4, nose: [1.8, 0.18, 1], main: [[7.8, 2.05, 0.28, 1]] } });
sideFit(C25B, { x0: 715, y0: 190.5, k: 38.7, H: 1.63, ref: "Citation CJ3 dimensioned drawing, side and top views, traced; " + C25B.ref,
  top: [[715, 207], [718, 201], [725, 197], [745, 191], [783, 180], [795, 171], [808, 163], [820, 160], [840, 159], [1060, 160], [1140, 163], [1200, 167], [1249, 172]],
  bot: [[715, 207], [718, 212], [725, 217], [740, 220.5], [760, 221.5], [905, 222], [950, 226], [1000, 231], [1040, 232.5], [1080, 231], [1120, 223], [1160, 211], [1200, 197], [1249, 179]],
  panes: [[[null, 185], [796, 185.5], [812, 164.5], [null, 164.5]], [[800, 183.5], [828, 181.5], [829, 165.5], [816, 165]]],
  le: [[1135, 178], [1142, 163], [1245, 84], [1255, 82]], te: [[1247, 178], [1254, 167], [1308, 82]], stab: [1243, 1301, 1282, 1317, 89, 90.5], bullet: [1241, 1312, 87, 4],
  eng: [[1052, 1146, 171.5, 0.86]], win: [[859.5, 985.5, 7, 176, 11, 14, { wo: 1 }]], doors: [[848, 871, 166, 214, -1]], wheels: [767, [1013], 252] });
const C750 = biz({ id: "c750", name: "Cessna Citation X", L: 22.05, W: 1.97, H: 1.97, span: 19.38, wx: 8.6, cr: 5.2, kink: { x: 3.1, c: 3.3 }, ct: 1.2, sweep: 41, tip: "none", windows: WO(5.7, 11.0, 7, 0.24, 0.28, 0.38), doors: [{ s: 4.5, w: 0.7, z0: -0.75, z1: 0.7, side: -1 }], engines: [{ kind: "body", x: 1.75, s0: 13.2, len: 3.6, z: 0.5, D: 1.3 }], tail: { high: true, s: 18.8, cr: 2.2, ct: 0.95, span: 7.95, z: 3.6, sweep: 42, dih: -2 }, fin: { s: 15.5, cr: 3.9, ct: 2.3, top: 3.7, sweep: 46, z0: 0.5 }, gear: { z: -1.95, nose: [2.6, 0.2, 2], main: [[11.9, 1.6, 0.33, 2]] } });
sideFit(C750, { wing: [-1.8, -1.9], x0: 257, y0: 337, k: 43.5, ref: "Citation X side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + C750.ref,
  top: [[257, 364], [263, 356], [275, 349], [293, 342], [317, 334], [337, 326.5], [350, 318], [357, 314], [370, 305.5], [385, 300.5], [405, 297.5], [435, 296], [500, 294.5], [700, 292], [760, 291], [850, 292], [940, 298], [1030, 307]],
  bot: [[257, 364], [263, 370], [275, 373], [299, 376], [340, 377.5], [397, 379], [437, 384], [477, 391], [537, 395], [597, 398], [680, 399], [737, 394], [797, 384], [857, 371], [917, 357], [977, 339], [1030, 319]],
  panes: [[[null, 327], [363, 328], [374, 312], [null, 312]], [[366, 328], [382, 329], [388, 311], [378, 311]], [[386, 328.5], [398, 328], [397, 313], [391, 312]]],
  le: [[905, 314], [905, 270], [930, 254], [1008, 196], [1028, 182]], te: [[1018, 314], [1106, 217], [1136, 182]], dorsal: [[870, 292], [910, 267.5]], stab: [1028, 1118, 1172, 1213, 204, 178], bullet: [1022, 1178, 191, 13.5],
  eng: [[732, 938, 303, 1.45]], win: [[485.5, 650.5, 6, 318, 11.5, 15.5, { wo: 1 }]], doors: [[438, 467, 305, 367, -1]], wheels: [341, [719], 422.5] });
C750.fairing = { ...C750.fairing, s1: 13.4 };
const E55P = biz({ id: "e55p", name: "Embraer Phenom 300", L: 15.64, W: 1.74, H: 1.74, span: 15.91, wx: 6.6, cr: 2.7, ct: 0.85, sweep: 26, tip: "blended", tipH: 0.95, tipOut: 0.45, windows: WO(4.6, 7.9, 5, 0.2, 0.42, 0.42), doors: [{ s: 3.7, w: 0.64, z0: -0.65, z1: 0.65, side: -1 }], engines: [{ kind: "body", x: 1.4, s0: 9.2, len: 2.3, z: 0.45, D: 0.9 }], tail: { high: true, s: 13.1, cr: 1.5, ct: 0.75, span: 5.3, z: 3.0, sweep: 25, dih: 0 }, fin: { s: 11.0, cr: 2.8, ct: 1.6, top: 3.08, sweep: 44, z0: 0.5 }, gear: { z: -1.55, nose: [2.0, 0.19, 1], main: [[8.2, 1.7, 0.27, 2]] } });
sideFit(E55P, { wing: [-0.4, -0.3], x0: 74, y0: 402, k: 79.8, ref: "Phenom 300E side elevation, traced; " + E55P.ref,
  top: [[74, 458], [80, 447], [95, 437], [130, 421], [180, 402], [222, 385], [250, 368], [275, 354], [300, 343], [330, 337], [365, 335.5], [450, 333], [640, 330], [800, 328], [900, 331], [1000, 336], [1110, 341], [1175, 346], [1193, 357]],
  bot: [[74, 458], [80, 466], [100, 470], [240, 470], [300, 468], [400, 469], [480, 483], [560, 494], [640, 500], [700, 502], [760, 498], [830, 485], [900, 466], [950, 452], [1030, 432], [1100, 414], [1170, 396], [1193, 370]],
  panes: [[[null, 385], [259, 385], [283, 356], [null, 356]], [[274, 380], [318, 379], [322, 361], [286, 363]]],
  le: [[975, 358], [975, 327], [1020, 288], [1095, 205], [1100, 165], [1118, 157]], te: [[1175, 358], [1234, 202], [1250, 157]], dorsal: [[850, 326], [1015, 291]], stab: [1122, 1250, 1255, 1321, 167, 158], bullet: [1098, 1304, 173, 11],
  eng: [[787, 1000, 355, 0.92]], win: [[478.5, 639, 4, 373, 29, 31, { wo: 1 }], [724, 724, 1, 370, 29, 31]], doors: [[391, 448, 339, 455, -1]] });
const LJ45 = biz({ id: "lj45", name: "Learjet 45", L: 17.68, W: 1.75, H: 1.75, span: 14.58, wx: 7.9, cr: 2.8, ct: 1.0, sweep: 17, tip: "blended", tipH: 0.95, tipOut: 0.4, windows: WO(5.0, 8.9, 7, 0.22, 0.32, 0.38), doors: [{ s: 4.1, w: 0.62, z0: -0.65, z1: 0.65, side: -1 }], engines: [{ kind: "body", x: 1.4, s0: 10.6, len: 2.7, z: 0.45, D: 0.95 }], tail: { high: true, s: 14.9, cr: 1.6, ct: 0.8, span: 5.2, z: 2.75, sweep: 30, dih: 0 }, fin: { s: 12.4, cr: 3.0, ct: 1.8, top: 2.83, sweep: 45, z0: 0.5 }, gear: { z: -1.55, nose: [2.4, 0.19, 1], main: [[9.4, 1.4, 0.27, 2]] } });
sideFit(LJ45, { x0: 274, y0: 317, k: 51.6, ref: "Learjet 45 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + LJ45.ref,
  top: [[274, 344.5], [280, 337], [292, 332], [304, 327], [328, 319], [350, 313], [376, 305], [394, 294], [414, 282], [428, 276.5], [445, 273.5], [465, 273], [900, 277], [960, 284], [1020, 287.5], [1110, 291.5]],
  bot: [[274, 344.5], [280, 350], [292, 353.5], [316, 356.5], [350, 359], [430, 361], [620, 361.5], [650, 365], [690, 371], [760, 373.5], [800, 372.5], [850, 363], [914, 348], [974, 335], [1040, 321.5], [1110, 306]],
  panes: [[[null, 304], [402, 304.5], [418, 288], [null, 288]], [[405, 304.5], [447, 304.5], [447, 288], [421, 288]]],
  le: [[985, 297], [985, 269], [1000, 264], [1017, 255], [1077, 190], [1086, 185]], te: [[1101, 297], [1155, 206], [1168, 185]], dorsal: [[930, 280], [990, 268]], stab: [1076, 1146, 1150, 1186, 205, 196], bullet: [1070, 1178, 194, 6.5],
  eng: [[796, 932, 299, 1.08]], win: [[519, 727, 8, 301, 12, 19, { wo: 1 }]], doors: [[467, 506, 278, 329, -1]], wheels: [360.5, [764], 406] });
const H25B = biz({ id: "h25b", name: "Hawker 800", L: 15.6, W: 1.93, H: 1.93, span: 15.66, wx: 6.0, cr: 3.2, ct: 1.0, sweep: 22, tip: "none", windows: WO(4.6, 8.4, 6, 0.25, 0.34, 0.44), doors: [{ s: 3.8, w: 0.66, z0: -0.7, z1: 0.7, side: -1 }], engines: [{ kind: "body", x: 1.55, s0: 9.3, len: 2.4, z: 0.45, D: 1.0 }], tail: { s: 13.2, cr: 1.8, ct: 0.9, span: 6.1, z: 2.1, sweep: 25, dih: 2 }, fin: { s: 11.3, cr: 3.2, ct: 1.4, top: 3.95, sweep: 47, z0: 0.5 }, gear: { z: -1.75, nose: [1.8, 0.2, 2], main: [[8.2, 1.4, 0.3, 2]] } });
sideFit(H25B, { wing: [0.2, 0.8], x0: 1, y0: 476, k: 92.3, H: 1.97, ref: "Hawker 800XP side elevation, traced; " + H25B.ref,
  top: [[1, 520], [10, 509], [30, 498], [60, 483], [96, 468], [143, 455], [175, 434], [208, 407], [230, 397], [260, 390], [300, 387], [450, 385], [600, 383], [770, 381.5], [830, 383], [900, 388], [1000, 402], [1100, 421], [1180, 439], [1235, 452], [1256, 468]],
  bot: [[1, 520], [10, 530], [35, 540], [96, 554], [150, 562], [210, 567], [445, 566], [520, 578], [585, 586], [620, 595], [680, 599], [760, 598], [900, 590], [1000, 574], [1050, 558], [1120, 535], [1180, 513], [1240, 487], [1256, 470]],
  panes: [[[null, 452], [204, 449], [227, 409], [null, 409]], [[219, 447], [254, 444], [259, 411], [235, 411]], [[264, 444], [290, 444], [291, 411], [267, 411]]],
  le: [[1046, 455], [1046, 360], [1195, 266], [1310, 188], [1325, 180], [1345, 177]], te: [[1240, 455], [1290, 385], [1375, 268], [1440, 176]], dorsal: [[856, 364], [1050, 360]], stab: [1200, 1345, 1290, 1375, 266, 262], bullet: [1197, 1413, 263, 11],
  eng: [[869, 1150, 468, 1.12]], win: [[486.5, 748, 6, 440, 24, 36, { wo: 1 }]], doors: [[330, 393, 423, 551, -1]], wheels: [206, [791], 645] });
const PC24 = biz({ id: "pc24", name: "Pilatus PC-24", L: 16.8, W: 1.9, H: 1.9, span: 17.0, wx: 7.0, cr: 3.0, ct: 1.0, sweep: 12, tip: "blended", tipH: 0.9, tipOut: 0.4, windows: WO(4.9, 8.7, 6, 0.25, 0.36, 0.44), doors: [{ s: 4.0, w: 0.65, z0: -0.7, z1: 0.7, side: -1 }], engines: [{ kind: "body", x: 1.5, s0: 9.8, len: 2.4, z: 0.55, D: 1.0 }], tail: { high: true, s: 14.0, cr: 1.8, ct: 0.95, span: 6.8, z: 3.5, sweep: 18, dih: 0 }, fin: { s: 11.8, cr: 3.0, ct: 1.9, top: 3.6, sweep: 38, z0: 0.5 }, gear: { z: -1.75, nose: [2.1, 0.22, 2], main: [[8.9, 1.65, 0.3, 2]] } });

// ── propeller aircraft ────────────────────────────────────────────────────
/** straight-tapered propeller aircraft from headline dimensions */
function prop(o) {
  const hw = o.W / 2, half = o.span / 2, dz = T(o.dih ?? 5), zr = o.zr ?? -0.75 * (o.H / 2), t = o.tail, f = o.fin, R = o.H / 2;
  const kx = o.kink?.x, sweep = T(o.sweep ?? 0);
  const at = (x, c, tc) => ({ x, s: o.wx + sweep * Math.max(0, x - (kx ?? hw)) + (o.cr - c) * (o.leK ?? 0.25), c, z: zr + dz * Math.max(0, x - (o.dx ?? hw)), t: tc });
  const secs = [{ ...at(0, o.cr, 0.16), z: zr }, at(o.high ? 0.02 : hw * 0.9, o.cr, 0.16), ...(kx ? [at(kx, o.kink.c ?? o.cr, 0.15)] : []), at(half - (o.tipOut ?? 0.25), o.ct, 0.12)];
  const q = secs.at(-1), tip = o.winglet ? TIPS.blended(q, o.winglet, o.tipOut ?? 0.4) : [{ ...q, x: half, s: q.s + q.c * 0.12, c: q.c * 0.7, t: 0.08 }];
  const th = t.span / 2;
  return {
    id: o.id, name: o.name, L: o.L, ref: o.ref ?? PUB, col: o.col,
    fus: { W: o.W, H: o.H, nose: "prop", start: o.start ?? 0.45, end: o.end ?? o.L * 0.95, tail: o.tailcone ?? o.L * 0.5, endZ: o.endZ ?? [0.55 * R, 0.2 * R, 0.05], belly: o.belly ?? 118, n: o.n, ...(o.fus || {}) },
    windows: o.windows, doors: o.doors ?? [], stripe: o.stripe ?? [{ s0: o.H * 0.9, s1: o.L * 0.88, z0: -0.2 * R, z1: 0.18 * R, w: 0.08 * o.H, taper: true }],
    fairing: o.fairing, wing: { secs, tip, tipSlot: o.winglet ? SLOT.TAIL : 0, bareLE: false, flaps: [{ x0: Math.max(hw, 0.4) + 0.1, x1: half * 0.56, c: 0.74 }, { x0: half * 0.58, x1: half * 0.95, c: 0.76 }] },
    htail: { slot: t.high ? SLOT.TAIL : SLOT.BODY, bareLE: false, secs: [{ x: 0.03, s: t.s, c: t.cr, z: t.z, t: 0.1 }, { x: th * 0.94, s: t.s + (t.cr - t.ct) * (t.leK ?? 0.6), c: t.ct, z: t.z + T(t.dih ?? 0) * th, t: 0.09 }, { x: th, s: t.s + (t.cr - t.ct) * (t.leK ?? 0.6) + t.ct * 0.2, c: t.ct * 0.65, z: t.z + T(t.dih ?? 0) * th, t: 0.07 }] },
    fin: { hinge: 0.62, secs: [{ s: f.s - (f.fillet ?? 0.5) * f.cr, c: f.cr * (1 + (f.fillet ?? 0.5)), z: (f.z0 ?? 0.35) * R, t: 0.08 }, { s: f.s + T(f.sweep) * 0.18 * (f.top - R), c: f.cr * 0.94, z: R + 0.18 * (f.top - R), t: 0.09 }, { s: f.s + T(f.sweep) * 0.95 * (f.top - R), c: f.ct, z: R + 0.95 * (f.top - R), t: 0.09 }, { s: f.s + T(f.sweep) * (f.top - R) + f.ct * 0.12, c: f.ct * 0.8, z: f.top, t: 0.06 }] },
    engines: o.engines, extra: o.extra, gear: o.gear,
  };
}
const strut = (x0, z0, x1, z1, s, r = 0.05) => ({ b, Y }) => b.mirror(() => b.with({ c: WHITE_ }, () => b.cyl([x0, Y(s), z0], [x1, Y(s + 0.1), z1], r, 6)));
const WHITE_ = hex("#eef0f2");
/** fixed gear with fairings, drawn in the air too; tail = {r, z} makes the single wheel a small tail wheel at its own height */
const fixed = (nose, main, zg0, r0, spats0 = true, tail) => ({ b, Y, hi }) => [0, 1].forEach((wh) => { // wh 0: nose or tail wheel, 1: the main pair
  const zg = !wh && tail ? tail.z : zg0, r = !wh && tail ? tail.r : r0, spats = spats0 && (wh || !tail);
  const xh = hi === 2, wd = r * 0.62;
  const tyre = [[-0.5, 0.56], [-0.5, 0.8], [-0.42, 0.93], [-0.22, 0.99], [0, 1], [0.22, 0.99], [0.42, 0.93], [0.5, 0.8], [0.5, 0.56]].map(([q, k]) => [q * wd, k * r]);
  // wheel fairing: blunt in front, fullest a third of the way back, drawn out to an edge behind
  const pant = Array.from({ length: xh ? 19 : 9 }, (_, i) => { const u = (i / (xh ? 18 : 8)) ** 1.5; return [u * r * 4.7, r * 0.99 * Math.max(0.012, 5.2 * (0.5 * Math.sqrt(u) - 0.18 * u - 0.36 * u * u + 0.04 * u ** 3))]; });
  const one = (x, s, zt, xt) => {
    b.with({ c: tail?.c ?? WHITE_ }, () => (Math.abs(x - xt) < 0.1 ? b.cyl([xt, Y(s), zt], [x, Y(s), zg + r], 0.045, xh ? 14 : 6) : b.wing([{ p: [xt, Y(s - 0.09), zt], chord: 0.2, t: 0.2, n: [0, 0, 1] }, { p: [x, Y(s - 0.06), zg + r * 1.2], chord: 0.13, t: 0.22, n: [0, 0, 1] }], { pts: xh ? 8 : 4, camber: 0 })));
    if (!hi) b.with({ c: hex("#15171a"), mat: MAT.MATTE }, () => b.cyl([x - wd / 2, Y(s), zg + r], [x + wd / 2, Y(s), zg + r], r, 6));
    else {
      b.with({ c: hex("#17191c"), mat: MAT.TYRE }, () => b.lathe([x, Y(s), zg + r], [1, 0, 0], tyre, xh ? 30 : 16));
      for (const q of [1, -1]) b.with({ c: hex("#c9ced4"), mat: MAT.METAL }, () => b.lathe([x, Y(s), zg + r], [q, 0, 0], [[0.48 * wd, 0.57 * r], [0.38 * wd, 0.5 * r], [0.3 * wd, 0.3 * r], [0.44 * wd, 0.2 * r], [0.46 * wd, 0]], xh ? 22 : 10));
    }
    if (spats) b.with({ c: WHITE_ }, () => b.lathe([x, Y(s - r * 1.58), zg + r * 1.32], [0, -1, 0], hi ? pant : [[0, 0.01], [r * 0.6, r * 0.62], [r * 1.7, r * 0.95], [r * 3, r * 0.6], [r * 4.4, 0.02]], xh ? 26 : hi ? 12 : 5, { squash: [0.6, 1] }));
  };
  if (wh) b.mirror(() => one(main[1], main[0], main[2], main[3])); else if (tail) { one(0, nose[0], zg + r * 1.5, 0); b.with({ c: hex("#6b7178"), mat: MAT.METAL }, () => b.cyl([0, Y(nose[0] - 0.42), nose[1]], [0, Y(nose[0]), zg + r * 2.1], 0.022, xh ? 10 : 5)); } else one(0, nose[0], nose[1], 0);
});
const TBM = prop({ id: "tbm9", name: "Daher TBM", L: 10.74, W: 1.3, H: 1.5, span: 12.83, wx: 3.45, cr: 1.75, ct: 0.95, zr: -0.6, dih: 6.5, start: 0.55, tailcone: 5.4, winglet: 0.65, tipOut: 0.25, fus: { win: { m: 1, z: [0.36, 0.68], posts: [[0, 0.32], [0.34, 0.85]] } }, windows: [{ s0: 4.4, s1: 6.2, n: 4, z: 0.32, w: 0.4, h: 0.36 }], doors: [{ s: 6.0, w: 1.05, z0: -0.55, z1: 0.55, side: -1 }], engines: [{ prop: true, s: 0.55, z: -0.17, D: 2.31, blades: 5, spin: { r: 0.25, len: 0.48 } }], tail: { s: 9.1, cr: 1.3, ct: 0.75, span: 4.99, z: 0.35 }, fin: { s: 8.1, cr: 2.0, ct: 0.95, top: 2.5, sweep: 38 }, gear: { z: -1.55, nose: [2.0, 0.2, 1], main: [[4.65, 1.94, 0.26, 1]] } });
/** turboprop nacelle on the wing: long cowl running aft over the wing */
const nacelle = (x, s, z, D, r, len, blades, extra = {}) => ({ prop: true, x, s, z, D, blades, spin: { r: r * 0.55, len: r * 0.95 }, nac: [[0, r * 0.62], [len * 0.05, r * 0.82], [len * 0.2, r], [len * 0.5, r * 0.98], [len * 0.78, r * 0.62], [len, r * 0.05]], squash: [0.88, 1.08], ...extra });
const twin = (o) => prop({ ...o, fus: { nose: "jet", start: 0, ...(o.fus || {}) }, start: 0 });
const AT76 = twin({ id: "at76", name: "ATR 72", L: 27.17, W: 2.87, H: 2.75, span: 27.05, wx: 11.1, cr: 2.57, kink: { x: 4.9 }, ct: 1.59, high: true, zr: 1.42, dih: 1.2, dx: 4.9, tailcone: 9.5, end: 25.5, endZ: [1.1, 0.5, 0.15], fus: { nose: "airbus" }, windows: W1(5.2, 20.2, 0.4, 0.76, 0.26, 0.36), doors: DR(-0.85, 0.85, 0.72, 22), engines: [nacelle(4.05, 9.3, 0.72, 3.93, 0.62, 4.9, 6)], tail: { high: true, s: 24.6, cr: 1.95, ct: 1.2, span: 7.31, z: 5.38, leK: 0.7 }, fin: { s: 21.4, cr: 3.9, ct: 2.1, top: 5.43, sweep: 32, z0: 0.6, fillet: 0.75 }, extra: [({ b, Y }) => b.mirror(() => b.with({ c: WHITE_, slot: SLOT.BELLY }, () => b.lathe([1.35, Y(10.9), -1.05], [0, -1, 0], [[0, 0.05], [0.7, 0.42], [2, 0.58], [3.6, 0.45], [4.8, 0.05]], 10)))], gear: { z: -2.2, nose: [1.8, 0.23, 2], main: [[12.7, 1.95, 0.43, 2, 1, -1.0]] } });
const DH8D = twin({ id: "dh8d", name: "De Havilland Dash 8-400", L: 32.83, W: 2.69, H: 2.69, span: 28.42, wx: 14.0, cr: 3.0, kink: { x: 4.4 }, ct: 1.45, high: true, zr: 1.4, dih: 2.4, dx: 4.4, tailcone: 10, end: 31.3, endZ: [1.05, 0.5, 0.15], windows: W1(5.4, 24.6, 0.4, 0.78, 0.26, 0.38), doors: DR(-0.85, 0.85, 0.72, 4.1, 25.8), engines: [nacelle(4.4, 11.5, 0.5, 4.11, 0.72, 7.6, 6)], tail: { high: true, s: 30.0, cr: 2.3, ct: 1.5, span: 9.27, z: 5.95, leK: 0.7 }, fin: { s: 26.4, cr: 4.5, ct: 2.6, top: 6.0, sweep: 32, z0: 0.6, fillet: 0.6 }, gear: { z: -2.45, nose: [2.6, 0.28, 2], main: [[17.0, 4.4, 0.5, 2, 1, 0.1]] } });
sideFit(DH8D, { x0: 211, y0: 341, k: 30.98, ref: "Dash 8 Q400 side elevation by Norebbo, traced for body, glass, windows, doors, tail and engines; " + DH8D.ref,
  top: [[211, 366], [217, 357], [229, 348], [241, 340], [253, 334], [265, 327.5], [275, 320], [285, 311.5], [300, 305], [318, 301.5], [335, 300.5], [1010, 301.5], [1080, 304], [1168, 308.5], [1184, 310]],
  bot: [[211, 366], [217, 372], [229, 375], [247, 378], [280, 379.7], [330, 380.3], [895, 380.3], [931, 377], [971, 370], [1031, 358], [1091, 346], [1151, 332], [1168, 327], [1184, 321]],
  panes: [[[null, 326], [281, 327], [293, 315], [null, 315]], [[284, 327.5], [318, 327.5], [318, 315], [297, 315]]],
  le: [[1055, 304], [1055, 283], [1069, 267], [1122, 186], [1134, 172]], te: [[1168, 308], [1214, 185], [1219, 172]], dorsal: [[905, 301], [1062, 271]], stab: [1140, 1210, 1148, 1208, 171, 170], bullet: [1110, 1228, 172, 9.5],
  win: [[399, 866, 29, 332.5, 8, 11.4]], doors: [[352, 376, 311, 366, -1], [878, 901, 310, 367]], wheels: [264, [702], 412] });
for (const q of [...DH8D.wing.secs, ...(DH8D.wing.tip ?? []), ...DH8D.engines]) q.z += q.x > 2 ? 0.18 : 0.04;

// ── military ──────────────────────────────────────────────────────────────
const MIL = { body: hex("#8d949b"), belly: hex("#868d94"), tail: hex("#8a9198"), wing: hex("#848b93"), engine: hex("#8b9299") };
const C17 = jet({ id: "c17", name: "Boeing C-17", L: 53.0, W: 6.85, H: 6.85, col: MIL, bareLE: false, nose: "airbus", span: 51.75, wx: 15.6, cr: 12.6, kink: { x: 10, c: 7.6 }, ct: 2.9, sweep: 27, dih: -3, zr: 3.2, tip: "blended", tipH: 2.7, tipOut: 0.9, bulge: 1.05, engines: [{ x: 7.1, s0: 12.6, len: 5.6, z: 0.9, D: 2.7 }, { x: 13.2, s0: 16.0, len: 5.6, z: 0.6, D: 2.7 }], tailcone: 23, endZ: [3.0, 1.9, 0.5], tail: { high: true, s: 45.2, cr: 6.6, ct: 2.7, span: 19.8, z: 11.6, sweep: 29, dih: -3 }, fin: { s: 38.4, cr: 9.0, ct: 7.2, top: 11.8, sweep: 38, z0: 0.6 }, gear: { z: -4.2, nose: [6, 0.5, 2], main: [[26, 3.6, 0.6, 2, 2, -2]] } });
const K35R = jet({ id: "k35r", name: "Boeing KC-135", L: 41.53, W: 3.66, H: 4.2, col: MIL, bareLE: false, nose: "boeing", span: 39.88, wx: 11.4, cr: 8.6, kink: { x: 8.3, c: 5.4 }, ct: 2.7, sweep: 37, dih: 7, engines: [{ x: 8.3, s0: 13.1, len: 3.8, z: -2.1, D: 2.25 }, { x: 14.1, s0: 17.5, len: 3.8, z: -1.35, D: 2.25 }], tail: { s: 35.0, cr: 4.6, ct: 1.9, span: 12.3, sweep: 38 }, fin: { s: 31.4, cr: 6.4, ct: 2.6, top: 9.2, sweep: 37 }, gear: { z: -3.6, nose: [4.5, 0.45, 2], main: [[19.0, 3.4, 0.6, 2, 2]] } });
const C130 = twin({ id: "c130", name: "Lockheed C-130", L: 29.79, W: 4.3, H: 4.4, col: MIL, span: 40.41, wx: 11.3, cr: 4.9, kink: { x: 5.2 }, ct: 2.35, high: true, zr: 2.15, dih: 2.5, dx: 2, leK: 0.1, tailcone: 13.5, end: 28.6, endZ: [1.9, 1.2, 0.3], fus: { nose: "airbus", win: { z: [0.18, 0.62], posts: [[0, 0.2], [0.2, 0.42], [0.42, 0.62]] } }, stripe: [], windows: undefined, engines: [nacelle(5.05, 8.9, 1.5, 4.11, 0.62, 5.6, 6), nacelle(10.2, 9.2, 1.75, 4.11, 0.62, 5.2, 6)], tail: { s: 24.9, cr: 4.4, ct: 1.9, span: 16.05, z: 1.6, leK: 0.55 }, fin: { s: 22.8, cr: 5.6, ct: 2.0, top: 8.9, sweep: 27, z0: 0.6 }, extra: [({ b, Y }) => b.mirror(() => b.with({ c: MIL.belly }, () => b.lathe([2.0, Y(11.4), -1.35], [0, -1, 0], [[0, 0.05], [0.9, 0.7], [3, 0.85], [6, 0.75], [8, 0.05]], 10)))], gear: { z: -2.9, nose: [4.2, 0.45, 2], main: [[15.0, 2.17, 0.65, 1, 2, -1.2]] } });
/** bubble canopy on a fuselage without cabin windows */
const canopy = (s0, s1, w, z0, h, bars = [0.3, 0.6], barC = "#d9dde1") => ({ b, Y, hi }) => { const n = hi ? 18 : 7, m = hi ? 12 : 6; b.with({ c: hex("#10161f"), mat: MAT.GLASS }, () => { const G = []; for (let i = 0; i <= n; i++) { const u = i / n, e = Math.sin(Math.PI * u ** 0.72) ** 0.62; G.push(Array.from({ length: m + 1 }, (_, j) => { const a = Math.PI * (j / m - 0.5); return [-Math.sin(a) * w * (0.35 + 0.65 * e), Y(s0 + (s1 - s0) * u), z0 + h * e * Math.cos(a) ** 0.85]; })); } b.grid(G); }); if (hi) b.with({ c: hex(barC) }, () => { for (const u of bars) { const e = Math.sin(Math.PI * u ** 0.72) ** 0.62, s = s0 + (s1 - s0) * u, R = (ds, k) => Array.from({ length: m + 1 }, (_, j) => { const a = Math.PI * (j / m - 0.5); return [-Math.sin(a) * w * (0.35 + 0.65 * e) * k, Y(s + ds), z0 + h * e * k * Math.cos(a) ** 0.85]; }); b.grid([R(-0.03, 1.012), R(0.03, 1.012)]); } }); };
const F16 = {
  id: "f16", name: "Fighter jet", L: 15.06, col: MIL, ref: "F-16C published length 15.06 m, span 9.96 m, height 5.09 m",
  fus: { W: 1.35, H: 1.5, end: 14.0, top: [[0, -0.12], [0.6, 0.06], [1.5, 0.26], [2.7, 0.44], [3.6, 0.54], [5.2, 0.74], [7, 0.74], [10, 0.62], [14, 0.52]], bot: [[0, -0.12], [0.6, -0.31], [1.5, -0.47], [3, -0.6], [4.5, -0.68], [6, -0.8], [11, -0.76], [14, -0.52]], wid: [[0, 0.01], [0.6, 0.19], [1.5, 0.36], [2.7, 0.48], [4, 0.54], [5.5, 0.62], [11, 0.66], [13, 0.58], [14, 0.52]], exhaust: 0.04, belly: 178, win: { m: 1, z: [0.02, 0.03], posts: [] } },
  wing: { secs: [{ x: 0, s: 4.0, c: 7.6, z: 0.05, t: 0.03 }, { x: 0.7, s: 5.1, c: 6.4, z: 0.05, t: 0.035 }, { x: 1.35, s: 7.05, c: 4.4, z: 0.03, t: 0.04 }, { x: 4.7, s: 9.85, c: 1.05, z: 0.0, t: 0.04 }], bareLE: false, flaps: [{ x0: 1.5, x1: 4.3, c: 0.77 }] },
  htail: { bareLE: false, secs: [{ x: 0.6, s: 11.9, c: 2.6, z: -0.05, t: 0.04 }, { x: 2.8, s: 13.75, c: 1.0, z: -0.35, t: 0.04 }] },
  fin: { secs: [{ s: 9.2, c: 4.4, z: 0.5, t: 0.05 }, { s: 10.3, c: 3.2, z: 1.0, t: 0.05 }, { s: 12.7, c: 1.4, z: 3.45, t: 0.04 }] },
  engines: [], extra: [canopy(2.75, 6.0, 0.44, 0.4, 0.78, [0.62], "#8a9198"), ({ b, Y, hi, col }) => {
    const n = hi ? 28 : 7, ov = (s, w, h, z) => Array.from({ length: n }, (_, i) => { const t = (i / n) * 2 * Math.PI; return [Math.cos(t) * w, Y(s), z + Math.sin(t) * h]; });
    b.with({ c: col.belly }, () => b.grid([ov(4.75, 0.52, 0.3, -0.95), ov(6.5, 0.55, 0.36, -0.82), ov(9.5, 0.5, 0.3, -0.62)], { wrapV: true }));
    b.with({ c: hex("#14161a"), mat: MAT.MATTE }, () => b.poly(ov(4.95, 0.48, 0.26, -0.95)));
    b.with({ c: hex("#4c4844"), mat: MAT.METAL }, () => b.lathe([0, Y(14), 0], [0, -1, 0], [[0, 0.52], [0.9, 0.42], [0.5, 0.36]], hi ? 18 : 8));
    b.with({ c: hex("#24272b") }, () => b.mirror(() => b.lathe([4.85, Y(9.4), 0], [0, -1, 0], [[0, 0.01], [0.3, 0.06], [2.6, 0.06], [2.7, 0.05]], 6)));
  }],
};

const DC87 = jet({ id: "dc87", name: "Douglas DC-8-70", L: 57.12, W: 3.73, H: 4.01, nose: "airbus", span: 45.23, wx: 22.5, cr: 9.3, kink: { x: 8.5, c: 6.3 }, ct: 2.2, sweep: 34.5, dih: 6.5, windows: [], doors: DR(-0.5, 1.1, 0.92, 6.1, 45.3), engines: [{ x: 7.9, s0: 20.1, len: 4.0, z: -2.05, D: 2.45 }, { x: 13.9, s0: 23.9, len: 4.0, z: -1.6, D: 2.45 }], tail: { s: 48.7, cr: 4.3, ct: 1.5, span: 14.5, sweep: 38 }, fin: { s: 47.3, cr: 5.0, ct: 1.7, top: 8.0, sweep: 41 }, gear: { z: -3.6, nose: [4.7, 0.35, 2], main: [[27.8, 3.18, 0.5, 2, 2]] } });
sideFit(DC87, { x0: 287.6, y0: 419.8, k: 16.59, H: 3.93, ref: "DC-8-73CF side elevation by Norebbo, traced for body, glass, doors, tail and engines; Douglas figures: length 57.12 m, span 45.23 m; wing placed from the drawing's engines and gear",
  top: [[287.6, 432.8], [289.7, 426.6], [295.5, 420.7], [302.4, 416.9], [311, 413.4], [321.4, 410.7], [328.3, 404.1], [338.6, 398.6], [352.4, 394.1], [373.1, 390.3], [400.7, 388.3], [421.4, 387.5], [1072.8, 387.9], [1111.7, 389], [1153, 390.7], [1165, 392.5], [1179, 403]],
  bot: [[287.6, 432.8], [289.7, 440], [295.5, 443.8], [311, 447.6], [331.7, 450.7], [359.3, 452.2], [923.4, 452.4], [951, 451], [1001.7, 445.5], [1072.8, 434.5], [1160, 414.8], [1168.6, 412.8], [1179, 406]],
  panes: [[[null, 411.5], [331, 411.5], [335.5, 403.5], [null, 403.5]], [[333.8, 412.3], [346.9, 412.3], [346.2, 405.8], [337.7, 404.2]]],
  le: [[1072, 394], [1072, 375], [1082.4, 365.5], [1153, 287]], te: [[1153, 394], [1181, 287]], dorsal: [[1018, 388], [1075, 373]], stab: [1096, 1167, 1211, 1235, 408, 382],
  eng: [[683.8, 747, 453.8, 2.45], [683.8 + 62.8, 811, 446.9, 2.45]], win: [], doors: [[381.7, 397.2, 401, 428.3], [1031.4, 1046.9, 401.7, 428], [528.3, 542, 401, 428.3], [903.8, 917.6, 401.2, 428.3], [663.4, 674.5, 404.5, 421.4], [696.6, 707.6, 404.5, 421.4], [413.8, 460, 392.4, 428.6, -1]], wheels: [365.6, [749.2], 480] });
export const FLEET = [B742, DC87, 
  FA7X, FA8X, GA6C, GA5C, PC12, PC24, GLF6, GLF5, GLF4, F900, F2TH, GLEX, GL7T, CL35, CL60, C68A, C56X, C25B, C750, E55P, LJ45, H25B,
  A319, A320, A321, A20N, A21N, B737, B738, B739, B38M, B39M, B752, B763, B772, B77W, B788, B789, B78X, B744, B748, A332, A333, A339, A359, A35K, A388,
  BCS1, BCS3, E75L, E190, E195, CRJ2, CRJ7, CRJ9, E145, MD80, AT76, DH8D,
  TBM, C17, K35R, C130, F16, ...HELI_GENERAL,
];
/** what aircraft2.mjs builds on */
export { E55P, sideFit, GL50, canopy, strake, FA7X, GA6C, A320, A319, B738, B737, B739, B77W, B752, B763, B744, A333, E75L, E190, CRJ9, E145, MD80, GLF6, GLF4, F2TH, GLEX, LJ45, C25B, C56X, TBM, AT76, DH8D, K35R, C130, F16, MIL, T, TIPS, W1, DR, WO, WHITE_, stretch, jet, rear, biz, prop, twin, nacelle, strut, fixed, neo, split, lowTip };
