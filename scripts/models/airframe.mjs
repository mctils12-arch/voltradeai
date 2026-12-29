// AIRFRAME — builds one aircraft from measured dimensions (metres).
// Stations are `s`, the distance aft of the nose, exactly as they read off a
// three-view drawing; the model frame is x right wing, y nose, z up, with the
// origin at mid-length on the fuselage centreline.
import { Builder, MAT, SLOT, FLAG, V3, curve, hex, lerp } from "./meshkit.mjs";
const { add, sub, mul, cross, norm } = V3;

export const WHITE = hex("#eef0f2"), LIGHT = hex("#c3c8ce"), GREY = hex("#9aa1a9"), DARK = hex("#30343a"),
  BLACK = hex("#101215"), BARE = hex("#c9ccd1"), GLASSC = hex("#10161f"), LINE = hex("#7d848c");

/** nose + tail shape in units of the fuselage half-height / width, by family */
const NOSES = {
  airbus: { D: 1.6, top: [[0, -0.38], [0.02, -0.235], [0.086, -0.063], [0.171, 0.068], [0.256, 0.135], [0.343, 0.195], [0.428, 0.375], [0.514, 0.5], [0.6, 0.62], [0.77, 0.79], [0.94, 0.88], [1.11, 0.94], [1.28, 0.977], [1.6, 1]], bot: [[0, -0.38], [0.024, -0.517], [0.088, -0.66], [0.21, -0.81], [0.405, -0.918], [0.65, -0.976], [1, -1]], win: { panes: [[[null, 0.165], [0.47, 0.155], [0.545, 0.4], [null, 0.4]], [[0.49, 0.15], [0.635, 0.135], [0.645, 0.4], [0.565, 0.4]], [[0.665, 0.135], [0.785, 0.15], [0.775, 0.37], [0.672, 0.395]]] } },
  boeing: { D: 1.6, top: [[0, -0.19], [0.006, -0.109], [0.031, -0.035], [0.072, 0.037], [0.156, 0.137], [0.241, 0.222], [0.32, 0.285], [0.375, 0.345], [0.45, 0.5], [0.576, 0.655], [0.747, 0.778], [0.92, 0.872], [1.182, 0.96], [1.58, 1]], bot: [[0, -0.19], [0.009, -0.255], [0.044, -0.34], [0.092, -0.415], [0.185, -0.515], [0.32, -0.64], [0.5, -0.775], [0.72, -0.89], [1.0, -0.965], [1.4, -1]], win: { panes: [[[null, 0.35], [0.565, 0.395], [0.605, 0.6], [null, 0.56]], [[0.585, 0.39], [0.722, 0.345], [0.735, 0.6], [0.628, 0.605]], [[0.745, 0.35], [0.88, 0.45], [0.87, 0.6], [0.758, 0.6]]] } },
  wide: { D: 1.6, top: [[0, -0.402], [0.007, -0.294], [0.037, -0.196], [0.081, -0.105], [0.142, 0.005], [0.228, 0.145], [0.313, 0.284], [0.411, 0.425], [0.497, 0.539], [0.62, 0.672], [0.742, 0.772], [0.864, 0.85], [0.987, 0.906], [1.158, 0.96], [1.354, 0.989], [1.6, 1]], bot: [[0, -0.402], [0.007, -0.465], [0.022, -0.51], [0.069, -0.585], [0.154, -0.676], [0.277, -0.754], [0.424, -0.823], [0.644, -0.89], [0.864, -0.938], [1.1, -0.975], [1.45, -1]], win: { panes: [[[null, 0.225], [0.37, 0.225], [0.505, 0.47], [null, 0.475]], [[0.4, 0.225], [0.565, 0.215], [0.6, 0.46], [0.535, 0.47]]] } },
  ejet: { D: 1.6, top: [[0, -0.53], [0.017, -0.411], [0.066, -0.29], [0.138, -0.172], [0.235, -0.032], [0.357, 0.128], [0.462, 0.258], [0.507, 0.355], [0.575, 0.469], [0.684, 0.611], [0.794, 0.74], [0.915, 0.849], [1.036, 0.925], [1.182, 0.973], [1.376, 0.997], [1.57, 1]], bot: [[0, -0.53], [0.012, -0.626], [0.066, -0.728], [0.187, -0.83], [0.332, -0.895], [0.551, -0.95], [0.769, -0.982], [1.0, -1]], win: { panes: [[[null, 0.265], [0.765, 0.25], [0.855, 0.565], [null, 0.57]], [[0.828, 0.255], [1.07, 0.25], [1.048, 0.54], [0.905, 0.555]]] } },
  cessna: { D: 1.7, top: [[0, -0.549], [0.008, -0.462], [0.041, -0.385], [0.118, -0.297], [0.209, -0.215], [0.402, -0.044], [0.608, 0.122], [0.755, 0.24], [0.865, 0.399], [1.046, 0.637], [1.175, 0.782], [1.303, 0.885], [1.458, 0.956], [1.638, 0.992], [1.85, 1]], bot: [[0, -0.549], [0.021, -0.688], [0.08, -0.785], [0.209, -0.845], [0.428, -0.89], [0.814, -0.935], [1.2, -0.97], [1.587, -1]], win: { mask: "#4b5565", panes: [[[null, 0.255], [1.135, 0.225], [1.25, 0.57], [null, 0.58]], [[1.22, 0.235], [1.535, 0.27], [1.525, 0.54], [1.325, 0.57]]] } },
  challenger: { D: 1.7, top: [[0, -0.578], [0.012, -0.488], [0.051, -0.413], [0.11, -0.33], [0.188, -0.233], [0.286, -0.11], [0.404, 0.037], [0.521, 0.175], [0.639, 0.306], [0.756, 0.435], [0.874, 0.601], [0.991, 0.735], [1.07, 0.809], [1.187, 0.888], [1.305, 0.942], [1.462, 0.984], [1.66, 1]], bot: [[0, -0.578], [0.016, -0.641], [0.071, -0.719], [0.149, -0.774], [0.247, -0.822], [0.384, -0.872], [0.58, -0.923], [0.776, -0.958], [0.991, -0.982], [1.27, -1]], win: { panes: [[[null, 0.445], [0.915, 0.47], [1.05, 0.745], [null, 0.745]], [[0.985, 0.52], [1.275, 0.6], [1.293, 0.755], [1.095, 0.755]]] } },
  b777: { D: 1.6, top: [[0, -0.229], [0.021, -0.08], [0.075, 0.022], [0.154, 0.096], [0.208, 0.155], [0.245, 0.218], [0.287, 0.299], [0.341, 0.387], [0.421, 0.49], [0.554, 0.612], [0.713, 0.719], [0.873, 0.808], [1.086, 0.897], [1.299, 0.963], [1.565, 1]], bot: [[0, -0.229], [0.021, -0.346], [0.075, -0.442], [0.154, -0.532], [0.287, -0.648], [0.447, -0.762], [0.66, -0.868], [0.873, -0.94], [1.139, -0.985], [1.405, -1]], win: { panes: [[[null, 0.15], [0.277, 0.144], [0.34, 0.3], [null, 0.3]], [[0.29, 0.144], [0.36, 0.115], [0.4, 0.3], [0.352, 0.3]], [[0.372, 0.11], [0.468, 0.15], [0.466, 0.3], [0.412, 0.3]]] } },
  b757: { D: 1.6, top: [[0, -0.543], [0.038, -0.371], [0.133, -0.215], [0.276, -0.06], [0.38, 0.075], [0.485, 0.31], [0.609, 0.538], [0.752, 0.723], [0.895, 0.847], [1.085, 0.945], [1.323, 1]], bot: [[0, -0.543], [0.029, -0.676], [0.133, -0.788], [0.324, -0.89], [0.562, -0.961], [0.847, -1]], win: { panes: [[[null, 0.09], [0.52, 0.08], [0.596, 0.36], [null, 0.36]], [[0.54, 0.08], [0.622, 0.04], [0.66, 0.36], [0.615, 0.36]], [[0.638, 0.036], [0.768, 0.105], [0.752, 0.36], [0.676, 0.36]]] } },
  a330: { D: 1.6, top: [[0, -0.146], [0.019, -0.029], [0.068, 0.068], [0.141, 0.148], [0.238, 0.24], [0.311, 0.345], [0.359, 0.42], [0.457, 0.544], [0.578, 0.661], [0.724, 0.772], [0.87, 0.858], [1.064, 0.938], [1.258, 0.984], [1.452, 1]], bot: [[0, -0.146], [0.019, -0.262], [0.092, -0.395], [0.189, -0.508], [0.335, -0.65], [0.529, -0.787], [0.724, -0.888], [0.918, -0.957], [1.15, -1]], win: { panes: [[[null, 0.225], [0.34, 0.214], [0.4, 0.415], [null, 0.415]], [[0.355, 0.214], [0.482, 0.204], [0.492, 0.418], [0.418, 0.418]], [[0.5, 0.204], [0.602, 0.214], [0.598, 0.38], [0.51, 0.418]]] } },
  a350: { D: 1.6, top: [[0, -0.501], [0.013, -0.402], [0.06, -0.272], [0.15, -0.103], [0.241, 0.029], [0.29, 0.106], [0.346, 0.224], [0.421, 0.354], [0.497, 0.467], [0.589, 0.577], [0.697, 0.679], [0.82, 0.771], [0.976, 0.856], [1.164, 0.925], [1.384, 0.972], [1.76, 1]], bot: [[0, -0.501], [0.011, -0.569], [0.055, -0.647], [0.136, -0.735], [0.265, -0.82], [0.425, -0.892], [0.569, -0.937], [0.8, -0.978], [1.1, -1]], win: { mask: "#15181c", maskGrow: 2.2, panes: [[[null, 0.135], [0.42, 0.17], [0.503, 0.38], [null, 0.375]], [[0.442, 0.165], [0.572, 0.15], [0.594, 0.39], [0.522, 0.39]], [[0.594, 0.15], [0.715, 0.18], [0.722, 0.32], [0.616, 0.385]]] } },
  crj: { D: 1.7, top: [[0, -0.569], [0.013, -0.45], [0.071, -0.346], [0.172, -0.219], [0.293, -0.075], [0.413, 0.075], [0.534, 0.223], [0.631, 0.375], [0.771, 0.562], [0.892, 0.703], [1.016, 0.808], [1.186, 0.907], [1.402, 0.969], [1.62, 1]], bot: [[0, -0.569], [0.017, -0.655], [0.104, -0.747], [0.22, -0.815], [0.449, -0.895], [0.675, -0.945], [0.988, -0.985], [1.3, -1]], win: { panes: [[[null, 0.235], [0.65, 0.22], [0.78, 0.515], [null, 0.52]], [[0.7, 0.225], [0.935, 0.22], [0.965, 0.495], [0.82, 0.51]]] } },
  // Gulfstream and Falcon business jets: the measured G600 and 7X noses, per unit of body height
  gulf: { D: 1.7, top: [[0, -0.466], [0.021, -0.405], [0.054, -0.347], [0.105, -0.277], [0.188, -0.178], [0.291, -0.058], [0.394, 0.05], [0.497, 0.14], [0.601, 0.202], [0.679, 0.235], [0.745, 0.355], [0.807, 0.458], [0.869, 0.553], [0.951, 0.665], [1.034, 0.76], [1.137, 0.842], [1.24, 0.9], [1.344, 0.941], [1.467, 0.97], [1.633, 0.991], [1.777, 1]], bot: [[0, -0.466], [0.017, -0.508], [0.054, -0.549], [0.126, -0.611], [0.229, -0.685], [0.353, -0.755], [0.497, -0.826], [0.642, -0.879], [0.807, -0.925], [0.972, -0.958], [1.179, -0.985], [1.426, -1], [1.72, -1]], wid: [[0, 0], [0.02, 0.071], [0.055, 0.133], [0.106, 0.204], [0.196, 0.306], [0.314, 0.408], [0.471, 0.533], [0.678, 0.675], [0.941, 0.808], [1.216, 0.91], [1.529, 0.98], [1.804, 1]], win: { mask: "#c2c7cd", panes: [[[null, 0.285], [0.91, 0.285], [1.059, 0.576], [null, 0.569]], [[0.988, 0.294], [1.298, 0.306], [1.375, 0.565], [1.122, 0.578]]] } },
  falcon: { D: 1.7, top: [[0, -0.494], [0.016, -0.395], [0.056, -0.302], [0.148, -0.185], [0.292, -0.05], [0.43, 0.052], [0.55, 0.13], [0.7, 0.21], [0.745, 0.25], [0.852, 0.438], [0.944, 0.592], [1.06, 0.732], [1.156, 0.802], [1.3, 0.882], [1.48, 0.947], [1.67, 0.985], [1.86, 1]], bot: [[0, -0.494], [0.016, -0.592], [0.056, -0.643], [0.148, -0.709], [0.292, -0.784], [0.43, -0.835], [0.57, -0.878], [0.71, -0.91], [0.97, -0.957], [1.16, -0.98], [1.48, -1]], wid: [[0, 0], [0.016, 0.08], [0.056, 0.16], [0.148, 0.28], [0.29, 0.42], [0.43, 0.53], [0.57, 0.62], [0.74, 0.71], [1.04, 0.84], [1.36, 0.94], [1.7, 0.985], [1.96, 1]], win: { panes: [[[null, 0.255], [0.985, 0.25], [1.06, 0.56], [null, 0.565]], [[1.062, 0.255], [1.34, 0.268], [1.324, 0.56], [1.14, 0.555]]] } },
  jet: { D: 1.7, top: [[0, -0.42], [0.012, -0.355], [0.05, -0.295], [0.15, -0.195], [0.4, -0.005], [0.66, 0.175], [0.84, 0.295], [0.95, 0.42], [1.1, 0.66], [1.25, 0.83], [1.45, 0.945], [1.75, 1]], bot: [[0, -0.42], [0.012, -0.49], [0.05, -0.565], [0.14, -0.655], [0.32, -0.77], [0.6, -0.885], [1, -0.965], [1.5, -1]], win: { panes: [[[null, 0.32], [1.05, 0.31], [1.24, 0.73], [null, 0.75]], [[1.1, 0.31], [1.5, 0.31], [1.5, 0.7], [1.31, 0.73]]] } },
  prop: { D: 1.4, top: [[0, -0.05], [0.12, 0.05], [0.5, 0.2], [1.0, 0.36], [1.25, 0.62], [1.55, 0.92], [2.0, 1]], bot: [[0, -0.42], [0.12, -0.6], [0.5, -0.85], [1.1, -0.98], [1.6, -1]], wid: [[0, 0.32], [0.12, 0.45], [0.6, 0.72], [1.2, 0.93], [1.8, 1]], win: { z: [0.4, 0.86], posts: [[0, 0.2], [0.2, 0.56, 0, 0], [0.56, 0.84, 0.05, -0.1]] } },
};
/** which nose each type wears, where its own entry doesn't say */
const FAMILY = {
  gulf: /^(glf\d|ga[78]c|g280)$/, crj: /^(crj\w|cl60)$/, b777: /^(b77\w|b76\d|b74\w|dc10|md11)$/, b757: /^b75\d$/, a330: /^a3([034]\d|10)$/, a350: /^a35\w$/, falcon: /^(f2th|f900|fa[1256]\w|fa50)$/, challenger: /^(cl35|glex|gl\dt)$/,
  ejet: /^(e1[79]\w|e29\d|e1[34]5|e35l|e75\w|bcs\d|su95|dh8\w|at\d\d)$/, cessna: /^(c5\w\w|c6[58]\w|c25\w|c700|c750|be40|prm1|e55p|e50p|e550|e545|hdjt|pc24|h25\w|lj\d\d|ea50|astr|galx|g150|ww24)$/,
};
const noseOf = (sp) => Object.keys(FAMILY).find((k) => FAMILY[k].test(sp.id)) ?? sp.fus.nose ?? "airbus";

/** fuselage profile curves in metres, from a family nose or explicit knots */
function profiles(sp) {
  const f = sp.fus, R = f.H / 2, W = f.W / 2, D = f.H, nose = NOSES[noseOf(sp)], E = f.end ?? sp.L;
  const tl = f.tail ?? 3.3 * D; // tail cone length
  const [zt, zb, ew] = f.endZ ?? [0.75 * R, 0.25 * R, 0.12 * W];
  const top = f.top ?? [...nose.top.map(([a, z]) => [a * D, z * R]), [E - tl * 0.55, R], [E - tl * 0.18, lerp(R, zt, 0.35)], [E, zt]];
  const bot = f.bot ?? [...nose.bot.map(([a, z]) => [a * D, z * R]), [E - tl, -R], [E - tl * 0.72, -R * 0.84], [E - tl * 0.35, lerp(-R, zb, 0.62)], [E, zb]];
  // seen from above the nose is about as slim as from the side
  const nT = curve(nose.top), nB = curve(nose.bot), nw = nose.wid ?? [0, 0.015, 0.05, 0.12, 0.25, 0.45, 0.7, 1, 1.35, 1.75].map((a) => [a, a === 1.75 ? 1 : Math.min(0.995, 0.53 * (nT(a) - nB(a)))]);
  const wid = f.wid ?? [...nw.map(([a, w]) => [a * D, w * W]), [E - tl * 0.98, W], [E - tl * 0.6, W * 0.83], [E - tl * 0.25, W * 0.42], [E, ew]];
  // the very tip is round: a power curve up to the second knot that meets the rest without a kink
  const blunt = (K) => { const c = curve(K), [s0, v0] = K[0], s1 = K[1][0], v1 = K[1][1], m = (c(s1 * 1.5) - v1) / (s1 * 0.5), p = Math.min(0.9, Math.max(0.4, m * (s1 - s0) / (v1 - v0 || 1))); return (s) => (s <= s0 || s >= s1 ? c(s) : v0 + (v1 - v0) * ((s - s0) / (s1 - s0)) ** p); };
  return (f.start ?? 0) > 0 ? { top: curve(top), bot: curve(bot), wid: curve(wid), E } : { top: blunt(top), bot: blunt(bot), wid: blunt(wid), E };
}

/** curved winglets: resample the last wing section and the tip sections along a
 *  smooth path, each new section square to it */
function smoothTip(last, tip, n = 14) {
  const K = [last, ...tip], d = [0]; for (let i = 1; i < K.length; i++) d.push(d[i - 1] + Math.hypot(K[i].x - K[i - 1].x, K[i].z - K[i - 1].z));
  const f = (k, dv) => curve(K.map((q, i) => [d[i], q[k] ?? dv])), X = f("x"), Z = f("z"), S = f("s"), C = f("c"), T = f("t", 0.1), D = d.at(-1), out = [];
  for (let i = 1; i <= n; i++) {
    const u = D * (i / n), e = D * 0.02, tx = X(Math.min(D, u + e)) - X(u - e), tz = Z(Math.min(D, u + e)) - Z(u - e), l = Math.hypot(tx, tz) || 1;
    out.push({ x: X(u), z: Z(u), s: S(u), c: C(u), t: T(u), n: [-tz / l, 0, tx / l] });
  }
  return out;
}

/** lod 0 light, 1 full, 2 close-up */
export function buildAircraft(sp0, hi = 1) {
  if (sp0.make) return sp0.make(hi); // helicopters bring their own builder (helikit.mjs)
  const xh = hi === 2, sp = xh && sp0.wing?.tip?.length ? { ...sp0, wing: { ...sp0.wing, tip: smoothTip(sp0.wing.secs.at(-1), sp0.wing.tip) } } : sp0;
  const b = new Builder(), L = sp.L, Y = (s) => L / 2 - s, P = profiles(sp), f = sp.fus;
  const col = { body: WHITE, belly: hex("#e3e6e9"), tail: WHITE, wing: hex("#b4bac1"), engine: WHITE, stripe: hex("#5b6b80"), ...(sp.col || {}) };
  /** skin point at station s, angle th from the top (radians) */
  const skin = (s, th, off = 0) => {
    const zt = P.top(s), zb = P.bot(s), w = P.wid(s), zc = (zt + zb) / 2 + (f.waist ?? 0) * (zt - zb) / 2;
    const n = f.n ?? 1, c = Math.cos(th), sn = Math.sin(th), q = (v) => Math.sign(v) * Math.abs(v) ** n;
    return [(w + off) * q(sn), Y(s), zc + (c > 0 ? zt - zc + off : zc - zb + off) * q(c)];
  };
  // ── fuselage ──
  const belly = (f.belly ?? 128) * Math.PI / 180, seg = xh ? 60 : hi ? 28 : 10, ths = [];
  for (let i = 0; i < seg; i++) ths.push((i / seg) * 2 * Math.PI);
  if (hi) ths.push(belly - 0.006, belly + 0.006, 2 * Math.PI - belly - 0.006, 2 * Math.PI - belly + 0.006);
  ths.sort((p, q) => p - q);
  const st = [], N = xh ? 96 : hi ? 44 : 13;
  const nz = 1.9 * f.H, f0 = f.start ?? 0; // close up, the nose gets its own fine stations, so glass and seals lie on the skin
  for (let i = 0; i <= N; i++) { const u = i / N; if (xh && f.H < 8 && P.E > nz * 2) st.push(u < 0.55 ? f0 + nz * (u / 0.55) ** 1.25 : f0 + nz + (P.E - f0 - nz) * ((u - 0.55) / 0.45)); else st.push((f.start ?? 0) + (P.E - (f.start ?? 0)) * (hi ? (u < 0.5 ? 0.24 * (u / 0.5) ** 1.9 : 0.24 + 0.76 * ((u - 0.5) / 0.5) ** 0.92) : u ** 1.45)); }
  b.grid(st.map((s) => ths.map((t) => skin(s, t))), {
    wrapV: true, capEnd: true, capStart: P.wid(f.start ?? 0) > 0.02,
    styleAt: (i, j) => (ths[j] > belly && ths[j] < 2 * Math.PI - belly ? { c: col.belly, slot: SLOT.BELLY } : { c: col.body, slot: SLOT.BODY }),
  });
  if (f.exhaust && hi) b.with({ c: BLACK, mat: MAT.MATTE, flags: FLAG.DECAL }, () => b.poly(ths.filter((_, i) => i % 2 === 0).map((t) => { const p = skin(P.E, t, -f.exhaust); return [p[0], p[1] - 0.004, p[2]]; })));
  /** decal patch on the skin between four (s, th degrees) corners */
  const patch = (c4, n = 4, m = 3, off = 0.012) => {
    const G = [];
    for (let i = 0; i <= n; i++) { G.push([]); for (let j = 0; j <= m; j++) { const u = i / n, v = j / m; G[i].push(skin(lerp(lerp(c4[0][0], c4[1][0], u), lerp(c4[3][0], c4[2][0], u), v), lerp(lerp(c4[0][1], c4[1][1], u), lerp(c4[3][1], c4[2][1], u), v) * Math.PI / 180, off)); } }
    b.grid(G);
  };
  // angle whose skin height is z at station s
  const thAt = (s, z) => { let lo = 0.002, h2 = Math.PI - 0.002; for (let i = 0; i < 24; i++) { const m = (lo + h2) / 2; if (skin(s, m)[2] > z) lo = m; else h2 = m; } return lo; };
  // ── flight-deck windows: bands between two heights, split by posts. A point
  // is (q, z): distance aft of where the nose profile crosses z, and height ──
  const R0 = f.H / 2, ws = f.win ?? NOSES[noseOf(sp)].win;
  const zk = ws.m ? 1 : R0, qk = ws.m ? 1 : f.H, [zLo, zHi] = (ws.z ?? [0, 0]).map((z) => z * zk);
  let roof = -9; for (let i = 0; i <= 60; i++) roof = Math.max(roof, P.top(f.H * 3 * i / 60));
  const sAt = (z0) => { const z = Math.min(z0, roof - 0.003), dq = f.H * 0.05; let h2 = dq; while (h2 < f.H * 3 && P.top(h2) < z) h2 += dq; let lo = h2 - dq; for (let i = 0; i < 30; i++) { const m = (lo + h2) / 2; if (P.top(m) < z) lo = m; else h2 = m; } return h2; };
  // panes: corners (distance along, height) lower front, lower back, upper back,
  // upper front; the front pane's fore edge sits on the centre post
  const PI2 = Math.PI * 2, gap = ws.gap ?? Math.min(0.1, 0.05 + f.H * 0.012), mid = Math.min(0.055, gap * 0.6);
  /** distance behind the profile at which the skin at height z is `x` metres off the centreline: the edge of the centre post */
  const post = (z, x = ws.all ? 0 : mid) => { if (!x) return 0; const s0 = sAt(z); let lo = 0, h2 = f.H; for (let i = 0; i < 26; i++) { const m = (lo + h2) / 2; if (skin(s0 + m, thAt(s0 + m, z))[0] < x) lo = m; else h2 = m; } return h2; };
  for (const p of ws.panes ?? []) if (p.length !== 4) throw new Error(`${sp.id ?? ""} pane with ${p.length} corners: panes take 4`);
  const panes = ws.panes ? ws.panes.map((p) => p.map(([s, z]) => [s == null ? post(z * zk) : s * qk - sAt(z * zk), z * zk])) : ws.posts.map(([q0, q1, dl = 0, dh = 0], i) => {
    const a = i ? q0 * qk + gap / 2 : post((zLo + zHi) / 2), c = q1 * qk - gap / 2, k = i ? 0.5 : 0;
    return [[a, zLo + dl * R0 * k], [c, zLo + dl * R0], [c, zHi + dh * R0], [a, zHi + dh * R0 * k]];
  });
  if (panes.length) panes[0].front = true;
  if (ws.panes) for (const c of panes) c.abs = c.map(([q, z]) => sAt(z) + q); // measured panes have straight edges seen from the side
  /** a pane with rounded corners laid on the skin, grown by `grow` metres; the front one crowds its points
   *  toward the centre post, where the skin turns fastest */
  const pane = (c, grow, off, rings, per, band = false) => {
    const uv = (u0, v) => { const u = c.front ? u0 * Math.abs(u0) : u0, z = lerp(lerp(c[0][1], c[1][1], u), lerp(c[3][1], c[2][1], u), v); if (c.abs) { const [a0, a1, a2, a3] = c.abs; const zf = ws.all ? Math.max(c[0][1], lerp(c[0][1], c[3][1], v)) : z; return [lerp(c.front ? sAt(zf) + post(zf) : lerp(a0, a3, v), lerp(a1, a2, v), u) - sAt(z), z]; } return [lerp(c.front ? post(z) : lerp(c[0][0], c[3][0], v), lerp(c[1][0], c[2][0], v), u), z]; };
    const w = Math.hypot(c.abs && !c.front ? c.abs[1] - c.abs[0] : c[1][0] - c[0][0], 0.001) + 0.001, h = Math.abs(c[3][1] - c[0][1]) + 0.001, r = Math.min(0.075, w * 0.3, h * 0.24), G = [], rim = [];
    // quarter arcs joined by straight runs, both cut fine enough to follow the skin; a one-piece windshield keeps
    // its corners square on the centreline, where its two halves meet, or a notch shows in the middle of its edge;
    // so does the dark surround (band), which runs on from pane to pane
    const arcs = [0, 1, 2, 3].map((e) => {
      const rr = (c.front && ws.all && (e === 1 || e === 2)) || (band && !(c === panes.at(-1) && (e === 0 || e === 3))) ? 0.001 : r, cx = e === 0 || e === 3 ? w - rr : rr, cy = e < 2 ? h - rr : rr;
      return [0, 1, 2, 3].map((i) => [cx + Math.cos((e + i / 3) * Math.PI / 2) * (rr + grow), cy + Math.sin((e + i / 3) * Math.PI / 2) * (rr + grow)]);
    });
    for (let e = 0; e < 4; e++) {
      const p = arcs[e][3], q = arcs[(e + 1) % 4][0], n = Math.max(2, per);
      rim.push(...arcs[e]); for (let i = 1; i < n; i++) rim.push([lerp(p[0], q[0], i / n), lerp(p[1], q[1], i / n)]);
    }
    for (let k = 0; k <= rings; k++) {
      const row = [], t = k / rings;
      for (const [px, py] of rim) {
        const x = w / 2 + (px - w / 2) * t, y = h / 2 + (py - h / 2) * t;
        const lay = (x, y) => { // the seal beside the centre post is measured across the nose, so the post stays open down its whole length
          const [q0, z] = uv(x / w, y / h), q = c.front && !ws.all && x < 0 ? post(z, Math.max(0.004, mid + x)) : q0, st = sAt(z) + Math.max(q, 0); return skin(st, q < 1e-9 ? 0 : thAt(st, z), off); };
        let pt = lay(x, y);
        // on a flat roof a little more height is a long way round: walk the seal back until it is as wide there as elsewhere
        const x0 = Math.max(0, Math.min(w, x)), y0 = Math.max(0, Math.min(h, y)), d = Math.hypot(x - x0, y - y0);
        if (d > 1e-4) {
          const p0 = lay(x0, y0), far = (p) => Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) > d * 1.15;
          if (far(pt)) { let lo = 0, h2 = 1; for (let i = 0; i < 12; i++) { const m = (lo + h2) / 2; pt = lay(x0 + (x - x0) * m, y0 + (y - y0) * m); if (far(pt)) h2 = m; else lo = m; } }
        }
        row.push(pt);
      }
      G.push(row);
    }
    b.grid(G.reverse(), { wrapV: true });
  };
  if (ws.mask && hi) b.with({ c: hex(ws.mask), flags: FLAG.DECAL }, () => b.mirror(() => panes.forEach((c) => pane(c, gap * 0.9 * (ws.maskGrow ?? 1), 0.012, xh ? 6 : 2, xh ? 10 : 3, true)))); // dark surround
  if (xh) b.with({ c: hex("#565c64"), mat: MAT.MATTE, flags: FLAG.DECAL }, () => b.mirror(() => panes.forEach((c) => pane(c, 0.022, 0.018, 6, 10)))); // rubber seal
  b.with({ c: GLASSC, mat: MAT.GLASS, flags: FLAG.DECAL }, () => b.mirror(() => panes.forEach((c, i) => {
    if (hi) pane(c, 0, 0.024, xh ? 6 : 2, xh ? 10 : 3);
    else if (i < 2 || ws.all) { const G = [[c[0], c[3]], [c[1], c[2]]].map((e) => e.map(([q, z]) => { const st = sAt(z) + q; return skin(st, thAt(st, z), 0.016); })); b.grid(G); }
  })));
  if (xh && f.H > 1.9 && panes.length) b.with({ c: hex("#1b1e22"), mat: MAT.MATTE }, () => b.mirror(() => { // wipers, parked along the sill
    const [c] = panes, at = (u, v, o) => { const k = u * u, q = lerp(lerp(c[0][0], c[1][0], k), lerp(c[3][0], c[2][0], k), v), z = lerp(lerp(c[0][1], c[1][1], k), lerp(c[3][1], c[2][1], k), v), st = c.abs ? lerp(sAt(z) + post(z), lerp(c.abs[1], c.abs[2], v), k) : sAt(z) + q; return skin(st, thAt(st, z), o); };
    const run = (p, r) => { for (let i = 0; i < 6; i++) b.cyl(at(...p.map(([a, z]) => lerp(a, z, i / 6))), at(...p.map(([a, z]) => lerp(a, z, (i + 1) / 6))), r, 6); };
    run([[0.1, 0.4], [-0.08, 0.1], [0.03, 0.056]], 0.011); run([[0.14, 0.7], [0.07, 0.14], [0.05, 0.05]], 0.01); // arm, then blade
  }));
  // ── cabin windows ──
  const oval = (s, z, w, h, n, off = 0.014, sq) => { // each point set at its own height, so a big window keeps its shape on a squarish cabin
    const zc = Math.min(z, P.top(s) - h / 2 - 0.04), ring = (k) => Array.from({ length: n }, (_, i) => { const a = (i / n) * 2 * Math.PI + Math.PI / n, e = sq ?? (w <= 0.44 ? 0.82 : sp.engines?.some((q) => q.prop) ? 0.6 : 0.88), cx = Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** e, cz = Math.sign(Math.sin(a)) * Math.abs(Math.sin(a)) ** e, q = s + cx * k * w / 2; return skin(q, thAt(q, zc + cz * k * h / 2), off); });
    const R = ring(1), mid = ring(0)[0], bow = Math.hypot(...[0, 1, 2].map((i) => R.reduce((q, p) => q + p[i], 0) / n - mid[i])); // how far the skin bows out behind a flat pane
    if (!xh || (w < 0.4 && bow < 0.006)) b.poly(R); else b.grid([0, 0.35, 0.7, 1].map(ring).reverse(), { wrapV: true });
  };
  if (sp.rearGlass) { const [s0, s1, a] = sp.rearGlass, g = 0.03; if (hi) b.with({ c: hex("#565c64"), mat: MAT.MATTE, flags: FLAG.DECAL }, () => patch([[s0 - g, -a - 2], [s1 + g, -a * 0.86 - 2], [s1 + g, a * 0.86 + 2], [s0 - g, a + 2]], 6, xh ? 22 : 8, 0.012)); b.with({ c: GLASSC, mat: MAT.GLASS, flags: FLAG.DECAL }, () => patch([[s0, -a], [s1, -a * 0.86], [s1, a * 0.86], [s0, a]], hi ? 6 : 2, xh ? 22 : hi ? 8 : 4, 0.02)); } // the back window of a high-wing single
  const wins = sp.windows ? [].concat(sp.windows) : [];
  // a door or exit inside a row of windows is centred on one of them, which is its window too; a window its edge would cut is left out
  const at = (w) => { const n = w.n ?? Math.round((w.s1 - w.s0) / w.pitch) + 1; return Array.from({ length: n }, (_, i) => n > 1 ? lerp(w.s0, w.s1, i / (n - 1)) : w.s0).filter((q) => !w.skip?.some(([a, c]) => q > a && q < c)); };
  const inDoor = (w, d) => (!w.side || !d.side || w.side === d.side) && w.z > d.z0 && w.z < d.z1, doors = (sp.doors || []).map((d) => {
    let s = d.s, win = false;
    for (const w of wins) if (inDoor(w, d)) { const q = at(w), near = q.reduce((m, v) => Math.abs(v - s) < Math.abs(m - s) ? v : m, 1e9); if (Math.abs(near - s) < d.w / 2) { win = true; if (q.length > 7) s = near; } }
    return { ...d, s, win };
  });
  b.mirror((sg) => {
    for (const w of wins) {
      if (w.side && w.side !== sg) continue;
      if (hi) {
        const row = at(w); for (const s of row) {
          if (row.length > 7 && doors.some((d) => (!d.side || d.side === sg) && inDoor(w, d) && Math.abs(Math.abs(s - d.s) - d.w / 2) < w.w * 0.62)) continue;
          b.with({ c: hex("#8a9098"), mat: MAT.METAL, flags: FLAG.DECAL }, () => w.frame !== false && oval(s, w.z, w.w * 1.22, w.h * 1.18, xh ? 20 : 10, 0.010, w.e));
          if (xh && w.frame === false) b.with({ c: hex("#c4c9cf"), flags: FLAG.DECAL }, () => oval(s, w.z, w.w * 1.3, w.h * 1.24, 18, 0.008));
          b.with({ c: GLASSC, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => oval(s, w.z, w.w, w.h, xh ? 18 : 10, 0.018, w.e));
        }
      } else {
        const a = thAt((w.s0 + w.s1) / 2, w.z + w.h * 0.35) * 180 / Math.PI, c = thAt((w.s0 + w.s1) / 2, w.z - w.h * 0.35) * 180 / Math.PI;
        b.with({ c: hex("#5d6875"), mat: MAT.WINDOW, flags: FLAG.DECAL }, () => patch([[w.s0, a], [w.s1, a], [w.s1, c], [w.s0, c]], 3, 1, 0.02));
      }
    }
    if (hi) for (const d of doors) {
      if (d.side && d.side !== sg) continue;
      const g = L < 9 ? 0.014 : 0.035, a = (z) => thAt(d.s, z) * 180 / Math.PI, r = (P.top(d.s) - P.bot(d.s)) / 2;
      const w = d.w, h = d.z1 - d.z0, cr = Math.min(0.17, w * 0.24, h * 0.2), nr = xh ? 5 : 2, ns = xh ? 14 : 5;
      const rim = (k) => { // the door's outline, k metres inside the opening, following the skin
        const pts = [], R = cr - k, put = (x, z) => pts.push(skin(d.s + x, thAt(d.s + x, z), 0.012));
        for (let e = 0; e < 4; e++) {
          const cx = (e === 0 || e === 3 ? 1 : -1) * (w / 2 - cr), cz = (d.z0 + d.z1) / 2 + (e < 2 ? 1 : -1) * (h / 2 - cr);
          for (let i = 0; i <= nr; i++) { const t = (e + i / nr) * Math.PI / 2; put(cx + Math.cos(t) * R, cz + Math.sin(t) * R); }
          const [dx, dz, l] = e === 0 ? [-1, 0, w - 2 * cr] : e === 1 ? [0, -1, h - 2 * cr] : e === 2 ? [1, 0, w - 2 * cr] : [0, 1, h - 2 * cr], t = (e + 1) * Math.PI / 2, m = e % 2 ? ns : 2;
          for (let i = 1; i < m; i++) put(cx + Math.cos(t) * R + dx * l * i / m, cz + Math.sin(t) * R + dz * l * i / m);
        }
        return pts;
      };
      b.with({ c: LINE, flags: FLAG.DECAL }, () => b.grid([rim(g), rim(0)], { wrapV: true }));
      if (xh) { // handle, and the small window airliner doors have
        const zm = lerp(d.z0, d.z1, 0.5), hk = L < 9 ? 0.45 : 1, hs = d.s + d.w * (L < 9 ? 0.4 : 0.22), hr = L < 9 ? d.z0 + (d.z1 - d.z0) * 0.44 : zm, h0 = a(hr - 0.05 * hk), h1 = a(hr + 0.05 * hk); // by height, because on a boxy body the angle jumps on a flat side
        b.with({ c: hex("#6d747c"), mat: MAT.METAL, flags: FLAG.DECAL }, () => patch([[hs - 0.11 * hk, h0], [hs + 0.11 * hk, h0], [hs + 0.11 * hk, h1], [hs - 0.11 * hk, h1]], 1, 1, 0.016));
        if (sp.fus.H > 3 && d.w > 0.6 && !d.win) b.with({ c: GLASSC, mat: MAT.WINDOW, flags: FLAG.DECAL }, () => oval(d.s, lerp(d.z0, d.z1, 0.74), 0.16, 0.24, 14, 0.018));
      }
    }
    // cheat line along the cabin, recoloured by a livery
    if (sp.stripe) for (const q of sp.stripe) {
      const a = (z, s) => thAt(s, z) * 180 / Math.PI, n = xh ? 72 : hi ? 16 : 5;
      b.with({ c: q.c ?? col.stripe, slot: SLOT.STRIPE, flags: FLAG.DECAL }, () => {
        const G = [];
        for (let i = 0; i <= n; i++) { const u = i / n, s = lerp(q.s0, q.s1, u), z = lerp(q.z0, q.z1, u), w = q.w * (q.taper ? 1 - 0.75 * (1 - u) : 1); G.push([z + w / 2, z, z - w / 2].map((zz) => skin(s, a(zz, s) * Math.PI / 180, xh ? 0.012 : 0.009))); }
        b.grid(G);
      });
    }
  });
  // ── wing-to-body fairing ──
  if (sp.fairing) {
    const q = sp.fairing, n = xh ? 34 : hi ? 14 : 5, m = xh ? 30 : hi ? 14 : 6, G = [];
    for (let i = 0; i <= n; i++) {
      const u = i / n, s = lerp(q.s0, q.s1, u), e = Math.sin(Math.PI * Math.min(1, Math.max(0, u))) ** 0.45, sh = q.pod ? Math.min(1, u / 0.09, (1 - u) / 0.3) ** 0.55 : 1; G.push([]);
      for (let j = 0; j <= m; j++) { const a = lerp(-Math.PI / 2, Math.PI / 2, j / m), k = Math.sign(Math.sin(a)) * Math.abs(Math.sin(a)) ** 0.8; G[i].push([k * q.w / 2 * (q.pod ? lerp(0.12, 1, sh) : lerp(0.55, 1, e)), Y(s), q.zTop - (q.zTop - q.zBot) * (q.pod ? lerp(0.02, 1, sh) : lerp(0.35, 1, e)) * Math.abs(Math.cos(a)) ** 0.62]); }
    }
    b.with({ c: col.belly, slot: SLOT.BELLY }, () => b.grid(G, { rev: true })); // skin faces out
  }
  // ── lifting surfaces ──
  const secOf = (w) => ({ p: [w.x, Y(w.s), w.z], chord: w.c, t: w.t ?? 0.11, n: w.n, camber: w.cam });
  const wingAt = (secs, x) => { // interpolated section at span x
    let i = 0; while (i < secs.length - 2 && x > secs[i + 1].x) i++;
    const A = secs[i], B = secs[i + 1], u = (x - A.x) / (B.x - A.x || 1);
    return { s: lerp(A.s, B.s, u), c: lerp(A.c, B.c, u), z: lerp(A.z, B.z, u), t: lerp(A.t ?? 0.11, B.t ?? 0.11, u) };
  };
  const upper = (secs, x, xc, off = 0.012, sgn = 1) => {
    const q = wingAt(secs, x), th = 5 * (0.2969 * Math.sqrt(xc) - 0.126 * xc - 0.3516 * xc * xc + 0.2843 * xc ** 3 - 0.1036 * xc ** 4);
    return [x, Y(q.s + xc * q.c), q.z + q.c * (sgn * th * q.t + 0.012 * 4 * xc * (1 - xc)) + sgn * off];
  };
  const pts = xh ? 15 : hi ? 9 : 3;
  const w = sp.wing;
  b.mirror((sg) => {
    // wing: bare-metal leading edge, grey box
    b.with({ c: col.wing, mat: MAT.PAINT }, () => b.wing([...w.secs, ...(w.tip || [])].map(secOf), {
      pts, styleAt: hi ? (i, j) => (i >= w.secs.length && w.tipSlot ? { c: w.tipColor ?? col.tail, slot: w.tipSlot, mat: MAT.PAINT } : w.bareLE !== false && Math.abs(j - pts) <= (xh ? 3 : 2) ? { c: BARE, mat: MAT.METAL } : null) : null,
    }));
    if (hi) {
      const strip = (x0, x1, c0, c1, c = LINE, wd = 0.035) => { const n = 6, G = []; for (let i = 0; i <= n; i++) { const x = lerp(x0, x1, i / n), xc = lerp(c0, c1, i / n), k = wd / wingAt(w.secs, x).c; G.push([upper(w.secs, x, xc), upper(w.secs, x, xc + k)]); } b.with({ c, flags: FLAG.DECAL }, () => b.grid(G)); };
      const cut = (x, c0, c1) => { const G = []; for (let i = 0; i <= 4; i++) { const xc = lerp(c0, c1, i / 4); G.push([upper(w.secs, x, xc), upper(w.secs, x + 0.035, xc)]); } b.with({ c: LINE, flags: FLAG.DECAL }, () => b.grid(G)); };
      for (const q of w.flaps || []) { strip(q.x0, q.x1, q.c ?? 0.74, q.c1 ?? q.c ?? 0.74); cut(q.x0, q.c ?? 0.74, 0.985); cut(q.x1, q.c1 ?? q.c ?? 0.74, 0.985); }
      if (w.slats) strip(w.slats[0], w.slats[1], w.slatC ?? 0.13, w.slatC ?? 0.13);
      for (const x of w.fences || []) { // flap track fairings: long canoes hanging under the trailing edge
        const q = wingAt(w.secs, x), r = Math.min(0.24, 0.032 * q.c + 0.05);
        if (xh) b.with({ c: col.wing }, () => b.lathe([x, Y(q.s + q.c * 0.42), q.z - q.c * 0.045], [0, -1, -0.05], [[0, 0.01], [q.c * 0.06, r * 0.42], [q.c * 0.16, r * 0.78], [q.c * 0.3, r], [q.c * 0.46, r * 0.86], [q.c * 0.62, r * 0.48], [q.c * 0.76, 0.02]], 18, { squash: [0.8, 1.5] }));
        else b.with({ c: col.wing }, () => b.lathe([x, Y(q.s + q.c * 0.55), q.z - q.c * 0.05], [0, -1, -0.06], [[0, 0], [q.c * 0.1, 0.12], [q.c * 0.35, 0.17], [q.c * 0.58, 0.02]], 8));
      }
      if (xh) {
        // spoiler panels ahead of the flaps, on the upper skin
        for (const q of (w.flaps || []).slice(0, 2)) { const c0 = (q.c1 ?? q.c ?? 0.74) - 0.115, c1 = (q.c1 ?? q.c ?? 0.74) - 0.012, n = Math.max(1, Math.round((q.x1 - q.x0) / 1.9)); if (sp.L > 14 && q.x1 - q.x0 > 1.2) { strip(q.x0 + 0.15, q.x1 - 0.15, c0, c0, LINE, 0.022); for (let i = 0; i <= n; i++) cut(lerp(q.x0 + 0.15, q.x1 - 0.18, i / n), c0, c1); } }
        // static wicks on the outer trailing edge; light grey, since dark ones line up edge-on into a jagged black line
        const e = w.secs.at(-1); b.with({ c: hex("#9ba1a8"), mat: MAT.MATTE }, () => { for (let i = 0; i < 4; i++) { const x = lerp(e.x * 0.72, e.x * 0.985, i / 3), q = wingAt(w.secs, x), p = [x, Y(q.s + q.c * 0.99), q.z]; b.cyl(p, add(p, [0.02, -Math.min(0.15, sp.L * 0.006), -0.01]), 0.006, 4, false); } });
      }
    }
    // tailplane
    const h0 = sp.htail && { ...sp.htail }, x0 = h0?.secs[0].x, h = x0 > 0.03 && x0 < 0.8 ? { ...h0, secs: [{ ...h0.secs[0], x: 0.01 }, ...h0.secs] } : h0; // carried through to the centreline, so it always meets the fin or the body
    // the baked shade sits on the corners: on a tailplane that spans from fin to fin, corners a hand's breadth out keep the dark near the fins
    if (hi && h?.even) { const S = []; h.secs.forEach((a, i) => { S.push(a); const z = h.secs[i + 1], g = z ? z.x - a.x : 0; if (g > 0.6) for (const u of [Math.min(0.3 / g, 0.25), 0.5, 1 - Math.min(0.3 / g, 0.25)]) S.push({ ...a, x: lerp(a.x, z.x, u), s: lerp(a.s, z.s, u), c: lerp(a.c, z.c, u), z: lerp(a.z, z.z, u), t: lerp(a.t, z.t, u) }); }); h.secs = S; }
    if (h) b.with({ c: h.slot ? col.tail : col.wing, slot: h.slot || 0 }, () => b.wing(h.secs.map(secOf), { pts: xh ? 12 : hi ? 7 : 3, camber: 0, styleAt: hi && h.bareLE !== false ? (i, j) => (Math.abs(j - (xh ? 12 : 7)) <= (xh ? 2 : 1) ? { c: BARE, mat: MAT.METAL } : null) : null }));
    if (hi && h) { const a = h.secs[0], z = h.secs[h.secs.length - 1], n = 5, G = []; for (let i = 0; i <= n; i++) { const x = lerp(lerp(a.x, z.x, 0.12), z.x * 0.97, i / n), q = wingAt(h.secs, x), k = 0.03 / q.c; G.push([upper(h.secs, x, 0.7, 0.004), upper(h.secs, x, 0.7 + k, 0.004)]); } b.with({ c: LINE, flags: FLAG.DECAL }, () => b.grid(G)); }
    // navigation lights: red left, green right, white at the tail
    const T = (w.tip?.length ? w.tip : w.secs).at(-1);
    b.with({ mat: MAT.LIGHT, c: sg > 0 ? hex("#2dff6a") : hex("#ff3b30") }, () => b.ball(T.x < 0.1 ? skin(T.s, 1.5, 0).map((q, k) => (k ? q : Math.abs(q))) : [T.x + 0.02, Y(T.s + T.c * 0.25), T.z], xh ? Math.min(0.055, L * 0.0016) : hi ? L * 0.0022 : L * 0.004, xh ? 12 : hi ? 6 : 4));
  });
  // a single jet's body ends in its exhaust, so its white light sits on the fin's trailing edge instead
  const finLight = sp.finLight && sp.fin ? (() => { const q = sp.fin.secs, a = q.at(-2) ?? q[0]; return [0, Y(a.s + a.c) - 0.01, a.z]; })() : null;
  b.with({ mat: MAT.LIGHT, c: hex("#ffffff") }, () => b.ball(finLight ?? [0, Y(P.E) - 0.02, (P.top(P.E) + P.bot(P.E)) / 2], xh ? Math.min(0.045, L * 0.0015) : L * 0.002, xh ? 10 : 4));
  // ── fin: sections stacked in z, thickness across x ──
  const fin = (q, x = 0, cant = 0) => {
    const secs = q.secs.map((v) => ({ p: [x + (v.x ?? 0) + Math.sin(cant) * (v.z - q.secs[0].z), Y(v.s), v.z], chord: v.c, t: v.t ?? 0.1, n: [1, 0, 0], camber: 0 }));
    if (xh && secs.length > 1) { // round the tip off instead of cutting it flat
      const e = secs.at(-1), d = secs.at(-2), k = Math.min(0.12, e.chord * 0.06), up = Math.sign(e.p[2] - d.p[2]) || 1;
      for (const [u, c, t] of [[0.5, 0.97, 0.86], [0.85, 0.9, 0.55], [1, 0.8, 0.12]]) secs.push({ ...e, p: [e.p[0], e.p[1] - e.chord * (1 - c) * 0.75, e.p[2] + up * k * u], chord: e.chord * c, t: e.t * t });
    }
    b.with({ c: col.tail, slot: SLOT.TAIL }, () => b.wing(secs, { pts: xh ? 13 : hi ? 7 : 3, camber: 0 }));
    if (hi && q.rudder !== false) for (const side of [1, -1]) b.at({ p: [x, 0, 0], x: [side, 0, 0] }, () => {
      const A = q.secs[0], Z = q.secs.at(-1), G = [], top = !x && sp.bullet && sp.bullet.z < Z.z + 0.05 && sp.bullet.z > lerp(A.z, Z.z, 0.6) ? sp.bullet.z - sp.bullet.r * 0.7 : lerp(A.z, Z.z, 0.97);
      // the hinge is one straight line, whatever the leading edge does
      const edge = (z) => { let k = 0; while (k < q.secs.length - 2 && z > q.secs[k + 1].z) k++; const a = q.secs[k], c = q.secs[k + 1], v = (z - a.z) / (c.z - a.z); return lerp(a.s, c.s, v) + lerp(a.c, c.c, v) * (q.hinge ?? 0.7); }, za = lerp(A.z, Z.z, 0.35), zb = lerp(A.z, top, 0.96), ea = edge(za), eb = edge(zb);
      for (let i = 0; i <= 5; i++) {
        const z = lerp(lerp(A.z, Z.z, 0.12), top, i / 5); let k = 0; while (k < q.secs.length - 2 && z > q.secs[k + 1].z) k++;
        const a = q.secs[k], c = q.secs[k + 1], v = (z - a.z) / (c.z - a.z), s = lerp(a.s, c.s, v), ch = lerp(a.c, c.c, v), t = lerp(a.t ?? 0.1, c.t ?? 0.1, v), xc = Math.min(0.97, Math.max(0.3, (ea + (eb - ea) * (z - za) / (zb - za) - s) / ch));
        const th = (e) => 5 * (0.2969 * Math.sqrt(e) - 0.126 * e - 0.3516 * e * e + 0.2843 * e ** 3 - 0.1036 * e ** 4) * t * ch + 0.006;
        const xo = th(xc) + side * Math.sin(cant) * (z - A.z); G.push([[xo, Y(s + ch * xc), z], [xo, Y(s + ch * xc + 0.035), z]]);
      }
      b.with({ c: LINE, flags: FLAG.DECAL }, () => b.grid(G));
    });
  };
  if (sp.fin) fin(sp.fin);
  if (sp.fins) for (const q of sp.fins) b.mirror(() => fin(q, q.x, q.cant || 0));
  if (sp.dorsal) b.with({ c: col.body, slot: SLOT.BODY }, () => { const q = sp.dorsal, n = 6; for (const sg of [1, -1]) { const G = []; for (let i = 0; i <= n; i++) { const u = i / n, s = lerp(q.s0, q.s1, u), zt = lerp(q.z0, q.z1, q.flat ? u : u ** 1.6); G.push([[0, Y(s), zt], [sg * q.w * (0.35 + 0.65 * u), Y(s), P.top(s) - 0.12]]); } b.grid(G); } });
  if (sp.bullet) { const q = sp.bullet; b.with({ c: col.tail, slot: SLOT.TAIL }, () => b.lathe([0, Y(q.s0), q.z], [0, -1, 0], [[0, 0], [0.04, 0.35], [0.14, 0.72], [0.35, 1], [0.7, 0.7], [1, 0.05]].map(([a, r]) => [a * (q.s1 - q.s0), r * q.r]), xh ? 28 : hi ? 12 : 6)); }
  // ── engines ──
  for (const e of sp.engines || []) {
    const put = () => (e.prop ? turboprop(b, e, Y, hi, col) : fanjet(b, e, Y, hi, col, P));
    if (e.x) b.mirror(put); else put();
  }
  for (const x of sp.extra || []) x({ b, Y, skin, thAt, hi, col, P, patch });
  if (xh && sp.wing.secs.at(-1).x > 1) {
    const blade = (s, up, h, c) => { const z = up ? P.top(s) - 0.02 : P.bot(s) + 0.02, g = up ? 1 : -1; b.with({ c: col.body === WHITE ? hex("#dfe2e6") : col.belly }, () => b.wing([{ p: [0, Y(s), z], chord: c, t: 0.09, n: [1, 0, 0] }, { p: [0, Y(s + c * 0.45), z + g * h], chord: c * 0.5, t: 0.08, n: [1, 0, 0] }], { pts: 6, camber: 0 })); };
    const big = f.H > 3, k = Math.min(1, f.H / 3.4), S0 = f.start ?? 0;
    if (L > 11) { blade(Math.max(L * 0.2, ...panes.flat().map(([q, z]) => sAt(z) + q + 0.9)), true, 0.34 * k, 0.4 * k); blade(L * 0.46, true, 0.34 * k, 0.4 * k); blade(L * 0.27, false, 0.3 * k, 0.36 * k); if (big) blade(L * 0.66, false, 0.3 * k, 0.36 * k); }
    // red beacons above and below
    const bs = sp.beacon ?? L * 0.4; if (bs) b.with({ c: hex("#c4252b"), mat: MAT.GLASS }, () => { b.lathe([0, Y(bs), P.top(bs) - 0.01], [0, 0, 1], [[0, 0.09 * k], [0.06 * k, 0.085 * k], [0.12 * k, 0.045 * k], [0.13 * k, 0]], 14); if (L > 11) b.lathe([0, Y(bs), P.bot(bs) + 0.01], [0, 0, -1], [[0, 0.09 * k], [0.06 * k, 0.085 * k], [0.12 * k, 0.045 * k], [0.13 * k, 0]], 14); });
    // pitot probes either side of the nose
    if (L > 11 && !sp.engines?.some((e) => e.prop && !e.x)) b.mirror(() => { const s = S0 + f.H * 0.62, th = 1.62, p = skin(s, th, 0), o = skin(s, th, 0.11 * k + 0.03); b.with({ c: hex("#8d949c"), mat: MAT.METAL }, () => { b.cyl(p, o, 0.014, 6, false); b.cyl(o, add(o, [0, 0.2 * k, 0]), 0.011, 6); }); });
    // auxiliary power unit exhaust in the tail cone
    if (big && !f.exhaust && !sp.engines?.some((e) => !e.x && !e.prop)) { const z = (P.top(P.E) + P.bot(P.E)) / 2, r = Math.min(P.top(P.E) - P.bot(P.E), 2 * P.wid(P.E)) * 0.42; if (r > 0.04) { b.with({ c: hex("#6a645d"), mat: MAT.METAL }, () => b.lathe([0, Y(P.E), z], [0, -1, 0], [[-0.05, r * 1.12], [0.08, r], [0.08, r * 0.86], [-0.12, r * 0.8]], 20)); b.with({ c: hex("#141312"), mat: MAT.MATTE }, () => b.lathe([0, Y(P.E - 0.1), z], [0, -1, 0], [[0.12, r * 0.86], [0.12, 0]], 20)); } }
  }
  // piston singles breathe through two openings beside the spinner
  const pe = sp.engines?.find((e) => e.prop && !e.x);
  if (hi && pe && f.start > 0 && L < 9.6) {
    const n = xh ? 20 : 10, w = P.wid(f.start), h = (P.top(f.start) - P.bot(f.start)) / 2, zc = lerp((P.top(f.start) + P.bot(f.start)) / 2, pe.z, 0.4), x0 = Math.max(pe.spin.r + 0.09, w * 0.6);
    const ring = (kw, y) => Array.from({ length: n }, (_, i) => { const a = (i / n) * 2 * Math.PI; return [x0 + Math.cos(a) * (w - x0) * 0.74 * kw, Y(f.start) + y, zc + Math.sin(a) * h * 0.34 * kw]; });
    b.mirror(() => {
      b.with({ c: hex("#101214"), mat: MAT.MATTE }, () => b.poly(ring(1, 0.008)));
      if (xh) b.with({ c: col.body, slot: SLOT.BODY }, () => b.grid([ring(1.16, 0), ring(1.1, 0.018), ring(1, 0.014)], { wrapV: true }));
    });
  }
  // ── landing gear (ground only) ──
  if (hi && sp.gear) b.with({ flags: FLAG.GEAR }, () => {
    const wheel = (x, s, z, r, wd, out) => { // tyre with a rounded shoulder, rim, hub
      const T = [[-0.5, 0.56], [-0.5, 0.8], [-0.44, 0.92], [-0.3, 0.985], [0, 1], [0.3, 0.985], [0.44, 0.92], [0.5, 0.8], [0.5, 0.56]].map(([a, q]) => [a * wd, q * r]);
      b.with({ c: hex("#17191c"), mat: MAT.TYRE }, () => b.lathe([x, Y(s), z], [1, 0, 0], T, 30));
      for (const g of [1, -1]) {
        b.with({ c: hex("#c9ced4"), mat: MAT.METAL }, () => b.lathe([x, Y(s), z], [g, 0, 0], [[0.48 * wd, 0.57 * r], [0.4 * wd, 0.52 * r], [0.26 * wd, 0.44 * r], [0.24 * wd, 0.24 * r], [0.42 * wd, 0.2 * r], [0.44 * wd, 0]], 22));
        b.with({ c: hex("#3a3e44"), mat: MAT.MATTE }, () => { for (let i = 0; i < 9; i++) { const a = (i / 9) * 2 * Math.PI, p = [x + g * wd * 0.262, Y(s) + Math.cos(a) * r * 0.34, z + Math.sin(a) * r * 0.34]; b.lathe(p, [g, 0, 0], [[0, r * 0.055], [0.002, 0]], 7); } });
      }
    };
    const leg = (x, s, zTop, zg, r, wd, n, tr = 1) => {
      if (r < 0.05) return; // only marks where the ground is, for craft that draw their own legs
      if (xh) {
        const zA = zg + r, zM = lerp(zA, zTop, 0.45), R = r * 0.21, span = n > 1 ? wd * 2.2 * (n - 1) : wd * 1.3, nose = Math.abs(x) < 0.01;
        b.with({ c: hex("#d5d9de") }, () => { b.cyl([x, Y(s), zTop], [x, Y(s), zM], R, 18); b.cyl([x, Y(s), zM + 0.02], [x, Y(s), zM - r * 0.12], R * 1.22, 18); });
        b.with({ c: hex("#e4e8ec"), mat: MAT.METAL }, () => b.cyl([x, Y(s), zM], [x, Y(s), zA], R * 0.68, 16));
        b.with({ c: hex("#aab0b7"), mat: MAT.METAL }, () => { // axle, scissor links, side and drag braces
          for (let k = 0; k < tr; k++) { const so = s + (tr > 1 ? (k - (tr - 1) / 2) * r * 2.4 : 0); b.cyl([x - span / 2, Y(so), zA], [x + span / 2, Y(so), zA], R * 0.5, 12); }
          if (tr > 1) b.cyl([x, Y(s - r * 1.2 * (tr - 1)), zA], [x, Y(s + r * 1.2 * (tr - 1)), zA], R * 0.72, 12);
          const kn = [x, Y(s + R * 3.4), (zM + zA) / 2 + r * 0.05]; b.cyl([x, Y(s + R), zM - r * 0.05], kn, R * 0.26, 8); b.cyl(kn, [x, Y(s + R * 0.8), zA + r * 0.15], R * 0.26, 8);
          b.cyl([x, Y(s), zM + (zTop - zM) * 0.12], nose ? [x, Y(s + (zTop - zM) * 0.95), zTop] : [x - (zTop - zM) * 0.7, Y(s), zTop + r * 0.1], R * 0.42, 10);
        });
        b.with({ c: hex("#2b2e33"), mat: MAT.MATTE }, () => b.cyl([x + R * 1.05, Y(s - R * 0.6), zTop], [x + R * 0.9, Y(s - R * 0.5), zA + r * 0.1], R * 0.1, 5, false)); // brake line
        b.with({ c: col.belly }, () => { // gear doors
          if (nose) b.mirror(() => b.box(r * 1.35, Y(s) - r * 0.5, zTop - r * 0.4, 0.028, r * 2.7, r * 1.15)); else b.box(x + R * 1.9, Y(s), lerp(zM, zTop, 0.52), 0.035, r * 1.7, (zTop - zM) * 0.96);
        });
        for (let k = 0; k < tr; k++) for (let i = 0; i < n; i++) wheel(x + (n > 1 ? (i - (n - 1) / 2) * wd * 2.2 : 0), s + (tr > 1 ? (k - (tr - 1) / 2) * r * 2.4 : 0), zA, r, wd);
        return;
      }
      b.with({ c: BARE, mat: MAT.METAL }, () => {
        b.cyl([x, Y(s), zTop], [x, Y(s), zg + r], r * 0.2, 6); const w2 = n > 1 ? wd * 1.1 * (n - 1) : 0, l2 = r * 1.2 * (tr - 1);
        for (let k = 0; k < tr && w2; k++) { const so = s + (tr > 1 ? (k - (tr - 1) / 2) * r * 2.4 : 0); b.cyl([x - w2, Y(so), zg + r], [x + w2, Y(so), zg + r], r * 0.16, 5, false); }
        if (tr > 1) b.cyl([x, Y(s - l2), zg + r], [x, Y(s + l2), zg + r], r * 0.2, 5, false);
      });
      for (let k = 0; k < tr; k++) for (let i = 0; i < n; i++) {
        const xo = x + (n > 1 ? (i - (n - 1) / 2) * wd * 2.2 : 0), so = s + (tr > 1 ? (k - (tr - 1) / 2) * r * 2.4 : 0);
        b.with({ c: BLACK, mat: MAT.MATTE }, () => b.cyl([xo - wd / 2, Y(so), zg + r], [xo + wd / 2, Y(so), zg + r], r, 12));
        b.with({ c: LIGHT }, () => b.cyl([xo - wd * 0.52, Y(so), zg + r], [xo + wd * 0.52, Y(so), zg + r], r * 0.5, 8));
      }
    };
    const g = sp.gear;
    leg(0, g.nose[0], P.bot(g.nose[0]) + 0.2, g.z, g.nose[1], g.nose[1] * 0.55, g.nose[2] ?? 2);
    b.mirror(() => { for (const m of g.main) if (m[5] != null && m[1] > P.wid(m[0]) * 0.95 && (xh || !w.secs[1] || w.secs.at(-1).x < 0.1)) { const hw = P.wid(m[0]) * 0.7, z = m[5] + 0.12; b.with({ c: hex("#d5d9de") }, () => b.cyl([hw, Y(m[0]), Math.max(z, P.bot(m[0]) + 0.15)], [m[1], Y(m[0]), m[5] - 0.02], m[2] * 0.22, xh ? 14 : 6)); }
      for (const m of g.main) leg(m[1], m[0], m[5] ?? wingAt(w.secs, Math.max(w.secs[0].x, m[1])).z, g.z, m[2], m[2] * 0.62, m[3] ?? 2, m[4] ?? 1); });
  });
  return b;
}

/** turbofan nacelle: {x, s0, s1, z, D, kind:"wing"|"body", pylon...} */
function fanjet(b, e, Y, hi, col, P) {
  const xh = hi === 2, R = e.D / 2, len = e.s1 - e.s0, x = e.x || 0, seg = xh ? 60 : hi ? 26 : 9, O = [x, Y(e.s0), e.z], aft = [0, -1, 0];
  const body = e.kind !== "wing";
  const outer = body
    ? [[0.03, 0.86], [0.1, 0.95], [0.28, 1], [0.5, 1], [0.75, 0.93], [1, e.tailR ?? 0.7]]
    : [[0.03, 0.87], [0.1, 0.955], [0.3, 1], [0.55, 0.985], [0.8, 0.9], [1, 0.78]];
  if (xh) { const c = curve(outer); outer.length = 0; for (let i = 0; i <= 22; i++) { const a = lerp(0.03, 1, (i / 22) ** 1.15); outer.push([a, c(a)]); } }
  b.with({ c: col.engine, slot: SLOT.ENGINE }, () => b.lathe(O, aft, outer.map(([a, r]) => [a * len, r * R]), seg, { squash: e.squash }));
  // bare-metal inlet lip rolling into a dark duct
  b.with({ c: BARE, mat: MAT.METAL }, () => b.lathe(O, aft, (xh ? [[0.07, 0.76], [0.045, 0.761], [0.025, 0.768], [0.01, 0.78], [0.002, 0.795], [0, 0.808], [0.002, 0.822], [0.009, 0.838], [0.02, 0.852], [0.032, 0.8625]] : [[0.07, 0.76], [0.02, 0.77], [0, 0.805], [0.006, 0.84], [0.032, 0.862]]).map(([a, r]) => [a * len, r * R]), seg, { squash: e.squash }));
  b.with({ c: hex("#5a6068"), mat: MAT.MATTE }, () => b.lathe(O, aft, [[0.07, 0.76], [0.2, 0.78], [0.26, 0.78]].map(([a, r]) => [a * len, r * R]), seg));
  const fy = 0.24 * len, nb = hi ? 22 : 0;
  b.with({ c: hex("#1b1e23"), mat: MAT.MATTE }, () => b.lathe(O, aft, [[fy + 0.02, 0], [fy + 0.02, 0.78 * R]], hi ? 22 : 9));
  if (xh) {
    // wide-chord fan: each blade twists from root to tip and curves back
    const nf = e.fan ?? (R > 1.4 ? 20 : R > 0.9 ? 22 : 24), hub = 0.25, rows = 6;
    b.with({ c: hex("#5b636e"), mat: MAT.METAL }, () => {
      for (let i = 0; i < nf; i++) {
        const G = [];
        for (let q = 0; q <= rows; q++) { const u = q / rows, r = lerp(hub, 0.755, u), a = (i / nf) * 2 * Math.PI + 0.16 * Math.sin(u * 2.6), tw = lerp(0.55, 1.12, u), w = lerp(0.15, 0.235, u) * R; const pt = (g) => { const t = a + g * w * Math.sin(tw) / (r * R), y = Y(e.s0) - fy + 0.02 - g * w * Math.cos(tw) + 0.05 * R * u * u; return [x + Math.cos(t) * r * R, y, e.z + Math.sin(t) * r * R]; }; G.push([pt(-0.5), pt(0), pt(0.5)]); }
        b.grid(G);
      }
    });
    b.with({ c: hex("#2a2d33") }, () => b.lathe(O, aft, [[fy - 0.36 * R, 0], [fy - 0.33 * R, 0.05 * R], [fy - 0.24 * R, 0.12 * R], [fy - 0.1 * R, 0.2 * R], [fy + 0.03 * R, 0.255 * R], [fy + 0.06 + 0.03 * R, 0.255 * R]], 32));
    b.with({ c: hex("#f2f4f6"), flags: FLAG.DECAL }, () => { const G = []; for (let i = 0; i <= 26; i++) { const u = i / 26, t = u * 5.2, r = lerp(0.035, 0.2, u), yy = fy - lerp(0.345, 0.1, u ** 1.35) * R - 0.012 * R; G.push([[r - 0.016, t], [r + 0.02, t + 0.12]].map(([q, a]) => [x + Math.cos(a) * q * R, Y(e.s0) - yy, e.z + Math.sin(a) * q * R])); } b.grid(G); }); // spiral
    // cowl joints: inlet, fan cowl, reverser sleeve
    const rc = curve(outer); b.with({ c: hex("#8c939b"), flags: FLAG.DECAL }, () => { for (const a of body ? [0.16, 0.62] : [0.17, 0.5, 0.86]) b.lathe(O, aft, [[a * len, rc(a) * R + 0.006], [a * len + 0.018, rc(a + 0.018 / len) * R + 0.006]], seg, { squash: e.squash }); });
    if (!body) b.with({ c: col.engine, slot: SLOT.ENGINE }, () => { const g = e.x > 0 ? -1 : 1, a = Math.PI / 2 + g * 0.85, r0 = rc(0.3) * R - 0.01, d = [Math.cos(a), 0, Math.sin(a)]; b.wing([{ p: [x + d[0] * r0, Y(e.s0 + len * 0.2), e.z + d[2] * r0], chord: len * 0.26, t: 0.03, n: [-d[2], 0, d[0]] }, { p: [x + d[0] * (r0 + 0.1 * R), Y(e.s0 + len * 0.3), e.z + d[2] * (r0 + 0.1 * R)], chord: len * 0.15, t: 0.03, n: [-d[2], 0, d[0]] }], { pts: 5, camber: 0 }); }); // vortex strake
  } else if (hi) {
    b.with({ c: hex("#7b838d"), mat: MAT.METAL }, () => {
      for (let i = 0; i < nb; i++) { const a = (i / nb) * 2 * Math.PI, d = 0.11, q = (r, t, yy) => [x + Math.cos(t) * r * R, Y(e.s0) - fy + yy, e.z + Math.sin(t) * r * R]; b.quad(q(0.24, a, 0.05), q(0.76, a + 0.1, 0.03), q(0.76, a + 0.1 + d, -0.01), q(0.24, a + d * 1.6, -0.01)); }
    });
    b.with({ c: hex("#9aa0a8"), mat: MAT.METAL }, () => b.lathe(O, aft, [[fy - 0.26 * R, 0], [fy - 0.12 * R, 0.14 * R], [fy, 0.25 * R]], 14));
  }
  if (body) {
    const r1 = (e.tailR ?? 0.7) * R;
    b.with({ c: hex("#5d5650"), mat: MAT.METAL }, () => b.lathe(O, aft, [[len, r1 * 0.97], [len + R * 0.12, r1 * 0.9], [len * 0.86, r1 * 0.86]], seg));
    b.with({ c: hex("#2a2725"), mat: MAT.MATTE }, () => b.lathe(O, aft, [[len * 0.86, r1 * 0.86], [len * 0.86, 0]], seg));
    b.with({ c: hex("#6b625a"), mat: MAT.METAL }, () => b.lathe(O, aft, [[len * 0.86, r1 * 0.45], [len + R * 0.35, 0.02]], hi ? 12 : 6));
  } else {
    b.with({ c: hex("#3a3d42"), mat: MAT.MATTE }, () => b.lathe(O, aft, [[len, 0.77 * R], [len * 0.93, 0.6 * R]], seg));
    b.with({ c: hex("#8c8881"), mat: MAT.METAL }, () => b.lathe(O, aft, [[len * 0.9, 0.62 * R], [len * 1.08, 0.55 * R], [len * 1.24, 0.4 * R]], seg));
    b.with({ c: hex("#2a2725"), mat: MAT.MATTE }, () => b.lathe(O, aft, [[len * 1.24, 0.395 * R], [len * 1.19, 0.38 * R], [len * 1.19, 0.28 * R]], seg));
    b.with({ c: hex("#5a534c"), mat: MAT.METAL }, () => b.lathe(O, aft, [[len * 1.18, 0.3 * R], [len * 1.42, 0.02]], hi ? 14 : 6));
  }
  // pylon
  const p = e.pylon;
  const grey = Math.max(...col.body) < 0.8 * Math.max(...WHITE); // a military jet's pylons are painted like the rest of it
  if (p) b.with({ c: p.slot || grey ? col.engine : LIGHT, slot: p.slot || 0 }, () => {
    if (body) b.wing([{ p: [p.x0, Y(p.s), p.z], chord: p.c, t: 0.14 }, { p: [x, Y(p.s + 0.1), e.z], chord: p.c * 0.95, t: 0.14 }], { pts: xh ? 12 : hi ? 6 : 3, camber: 0, tip: false });
    else b.wing([{ p: [x, Y(e.s0 + len * 0.3), e.z + R * 0.7], chord: len * 1.12, t: 0.11, n: [1, 0, 0] }, { p: [x, Y(e.s0 + len * 0.34), e.z + R * 1.06], chord: lerp(len * 1.15, p.c, 0.35), t: 0.1, n: [1, 0, 0] }, { p: [x, Y(p.s), p.z], chord: p.c, t: 0.07, n: [1, 0, 0] }], { pts: xh ? 12 : hi ? 6 : 3, camber: 0, tip: false });
  });
}

/** propeller: {x, s, z, D, blades, spin:{r,len}, nac:[[ds, r]...]} */
function turboprop(b, e, Y, hi, col) {
  const xh = hi === 2, x = e.x || 0, R = e.D / 2, O = [x, Y(e.s), e.z], H = [x, Y(e.s - (e.fwd ?? 0)), e.z]; // blades sit fwd metres ahead of the spinner's back plate
  if (e.nac) b.with({ c: col.engine, slot: SLOT.ENGINE }, () => b.lathe(O, [0, -1, 0], xh && e.nac.length > 2 ? (() => { const c = curve(e.nac), a = e.nac[0][0], z = e.nac.at(-1)[0]; return Array.from({ length: 21 }, (_, i) => { const q = lerp(a, z, i / 20); return [q, c(q)]; }); })() : e.nac, xh ? 36 : hi ? 16 : 7, { squash: e.squash }));
  b.with({ c: e.spinC ?? BARE, mat: MAT.METAL }, () => b.lathe(O, [0, 1, 0], xh ? Array.from({ length: 13 }, (_, i) => { const u = i / 12; return [lerp(-0.05, e.spin.len, u), Math.max(0.002, e.spin.r * Math.max(0, 1 - u ** 1.6) ** 0.9)]; }) : [[-0.05, e.spin.r], [e.spin.len * 0.3, e.spin.r * 0.87], [e.spin.len * 0.65, e.spin.r * 0.54], [e.spin.len, 0.01]], xh ? 32 : hi ? 14 : 6));
  for (let i = 0; i < e.blades; i++) {
    const a = (i / e.blades) * 2 * Math.PI + (e.phase ?? 0.3), d = [Math.cos(a), 0, Math.sin(a)], tn = [-Math.sin(a), 0, Math.cos(a)];
    const at = (r, ch, tw) => ({ p: add(add(H, mul(d, r * R)), mul(norm(add(mul(tn, Math.cos(tw)), [0, Math.sin(tw), 0])), ch / 2)), aft: mul(norm(add(mul(tn, Math.cos(tw)), [0, Math.sin(tw), 0])), -1), n: norm(add(mul(tn, -Math.sin(tw)), [0, Math.cos(tw), 0])), chord: ch, t: 0.1 });
    const c = e.chord ?? 0.085 * e.D;
    b.with({ c: e.bladeC ?? hex("#23262b"), mat: MAT.PAINT }, () => b.wing(xh ? [at(0.1, c * 0.42, 1.0), at(0.2, c * 0.72, 0.85), at(0.35, c * 0.97, 0.7), at(0.55, c, 0.54), at(0.75, c * 0.95, 0.41), at(0.9, c * 0.8, 0.33), at(0.97, c * 0.6, 0.29), at(1, c * 0.32, 0.28)] : [at(0.12, c * 0.6, 0.9), at(0.4, c, 0.65), at(0.8, c * 0.92, 0.38), at(1, c * 0.45, 0.28)], { pts: xh ? 7 : hi ? 3 : 2, camber: 0 }));
    if (xh) b.with({ c: hex("#e8c33a") }, () => b.wing([at(0.955, c * 0.7, 0.3), at(0.985, c * 0.52, 0.285)].map((q) => ({ ...q, t: 0.125 })), { pts: 6, camber: 0, tip: false }));
  }
  if (hi) b.with({ c: hex("#aeb6c0"), mat: MAT.DISC }, () => b.lathe(add(H, [0, 0.03, 0]), [0, 1, 0], [[0, e.spin.r], [0, R]], 28));
}
