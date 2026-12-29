// MESHKIT — small offline geometry kit for the map's craft models
// (planes, ships, satellites). Pure Node, no dependencies. Output is the
// committed .vtm v2 asset the client draws (client/src/lib/models/vtm2.ts).
//
// Everything built with this kit is OUR OWN geometry, laid out from published
// dimensions — nothing is copied from another 3D model. Sources per model are
// listed in client/public/models/MODELS.json.
//
// .vtm v2 (little-endian, then gzip):
//   0  "VTM2"
//   4  u32 vertexCount V (<= 65535)
//   8  u32 triCount hi   12 u32 triCount lo   (lo index range follows hi)
//   16 f32x3 bbox min    28 f32x3 bbox max    (model units; metres for craft)
//   40 f32 real length in metres (0 = unknown)
//   44 f32 ground offset: how far to raise the model so its wheels touch 0
//   48 V x 16 bytes: u16x3 pos (bbox-normalised) u8 paintSlot u8 flags
//                    i8x3 normal u8 material     u8x3 rgb u8 ambientOcclusion
//   .. u16x3 x (hi + lo) indices
import fs from "node:fs";
import { basename } from "node:path";
import zlib from "node:zlib";
import { lightOf, wantsFar, withFar } from "./far.mjs";

/** surface materials (client shader: lib/models/litShader.ts mirrors these) */
export const MAT = { PAINT: 0, METAL: 1, GLASS: 2, CELL: 3, FOIL: 4, LIGHT: 5, MATTE: 6, DISC: 7, WINDOW: 8, CORR: 9, HULL: 10, DECK: 11, FOAM: 12, WOOD: 13, TYRE: 14 };
/** paint slots a livery may recolour; 0 = fixed colour */
export const SLOT = { NONE: 0, BODY: 1, TAIL: 2, BELLY: 3, ENGINE: 4, STRIPE: 5 };
/** vertex flags: DECAL sits on another surface (depth-biased);
 *  GEAR is only drawn when the aircraft is on the ground;
 *  ONESIDE is not drawn from behind (panels modelled as two coincident skins) */
export const FLAG = { DECAL: 1, GEAR: 2, ONESIDE: 4 };

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const lerp = (a, b, t) => a + (b - a) * t;
export const V3 = { sub, add, mul, cross, dot, norm };
export const hex = (h) => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];

/** monotone piecewise-cubic interpolation through [x, y] knots (no overshoot) */
export function curve(knots) {
  const n = knots.length, x = knots.map((k) => k[0]), y = knots.map((k) => k[1]);
  const d = [], m = new Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) d.push((y[i + 1] - y[i]) / (x[i + 1] - x[i]));
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (2 * d[i - 1] * d[i]) / (d[i - 1] + d[i]);
  return (t) => {
    if (t <= x[0]) return y[0];
    if (t >= x[n - 1]) return y[n - 1];
    let i = 0; while (t > x[i + 1]) i++;
    const h = x[i + 1] - x[i], u = (t - x[i]) / h, u2 = u * u, u3 = u2 * u;
    return (2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * h * m[i] + (-2 * u3 + 3 * u2) * y[i + 1] + (u3 - u2) * h * m[i + 1];
  };
}

export class Builder {
  constructor() { this.v = []; this.t = []; this.stack = []; this.m = null; this.flip = false; this.style = { c: [0.8, 0.8, 0.8], mat: MAT.PAINT, slot: 0, flags: 0 }; }
  /** run fn with style overrides */
  with(style, fn) { const s = this.style; this.style = { ...s, ...style }; try { fn(); } finally { this.style = s; } }
  /** run fn inside a local frame: {p:[x,y,z], x,y,z: axis vectors, s: scale} */
  at(frame, fn) {
    const f = { p: [0, 0, 0], x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1], s: 1, ...frame };
    const prev = this.m, pf = this.flip;
    if (dot(cross(f.x, f.y), f.z) * f.s < 0) this.flip = !pf; // mirrored frame: keep faces outward
    const loc = (p) => add(f.p, add(add(mul(f.x, p[0] * f.s), mul(f.y, p[1] * f.s)), mul(f.z, p[2] * f.s)));
    this.m = prev ? (p) => prev(loc(p)) : loc;
    try { fn(); } finally { this.m = prev; this.flip = pf; }
  }
  /** rotate about an axis through a point (degrees) */
  rot(axis, deg, p, fn) {
    const a = norm(axis), c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180);
    const r = (v) => add(add(mul(v, c), mul(cross(a, v), s)), mul(a, dot(a, v) * (1 - c)));
    const q = p || [0, 0, 0];
    const x = r([1, 0, 0]), y = r([0, 1, 0]), z = r([0, 0, 1]);
    this.at({ p: sub(q, r(q)), x, y, z }, fn);
  }
  /** draw fn twice, the second time mirrored in x */
  mirror(fn) { fn(1); this.at({ x: [-1, 0, 0] }, () => fn(-1)); }
  vert(p, n, c) {
    const s = this.style;
    this.v.push({ p: this.m ? this.m(p) : p, n, c: c || s.c, mat: s.mat, slot: s.slot, flags: s.flags, ao: 1 });
    return this.v.length - 1;
  }
  tri(a, b, c) { this.t.push(this.flip ? [a, c, b] : [a, b, c]); }
  /** flat polygon (convex fan) */
  poly(pts, c) {
    const i0 = pts.map((p) => this.vert(p, null, c));
    // shade a flat face from points pulled in from its corners: a corner that
    // happens to sit inside a neighbouring part must not blacken the face
    const ctr = mul(i0.reduce((a, i) => add(a, this.v[i].p), [0, 0, 0]), 1 / i0.length);
    for (const i of i0) this.v[i].q = add(mul(this.v[i].p, 0.8), mul(ctr, 0.2));
    for (let i = 1; i < pts.length - 1; i++) this.tri(i0[0], i0[i], i0[i + 1]);
  }
  quad(a, b, c, d, col) { this.poly([a, b, c, d], col); }
  /** smooth surface over a point grid P[i][j]; wrapV joins last column to first */
  grid(P, { wrapV = false, colorAt = null, styleAt = null, capStart = false, capEnd = false, rev = false } = {}) {
    const nu = P.length, nv = P[0].length, id = [];
    for (let i = 0; i < nu; i++) {
      id.push([]);
      for (let j = 0; j < nv; j++) {
        const st = styleAt ? styleAt(i, j) : null;
        if (st) this.with(st, () => id[i].push(this.vert(P[i][j], null, st.c)));
        else id[i].push(this.vert(P[i][j], null, colorAt ? colorAt(i, j) : undefined));
      }
    }
    const g = [];
    for (let i = 0; i < nu - 1; i++) for (let j = 0; j < (wrapV ? nv : nv - 1); j++) {
      const j1 = (j + 1) % nv;
      if (rev) g.push([id[i][j], id[i + 1][j1], id[i + 1][j]], [id[i][j], id[i][j1], id[i + 1][j1]]);
      else g.push([id[i][j], id[i + 1][j], id[i + 1][j1]], [id[i][j], id[i + 1][j1], id[i][j1]]);
    }
    this.smooth(g);
    if (capStart) this.poly([...P[0]].reverse());
    if (capEnd) this.poly(P[nu - 1]);
  }
  /** push triangles with area-weighted shared normals */
  smooth(tris) {
    const acc = new Map();
    for (const [a, q, r] of tris) {
      const b = this.flip ? r : q, c = this.flip ? q : r;
      const pa = this.v[a].p, n = cross(sub(this.v[b].p, pa), sub(this.v[c].p, pa));
      if (Math.hypot(...n) < 1e-14) continue;
      this.t.push([a, b, c]);
      for (const i of [a, b, c]) acc.set(i, add(acc.get(i) || [0, 0, 0], n));
    }
    // coincident grid points (poles, closed tips) share their normal
    const byPos = new Map();
    for (const [i, n] of acc) { const k = this.v[i].p.map((q) => q.toFixed(5)).join(); byPos.set(k, add(byPos.get(k) || [0, 0, 0], n)); }
    for (const i of acc.keys()) this.v[i].n = norm(byPos.get(this.v[i].p.map((q) => q.toFixed(5)).join()));
  }
  box(cx, cy, cz, sx, sy, sz, c) {
    const x0 = cx - sx / 2, x1 = cx + sx / 2, y0 = cy - sy / 2, y1 = cy + sy / 2, z0 = cz - sz / 2, z1 = cz + sz / 2;
    this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], c);
    this.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], c);
    this.quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], c);
    this.quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], c);
    this.quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], c);
    this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], c);
  }
  /** surface of revolution: prof = [[along, radius], ...] on an axis from p along dir */
  lathe(p, dir, prof, seg = 16, opts = {}) {
    const d = norm(dir), u = norm(cross(Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], d)), w = cross(d, u);
    const sq = opts.squash || [1, 1];
    const P = prof.map(([a, r]) => Array.from({ length: seg }, (_, k) => {
      const t = (k / seg) * Math.PI * 2;
      return add(add(p, mul(d, a)), add(mul(u, Math.cos(t) * r * sq[0]), mul(w, Math.sin(t) * r * sq[1])));
    }));
    this.grid(P, { wrapV: true, rev: true, ...opts }); // rev: skin faces out
  }
  cyl(a, b, r, seg = 10, caps = true, r2 = r) {
    const L = Math.hypot(...sub(b, a)), i0 = this.v.length;
    this.lathe(a, sub(b, a), [[0, r], [L, r2]], seg, { capStart: caps, capEnd: caps });
    if (Math.max(r, r2) < 0.03) for (let i = i0; i < this.v.length; i++) this.v[i].thin = true; // wipers, aerials, links: never the skin a decal sits on
  }
  /** thin rod */
  rod(a, b, r = 0.02) { this.cyl(a, b, r, 5, false); }
  /** ball (or ellipsoid cap) */
  ball(p, r, seg = 10) {
    const n = Math.max(4, seg >> 1), prof = [];
    for (let i = 0; i <= n; i++) { const a = (i / n) * Math.PI; prof.push([-Math.cos(a) * r, Math.sin(a) * r]); }
    this.lathe(p, [0, 0, 1], prof, seg);
  }
  /** parabolic dish opening along dir, with a feed on three struts */
  dish(p, dir, r, depth, { seg = 24, rings = 5, back, face, feed = true } = {}) {
    const d = norm(dir), prof = [];
    for (let i = 0; i <= rings; i++) { const q = i / rings; prof.push([depth * q * q, r * q]); }
    this.with(face ? { c: face } : {}, () => this.lathe(p, d, prof, seg, { rev: false }));
    this.with(back ? { c: back } : {}, () => this.lathe(sub(p, mul(d, r * 0.02)), d, prof, seg));
    if (feed) {
      const f = add(p, mul(d, r * 0.8));
      this.cyl(f, add(f, mul(d, r * 0.12)), r * 0.09, 8);
      const u = norm(cross(Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], d)), w = cross(d, u);
      for (let k = 0; k < 3; k++) {
        const t = (k / 3) * Math.PI * 2;
        this.rod(add(add(p, mul(d, depth * 0.7)), add(mul(u, Math.cos(t) * r * 0.82), mul(w, Math.sin(t) * r * 0.82))), f, r * 0.012);
      }
    }
  }
  /** solar array lying in the local x/y plane, centre c, size w x h: cells on
   *  +z, substrate on -z, panel gaps along y */
  array(c, w, h, { panels = 1, cols = 4, rows = 4, axis = "y", thick = 0.03, cell = hex("#1b2a5c"), cell2, back = hex("#b9bcc4"), frame = hex("#8d929c"), gap = 0.04, faces = 1 } = {}) {
    const alongY = axis === "y", L = alongY ? h : w, W = alongY ? w : h, pl = L / panels;
    const pt = (a, b, z) => alongY ? [c[0] + b, c[1] + a, c[2] + z] : [c[0] + a, c[1] + b, c[2] + z];
    for (let k = 0; k < panels; k++) {
      const a0 = -L / 2 + pl * k + (panels > 1 ? pl * gap / 2 : 0), a1 = -L / 2 + pl * (k + 1) - (panels > 1 ? pl * gap / 2 : 0);
      const mid = pt((a0 + a1) / 2, 0, 0);
      this.with({ c: back, mat: MAT.MATTE }, () => this.box(mid[0], mid[1], mid[2] - thick / 2, alongY ? W : a1 - a0, alongY ? a1 - a0 : W, thick));
      for (let f = 0; f < faces; f++) {
        const z = f ? -thick - 0.002 : 0.002;
        this.with({ c: frame, mat: MAT.METAL }, () => this.quad(pt(a0, -W / 2, z), pt(a0, W / 2, z), pt(a1, W / 2, z), pt(a1, -W / 2, z)));
        const m = Math.min(W, a1 - a0) * 0.03, cw = (W - m * 2) / cols, ch = (a1 - a0 - m * 2) / rows, g = Math.min(cw, ch) * 0.07;
        const zc = f ? z - 0.003 : z + 0.003;
        this.with({ mat: MAT.CELL, flags: FLAG.DECAL }, () => {
          for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
            const b0 = -W / 2 + m + cw * i + g, b1 = b0 + cw - g * 2, e0 = a0 + m + ch * j + g, e1 = e0 + ch - g * 2;
            const col = cell2 && (i + j) % 2 ? cell2 : cell;
            this.quad(pt(e0, b0, zc), pt(e0, b1, zc), pt(e1, b1, zc), pt(e1, b0, zc), col);
          }
        });
      }
    }
  }
  /** loft of airfoil sections: {p: LE point, chord, t: thickness ratio, n: thickness direction, aft} */
  wing(sections, { pts = 9, camber = 0.012, tip = true, styleAt = null } = {}) {
    const xs = []; for (let i = 0; i <= pts; i++) xs.push((1 - Math.cos((i / pts) * Math.PI)) / 2);
    const thick = (x) => 5 * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
    const ring = (s) => {
      const aft = s.aft || [0, -1, 0], n = norm(s.n || [0, 0, 1]), r = [];
      const at = (x, sg) => add(add(s.p, mul(aft, x * s.chord)), mul(n, s.chord * (sg * thick(x) * s.t + (s.camber ?? camber) * 4 * x * (1 - x))));
      for (let i = pts; i >= 0; i--) r.push(at(xs[i], 1));   // upper, TE -> LE
      for (let i = 1; i < pts; i++) r.push(at(xs[i], -1));   // lower, LE -> TE
      return r;
    };
    const P = sections.map(ring);
    // upright surfaces (fins) run the other way round than wings: keep the skin outward
    const a = sections[0], rev = dot(cross(sub(sections[1].p, a.p), a.aft || [0, -1, 0]), a.n || [0, 0, 1]) > 0;
    this.grid(P, { wrapV: true, styleAt, rev });
    if (tip) { // close the tip with a strip (sections are not convex enough for a fan)
      const e = P[P.length - 1], N = e.length;
      for (let i = 0; i < pts; i++) rev ? this.quad(e[(N - i) % N], e[(N - i - 1) % N], e[i + 1], e[i]) : this.quad(e[i], e[i + 1], e[(N - i - 1) % N], e[(N - i) % N]);
    }
    return { ring, thick };
  }

  bounds(keep = () => true) {
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (const v of this.v) if (keep(v)) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], v.p[k]); mx[k] = Math.max(mx[k], v.p[k]); }
    return { mn, mx };
  }
  /** resolve flat normals (each corner of a flat triangle already has its own vertex) */
  finish() {
    const need = new Map();
    for (const [a, b, c] of this.t) {
      if (this.v[a].n && this.v[b].n && this.v[c].n) continue;
      const n = cross(sub(this.v[b].p, this.v[a].p), sub(this.v[c].p, this.v[a].p));
      for (const i of [a, b, c]) if (!this.v[i].n) need.set(i, add(need.get(i) || [0, 0, 0], n));
    }
    for (const [i, n] of need) this.v[i].n = norm(n);
    for (const v of this.v) if (!v.n) v.n = [0, 0, 1];
    return this;
  }
  /** turn over parts whose skin faces inward: lit from the wrong side they show as dark patches. A part is a set of
   *  triangles sharing corners; rays leave each one both ways, and it is inside out when they get away behind it but
   *  not on the side it faces. Decals follow the skin they sit on; one-sided panels, discs and foam stay as drawn */
  faceOut({ report = null } = {}) {
    this.finish();
    const V = this.v, sheet = (i) => V[i].flags & (FLAG.DECAL | FLAG.ONESIDE) || V[i].mat === MAT.DISC || V[i].mat === MAT.FOAM;
    const T = this.t.filter(([a]) => !sheet(a)); if (!T.length) return this;
    const { mn, mx } = this.bounds((v) => v.mat !== MAT.FOAM), diag = Math.hypot(...sub(mx, mn)), eps = diag * 1.5e-4, hit = bvh(T.map((t) => t.map((i) => V[i].p)));
    const P = Int32Array.from(V, (_, i) => i), find = (i) => { while (P[i] !== i) i = P[i] = P[P[i]]; return i; };
    for (const [a, b, c] of T) { P[find(a)] = find(b); P[find(c)] = find(b); }
    const cone = Array.from({ length: 9 }, (_, r) => { const h = 1 - r / 9.5, w = Math.sqrt(1 - h * h), a = r * 2.39996323; return [Math.cos(a) * w, Math.sin(a) * w, h]; });
    const vote = new Map();
    for (const t of T) {
      const [a, b, c] = t.map((i) => V[i].p), e = cross(sub(b, a), sub(c, a)), A = Math.hypot(...e); if (A < diag * diag * 1e-7) continue;
      const g = mul(e, 1 / A), n = dot(g, add(add(V[t[0]].n, V[t[1]].n), V[t[2]].n)) < 0 ? mul(g, -1) : g, o = mul(add(add(a, b), c), 1 / 3);
      const u = norm(cross(Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], n)), w = cross(n, u);
      const free = (sg, need) => { let k = 0; for (const d of cone) if (hit(add(o, mul(n, eps * sg)), add(add(mul(u, d[0]), mul(w, d[1])), mul(n, d[2] * sg)), diag * 2) == null && ++k >= need) return true; return false; };
      const out = free(1, 1), back = free(-1, 4); if (out === back) continue; // buried, or an open sheet seen from both sides
      const r = find(t[0]), q = vote.get(r) ?? [0, 0]; q[back ? 1 : 0] += A / 2; vote.set(r, q);
    }
    const turn = new Set([...vote].filter(([, [out, inn]]) => inn > out).map(([r]) => r)); if (report) report([...turn].map((r) => ({ area: vote.get(r), at: V[r].p, slot: V[r].slot, mat: V[r].mat })));
    if (!turn.size) return this;
    this.t = this.t.map((t) => (!sheet(t[0]) && turn.has(find(t[0])) ? [t[0], t[2], t[1]] : t));
    for (let i = 0; i < V.length; i++) if (!sheet(i) && turn.has(find(i))) V[i].n = mul(V[i].n, -1);
    return this;
  }
  /** baked ambient occlusion: hemisphere rays against a BVH of the mesh */
  bakeAO({ rays = 40, reach = null, strength = 1, mirror = false, grid = 4000 } = {}) { // mirror: both sides alike, so bake one
    this.finish();
    const { mn, mx } = this.bounds((v) => v.mat !== MAT.FOAM), diag = Math.hypot(...sub(mx, mn)), R = reach ?? diag * 0.12, eps = diag * 4e-4;
    const solid = this.t.filter(([a]) => !(this.v[a].flags & (FLAG.DECAL | FLAG.GEAR)) && this.v[a].mat !== MAT.DISC && this.v[a].mat !== MAT.FOAM);
    const hit = bvh(solid.map((t) => t.map((i) => this.v[i].p)));
    const skin = bvh(solid.filter(([i]) => !this.v[i].thin).map((t) => t.map((i) => this.v[i].p)));
    // decals face away from the skin they sit on, whichever way they were drawn
    const turned = new Set();
    this.t = this.t.map((t) => {
      const v = t.map((i) => this.v[i]); if (!(v[0].flags & FLAG.DECAL)) return t;
      const e = cross(sub(v[1].p, v[0].p), sub(v[2].p, v[0].p)), n = norm(e), o = mul(add(add(v[0].p, v[1].p), v[2].p), 1 / 3), lim = diag * 0.012;
      if (Math.hypot(...e) < 1e-12) return t;
      const back = skin(o, mul(n, -1), lim) ?? 9e9, front = skin(o, n, lim) ?? 9e9; // a wiper lying on the glass must not turn it over
      const out = front < back ? [t[0], t[2], t[1]] : t, w = front < back ? mul(n, -1) : n;
      for (const i of t) if (!turned.has(i)) { turned.add(i); if (dot(this.v[i].n, w) < 0) this.v[i].n = mul(this.v[i].n, -1); }
      return out;
    });
    const dirs = []; // cosine-weighted, fixed (deterministic builds)
    for (let i = 0; i < rays; i++) { const u = (i + 0.5) / rays, a = i * 2.39996323, r = Math.sqrt(u); dirs.push([Math.cos(a) * r, Math.sin(a) * r, Math.sqrt(1 - u)]); }
    const cache = new Map();
    for (const v of this.v) {
      if (v.mat === MAT.LIGHT || v.mat === MAT.DISC || v.mat === MAT.FOAM) continue; // foam keeps its strength in v.ao
      const f = mirror && (v.q ?? v.p)[0] < 0 ? -1 : 1, at = [...(v.q ?? v.p)], N = [...v.n]; at[0] *= f; N[0] *= f;
      const k = at.map((q) => (q / diag * grid) | 0).join() + N.map((q) => (q * 8) | 0).join();
      let ao = cache.get(k);
      if (ao == null) {
        const n = N, u = norm(cross(Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], n)), w = cross(n, u);
        const o = add(at, mul(n, eps * (v.flags & FLAG.DECAL ? 4 : 1.5)));
        let open = 0;
        for (const d of dirs) {
          const t = hit(o, add(add(mul(u, d[0]), mul(w, d[1])), mul(n, d[2])), R);
          open += t == null ? 1 : Math.min(1, t / R) ** 0.7;
        }
        ao = 1 - (1 - open / rays) * strength;
        cache.set(k, ao);
      }
      v.ao = Math.max(0.12, ao);
    }
    return this;
  }
}

/** tiny median-split BVH; returns (origin, dir, tmax) -> nearest t or null */
function bvh(tris) {
  const cen = tris.map((t) => mul(add(add(t[0], t[1]), t[2]), 1 / 3));
  const build = (ids) => {
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (const i of ids) for (const p of tris[i]) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], p[k]); mx[k] = Math.max(mx[k], p[k]); }
    if (ids.length <= 6) return { mn, mx, ids };
    const e = sub(mx, mn), ax = e[0] > e[1] ? (e[0] > e[2] ? 0 : 2) : (e[1] > e[2] ? 1 : 2);
    ids.sort((a, b) => cen[a][ax] - cen[b][ax]);
    const m = ids.length >> 1;
    return { mn, mx, l: build(ids.slice(0, m)), r: build(ids.slice(m)) };
  };
  if (!tris.length) return () => null;
  const root = build(tris.map((_, i) => i));
  return (o, d, tmax) => {
    let best = tmax, found = false; const inv = d.map((x) => 1 / (x || 1e-12)), st = [root];
    while (st.length) {
      const n = st.pop(); let t0 = 0, t1 = best;
      for (let k = 0; k < 3; k++) { const a = (n.mn[k] - o[k]) * inv[k], b = (n.mx[k] - o[k]) * inv[k]; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
      if (t0 > t1) continue;
      if (!n.ids) { st.push(n.l, n.r); continue; }
      for (const i of n.ids) {
        const [a, b, c] = tris[i], e1 = sub(b, a), e2 = sub(c, a), p = cross(d, e2), det = dot(e1, p);
        if (Math.abs(det) < 1e-12) continue;
        const f = 1 / det, s = sub(o, a), u = f * dot(s, p); if (u < 0 || u > 1) continue;
        const q = cross(s, e1), v = f * dot(d, q); if (v < 0 || u + v > 1) continue;
        const t = f * dot(e2, q); if (t > 1e-6 && t < best) { best = t; found = true; }
      }
    }
    return found ? best : null;
  };
}

/** write hi + lo builders into one gzipped .vtm v2 */
export function writeVtm2(path, hi, lo, { lengthM = 0, groundM = 0 } = {}) {
  hi.finish(); lo?.finish();
  const verts = [], idx = [], { mn, mx } = (() => {
    const a = hi.bounds(), b = lo ? lo.bounds() : a;
    return { mn: a.mn.map((v, k) => Math.min(v, b.mn[k])), mx: a.mx.map((v, k) => Math.max(v, b.mx[k])) };
  })();
  const push = (b) => {
    const map = new Map();
    const id = (i) => {
      const v = b.v[i], rec = Buffer.alloc(16);
      for (let k = 0; k < 3; k++) rec.writeUInt16LE(Math.round(((v.p[k] - mn[k]) / ((mx[k] - mn[k]) || 1)) * 65535), k * 2);
      rec[6] = v.slot; rec[7] = v.flags;
      for (let k = 0; k < 3; k++) rec.writeInt8(Math.round(v.n[k] * 127), 8 + k);
      rec[11] = v.mat;
      for (let k = 0; k < 3; k++) rec[12 + k] = Math.round(Math.max(0, Math.min(1, v.c[k])) * 255);
      rec[15] = Math.round(v.ao * 255);
      const key = rec.toString("latin1");
      let n = map.get(key);
      if (n == null) { n = verts.length; verts.push(rec); map.set(key, n); }
      return n;
    };
    let count = 0;
    // see-through rotor discs go last, so they blend over the finished craft
    const clear = (t) => b.v[t[0]].mat === MAT.DISC || b.v[t[0]].mat === MAT.FOAM;
    const order = [...b.t.filter((t) => !clear(t)), ...b.t.filter(clear)];
    for (const t of order) { const q = t.map(id); if (q[0] === q[1] || q[1] === q[2] || q[0] === q[2]) continue; idx.push(...q); count++; }
    return count;
  };
  const tHi = push(hi), tLo = lo ? push(lo) : 0;
  if (verts.length > 65535) throw new Error(`${path}: ${verts.length} vertices exceed u16 indices`);
  const head = Buffer.alloc(48);
  head.write("VTM2", 0, "ascii");
  head.writeUInt32LE(verts.length, 4); head.writeUInt32LE(tHi, 8); head.writeUInt32LE(tLo, 12);
  for (let k = 0; k < 3; k++) { head.writeFloatLE(mn[k], 16 + k * 4); head.writeFloatLE(mx[k], 28 + k * 4); }
  head.writeFloatLE(lengthM, 40); head.writeFloatLE(groundM, 44);
  const ib = Buffer.alloc(idx.length * 2); idx.forEach((v, i) => ib.writeUInt16LE(v, i * 2));
  const packed = packVtm(Buffer.concat([head, ...verts, ib]));
  const out = zlib.gzipSync(wantsFar(basename(path)) && lo ? withFar(packed, lightOf(packed)) : packed, { level: 9 });
  out[9] = 255; // gzip OS byte: identical output on every machine
  fs.writeFileSync(path, out);
  return { verts: verts.length, tHi, tLo, bytes: out.length, mn, mx };
}
/** The stored form ("VTM3"): the same header and numbers as the in-memory v2
 *  layout, but one column at a time and as differences, which gzip packs about
 *  five times smaller. vtm2.ts unpackVtm turns it back. */
export function packVtm(raw) {
  { // vertices in the order the triangles first use them; unused ones go
    const V = raw.readUInt32LE(4), n = (raw.readUInt32LE(8) + raw.readUInt32LE(12)) * 3, I = 48 + V * 16, at = new Int32Array(V).fill(-1), keep = [], idx = Buffer.alloc(n * 2);
    for (let i = 0; i < n; i++) { const q = raw.readUInt16LE(I + i * 2); if (at[q] < 0) { at[q] = keep.length; keep.push(raw.subarray(48 + q * 16, 64 + q * 16)); } idx.writeUInt16LE(at[q], i * 2); }
    const head = Buffer.from(raw.subarray(0, 48)); head.writeUInt32LE(keep.length, 4); raw = Buffer.concat([head, ...keep, idx]);
  }
  const V = raw.readUInt32LE(4), n = (raw.readUInt32LE(8) + raw.readUInt32LE(12)) * 3, B = 48, I = B + V * 16, out = Buffer.alloc(I + n * 2);
  raw.copy(out, 0, 0, B); out.write("VTM3", 0, "ascii"); let o = B;
  for (let k = 0; k < 3; k++) { // positions: zigzag differences, low bytes then high bytes
    for (let i = 0, p = 0; i < V; i++) { const q = raw.readUInt16LE(B + i * 16 + k * 2), d = (q - p) & 65535, z = ((d << 1) ^ (d & 32768 ? 0x1ffff : 0)) & 65535; p = q; out[o + i] = z & 255; out[o + V + i] = z >> 8; }
    o += 2 * V;
  }
  for (let k = 6; k < 16; k++) { for (let i = 0, p = 0; i < V; i++) { const q = raw[B + i * 16 + k]; out[o + i] = (q - p) & 255; p = q; } o += V; }
  // indices: how far behind the next unused vertex each one points
  for (let i = 0, h = 0; i < n; i++) { const q = raw.readUInt16LE(I + i * 2), c = h - q; if (!c) h++; out[o + i] = c & 255; out[o + n + i] = c >> 8; }
  return out;
}
export { lerp };
