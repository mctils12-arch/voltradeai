// NASA public-domain spacecraft models -> .vtm v2.
//   node scripts/models/nasa.mjs <dir with source .glb files> <toolDir> [id,...]
// <toolDir>/node_modules must hold @gltf-transform/{core,extensions,functions},
// draco3dgltf, meshoptimizer and sharp: offline tools, not app dependencies.
// Source: github.com/nasa/NASA-3D-Resources (US government work, no copyright;
// NASA asks for credit and forbids implying endorsement). Colour is sampled
// from NASA's own textures; the mesh is simplified, never redrawn.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Builder, FLAG, MAT, hex, writeVtm2 } from "./meshkit.mjs";

const [, , SRC, TOOLS, only] = process.argv;
const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../client/public/models");
const req = createRequire(path.resolve(TOOLS, "x.js"));
const load = async (n) => import(pathToFileURL(req.resolve(n)).href);
const { NodeIO } = await load("@gltf-transform/core"); const { ALL_EXTENSIONS } = await load("@gltf-transform/extensions");
const { MeshoptSimplifier } = await load("meshoptimizer"); const draco = (await load("draco3dgltf")).default; const sharp = (await load("sharp")).default;
await MeshoptSimplifier.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ "draco3d.decoder": await draco.createDecoderModule() });

// id -> display name, real longest dimension in metres (published), axis remap
// [x,y,z] = which source axis (signed, 1-based) becomes ours: x along the
// wings, y along flight, z away from Earth. An order that is a true turn, never a mirror (models.test.ts)
export const NASA = JSON.parse(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "nasa.json"), "utf8"));
const mul4 = (m, p, w = 1) => [0, 1, 2].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r] * w);

/** some NASA files name textures that were never shipped: drop those to white */
function inlineMissing(buf) {
  const n = buf.readUInt32LE(12), j = JSON.parse(buf.toString("utf8", 20, 20 + n));
  if (!j.images?.some((i) => i.uri && !i.uri.startsWith("data:"))) return new Uint8Array(buf);
  const bad = new Set(j.images.flatMap((i, k) => (i.uri && !i.uri.startsWith("data:") ? [k] : [])));
  for (const m of j.materials ?? []) for (const o of [m.pbrMetallicRoughness ?? {}, m]) for (const k of Object.keys(o)) if (/Texture$/.test(k) && bad.has(j.textures[o[k].index]?.source)) delete o[k];
  const PX = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==";
  for (const k of bad) j.images[k] = { uri: PX };
  let t = Buffer.from(JSON.stringify(j)); t = Buffer.concat([t, Buffer.alloc((4 - (t.length % 4)) % 4, 32)]);
  const h = Buffer.alloc(20); buf.copy(h, 0, 0, 20); h.writeUInt32LE(t.length, 12);
  const out = Buffer.concat([h, t, buf.subarray(20 + n)]); out.writeUInt32LE(out.length, 8); return new Uint8Array(out);
}

/** NASA's preview files paint solar cells as one flat shade or as a picture that
 *  smears once the mesh is simplified. Lay real, separate cells on each flat
 *  panel instead, clipped to its true outline. */
function cellGrid(T, { size = [0.2, 0.2], c = "#1d2a55", vary = 0.16, side = null, minArea = 0.08, lift = 0.004, gap = 0.06 }) {
  const sub = (a, b) => a.map((v, k) => v - b[k]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], nm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
  const F = T.map((p) => { const n = cr(sub(p[1], p[0]), sub(p[2], p[0])); return { p, a: Math.hypot(...n) / 2, n: nm(n) }; }).filter((f) => f.a > 1e-6 && (!side || dot(f.n, side) > 0.3));
  const par = F.map((_, i) => i), find = (i) => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; }, at = new Map(), out = [], rgb = hex(c);
  F.forEach((f, i) => { for (const p of f.p) { const k = p.map((v) => Math.round(v * 500)).join() + "|" + f.n.map((v) => Math.round(v * 6)).join(); at.has(k) ? (par[find(i)] = find(at.get(k))) : at.set(k, i); } });
  const G = new Map(); F.forEach((f, i) => { const r = find(i); (G.get(r) ?? G.set(r, []).get(r)).push(f); });
  for (const g of G.values()) {
    if (g.reduce((s, f) => s + f.a, 0) < minArea) continue;
    const n = nm(g.reduce((s, f) => s.map((v, k) => v + f.n[k] * f.a), [0, 0, 0])), o = g[0].p[0];
    let e = [1, 0, 0], L = 0; const cnt = new Map(); // longest outline edge sets the cell direction
    for (const f of g) for (let j = 0; j < 3; j++) { const a = f.p[j], b = f.p[(j + 1) % 3], ka = a.map((v) => Math.round(v * 500)).join(), kb = b.map((v) => Math.round(v * 500)).join(), k = ka < kb ? ka + "/" + kb : kb + "/" + ka; const c2 = cnt.get(k) ?? { a, b, n: 0 }; c2.n++; cnt.set(k, c2); }
    for (const q of cnt.values()) if (q.n === 1) { const l = Math.hypot(...sub(q.b, q.a)); if (l > L) { L = l; e = nm(sub(q.b, q.a)); } }
    const w = cr(n, e), P = g.map((f) => f.p.map((p) => { const d = sub(p, o); return [dot(d, e), dot(d, w)]; })), all = P.flat();
    const lo = [0, 1].map((k) => Math.min(...all.map((p) => p[k]))), hi = [0, 1].map((k) => Math.max(...all.map((p) => p[k])));
    const N = [0, 1].map((k) => Math.max(1, Math.round((hi[k] - lo[k]) * 0.97 / size[k]))), st = [0, 1].map((k) => (hi[k] - lo[k]) * 0.97 / N[k]), m = [0, 1].map((k) => lo[k] + (hi[k] - lo[k]) * 0.015);
    const inside = (x, y) => P.some(([a, b, d]) => { const s = (p, q) => (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]), t = [s(a, b), s(b, d), s(d, a)]; return t.every((v) => v > -1e-6) || t.every((v) => v < 1e-6); });
    for (let i = 0; i < N[0]; i++) for (let j = 0; j < N[1]; j++) {
      const x0 = m[0] + st[0] * (i + gap / 2), x1 = m[0] + st[0] * (i + 1 - gap / 2), y0 = m[1] + st[1] * (j + gap / 2), y1 = m[1] + st[1] * (j + 1 - gap / 2), q = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      if (!q.every(([x, y]) => inside(x, y))) continue;
      const k = 1 + vary * (((i * 7 + j * 13) % 5) / 4 - 0.5);
      out.push({ p: q.map(([x, y]) => o.map((v, t) => v + e[t] * x + w[t] * y + n[t] * lift)), c: rgb.map((v) => Math.min(1, v * k)) });
    }
  }
  return out;
}

/** What the parts of NASA's preview files are made of, by the names NASA gave
 *  their materials: gold and silver blankets, black kapton, solar cells. First
 *  match wins; a craft's own "mats" come before these. Craft with a "pose" (the
 *  deep space ones) name every material themselves. */
const COMMON = [
  [/black_krinkle|black-?foil/i, ["#202226", "FOIL"]],
  [/foil_silver|silver.?foil|aluminum|^shiny$/i, ["#c3c8ce", "FOIL"]],
  [/shiny_panel/i, ["#151d38", "CELL"]],
  [/solar.?panel.?(faces?|front)$|PanelSolar$|^SolarPannls$|solarArray$|^Solar Panel \d$|Rsat-Solarpanels\d|^QS_solar$/i, ["#151d38", "CELL"]],
  [/copper/i, ["#b8794a", "FOIL"]],
  [/bronze|brown/i, ["#a98f5e", "FOIL"]],
  [/gold|foil/i, ["#cf9843", "FOIL"]],
  [/silver/i, ["#c3c8ce", "FOIL"]],
];
/** one tiny quad per solar cell, thousands of them, lost when the mesh is made lighter */
const CELLQUAD = /NGTDRSS-SolarPanel\d\d|SolarFaces\d|cal_solar_\d|Calipso-solar-\d|Parasol-Solar\d|AIM-solar-\d|LRO-solarpanel-\d|ICESAT2-Solar\d|ICON-solar\d|^Solar-\d/i;
const matName = (m) => (m?.getName() ?? "").replace(/\.\d+$/, "");

async function convert(id, o) {
  const pos = [], col = [], mat = [], tri = [], cells = [];
  if (o.vtm1) { // an asset this repo already converted from a larger NASA original
    const b = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "vtm1", o.vtm1)), V = b.readUInt32LE(4), T = b.readUInt32LE(8), f = (k) => b.readFloatLE(12 + k * 4);
    for (let i = 0; i < V; i++) { for (let k = 0; k < 3; k++) { pos.push(f(k) + (b.readUInt16LE(36 + (i * 3 + k) * 2) / 65535) * (f(3 + k) - f(k))); col.push(b[36 + 9 * V + i * 3 + k] / 255); } mat.push(MAT.PAINT); }
    for (let i = 0; i < T * 3; i++) tri.push(b.readUInt16LE(36 + 12 * V + i * 2));
  } else await readGlb();
  async function readGlb() {
  const doc = await io.readBinary(inlineMissing(fs.readFileSync(path.join(SRC, `${o.file ?? id}.glb`)))), tex = new Map();
  const quads = []; // where NASA drew the cells: the panel under them gets ours
  if (!o.pose) for (const node of doc.getRoot().listNodes()) for (const pr of node.getMesh()?.listPrimitives() ?? []) {
    if (pr.getMode() !== 4 || !CELLQUAD.test(matName(pr.getMaterial()))) continue;
    const M = node.getWorldMatrix(), P = pr.getAttribute("POSITION"), I = pr.getIndices(), n = I ? I.getCount() : P.getCount();
    for (let k = 0; k < n; k += 3) { const [a, b, c] = [0, 1, 2].map((j) => mul4(M, P.getElement(I ? I.getScalar(k + j) : k + j, []))), u = b.map((v, t) => v - a[t]), w = c.map((v, t) => v - a[t]), nn = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...nn) || 1; quads.push({ p: a, n: nn.map((v) => v / l), a: l }); }
  }
  const cellMax = quads.length ? quads.map((q) => q.a).sort((a, b) => a - b)[quads.length >> 1] * 20 : 0; // a whole panel can carry a cell's material by mistake
  const span = quads.length ? Math.hypot(...[0, 1, 2].map((k) => quads.reduce((m, q) => Math.max(m, q.p[k]), -1e9) - quads.reduce((m, q) => Math.min(m, q.p[k]), 1e9))) : 0;
  const underCells = (W) => { // the same plane, the same side, and cells over this very triangle
    const u = W[1].map((v, c) => v - W[0][c]), w = W[2].map((v, c) => v - W[0][c]), nn = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...nn); if (l < 1e-12) return false;
    const n = nn.map((v) => v / l), lo = [0, 1, 2].map((k) => Math.min(W[0][k], W[1][k], W[2][k]) - span * 0.004), hi = [0, 1, 2].map((k) => Math.max(W[0][k], W[1][k], W[2][k]) + span * 0.004); let hits = 0;
    if (l / 2 < span * span * 2e-4) return false;
    for (const q of quads) { if (q.n[0] * n[0] + q.n[1] * n[1] + q.n[2] * n[2] < 0.97 || q.p.some((v, k) => v < lo[k] || v > hi[k]) || Math.abs(q.p.reduce((t, v, k) => t + (v - W[0][k]) * n[k], 0)) > span * 0.004) continue; if (++hits > 3) return true; }
    return false;
  };
  const texel = async (t) => { if (!t) return null; if (!tex.has(t)) { try { const { data, info } = await sharp(Buffer.from(t.getImage())).ensureAlpha().raw().toBuffer({ resolveWithObject: true }); tex.set(t, { data, w: info.width, h: info.height }); } catch { tex.set(t, null); } } return tex.get(t); };
  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh(); if (!mesh) continue; const M = node.getWorldMatrix();
    const det = M[0] * (M[5] * M[10] - M[6] * M[9]) - M[4] * (M[1] * M[10] - M[2] * M[9]) + M[8] * (M[1] * M[6] - M[2] * M[5]);
    for (const pr of mesh.listPrimitives()) {
      if (pr.getMode() !== 4) continue;
      const P = pr.getAttribute("POSITION"), m = pr.getMaterial(), f = m?.getBaseColorFactor() ?? [0.7, 0.7, 0.7, 1]; if (!P || f[3] < 0.15) continue;
      let T = await texel(m?.getBaseColorTexture()); if (T && o.flat) { const a = [0, 0, 0]; for (let i = 0; i < T.data.length; i += 4) for (let k = 0; k < 3; k++) a[k] += T.data[i + k] / (T.data.length / 4); T = { w: 1, h: 1, data: a }; }
      const uv = pr.getAttribute(`TEXCOORD_${m?.getBaseColorTextureInfo()?.getTexCoord() ?? 0}`), vc = pr.getAttribute("COLOR_0");
      const I = pr.getIndices(), n = I ? I.getCount() : P.getCount(), idx = (k) => (I ? I.getScalar(k) : k);
      const metal = (m?.getMetallicFactor() ?? 0) > 0.6 && !m?.getMetallicRoughnessTexture();
      // "mats": the first entry that fits gives the real colour and surface,
      // where NASA's file only holds a flat preview shade. An entry is
      // [colour, surface, {tint, box, n}]: tint keeps the picture's light and
      // dark, box [x0,x1,y0,y1,z0,z1] and n [x,y,z] (source axes) pick a part
      const tag = `${node.getName()}|${m?.getName()}`, rules = Object.entries(o.mats ?? {}).filter(([re]) => new RegExp(re.split("#")[0], "i").test(tag)).map(([, r]) => r); if (rules[0] === null) continue;
      if (!o.pose) { const mm = matName(m); if (node.getName() === "_root") continue; // "_root" is a stray white cube
        const c = COMMON.find(([re]) => re.test(mm)); if (c && !(rules.at(-1) && !rules.at(-1)[2]?.box && !rules.at(-1)[2]?.n)) rules.push(c[1]); }
      const cellMat = !o.pose && CELLQUAD.test(matName(m)), to = (v) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055), a = [], fac = f.slice(0, 3).map(to);
      for (let k = 0; k < n; k += 3) {
        const q = [idx(k), idx(k + 1), idx(k + 2)]; if (det < 0) q.reverse();
        // one colour per face corner would shatter on simplify: sample at the
        // corner pulled a third toward the centre, so edges stay clean
        const U = uv && T ? q.map((i) => uv.getElement(i, [])) : null, uc = U && [0, 1].map((c) => (U[0][c] + U[1][c] + U[2][c]) / 3);
        const base = pos.length / 3, W = rules.length || quads.length ? q.map((i) => mul4(M, P.getElement(i, []))) : null;
        if (cellMat) { const u = W[1].map((v, c) => v - W[0][c]), w = W[2].map((v, c) => v - W[0][c]); if (Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) <= cellMax) continue; }
        const ov = quads.length && underCells(W) ? ["#151d38", "CELL"] : W && rules.find((r) => { if (!r?.[2]) return true; const { box, n: d } = r[2], ce = [0, 1, 2].map((c) => (W[0][c] + W[1][c] + W[2][c]) / 3);
          if (box && ce.some((v, c) => v < box[c * 2] || v > box[c * 2 + 1])) return false; if (!d && !r[2].perp) return true;
          const u = W[1].map((v, c) => v - W[0][c]), w = W[2].map((v, c) => v - W[0][c]), nn = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; const dt = (e) => (nn[0] * e[0] + nn[1] * e[1] + nn[2] * e[2]) / (Math.hypot(...nn) || 1); return (!d || dt(d) > 0.7) && (!r[2].perp || Math.abs(dt(r[2].perp)) < 0.2); });
        if (ov?.[0] === null) continue;
        const surf = ov?.[1] ? MAT[ov[1]] : metal ? MAT.METAL : MAT.PAINT, tint = ov?.[2]?.tint;
        q.forEach((i, j) => {
          pos.push(...mul4(M, P.getElement(i, [])));
          let c = [...fac]; if (vc) { const e = vc.getElement(i, []); c = c.map((v, t) => v * to(e[t])); }
          if (U) { const u = U[j].map((v, t) => v * 0.7 + uc[t] * 0.3), x = Math.min(T.w - 1, Math.floor((u[0] - Math.floor(u[0])) * T.w)), y = Math.min(T.h - 1, Math.floor((u[1] - Math.floor(u[1])) * T.h)), p = (y * T.w + x) * 4; c = c.map((v, t) => (v * T.data[p + t]) / 255); }
          if (ov) { const t = parseInt(ov[0].slice(1), 16), w = [t >> 16, (t >> 8) & 255, t & 255].map((v) => v / 255); c = T && tint ? c.map((v, k) => v * tint * w[k]) : w; }
          col.push(...c.map((v) => Math.min(1, v))); mat.push(surf);
        });
        if (ov?.[1] === "CELL") cells.push(tri.length / 3);
        tri.push(base, base + 1, base + 2);
      }
    }
  }
  }
  // "fill": panels whose middle NASA's file leaves open under the cells,
  // [x0, x1, y, z0, z1] in the file's axes: cells above, white behind
  for (const [x0, x1, y, z0, z1] of o.fill ?? []) for (const up of [1, 0]) {
    const b = pos.length / 3, c = up ? hex("#151d38") : hex("#dfe1e4"); if (up) cells.push(tri.length / 3, tri.length / 3 + 1);
    for (const [x, z] of [[x0, z0], [x0, z1], [x1, z1], [x1, z0]]) { pos.push(x, y - (up ? 0 : 0.3), z); col.push(...c); mat.push(up ? MAT.CELL : MAT.PAINT); }
    tri.push(...(up ? [b, b + 1, b + 2, b, b + 2, b + 3] : [b, b + 2, b + 1, b, b + 3, b + 2]));
  }
  // axes + real size
  const ax = o.axes ?? [-1, 3, 2], mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let i = 0; i < pos.length; i += 3) { const p = [pos[i], pos[i + 1], pos[i + 2]], q = ax.map((a) => Math.sign(a) * p[Math.abs(a) - 1]); for (let k = 0; k < 3; k++) { pos[i + k] = q[k]; mn[k] = Math.min(mn[k], q[k]); mx[k] = Math.max(mx[k], q[k]); } }
  if (o.roll) { // some files hold the craft leaning over: turn it upright about the flight direction
    const c = Math.cos(o.roll * Math.PI / 180), t = Math.sin(o.roll * Math.PI / 180); mn.fill(1e9); mx.fill(-1e9);
    for (let i = 0; i < pos.length; i += 3) { const [x, y, z] = [pos[i], pos[i + 1], pos[i + 2]], q = [x * c + z * t, y, z * c - x * t]; for (let k = 0; k < 3; k++) { pos[i + k] = q[k]; mn[k] = Math.min(mn[k], q[k]); mx[k] = Math.max(mx[k], q[k]); } }
  }
  const body = ax.map((a, k) => { const c = (o.pose?.body ?? [0, 0, 0])[Math.abs(a) - 1]; return +((Math.sign(a) * c - (mn[k] + mx[k]) / 2) * (o.sizeM / Math.max(...mx.map((v, i) => v - mn[i])))).toFixed(2); });
  const flip = ((a) => { const s = a.map((v) => Math.sign(v)), p = a.map((v) => Math.abs(v)); const inv = (p[0] > p[1]) + (p[0] > p[2]) + (p[1] > p[2]); return (inv % 2 ? -1 : 1) * s[0] * s[1] * s[2]; })(ax) < 0;
  if (flip) for (let i = 0; i < tri.length; i += 3) [tri[i + 1], tri[i + 2]] = [tri[i + 2], tri[i + 1]];
  const ext = Math.max(...mx.map((v, k) => v - mn[k])), sc = o.sizeM / ext;
  for (let i = 0; i < pos.length; i++) pos[i] = (pos[i] - (mn[i % 3] + mx[i % 3]) / 2) * sc;
  if (cells.length && !o.pose && !o.cell?.size) { let a = 0; for (const t of cells) { const [p, q, r] = [0, 1, 2].map((j) => tri[t * 3 + j] * 3), u = [0, 1, 2].map((k) => pos[q + k] - pos[p + k]), w = [0, 1, 2].map((k) => pos[r + k] - pos[p + k]); a += Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2; }
    const e = Math.sqrt(a / (o.cells ?? 1000)); o.cell = { c: "#1a2344", vary: 0.1, ...o.cell, size: [e, e], minArea: e * e * 3, lift: o.sizeM * 4e-4 }; }
  const grids = cells.length && !o.cell?.off ? cellGrid(cells.map((t) => [0, 1, 2].map((j) => { const i = tri[t * 3 + j]; return [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]; })), o.cell ?? {}) : [];
  // weld by position + 5-bit colour so simplification keeps paint edges
  const key = new Map(), remap = new Uint32Array(pos.length / 3), wp = [], wc = [], wm = [];
  for (let i = 0; i < remap.length; i++) { const k = [0, 1, 2].map((c) => Math.round(pos[i * 3 + c] / o.sizeM * 20000)).join() + "|" + [0, 1, 2].map((c) => Math.round(col[i * 3 + c] * 12)).join(); let n = key.get(k); if (n == null) { n = wp.length / 3; key.set(k, n); wp.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]); wc.push(col[i * 3], col[i * 3 + 1], col[i * 3 + 2]); wm.push(mat[i]); } remap[i] = n; }
  const I0 = new Uint32Array(tri.map((i) => remap[i])), Pf = new Float32Array(wp), Cf = new Float32Array(wc);
  // drop bolts and brackets too small to see, coarsest models hardest
  const comp = (() => {
    const pid = new Map(), par = []; const at = (i) => { const k = [0, 1, 2].map((c) => Math.round(Pf[i * 3 + c] / o.sizeM * 20000)).join(); let n = pid.get(k); if (n == null) { n = par.length; par.push(n); pid.set(k, n); } return n; };
    const find = (i) => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; }, V = Uint32Array.from({ length: Pf.length / 3 }, (_, i) => at(i));
    for (let i = 0; i < I0.length; i += 3) { const r = find(V[I0[i]]); par[find(V[I0[i + 1]])] = r; par[find(V[I0[i + 2]])] = find(r); }
    const bb = new Map(); for (let i = 0; i < V.length; i++) { const r = find(V[i]); let e = bb.get(r); if (!e) bb.set(r, (e = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9])); for (let k = 0; k < 3; k++) { e[k] = Math.min(e[k], Pf[i * 3 + k]); e[3 + k] = Math.max(e[3 + k], Pf[i * 3 + k]); } }
    return (i) => { const e = bb.get(find(V[i])); return Math.hypot(e[3] - e[0], e[4] - e[1], e[5] - e[2]) / o.sizeM; };
  })();
  const keep = (min) => { const r = []; for (let i = 0; i < I0.length; i += 3) if (comp(I0[i]) > min) r.push(I0[i], I0[i + 1], I0[i + 2]); return new Uint32Array(r); };
  const make = (target) => {
    let idx = I0;
    for (const min of [...(!o.pose && !o.vtm1 && I0.length > 180000 ? [] : [0]), 0.006, 0.012, 0.02, 0.035, 0.06, ...(target < 2000 && o.pose ? [0.1, 0.16, 0.25] : [])]) {
      const I = min ? keep(min) : I0; if (I.length <= target * 3) { idx = I; break; }
      for (const e of [0.004, 0.012, 0.03]) { idx = MeshoptSimplifier.simplifyWithAttributes(I, Pf, 3, Cf, 3, [0.5, 0.5, 0.5], null, target * 3, e, ["Prune"])[0]; if (idx.length <= target * 3.6) break; }
      if (idx.length <= target * 3.6) break;
    }
    if (idx.length > target * 3.6) idx = MeshoptSimplifier.simplify(keep(0.02), Pf, 3, target * 3, 0.1, ["Prune"])[0];
    if (o.pose && target < 2000 && idx.length > target * 3.6) idx = MeshoptSimplifier.simplifySloppy(keep(0.1), Pf, 3, null, target * 3, 0.1)[0]; // lattice booms never thin out politely
    const b = new Builder(), nrm = new Map();
    const P = (i) => [Pf[i * 3], Pf[i * 3 + 1], Pf[i * 3 + 2]], faces = [];
    for (let i = 0; i < idx.length; i += 3) { const [p, q, r] = [P(idx[i]), P(idx[i + 1]), P(idx[i + 2])], u = q.map((v, k) => v - p[k]), w = r.map((v, k) => v - p[k]), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n); if (l < 1e-12) continue; faces.push({ v: [idx[i], idx[i + 1], idx[i + 2]], n, u: n.map((c) => c / l), p: [p, q, r] }); }
    const pk = (p) => p.map((c) => Math.round(c / o.sizeM * 20000)).join();
    for (const f of faces) for (const p of f.p) { const k = pk(p); (nrm.get(k) ?? nrm.set(k, []).get(k)).push(f); }
    for (const f of faces) { // smooth across edges under 35 degrees, crisp above
      const id = f.v.map((vi, j) => { const n = [0, 0, 0]; for (const g of nrm.get(pk(f.p[j]))) if (g.u[0] * f.u[0] + g.u[1] * f.u[1] + g.u[2] * f.u[2] > 0.82) for (let k = 0; k < 3; k++) n[k] += g.n[k]; const l = Math.hypot(...n) || 1; b.style = { c: [Cf[vi * 3], Cf[vi * 3 + 1], Cf[vi * 3 + 2]], mat: wm[vi], slot: 0, flags: o.vtm1 ? FLAG.ONESIDE : 0 }; return b.vert(f.p[j], n.map((c) => c / l)); });
      b.tri(...id);
    }
    if (target > 2000) b.with({ mat: MAT.CELL, flags: o.pose ? FLAG.DECAL : FLAG.DECAL | FLAG.ONESIDE, slot: 0 }, () => { for (const q of grids) b.quad(...q.p, q.c); });
    return b;
  };
  let target = o.tris ?? 9000, hi, r;
  for (;;) { hi = make(target); const lo = make(o.lo ?? 900); hi.bakeAO({ rays: 24, strength: 0.85 }); lo.bakeAO({ rays: 8, strength: 0.85 }); r = writeVtm2(path.join(OUT, `nasa_${id}.vtm`), hi, lo, { lengthM: 0 }); if (r.bytes < (o.maxBytes ?? 200e3) || target < 3000) break; target *= 0.7; }
  console.log(id, I0.length / 3, "->", r.tHi, r.tLo, r.bytes, r.mx.map((v, k) => (v - r.mn[k]).toFixed(1)).join("x"));
  return { id: `nasa_${id}`, kind: "satellite", name: o.name, shape: o.general ? "general" : "type", source: `NASA 3D Resources: ${o.src}`, licence: "public domain (US government work); credit NASA, no endorsement implied", paidSite: true, sizeM: r.mx.map((v, k) => +(v - r.mn[k]).toFixed(2)), triangles: [r.tHi, r.tLo], bytes: r.bytes, ...(o.pose ? { faces: o.pose.faces, bodyAt: body, ...(o.pose.frameM ? { frameM: o.pose.frameM } : {}) } : {}) };
}
fs.mkdirSync(OUT, { recursive: true });
const ids = Object.keys(NASA).filter((i) => !only || only.split(",").includes(i)), rows = [];
for (const id of ids) try { rows.push(await convert(id, NASA[id])); } catch (e) { console.log(id, "FAILED", e.stack.split("\n").slice(0, 3).join(" | ")); }
const part = path.join(OUT, `.nasa-${process.pid}.json`); fs.writeFileSync(part, JSON.stringify(rows));
