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
// wings, y along flight, z away from Earth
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

async function convert(id, o) {
  const pos = [], col = [], mat = [], tri = [];
  if (o.vtm1) { // an asset this repo already converted from a larger NASA original
    const b = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "vtm1", o.vtm1)), V = b.readUInt32LE(4), T = b.readUInt32LE(8), f = (k) => b.readFloatLE(12 + k * 4);
    for (let i = 0; i < V; i++) { for (let k = 0; k < 3; k++) { pos.push(f(k) + (b.readUInt16LE(36 + (i * 3 + k) * 2) / 65535) * (f(3 + k) - f(k))); col.push(b[36 + 9 * V + i * 3 + k] / 255); } mat.push(MAT.PAINT); }
    for (let i = 0; i < T * 3; i++) tri.push(b.readUInt16LE(36 + 12 * V + i * 2));
  } else await readGlb();
  async function readGlb() {
  const doc = await io.readBinary(inlineMissing(fs.readFileSync(path.join(SRC, `${o.file ?? id}.glb`)))), tex = new Map();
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
      const metal = (m?.getMetallicFactor() ?? 0) > 0.6 && !m?.getMetallicRoughnessTexture(), cells = o.cells && [m?.getName(), node.getName()].some((n) => new RegExp(o.cells[0]).test(n ?? "")); // "cells": solar panels, by the name of the part or its material, in one colour; the shader draws their lines
      const to = (v) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055), a = [], fac = f.slice(0, 3).map(to);
      for (let k = 0; k < n; k += 3) {
        const q = [idx(k), idx(k + 1), idx(k + 2)]; if (det < 0) q.reverse();
        // one colour per face corner would shatter on simplify: sample at the
        // corner pulled a third toward the centre, so edges stay clean
        const U = uv && T ? q.map((i) => uv.getElement(i, [])) : null, uc = U && [0, 1].map((c) => (U[0][c] + U[1][c] + U[2][c]) / 3);
        const base = pos.length / 3;
        q.forEach((i, j) => {
          pos.push(...mul4(M, P.getElement(i, [])));
          let c = [...fac]; if (vc) { const e = vc.getElement(i, []); c = c.map((v, t) => v * to(e[t])); }
          if (U) { const u = U[j].map((v, t) => v * 0.7 + uc[t] * 0.3), x = Math.min(T.w - 1, Math.floor((u[0] - Math.floor(u[0])) * T.w)), y = Math.min(T.h - 1, Math.floor((u[1] - Math.floor(u[1])) * T.h)), p = (y * T.w + x) * 4; c = c.map((v, t) => (v * T.data[p + t]) / 255); }
          const leaf = o.foil && c[0] > 0.4 && c[1] > c[0] * 0.4 && c[2] < c[0] * 0.5; // "foil": NASA's flat yellow is the gold film of the real craft
          col.push(...(cells ? hex(o.cells[1]) : leaf ? hex(o.foil) : c)); mat.push(cells ? MAT.CELLS : leaf ? MAT.FOIL : metal ? MAT.METAL : MAT.PAINT);
        });
        tri.push(base, base + 1, base + 2);
      }
    }
  }
  }
  // axes + real size
  const ax = o.axes ?? [1, 3, 2], mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let i = 0; i < pos.length; i += 3) { const p = [pos[i], pos[i + 1], pos[i + 2]], q = ax.map((a) => Math.sign(a) * p[Math.abs(a) - 1]); for (let k = 0; k < 3; k++) { pos[i + k] = q[k]; mn[k] = Math.min(mn[k], q[k]); mx[k] = Math.max(mx[k], q[k]); } }
  const flip = ((a) => { const s = a.map((v) => Math.sign(v)), p = a.map((v) => Math.abs(v)); const inv = (p[0] > p[1]) + (p[0] > p[2]) + (p[1] > p[2]); return (inv % 2 ? -1 : 1) * s[0] * s[1] * s[2]; })(ax) < 0;
  if (flip) for (let i = 0; i < tri.length; i += 3) [tri[i + 1], tri[i + 2]] = [tri[i + 2], tri[i + 1]];
  const ext = Math.max(...mx.map((v, k) => v - mn[k])), sc = o.sizeM / ext;
  for (let i = 0; i < pos.length; i++) pos[i] = (pos[i] - (mn[i % 3] + mx[i % 3]) / 2) * sc;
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
    for (const min of [0, 0.006, 0.012, 0.02, 0.035, 0.06]) {
      const I = min ? keep(min) : I0; if (I.length <= target * 3) { idx = I; break; }
      for (const e of o.fine ? [0.0006, 0.0012, 0.0025, 0.004, 0.012, 0.03] : [0.004, 0.012, 0.03]) { idx = MeshoptSimplifier.simplifyWithAttributes(I, Pf, 3, Cf, 3, [0.5, 0.5, 0.5], null, target * 3, e, ["Prune"])[0]; if (idx.length <= target * 3.6) break; }
      if (idx.length <= target * 3.6) break;
    }
    if (idx.length > target * 3.6) idx = MeshoptSimplifier.simplify(keep(0.02), Pf, 3, target * 3, 0.1, ["Prune"])[0];
    const b = new Builder(), nrm = new Map();
    const P = (i) => [Pf[i * 3], Pf[i * 3 + 1], Pf[i * 3 + 2]], faces = [];
    for (let i = 0; i < idx.length; i += 3) { const [p, q, r] = [P(idx[i]), P(idx[i + 1]), P(idx[i + 2])], u = q.map((v, k) => v - p[k]), w = r.map((v, k) => v - p[k]), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n); if (l < 1e-12) continue; faces.push({ v: [idx[i], idx[i + 1], idx[i + 2]], n, u: n.map((c) => c / l), p: [p, q, r] }); }
    const pk = (p) => p.map((c) => Math.round(c / o.sizeM * 20000)).join();
    for (const f of faces) for (const p of f.p) { const k = pk(p); (nrm.get(k) ?? nrm.set(k, []).get(k)).push(f); }
    for (const f of faces) { // smooth across edges under 35 degrees, crisp above
      const id = f.v.map((vi, j) => { const n = [0, 0, 0]; for (const g of nrm.get(pk(f.p[j]))) if (g.u[0] * f.u[0] + g.u[1] * f.u[1] + g.u[2] * f.u[2] > 0.82) for (let k = 0; k < 3; k++) n[k] += g.n[k]; const l = Math.hypot(...n) || 1; b.style = { c: [Cf[vi * 3], Cf[vi * 3 + 1], Cf[vi * 3 + 2]], mat: wm[vi], slot: 0, flags: o.vtm1 ? FLAG.ONESIDE : 0 }; return b.vert(f.p[j], n.map((c) => c / l)); });
      b.tri(...id);
    }
    return b;
  };
  // fine: looked at from arm's length, so round things have to stay round: the smallest error that fits the count is tried first
  // aoMin: open shells; a face turned inward by the simplifier would be a black hole
  let target = o.tris ?? 9000, hi, r;
  for (;;) { hi = make(target); const lo = make(900); hi.bakeAO({ rays: 24, strength: 0.85 }); lo.bakeAO({ rays: 8, strength: 0.85 }); if (o.aoMin) for (const m of [hi, lo]) for (const v of m.v) v.ao = Math.max(v.ao, o.aoMin); r = writeVtm2(path.join(OUT, `nasa_${id}.vtm`), hi, lo, { lengthM: 0 }); if (r.bytes < (o.maxBytes ?? 200e3) || target < 3000) break; target *= 0.7; }
  console.log(id, I0.length / 3, "->", r.tHi, r.tLo, r.bytes, r.mx.map((v, k) => (v - r.mn[k]).toFixed(1)).join("x"));
  return { id: `nasa_${id}`, kind: o.kind ?? "satellite", name: o.name, shape: o.general ? "general" : "type", source: `NASA 3D Resources: ${o.src}`, licence: "public domain (US government work); credit NASA, no endorsement implied", paidSite: true, sizeM: r.mx.map((v, k) => +(v - r.mn[k]).toFixed(2)), triangles: [r.tHi, r.tLo], bytes: r.bytes };
}
fs.mkdirSync(OUT, { recursive: true });
const ids = Object.keys(NASA).filter((i) => !only || only.split(",").includes(i)), rows = [];
for (const id of ids) try { rows.push(await convert(id, NASA[id])); } catch (e) { console.log(id, "FAILED", e.stack.split("\n").slice(0, 3).join(" | ")); }
const part = path.join(OUT, `.nasa-${process.pid}.json`); fs.writeFileSync(part, JSON.stringify(rows));
