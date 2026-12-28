// The small picture of each plane type on the plane page's cards, drawn from the site's own
// 3D models (client/public/models/*.vtm). No browser and no graphics chip needed.
// Usage: npx tsx --tsconfig tsconfig.json scripts/planeapp_pictures.ts [model id ...]
import fs from "node:fs";
import sharp from "sharp";
import { AIR_MODEL_IDS } from "../client/src/lib/models/airTypes";
import { PRIVATE_PAINTS } from "../client/src/lib/models/airPaint";
import { decodeVtm2, inflateVtm } from "../client/src/lib/models/vtm2";

const W = 1280, H = 720, OUT = "client/planeapp/public/craft/", MODELS = "client/public/models/";
type V = number[];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: V) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const cross = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mix = (a: number, b: number, t: number) => a + (b - a) * t, clamp = (x: number) => Math.max(0, Math.min(1, x));
const smooth = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const hex = (c: number) => [(c >> 16) & 255, (c >> 8) & 255, c & 255].map((x) => x / 255);
/** sky above, grey ground below: what shiny parts reflect */
const around = (r: V) => { const up = smooth(-0.55, 0.05, r[2]), z = clamp(r[2]); return [[0.34, 0.62, 0.3], [0.37, 0.7, 0.46], [0.42, 0.8, 0.72]].map(([ground, low, high]) => mix(ground, mix(low, high, z), up)); };

/** the same light as the map's 3D planes: one sun, the sky, and a film curve */
function lit(srgb: V, mat: number, N: V, E: V, L: V, ao: number): V {
  if (mat === 5) return srgb; // lamps shine by themselves
  const base = srgb.map((c) => c ** 2.2), [rough, metal, f0] = ({ 1: [0.34, 0.85, 0.04], 2: [0.08, 0, 0.1], 6: [0.9, 0, 0.02], 8: [0.1, 0, 0.09] } as Record<number, V>)[mat] ?? [0.42, 0, 0.04];
  const half = unit([L[0] + E[0], L[1] + E[1], L[2] + E[2]]), nl = Math.max(dot(N, L), 0), nv = Math.max(dot(N, E), 0.02), nh = Math.max(dot(N, half), 0), vh = Math.max(dot(E, half), 0);
  const a2 = rough ** 4 + 1e-4, d = nh * nh * (a2 - 1) + 1, k = (rough + 1) ** 2 * 0.125, spec = a2 / (Math.PI * d * d) / (4 * (nl * (1 - k) + k) * (nv * (1 - k) + k));
  const sky = around(N), r = dot(N, E) * 2, mirror = around([N[0] * r - E[0], N[1] * r - E[1], N[2] * r - E[2]]), sun = [2.1, 2.0265, 1.89];
  return [0, 1, 2].map((i) => {
    const F0 = mix(f0, base[i], metal), F = F0 + (1 - F0) * (1 - vh) ** 5, Fe = F0 + (Math.max(1 - rough, F0) - F0) * (1 - nv) ** 5, diffuse = base[i] * (1 - metal);
    const c = ((diffuse / Math.PI) * 3 + Math.min(spec, 6) * F) * nl * sun[i] * mix(0.35, 1, ao) * 0.72 + diffuse * (sky[i] * 0.95 + 0.05) * ao + mirror[i] * Fe * mix(1, ao, 0.8) * (1 - rough * 0.55);
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)) ** (1 / 2.2);
  });
}
type Paint = (typeof PRIVATE_PAINTS)["jets"][number];
/** business jets wear one of the site's own private schemes: belly line and fin colour */
const PAINTED = /^(fa|glf|gl|g2|gal|cl|c25|c5|c6|c7|e5|e3|e4|lj|h25|be4|ga|f2th|f900|asta|hdjt|prm|ea5|pc24)/;
function paint(own: V, slot: number, p: V, box: { fus: V; finZ: V }, P: Paint): V {
  const [nose, length, middle, radius] = box.fus, h = (p[2] - middle) / radius, u = (nose - p[1]) / length;
  if (slot === 2 && Math.abs(p[0]) < 0.45 && p[2] > box.finZ[0] && p[2] < box.finZ[2]) return hex(P.tail);
  if (slot === 2 || slot === 3) return hex(P.body);
  if (slot !== 1 || Math.abs(p[0]) >= radius * 1.3) return own;
  if (P.sweep < 1.2 && u > P.sweep - P.lean * h) return hex(P.tail);
  const edge = P.line + P.rise * clamp((u - 0.42) / 0.58) ** 1.7;
  return hex(P.band > 0 && h > edge && h < edge + P.band ? P.accent : h > edge ? P.body : P.belly);
}

async function draw(id: string): Promise<Buffer> {
  const fine = `${MODELS}${id}-x.vtm`, raw = fs.readFileSync(fs.existsSync(fine) ? fine : `${MODELS}${id}.vtm`);
  const m = decodeVtm2(await inflateVtm(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer)), v = m.vertices, dv = new DataView(v.buffer, v.byteOffset, v.byteLength);
  const each = <T,>(f: (i: number) => T) => Array.from({ length: m.vertexCount }, (_, i) => f(i));
  const pos = each((i) => [0, 1, 2].map((k) => m.bboxMin[k] + (dv.getUint16(i * 16 + k * 2, true) / 65535) * (m.bboxMax[k] - m.bboxMin[k]))), normal = each((i) => unit([8, 9, 10].map((k) => dv.getInt8(i * 16 + k))));
  // seen from ahead, a little above and to its left
  const az = (38 * Math.PI) / 180, el = (15 * Math.PI) / 180, eye = [-Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)], right = unit(cross([0, 0, 1], eye)), up = cross(eye, right);
  const size = Math.hypot(m.bboxMax[0] - m.bboxMin[0], m.bboxMax[1] - m.bboxMin[1]), far = size * 3.2, mid = [0, 1, 2].map((k) => (m.bboxMin[k] + m.bboxMax[k]) / 2);
  const seen = pos.map((p) => { const q = p.map((x, k) => x - mid[k]), z = far - dot(q, eye); return [dot(q, right) / z, dot(q, up) / z, z]; });
  const tris: number[] = [];
  for (let i = m.hi.start; i < m.hi.start + m.hi.count; i += 3) if (![0, 1, 2].some((k) => v[m.indices[i + k] * 16 + 7] & 2)) tris.push(i);
  let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
  for (const i of tris) for (let k = 0; k < 3; k++) { const q = seen[m.indices[i + k]]; x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
  const s = Math.min((W - 30) / (x1 - x0), (H - 30) / (y1 - y0)), X = (q: V) => (q[0] - (x0 + x1) / 2) * s + W / 2, Y = (q: V) => H / 2 - (q[1] - (y0 + y1) / 2) * s;
  const depth = new Float32Array(W * H).fill(1e9), out = Buffer.alloc(W * H * 4), sun = unit([-0.35, 0.45, 0.82]), P = PAINTED.test(id) ? PRIVATE_PAINTS.jets[3] : null, box = (m as unknown as { paintBox?: { fus: V; finZ: V } }).paintBox;
  // what is solid first, then the turning propellers, which are seen through
  for (const pass of [0, 1]) for (const i of tris) {
    const t = [0, 1, 2].map((k) => m.indices[i + k]), mat = dv.getInt8(t[0] * 16 + 11), disc = mat === 7; if (disc !== (pass === 1)) continue;
    const flags = v[t[0] * 16 + 7], slot = v[t[0] * 16 + 6], a = t.map((j) => [X(seen[j]), Y(seen[j]), seen[j][2]]), area = (a[1][0] - a[0][0]) * (a[2][1] - a[0][1]) - (a[1][1] - a[0][1]) * (a[2][0] - a[0][0]); if (Math.abs(area) < 1e-6) continue;
    const span = (k: number, max: number) => [Math.max(0, Math.floor(Math.min(...a.map((q) => q[k])))), Math.min(max - 1, Math.ceil(Math.max(...a.map((q) => q[k]))))], [xa, xb] = span(0, W), [ya, yb] = span(1, H);
    for (let y = ya; y <= yb; y++) for (let x = xa; x <= xb; x++) {
      const px = x + 0.5, py = y + 0.5, w1 = ((px - a[0][0]) * (a[2][1] - a[0][1]) - (py - a[0][1]) * (a[2][0] - a[0][0])) / area, w2 = ((a[1][0] - a[0][0]) * (py - a[0][1]) - (a[1][1] - a[0][1]) * (px - a[0][0])) / area, w0 = 1 - w1 - w2; if (Math.min(w0, w1, w2) < -1e-4) continue;
      // markings lie on the skin: a hair nearer than what they are painted on
      const z = w0 * a[0][2] + w1 * a[1][2] + w2 * a[2][2] - (flags & 1 ? size * 0.002 : 0), o = y * W + x; if (z > depth[o]) continue;
      const at = (g: (j: number) => number) => w0 * g(t[0]) + w1 * g(t[1]) + w2 * g(t[2]); let n = unit([0, 1, 2].map((k) => at((j) => normal[j][k])));
      if (dot(n, eye) < 0) { if (flags & 4) continue; n = n.map((q) => -q); }
      let color = [12, 13, 14].map((k) => at((j) => v[j * 16 + k]) / 255);
      if (mat === 0 && P && box) color = paint(color, slot, [0, 1, 2].map((k) => at((j) => pos[j][k])), box, P);
      const rgb = disc ? color : lit(color, mat, n, eye, sun, at((j) => v[j * 16 + 15]) / 255), alpha = disc ? 0.28 : 1, q = o * 4, under = out[q + 3] / 255, sum = alpha + under * (1 - alpha);
      for (let k = 0; k < 3; k++) out[q + k] = Math.round((rgb[k] * 255 * alpha + out[q + k] * under * (1 - alpha)) / sum);
      out[q + 3] = Math.round(sum * 255); if (!disc) depth[o] = z;
    }
  }
  return sharp(out, { raw: { width: W, height: H, channels: 4 } }).resize(384, 216).webp({ quality: 78, alphaQuality: 80, effort: 6 }).toBuffer();
}

fs.mkdirSync(OUT, { recursive: true });
for (const id of process.argv.length > 2 ? process.argv.slice(2) : AIR_MODEL_IDS) { const b = await draw(id); fs.writeFileSync(`${OUT}${id}.webp`, b); console.log(id, b.length); }
