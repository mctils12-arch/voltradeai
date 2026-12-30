// Real stars with real distances, for the deep-space view: client/public/space/deep/stars.bin and stars.json.
//   node scripts/space/build_stars.mjs <bigsky.0.4.1.stars.csv.gz>
// SOURCE: the Big Sky catalog (github.com/steveberardi/bigsky, release v0.4.1, MIT), which carries the places, V
// magnitudes, B-V colours and parallaxes of ESA's Hipparcos catalogue (1997) and the star names the IAU has approved.
// KEPT: every star to V 7.6, and every Hipparcos star within 100 light years. A parallax under 1 mas (or none, or a
// negative one) says only "very far": such a star is put somewhere past 1,000 parsecs and flagged. Hipparcos is good to about 1 mas,
// so past 300 parsecs a distance is a rough one; those are flagged too, and the card says so.
// FORMAT, little-endian: "VTSTAR02", uint32 count, uint32 stride (10); then per star, brightest first:
//   int16 x, int16 y  direction, J2000 equatorial, octahedral
//   uint16 d          distance, parsecs = 10^(d / 65535 * 5) - 1
//   int16 V * 100;  uint8 colour (B-V + 0.5) * 100;  uint8 flags: 1 = rough distance, 2 = distance not known
import { createReadStream, readFileSync, writeFileSync } from "node:fs";
import { createGunzip } from "node:zlib";
import { createInterface } from "node:readline";
const D = Math.PI / 180, OUT = new URL("../../client/public/space/deep/", import.meta.url);
const split = (l) => { const o = []; let c = "", q = false; for (const ch of l) { if (ch === '"') q = !q; else if (ch === "," && !q) { o.push(c); c = ""; } else c += ch; } o.push(c); return o; };
// the bright-star catalogue has a colour for the few that Tycho leaves out (Sirius, Vega: too bright for it)
const old = readFileSync(new URL("../../client/public/space/bsc5.bin", import.meta.url)), bright = [];
for (let i = 0, n = old.readUInt32LE(8); i < n; i++) { const o = 16 + i * 12; bright.push({ d: [0, 2, 4].map((k) => old.readInt16LE(o + k) / 32767), v: old.readInt16LE(o + 6) / 100, r: old[o + 8], b: old[o + 10] }); }
// published B-V of the brightest, by Hipparcos number (Hipparcos main catalogue, field H37)
const KNOWN = { 32349: 0.009, 30438: 0.164, 69673: 1.239, 71683: 0.71, 71681: 0.9, 91262: -0.001, 24608: 0.795, 24436: -0.03, 37279: 0.432, 7588: -0.158, 27989: 1.5, 68702: -0.231, 97649: 0.221, 60718: -0.243, 21421: 1.538, 65474: -0.235, 80763: 1.865, 37826: 0.991, 113368: 0.145, 102098: 0.092, 62434: -0.238, 49669: -0.087, 33579: -0.211, 36850: 0.034, 61084: 1.6, 85927: -0.231, 25336: -0.224, 25428: -0.13 };
const bvOf = (dir, v) => { let best = null, m = 1 - 1e-5; for (const s of bright) { const c = s.d[0] * dir[0] + s.d[1] * dir[1] + s.d[2] * dir[2]; if (c > m && Math.abs(s.v - v) < 1) { m = c; best = s; } } if (!best) return 0.6; const q = best.b / best.r; return q >= 1 ? 0.35 - Math.min(0.55, (q - 1) * 0.9) : 0.35 + (1 - q) * 1.6; };
const rows = createInterface({ input: createReadStream(process.argv[2]).pipe(createGunzip()) });
let head = null; const out = []; let guessed = 0;
for await (const line of rows) {
  const f = split(line); if (!head) { head = Object.fromEntries(f.map((n, i) => [n, i])); continue; }
  const V = parseFloat(f[head.magnitude]), plx = parseFloat(f[head.parallax_mas]) || 0, hip = f[head.hip_id];
  if (!hip || !Number.isFinite(V) || !(V <= 7.6 || plx > 32.6)) continue;
  const ra = +f[head.ra_degrees_j2000] * D, de = +f[head.dec_degrees_j2000] * D, dir = [Math.cos(de) * Math.cos(ra), Math.cos(de) * Math.sin(ra), Math.sin(de)];
  let bv = KNOWN[parseInt(hip)] ?? parseFloat(f[head.bv]); if (!Number.isFinite(bv)) { bv = bvOf(dir, V); guessed++; }
  // too far for Hipparcos to tell: over 3,000 light years is all that is known. Put them between there and 6,500, by their
  // number, so they don't stand on a shell round the Sun that isn't there.
  const n = parseInt(hip), pc = plx >= 1 ? 1000 / plx : 1000 + 1000 * ((n * 0.6180339887) % 1);
  out.push({ dir, V, pc, bv, flags: plx < 1 ? 2 : plx < 3.3 ? 1 : 0, hip: +hip.replace(/\D.*/, ""), name: f[head.name], bayer: f[head.bayer], con: f[head.constellation] });
}
out.sort((a, b) => a.V - b.V || a.hip - b.hip);
// a double star listed once for each half with the same place and light is one star here
for (let i = out.length - 1; i > 0; i--) if (out[i].hip === out[i - 1].hip && out[i].V === out[i - 1].V) out.splice(i, 1);
const buf = Buffer.alloc(16 + out.length * 10); buf.write("VTSTAR02", 0, "latin1"); buf.writeUInt32LE(out.length, 8); buf.writeUInt32LE(10, 12);
out.forEach((s, i) => {
  const o = 16 + i * 10, l = Math.abs(s.dir[0]) + Math.abs(s.dir[1]) + Math.abs(s.dir[2]); let x = s.dir[0] / l, y = s.dir[1] / l;
  if (s.dir[2] < 0) [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
  buf.writeInt16LE(Math.round(x * 32767), o); buf.writeInt16LE(Math.round(y * 32767), o + 2);
  buf.writeUInt16LE(Math.round(Math.log10(s.pc + 1) / 5 * 65535), o + 4); buf.writeInt16LE(Math.round(s.V * 100), o + 6);
  buf[o + 8] = Math.max(0, Math.min(255, Math.round((s.bv + 0.5) * 100))); buf[o + 9] = s.flags;
});
writeFileSync(new URL("stars.bin", OUT), buf);
const names = out.map((s, i) => [i, s.hip, s.name, [s.bayer, s.con].filter(Boolean).join(" ")]).filter((r) => r[2]);
writeFileSync(new URL("stars.json", OUT), JSON.stringify({ source: "ESA Hipparcos (1997), through the Big Sky catalog v0.4.1", url: "https://github.com/steveberardi/bigsky", license: "MIT", epoch: "J2000", built: new Date().toISOString().slice(0, 10), count: out.length, columns: ["index in stars.bin", "Hipparcos number", "name", "Bayer letter and constellation"], names }));
console.log(out.length, "stars,", buf.length, "bytes,", names.length, "named,", guessed, "colours from BSC5,", out.filter((s) => s.flags & 2).length, "distance unknown,", out.filter((s) => s.flags & 1).length, "rough"); console.log(names.slice(0, 12).map((r) => r[2] + " " + out[r[0]].pc.toFixed(1) + " bv " + out[r[0]].bv.toFixed(2)).join(" | "));
