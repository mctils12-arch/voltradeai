#!/usr/bin/env node
// GRID OVERVIEW, step 1: whole lines out of ONE region's tile archive.
//
// The per-state / per-country archives (scripts/build_power_tiles.sh) hold
// every mapped line at their own max zoom; the continent files were cut with
// tippecanoe --drop-densest-as-needed, which throws features away until a tile
// fits 500 KB, so two thirds of the line length went missing and the rest drew
// as loose pieces (Mike, 2026-12-27: "very fragmented like even the high kv
// ones"). This reads a region at its max zoom, clips each piece to its tile,
// joins the pieces that meet at tile edges and drops the tower points the map
// never draws. NOTHING is bridged: two pieces are joined only where their ends
// are the same point (within the tile grid's own rounding).
//
//   node scripts/grid_overview_lines.mjs <region.pmtiles | overpass.geojson> <out-prefix>
// writes <out>.detail.ndjson (lines + substation/plant outlines, with tags)
//        <out>.trunk.ndjson  (>=100 kV only: voltage, name, operator)
//        <out>.stats.json
import { openSync, readSync, closeSync, readFileSync, writeFileSync, createWriteStream } from "node:fs";
import { gunzipSync } from "node:zlib";
import { pathToFileURL } from "node:url";

// ── voltage: the highest circuit on the towers ──────────────────────────────
/** OSM voltage tag -> highest listed volts, or -1 when untagged / not a number. "345000;138000" -> 345000 */
export function maxVolts(tag) {
  if (tag === undefined || tag === null) return -1;
  let best = -1;
  for (const part of String(tag).split(";")) {
    const s = part.trim();
    if (!/^\d+(\.\d+)?$/.test(s)) continue;
    best = Math.max(best, Number(s));
  }
  return best;
}

// ── a reader for exactly what these archives hold (PMTiles v3, gzip, MVT) ───
function varint(b, p) { let r = 0, m = 1, c; do { c = b[p.i++]; r += (c & 127) * m; m *= 128; } while (c & 128); return r; }
function directory(b) {
  const p = { i: 0 }, n = varint(b, p), e = []; let id = 0;
  for (let i = 0; i < n; i++) { id += varint(b, p); e.push({ id, run: 0, len: 0, off: 0 }); }
  for (let i = 0; i < n; i++) e[i].run = varint(b, p);
  for (let i = 0; i < n; i++) e[i].len = varint(b, p);
  for (let i = 0; i < n; i++) { const v = varint(b, p); e[i].off = v === 0 && i > 0 ? e[i - 1].off + e[i - 1].len : v - 1; }
  return e;
}
function tileZxy(id) {
  let acc = 0, z = 0;
  for (;; z++) { const n = 4 ** z; if (acc + n > id) break; acc += n; }
  let t = id - acc, x = 0, y = 0;
  for (let s = 1; s < 2 ** z; s *= 2) {
    const rx = 1 & Math.floor(t / 2), ry = 1 & (t ^ rx);
    if (ry === 0) { if (rx === 1) { x = s - 1 - x; y = s - 1 - y; } [x, y] = [y, x]; }
    x += s * rx; y += s * ry; t = Math.floor(t / 4);
  }
  return [z, x, y];
}
/** tiles of an archive: its max zoom only, or every zoom `want(z)` accepts */
export function* tilesAtMaxZoom(file, want) {
  const fd = openSync(file, "r");
  const read = (o, l) => { const b = Buffer.alloc(l); readSync(fd, b, 0, l, o); return b; };
  const h = read(0, 127), g = (o) => Number(h.readBigUInt64LE(o));
  if (h.toString("latin1", 0, 7) !== "PMTiles") throw new Error(`${file}: not a PMTiles archive`);
  const un = (b, c) => (c === 2 ? gunzipSync(b) : b);
  const maxz = h[101], ic = h[97], tc = h[98], leafAt = g(40), dataAt = g(56);
  const walk = function* (entries) {
    for (const e of entries) {
      if (e.run === 0) { yield* walk(directory(un(read(leafAt + e.off, e.len), ic))); continue; }
      const [z] = tileZxy(e.id);
      if (want ? !want(z) : z !== maxz) continue;
      const bytes = un(read(dataAt + e.off, e.len), tc);
      for (let k = 0; k < e.run; k++) { const [, x, y] = tileZxy(e.id + k); yield { z, x, y, bytes }; }
    }
  };
  try { yield* walk(directory(un(read(g(8), g(16)), ic))); } finally { closeSync(fd); }
}
const td = new TextDecoder();
export function* tileFeatures(b) {
  const fields = function* (s, e) {
    const p = { i: s };
    while (p.i < e) {
      const k = varint(b, p), t = k & 7, n = k >>> 3;
      if (t === 0) yield [n, varint(b, p)];
      else if (t === 2) { const l = varint(b, p); yield [n, p.i, p.i + l]; p.i += l; }
      else if (t === 5) { yield [n, b.readFloatLE(p.i)]; p.i += 4; } else if (t === 1) { yield [n, b.readDoubleLE(p.i)]; p.i += 8; } else throw new Error("bad tile");
    }
  };
  for (const L of fields(0, b.length)) {
    if (L[0] !== 3) continue;
    const keys = [], vals = [], feats = []; let ext = 4096;
    for (const f of fields(L[1], L[2])) {
      if (f[0] === 2) feats.push(f); else if (f[0] === 3) keys.push(td.decode(b.subarray(f[1], f[2])));
      else if (f[0] === 5) ext = f[1];
      else if (f[0] === 4) { let v; for (const q of fields(f[1], f[2])) v = q[0] === 1 ? td.decode(b.subarray(q[1], q[2])) : q[0] === 6 ? (q[1] % 2 ? -(q[1] + 1) / 2 : q[1] / 2) : q[1]; vals.push(v); }
    }
    for (const f of feats) {
      let type = 0, tg, gm;
      for (const q of fields(f[1], f[2])) { if (q[0] === 3) type = q[1]; else if (q[0] === 2) tg = q; else if (q[0] === 4) gm = q; }
      if (type === 1 || !gm) continue; // towers: points, never drawn by the grid layers
      const props = {};
      if (tg) { const p = { i: tg[1] }; while (p.i < tg[2]) { const k = varint(b, p), v = varint(b, p); props[keys[k]] = vals[v]; } }
      const parts = []; let cur, x = 0, y = 0; const p = { i: gm[1] };
      while (p.i < gm[2]) {
        const c = varint(b, p), op = c & 7; if (op === 7) { cur.push(cur[0]); continue; }
        for (let i = c >>> 3; i > 0; i--) {
          const a = varint(b, p), d = varint(b, p);
          x += a % 2 ? -(a + 1) / 2 : a / 2; y += d % 2 ? -(d + 1) / 2 : d / 2;
          if (op === 1) parts.push((cur = [])); cur.push([x, y]);
        }
      }
      yield { type, props, parts, ext };
    }
  }
}

// ── clip to the tile, then join ends ────────────────────────────────────────
/** the runs of a line inside [0, ext] on both axes; cut points are rounded to the tile grid */
export function clipLine(line, ext) {
  const out = []; let cur = null;
  for (let i = 1; i < line.length; i++) {
    const [x0, y0] = line[i - 1], [x1, y1] = line[i], dx = x1 - x0, dy = y1 - y0;
    let t0 = 0, t1 = 1, ok = true;
    for (const [p, q] of [[-dx, x0], [dx, ext - x0], [-dy, y0], [dy, ext - y0]]) {
      if (p === 0) { if (q < 0) ok = false; continue; }
      const r = q / p; if (p < 0) t0 = Math.max(t0, r); else t1 = Math.min(t1, r);
    }
    if (!ok || t0 >= t1) { if (cur) { out.push(cur); cur = null; } continue; }
    const at = (t) => [Math.round(x0 + t * dx), Math.round(y0 + t * dy)];
    if (!cur || t0 > 0) { if (cur) out.push(cur); cur = [at(t0)]; }
    cur.push(at(t1));
    if (t1 < 1) { out.push(cur); cur = null; }
  }
  if (cur) out.push(cur);
  return out.filter((l) => l.some((p) => p[0] !== l[0][0] || p[1] !== l[0][1]));
}

/** join lines of one group end to end. Ends meet when they are within `tol` grid units
 *  (the rounding of one point stored in two tiles), never across a real gap. */
export function joinLines(lines, tol = 2) {
  const cell = tol + 1, grid = new Map();
  const key = (x, y) => `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
  const ends = []; // {line, end, used}
  lines.forEach((l, li) => [0, 1].forEach((e) => {
    const p = e ? l[l.length - 1] : l[0], rec = { li, e, p, mate: null }; ends.push(rec);
    const k = key(...p); const a = grid.get(k); if (a) a.push(rec); else grid.set(k, [rec]);
  }));
  for (const r of ends) {
    if (r.mate) continue;
    let best = null, bd = Infinity; const cx = Math.floor(r.p[0] / cell), cy = Math.floor(r.p[1] / cell);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const o of grid.get(`${cx + i},${cy + j}`) || []) {
      if (o.mate || o.li === r.li) continue;
      const d = Math.max(Math.abs(o.p[0] - r.p[0]), Math.abs(o.p[1] - r.p[1]));
      if (d <= tol && d < bd) { bd = d; best = o; }
    }
    if (best) { r.mate = best; best.mate = r; }
  }
  const done = new Uint8Array(lines.length), out = [];
  const walk = (li, fromEnd) => { // walk away from `fromEnd`
    const pts = [];
    let cur = li, enter = fromEnd;
    while (!done[cur]) {
      done[cur] = 1;
      const l = enter === 0 ? lines[cur] : [...lines[cur]].reverse();
      for (const p of l) { const q = pts[pts.length - 1]; if (!q || q[0] !== p[0] || q[1] !== p[1]) pts.push(p); }
      const exit = ends[cur * 2 + (enter === 0 ? 1 : 0)].mate; if (!exit) break;
      cur = exit.li; enter = exit.e;
    }
    return pts;
  };
  for (const r of ends) if (!r.mate && !done[r.li]) out.push(walk(r.li, r.e));
  lines.forEach((_, li) => { if (!done[li]) out.push(walk(li, 0)); }); // closed loops
  return out;
}

// every tag the line's click card and tap-to-trace read (client/src/lib/linePick.ts, lineTrace.ts)
const KEEP = ["name", "voltage", "ref", "operator", "owner", "circuits", "cables", "frequency", "location", "line", "wires", "start_date"];
/** an Overpass extract as GeoJSON (ways with `power_type` and the usual tags) as one tile of the same shape the
 *  archives give, on the zoom-9 grid the region files are cut to, so both sources round to the same points */
function* geojsonTile(file) {
  const Z = 9, ext = 4096, w = 2 ** Z * ext;
  const X = ([lng, lat]) => [Math.round(((lng + 180) / 360) * w), Math.round((0.5 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / (2 * Math.PI)) * w)];
  for (const f of JSON.parse(readFileSync(file, "utf8")).features) {
    if (f.geometry?.type !== "LineString" || f.geometry.coordinates.length < 2) continue;
    yield { type: 2, props: { ...f.properties, power: f.properties.power_type ?? "line" }, parts: [f.geometry.coordinates.map(X)], ext };
  }
}
const round6 = (n) => Math.round(n * 1e6) / 1e6;

function main([file, out]) {
  const lines = new Map(), polys = []; let n = 1, stats = { file, pieces: 0, joined: 0, trunk: 0, km: {}, polys: 0 };
  const seenPoly = new Set();
  const geojson = file.endsWith(".geojson");
  for (const t of geojson ? [{ z: 9, x: 0, y: 0 }] : tilesAtMaxZoom(file)) {
    n = 2 ** t.z;
    for (const f of geojson ? geojsonTile(file) : tileFeatures(t.bytes)) {
      const kind = f.props.power;
      const X = (p) => [p[0] + t.x * f.ext, p[1] + t.y * f.ext];
      if (f.type === 2 && (kind === "line" || kind === "minor_line" || kind === "cable")) {
        const props = { power: kind }; for (const k of KEEP) if (f.props[k] !== undefined && f.props[k] !== "") props[k] = f.props[k];
        const gk = JSON.stringify(props); let g = lines.get(gk); if (!g) lines.set(gk, (g = { props, ext: f.ext, parts: [] }));
        for (const part of f.parts) for (const c of geojson ? [part] : clipLine(part, f.ext)) { g.parts.push(c.map(X)); stats.pieces++; }
      } else if (f.type === 3 && (kind === "substation" || kind === "plant")) {
        const props = { power: kind }; for (const k of ["name", "voltage", "operator"]) if (f.props[k]) props[k] = f.props[k];
        // a polygon crossing a tile edge is stored once per tile, clipped to its buffer: keep each piece once
        const k = JSON.stringify([props, f.parts.map((r) => r.map(X))]); if (seenPoly.has(k)) continue; seenPoly.add(k);
        polys.push({ props, ext: f.ext, rings: f.parts.map((r) => r.map(X)) });
      }
    }
  }
  const lonlat = (p, ext) => { const w = n * ext; return [round6((p[0] / w) * 360 - 180), round6((Math.atan(Math.sinh(Math.PI * (1 - (2 * p[1]) / w))) * 180) / Math.PI)]; };
  const R = 6371.0088, km = (c) => { let s = 0; for (let i = 1; i < c.length; i++) { const la = (c[i][1] + c[i - 1][1]) * Math.PI / 360; s += Math.hypot((c[i][0] - c[i - 1][0]) * Math.cos(la), c[i][1] - c[i - 1][1]) * Math.PI / 180 * R; } return s; };
  const det = createWriteStream(`${out}.detail.ndjson`), tr = createWriteStream(`${out}.trunk.ndjson`), byV = new Map();
  for (const g of lines.values()) {
    const v = maxVolts(g.props.voltage), cls = v < 0 ? "unknown" : v >= 230000 ? "hv" : v >= 100000 ? "mv" : "low";
    for (const l of joinLines(g.parts)) {
      const c = l.map((p) => lonlat(p, g.ext)); stats.joined++; stats.km[cls] = (stats.km[cls] || 0) + km(c);
      det.write(JSON.stringify({ type: "Feature", properties: { ...g.props, v }, geometry: { type: "LineString", coordinates: c } }) + "\n");
      if (v >= 100000) { const { name, operator, voltage } = g.props, k = JSON.stringify([v, g.ext, name, operator, voltage]); let b = byV.get(k); if (!b) byV.set(k, (b = { props: { power: "line", name, operator, voltage, v, t: 1 }, ext: g.ext, parts: [] })); b.parts.push(l); }
    }
  }
  for (const b of byV.values()) for (const l of joinLines(b.parts)) {
    stats.trunk++; tr.write(JSON.stringify({ type: "Feature", properties: b.props, geometry: { type: "LineString", coordinates: l.map((p) => lonlat(p, b.ext)) } }) + "\n");
  }
  for (const q of polys) { stats.polys++; det.write(JSON.stringify({ type: "Feature", properties: q.props, geometry: { type: "Polygon", coordinates: q.rings.map((r) => r.map((p) => lonlat(p, q.ext))) } }) + "\n"); }
  for (const k in stats.km) stats.km[k] = Math.round(stats.km[k]);
  det.end(); tr.end(); writeFileSync(`${out}.stats.json`, JSON.stringify(stats));
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main(process.argv.slice(2));
