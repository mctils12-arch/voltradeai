#!/usr/bin/env node
// QC-2 (human directive 2026-08-11: "the plane need to take off from an
// airport at its height and the land at an airport at the height we need
// software for that"): prune OurAirports airports.csv (public domain /
// CC0-style DPL — https://ourairports.com/data/) into a compact runtime
// index datacore/aircraft/airports_min.json used by server/airportsIndex.
//
// Usage: node scripts/build_airports.mjs <path/to/airports.csv> [--codes]
// --codes adds today's flight plan codes (`ic`) to the list as it is and
// changes nothing else in it: airports get new codes more often than the
// whole list is taken in again.
// Keeps every open airport/seaplane base/heliport with valid coordinates;
// drops closed + balloonports. Elevation stored in METERS (archive
// convention); missing elevation stays null — never fabricated.
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import path from "node:path";

const src = process.argv[2];
if (!src) { console.error("usage: node scripts/build_airports.mjs <airports.csv>"); process.exit(1); }

// minimal RFC-4180 CSV row parser (quoted fields with embedded commas/quotes)
function parseCsvLine(line) {
  const out = [];
  let cur = "", inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQ) {
      if (ch === '"') {
        if (line[i + 1] === '"') { cur += '"'; i++; }
        else inQ = false;
      } else cur += ch;
    } else if (ch === '"') inQ = true;
    else if (ch === ",") { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

const TYPE_CODE = {
  large_airport: "L", medium_airport: "M", small_airport: "S",
  seaplane_base: "W", heliport: "H",
};

const lines = readFileSync(src, "utf-8").split("\n");
const header = parseCsvLine(lines[0]);
const col = Object.fromEntries(header.map((h, i) => [h.replace(/^"|"$/g, ""), i]));
const rows = [], codes = new Map(); // ident -> the code flight plans use, with where it is
for (let i = 1; i < lines.length; i++) {
  if (!lines[i].trim()) continue;
  const f = parseCsvLine(lines[i]);
  const ty = TYPE_CODE[f[col.type]];
  if (!ty) continue; // closed / balloonport
  const la = parseFloat(f[col.latitude_deg]);
  const lo = parseFloat(f[col.longitude_deg]);
  if (!Number.isFinite(la) || !Number.isFinite(lo)) continue;
  const elFt = parseFloat(f[col.elevation_ft]);
  const ident = f[col.ident];
  if (!ident) continue;
  const code = (f[col.icao_code] || f[col.gps_code] || "").trim().toUpperCase();
  if (/^[A-Z0-9]{3,4}$/.test(code) && code !== ident.toUpperCase() && ty !== "H" && !/duplicate/i.test(f[col.name])) codes.set(ident, { code, la, lo });
  rows.push({
    id: ident,
    n: f[col.name] || ident,
    la: +la.toFixed(4), lo: +lo.toFixed(4),
    el: Number.isFinite(elFt) ? Math.round(elFt * 0.3048) : null,
    ty,
  });
}
const dest = path.join(process.cwd(), "datacore", "aircraft", "airports_min.json");
/** `ic` on each airport whose code differs from its ident, unless another airport has that code */
function addCodes(list) {
  const idents = new Set(list.map((a) => a.id.toUpperCase())), asked = new Map();
  for (const a of list) { delete a.ic; const c = codes.get(a.id); if (c && !idents.has(c.code) && Math.abs(c.la - a.la) < 0.05 && Math.abs(c.lo - a.lo) < 0.05) asked.set(c.code, [...(asked.get(c.code) ?? []), a]); }
  let n = 0;
  for (const [code, who] of asked) if (who.length === 1) { who[0].ic = code; n++; }
  return n;
}
if (process.argv.includes("--codes")) {
  if (!existsSync(dest)) { console.error(`${dest} is missing: build the list first`); process.exit(1); }
  const have = JSON.parse(readFileSync(dest, "utf-8"));
  console.log(`${addCodes(have.airports)} of ${have.airports.length} airports have a second code`);
  writeFileSync(dest, JSON.stringify(have));
  process.exit(0);
}
addCodes(rows);
const out = {
  source: "OurAirports (ourairports.com/data, public-domain dedication)",
  built: new Date().toISOString().slice(0, 10),
  count: rows.length,
  airports: rows,
};
mkdirSync(path.dirname(dest), { recursive: true });
writeFileSync(dest, JSON.stringify(out));
console.log(`wrote ${dest}: ${rows.length} airports, ${(JSON.stringify(out).length / 1e6).toFixed(1)}MB`);
const byTy = {};
for (const r of rows) byTy[r.ty] = (byTy[r.ty] || 0) + 1;
console.log("by type:", byTy);
