// Ratchet: the nautical-mile and foot factors live in lib/units.ts only.
//
// 1.852 (km per nm), 1852 (m per nm) and 0.3048 (m per ft) were defined
// separately in a dozen client files until the 2026-12-16 dedup; every one
// now imports KM_PER_NM / M_PER_NM / M_PER_FT from lib/units.ts. A literal
// reappearing anywhere else under client/src fails here. lib/mapScale.ts keeps
// its own factors by design (the scale bar's nice-number ladder). The older
// 3.28084 (ft per m, rounded) is pinned per file: it may not spread, and a
// file that drops it must lower its pin.
//
// Hermetic: `npx tsx --test client/src/lib/units.ratchet.test.ts`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KM_PER_NM, M_PER_FT, M_PER_NM } from "./units.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "..");
const EXEMPT = new Set(["lib/units.ts", "lib/mapScale.ts"]);

const FORBIDDEN = /(?<![\d.])(?:1\.852|0\.3048|1852)(?![\d])/;
const ROUNDED_FT = /(?<![\d.])(?:3\.28084|3280\.84)(?![\d])/;
/** file -> allowed lines with the rounded ft-per-m factor (not migrated: an API
 *  parameter and a vertical-speed model whose outputs tests compare exactly) */
const ROUNDED_ALLOW: Record<string, number> = {
  "lib/air/flightPlan.ts": 1,
  "lib/air/trackModel.ts": 1,
  "pages/datamap.tsx": 1,
};

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = path.join(dir, name);
    if (statSync(p).isDirectory()) walk(p, out);
    else if (/\.(ts|tsx)$/.test(name) && !/\.test\.ts$/.test(name)) out.push(p);
  }
  return out;
}

function scan(re: RegExp): Map<string, string[]> {
  const found = new Map<string, string[]>();
  for (const abs of walk(SRC)) {
    const rel = path.relative(SRC, abs).split(path.sep).join("/");
    if (EXEMPT.has(rel)) continue;
    readFileSync(abs, "utf8").split("\n").forEach((line, i) => {
      if (/^\s*(\/\/|\*|\/\*)/.test(line)) return;
      if (re.test(line)) found.set(rel, [...(found.get(rel) ?? []), `${rel}:${i + 1}: ${line.trim().slice(0, 140)}`]);
    });
  }
  return found;
}

test("the units module exports the exact factors", () => {
  assert.equal(KM_PER_NM, 1.852);
  assert.equal(M_PER_NM, 1852);
  assert.equal(M_PER_FT, 0.3048);
});

test("no 1.852 / 1852 / 0.3048 literal outside lib/units.ts (import KM_PER_NM / M_PER_NM / M_PER_FT)", () => {
  assert.deepEqual(Array.from(scan(FORBIDDEN).values()).flat(), []);
});

test("the rounded 3.28084 ft-per-m factor does not spread, and its pins only tighten", () => {
  const found = scan(ROUNDED_FT);
  const over = Array.from(found).filter(([rel, hits]) => hits.length > (ROUNDED_ALLOW[rel] ?? 0)).flatMap(([, h]) => h);
  assert.deepEqual(over, [], "use M_PER_FT from lib/units.ts");
  const loose = Object.entries(ROUNDED_ALLOW).filter(([rel, n]) => (found.get(rel)?.length ?? 0) < n).map(([rel]) => rel);
  assert.deepEqual(loose, [], "lower these pins in ROUNDED_ALLOW");
});

test("the pattern catches the old copies and leaves longer numbers alone", () => {
  for (const s of ["const NM_KM = 1.852;", "const FT = 0.3048;", "const NM_M = 1852;", "x * 1852 : 0"]) assert.ok(FORBIDDEN.test(s), s);
  for (const s of ["18520", "11.852", "0.30481", "21852"]) assert.ok(!FORBIDDEN.test(s), s);
});
