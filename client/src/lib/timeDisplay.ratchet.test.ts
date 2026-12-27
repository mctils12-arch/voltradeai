// Ratchet: no NEW hand-built Zulu / UTC clock strings outside lib/timeDisplay.ts.
//
// The site-wide Local / Zulu setting (lib/timeDisplay.ts, #2084, Part 16: "every
// time on the map … goes through it. No hardcoded Zulu-only strings.") only
// works if display code formats clocks through fmtClock / fmtClockDay /
// fmtDateTime / fmtZuluClock. The 2026-12-16 dedup moved the copies it could;
// what is left is pinned below, file by file, with the reason. A new match in
// any file fails; a file whose count DROPS must lower its pin here (the
// ratchet only tightens), exactly like scripts/counter_ratchet.sh.
//
// Hermetic: `npx tsx --test client/src/lib/timeDisplay.ratchet.test.ts`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "..");

/** Display-clock shapes: an ISO string cut to its clock, a literal " UTC" or
 *  "Z" glued after an interpolated time. Parse inputs such as `${d}T12:00:00Z`
 *  do not match (no interpolation directly before the Z). */
export const CLOCK_PATTERNS: RegExp[] = [
  /toISOString\(\)\.slice\(\s*(?:11|0\s*,\s*16)\b/, // "…T16:40" cut into a clock
  /\+\s*["'`] UTC["'`]/,                             // + " UTC"
  /\}\s?UTC\b/,                                      // `${t} UTC` / {t} UTC
  /\+\s*["']Z["']/,                                  // + "Z"
  /\)\}?Z[`".\s)]/,                                  // `${x.slice(11, 16)}Z`
  /\}Z[`".\s)]/,                                     // `${hm}Z`
];

/** file (relative to client/src) -> matching lines allowed, with the reason. */
export const ALLOW: Record<string, { n: number; why: string }> = {
  "components/RegionPicker.tsx": { n: 1, why: "SVG path close command 'Z', not a clock" },
  "bot/format.ts": { n: 1, why: "trading pages (/bot) are outside the map's time setting" },
  "lib/replay/openReplay.ts": { n: 2, why: "replayLine wording pinned by openReplay.test.ts" },
  "lib/replay/straitsReplay.ts": { n: 2, why: "'hour 16 UTC' wording pinned by straitsReplay.test.ts" },
  "lib/replay/gridReplay.ts": { n: 2, why: "'hour 14 UTC' wording pinned by gridReplay.test.ts (EIA-930 hours are UTC buckets)" },
  "lib/air/closeApproachView.ts": { n: 1, why: "Zulu-mode '14:02:31 UTC' pinned by closeApproachView.test.ts" },
  "pages/datamap.tsx": { n: 13, why: "GIBS imagery DATES (a UTC day, not a clock: 7), GOES/FIRMS/NWS source stamps and the TLE epoch quoted as the source publishes them (6, not yet migrated)" },
  "pages/streams.tsx": { n: 1, why: "/streams status page, not yet migrated" },
  "pages/euPower.tsx": { n: 1, why: "ENTSO-E timestamps quoted as published, not yet migrated" },
};

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = path.join(dir, name);
    if (statSync(p).isDirectory()) walk(p, out);
    else if (/\.(ts|tsx)$/.test(name) && !/\.test\.ts$/.test(name)) out.push(p);
  }
  return out;
}

function countMatches(): Map<string, string[]> {
  const found = new Map<string, string[]>();
  for (const abs of walk(SRC)) {
    const rel = path.relative(SRC, abs).split(path.sep).join("/");
    if (rel === "lib/timeDisplay.ts") continue; // the one home of clock formatting
    const lines = readFileSync(abs, "utf8").split("\n");
    lines.forEach((line, i) => {
      if (/^\s*(\/\/|\*|\/\*)/.test(line)) return; // comments describe formats; they do not render them
      if (CLOCK_PATTERNS.some((re) => re.test(line))) {
        const arr = found.get(rel) ?? [];
        arr.push(`${rel}:${i + 1}: ${line.trim().slice(0, 140)}`);
        found.set(rel, arr);
      }
    });
  }
  return found;
}

test("no new hand-built Zulu/UTC clock strings outside lib/timeDisplay.ts", () => {
  const found = countMatches();
  const over: string[] = [];
  for (const [rel, hits] of Array.from(found)) {
    const allowed = ALLOW[rel]?.n ?? 0;
    if (hits.length > allowed) over.push(`${rel}: ${hits.length} > pinned ${allowed}\n    ${hits.join("\n    ")}`);
  }
  assert.deepEqual(over, [], "format clocks through lib/timeDisplay.ts (fmtClock / fmtClockDay / fmtDateTime / fmtZuluClock) so the Local / Zulu setting applies");
});

test("the allowlist only tightens: a pin above its file's real count must be lowered", () => {
  const found = countMatches();
  const loose = Object.entries(ALLOW)
    .filter(([rel, { n }]) => (found.get(rel)?.length ?? 0) < n)
    .map(([rel, { n }]) => `${rel}: pinned ${n}, now ${found.get(rel)?.length ?? 0}`);
  assert.deepEqual(loose, [], "lower these pins in ALLOW");
});

test("the patterns catch the shapes the dedup removed, and leave parse inputs alone", () => {
  const hit = (s: string) => CLOCK_PATTERNS.some((re) => re.test(s));
  assert.ok(hit('const zuluT = (t: number) => new Date(t).toISOString().slice(11, 19) + "Z";'));
  assert.ok(hit('return d.toISOString().slice(0, 16).replace("T", " ") + " UTC";'));
  assert.ok(hit("` · obs ${w.obsTime.slice(11, 16)}Z`"));
  assert.ok(hit("const hm = `${h}:${m}Z`;"));
  assert.ok(hit("`as received at ${at} UTC`"));
  assert.ok(!hit("Date.parse(`${d}T12:00:00Z`)"));
  assert.ok(!hit("new Date(`${iso}T00:00:00Z`)"));
});
